/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_pipeline_cache_key.h"

#include <string.h>

#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_limits.h"
#include "pvr_sampler.h"

#include "pco/pco_data.h"

#include "vk_descriptor_set_layout.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"
#include "vk_ycbcr_conversion.h"

#include "util/macros.h"
#include "util/u_math.h"

/* Conservative structural limits for the layout walker.  They bound the work
 * done while building a key before anything is compiled.
 */
#define PVR_KEY_MAX_BINDINGS_PER_SET 4096u
#define PVR_KEY_MAX_IMMUTABLE_SAMPLERS 4096u

void
pvr_key_bytes(struct pvr_pipeline_key *key, const void *data, size_t size)
{
   const uint8_t *bytes = data;

   while (size) {
      const size_t space = sizeof(key->run) - key->size;
      const size_t copy = MIN2(size, space);

      memcpy(key->run + key->size, bytes, copy);
      key->size += copy;
      bytes += copy;
      size -= copy;

      if (key->size == sizeof(key->run)) {
         _mesa_blake3_update(&key->hash, key->run, key->size);
         key->size = 0;
      }
   }
}

void
pvr_key_u32(struct pvr_pipeline_key *key, uint32_t word)
{
   const uint8_t bytes[4] = {
      word & 0xffu,
      (word >> 8) & 0xffu,
      (word >> 16) & 0xffu,
      word >> 24,
   };

   pvr_key_bytes(key, bytes, sizeof(bytes));
}

void
pvr_key_u64(struct pvr_pipeline_key *key, uint64_t value)
{
   pvr_key_u32(key, (uint32_t)value);
   pvr_key_u32(key, (uint32_t)(value >> 32));
}

void
pvr_key_finish(struct pvr_pipeline_key *key, blake3_hash *out)
{
   _mesa_blake3_update(&key->hash, key->run, key->size);
   key->size = 0;
   _mesa_blake3_final(&key->hash, *out);
}

static bool
pvr_key_stage_mask_supported(VkShaderStageFlags stages)
{
   const VkShaderStageFlags supported = VK_SHADER_STAGE_COMPUTE_BIT |
                                       VK_SHADER_STAGE_VERTEX_BIT |
                                       VK_SHADER_STAGE_FRAGMENT_BIT;

   /* The broad aliases are meaningful Vulkan masks even though this driver
    * only implements three stages.  Keep the exact bits in the key.
    */
   if (stages == VK_SHADER_STAGE_ALL || stages == VK_SHADER_STAGE_ALL_GRAPHICS)
      return true;

   return stages != 0 && (stages & ~supported) == 0;
}

static bool
pvr_key_ycbcr_state_supported(const struct vk_ycbcr_conversion_state *state)
{
   if (!vk_format_get_ycbcr_info(state->format))
      return false;

   switch (state->ycbcr_model) {
   case VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY:
   case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_IDENTITY:
   case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709:
   case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601:
   case VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020:
      break;
   default:
      return false;
   }

   switch (state->ycbcr_range) {
   case VK_SAMPLER_YCBCR_RANGE_ITU_FULL:
   case VK_SAMPLER_YCBCR_RANGE_ITU_NARROW:
      break;
   default:
      return false;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(state->mapping); i++) {
      switch (state->mapping[i]) {
      case VK_COMPONENT_SWIZZLE_IDENTITY:
      case VK_COMPONENT_SWIZZLE_ZERO:
      case VK_COMPONENT_SWIZZLE_ONE:
      case VK_COMPONENT_SWIZZLE_R:
      case VK_COMPONENT_SWIZZLE_G:
      case VK_COMPONENT_SWIZZLE_B:
      case VK_COMPONENT_SWIZZLE_A:
         break;
      default:
         return false;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(state->chroma_offsets); i++) {
      switch (state->chroma_offsets[i]) {
      case VK_CHROMA_LOCATION_COSITED_EVEN:
      case VK_CHROMA_LOCATION_MIDPOINT:
         break;
      default:
         return false;
      }
   }

   switch (state->chroma_filter) {
   case VK_FILTER_NEAREST:
   case VK_FILTER_LINEAR:
      break;
   default:
      return false;
   }

   return true;
}

/* Opaque sampler state, packed semantically.
 *
 * Word 0 bits 50..55 are the border palette index (and overlap the YUV plane
 * address field) and bits 56..58 hold the W address mode.  The palette index
 * is never part of the key: it depends on table insertion order.  For a YCbCr
 * sampler bits 50..63 are a plane address field that descriptor writes patch,
 * so they must be zero in the immutable template.  Word 1 only carries the
 * seamless-cube bit in bit 63; the lower bits are plane addresses.
 */
static bool
pvr_key_sampler_words(struct pvr_pipeline_key *key,
                      const uint64_t words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS],
                      bool converted)
{
   uint64_t word0 = words[0];
   const uint64_t word1 = words[1];

   static_assert(ROGUE_NUM_TEXSTATE_SAMPLER_WORDS == 2,
                 "sampler word layout changed");

   if (converted) {
      if (word0 & (UINT64_MAX << 50))
         return false;
   } else {
      word0 &= ~(UINT64_C(0x3f) << 50);
   }

   if (word1 & (UINT64_MAX >> 1))
      return false;

   pvr_key_u64(key, word0);
   pvr_key_u64(key, word1);
   return true;
}

static bool
pvr_key_sampler(struct pvr_pipeline_key *key, const struct pvr_sampler *sampler)
{
   const struct pvr_sampler_descriptor *desc;
   const bool converted = sampler->vk.ycbcr_conversion != NULL;

   if (!sampler->cache_key_supported)
      return false;

   desc = &sampler->descriptor;

   /* The descriptor is packed; copy each word pair before taking its
    * address so the walker never forms a misaligned pointer.
    */
   uint64_t words[ROGUE_NUM_TEXSTATE_SAMPLER_WORDS];
   memcpy(words, desc->words, sizeof(words));
   if (!pvr_key_sampler_words(key, words, converted))
      return false;
   for (unsigned i = 0; i < PCO_SAMPLER_META_COUNT; i++)
      pvr_key_u32(key, desc->meta[i]);
   memcpy(words, desc->gather_words, sizeof(words));
   if (!pvr_key_sampler_words(key, words, converted))
      return false;
   memcpy(words, desc->min_words, sizeof(words));
   if (!pvr_key_sampler_words(key, words, converted))
      return false;

   pvr_key_u32(key, sampler->vk.flags);
   pvr_key_u32(key, sampler->vk.reduction_mode);
   pvr_key_u32(key, sampler->vk.border_color);
   pvr_key_u32(key, sampler->vk.format);
   for (unsigned i = 0; i < ARRAY_SIZE(sampler->vk.border_color_value.uint32); i++)
      pvr_key_u32(key, sampler->vk.border_color_value.uint32[i]);

   pvr_key_u32(key, converted);
   if (converted) {
      const struct vk_ycbcr_conversion_state *state =
         &sampler->vk.ycbcr_conversion->state;

      if (!pvr_key_ycbcr_state_supported(state))
         return false;

      pvr_key_u32(key, state->format);
      pvr_key_u32(key, state->ycbcr_model);
      pvr_key_u32(key, state->ycbcr_range);
      for (unsigned i = 0; i < ARRAY_SIZE(state->mapping); i++)
         pvr_key_u32(key, state->mapping[i]);
      for (unsigned i = 0; i < ARRAY_SIZE(state->chroma_offsets); i++)
         pvr_key_u32(key, state->chroma_offsets[i]);
      pvr_key_u32(key, state->chroma_filter);
      pvr_key_u32(key, state->chroma_reconstruction);
   }

   return true;
}

static bool
pvr_key_immutable_samplers(struct pvr_pipeline_key *key,
                           const struct pvr_descriptor_set_layout_binding *binding,
                           uint32_t *immutable_total)
{
   for (unsigned i = 0; i < binding->immutable_sampler_count; i++) {
      const struct pvr_sampler *sampler = binding->immutable_samplers[i];

      pvr_key_u32(key, sampler != NULL);
      if (!sampler)
         return false;
      if (!pvr_key_sampler(key, sampler))
         return false;
   }

   uint32_t total;
   if (__builtin_add_overflow(*immutable_total,
                             binding->immutable_sampler_count, &total) ||
       total > PVR_KEY_MAX_IMMUTABLE_SAMPLERS)
      return false;

   *immutable_total = total;
   return true;
}

static bool
pvr_key_set_layout(struct pvr_pipeline_key *key,
                   const struct pvr_descriptor_set_layout *set,
                   uint32_t *immutable_total)
{
   const VkDescriptorSetLayoutCreateFlags allowed_set_flags =
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   uint32_t descriptors = 0, immutables = 0, dynamics = 0, stages = 0;
   uint32_t expected_byte = 0, expected_dyn = 0;
   uint64_t bytes = 0;

   if (!set->cache_key_supported)
      return false;
   if (set->vk.flags & ~allowed_set_flags)
      return false;
   if (set->binding_count > PVR_KEY_MAX_BINDINGS_PER_SET)
      return false;
   if (set->descriptor_count > PVR_MAX_DESCRIPTORS_PER_SET)
      return false;

   pvr_key_u32(key, set->vk.flags);
   pvr_key_u32(key, set->descriptor_count);
   pvr_key_u32(key, set->dynamic_buffer_count);
   pvr_key_u32(key, set->binding_count);
   pvr_key_u32(key, set->immutable_sampler_count);
   pvr_key_u32(key, set->stage_flags);
   pvr_key_u32(key, set->size);

   for (unsigned b = 0; b < set->binding_count; b++) {
      const struct pvr_descriptor_set_layout_binding *binding =
         &set->bindings[b];
      const bool present = binding->descriptor_count != 0;
      const bool dynamic = vk_descriptor_type_is_dynamic(binding->type);
      uint64_t descriptor_bytes = 0, end;
      uint32_t total;

      pvr_key_u32(key, present);
      if (!present)
         continue;

      if (!pvr_descriptor_type_supported(binding->type))
         return false;

      /* Update-after-bind is only admitted on inline uniform blocks. */
      if (binding->flags &
          ~(binding->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
               ? (VkDescriptorBindingFlags)VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT
               : 0))
         return false;

      if (!pvr_key_stage_mask_supported(binding->stage_flags))
         return false;

      if (binding->descriptor_count > PVR_MAX_DESCRIPTORS_PER_SET)
         return false;

      if (binding->stride != pvr_descriptor_size(binding->type))
         return false;

      const uint32_t expected_immutable =
         binding->immutable_samplers ? binding->descriptor_count : 0;
      if (binding->immutable_sampler_count != expected_immutable)
         return false;
      if (binding->immutable_sampler_count && !binding->immutable_samplers)
         return false;

      if (dynamic) {
         if (binding->offset != UINT32_MAX ||
             binding->dynamic_buffer_idx != expected_dyn)
            return false;
         if ((uint64_t)binding->dynamic_buffer_idx +
                binding->descriptor_count >
             set->dynamic_buffer_count)
            return false;
         expected_dyn += binding->descriptor_count;
      } else {
         if (binding->dynamic_buffer_idx != UINT32_MAX ||
             binding->offset != expected_byte)
            return false;
         if (__builtin_mul_overflow((uint64_t)binding->descriptor_count,
                                   (uint64_t)binding->stride,
                                   &descriptor_bytes) ||
             __builtin_add_overflow((uint64_t)binding->offset,
                                    descriptor_bytes, &end) ||
             end > set->size)
            return false;
         expected_byte = end;
      }

      pvr_key_u32(key, binding->type);
      pvr_key_u32(key, binding->flags);
      pvr_key_u32(key, binding->stage_flags);
      pvr_key_u32(key, binding->descriptor_count);
      pvr_key_u32(key, binding->offset);
      pvr_key_u32(key, binding->dynamic_buffer_idx);
      pvr_key_u32(key, binding->stride);
      pvr_key_u32(key, binding->immutable_sampler_count);

      if (!pvr_key_immutable_samplers(key, binding, immutable_total))
         return false;

      if (__builtin_add_overflow(descriptors, binding->descriptor_count,
                                &total))
         return false;
      descriptors = total;

      if (__builtin_add_overflow(immutables, binding->immutable_sampler_count,
                                &total))
         return false;
      immutables = total;

      if (dynamic) {
         if (__builtin_add_overflow(dynamics, binding->descriptor_count,
                                   &total))
            return false;
         dynamics = total;
      } else {
         bytes += descriptor_bytes;
      }

      stages |= binding->stage_flags;
   }

   if (descriptors != set->descriptor_count ||
       immutables != set->immutable_sampler_count ||
       dynamics != set->dynamic_buffer_count ||
       expected_byte != set->size || bytes != set->size ||
       stages != set->stage_flags)
      return false;

   return true;
}

bool
pvr_pipeline_layout_key(struct pvr_pipeline_key *key,
                        UNUSED const struct pvr_device *device,
                        const struct vk_pipeline_layout *layout)
{
   VkPushConstantRange ranges[MESA_VK_MAX_PUSH_CONSTANT_RANGES];
   uint32_t running_dynamic = 0;
   uint32_t immutable_total = 0;
   bool push_seen = false;

   if (!layout)
      return false;

   if (layout->set_count >
       MIN2(PVR_MAX_DESCRIPTOR_SETS, ARRAY_SIZE(layout->set_layouts)))
      return false;

   if (layout->create_flags &
       ~VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT)
      return false;

   if (layout->push_descriptor_idx != UINT32_MAX &&
       layout->push_descriptor_idx >= layout->set_count)
      return false;

   if (layout->push_range_count > ARRAY_SIZE(ranges))
      return false;

   for (unsigned r = 0; r < layout->push_range_count; r++) {
      const VkPushConstantRange *range = &layout->push_ranges[r];
      const uint64_t end = (uint64_t)range->offset + range->size;

      if (!range->size || (range->offset & 3) || (range->size & 3))
         return false;
      if (!pvr_key_stage_mask_supported(range->stageFlags))
         return false;
      if (end > PVR_MAX_PUSH_CONSTANTS_SIZE)
         return false;

      ranges[r] = *range;
   }

   /* Sort a local copy: the Vulkan object is shared and must not change. */
   for (unsigned i = 1; i < layout->push_range_count; i++) {
      const VkPushConstantRange range = ranges[i];
      unsigned j = i;

      while (j > 0 &&
             (ranges[j - 1].offset > range.offset ||
              (ranges[j - 1].offset == range.offset &&
               (ranges[j - 1].size > range.size ||
                (ranges[j - 1].size == range.size &&
                 ranges[j - 1].stageFlags > range.stageFlags))))) {
         ranges[j] = ranges[j - 1];
         j--;
      }
      ranges[j] = range;
   }

   pvr_key_u32(key, layout->create_flags);
   pvr_key_u32(key, layout->set_count);
   pvr_key_u32(key, layout->push_descriptor_idx);

   for (unsigned s = 0; s < layout->set_count; s++) {
      const struct vk_descriptor_set_layout *vk_set = layout->set_layouts[s];
      const struct pvr_descriptor_set_layout *set;

      pvr_key_u32(key, vk_set != NULL);
      pvr_key_u32(key, layout->dynamic_descriptor_offset[s]);
      if (layout->dynamic_descriptor_offset[s] != running_dynamic)
         return false;
      if (!vk_set)
         continue;

      set = vk_to_pvr_descriptor_set_layout(
         (struct vk_descriptor_set_layout *)vk_set);

      if (vk_set->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) {
         if (layout->push_descriptor_idx != s)
            return false;
         push_seen = true;
      }

      if (!pvr_key_set_layout(key, set, &immutable_total))
         return false;

      if (__builtin_add_overflow(running_dynamic,
                                set->dynamic_buffer_count,
                                &running_dynamic))
         return false;
   }

   if (layout->push_descriptor_idx != UINT32_MAX && !push_seen)
      return false;

   pvr_key_u32(key, layout->push_range_count);
   for (unsigned r = 0; r < layout->push_range_count; r++) {
      pvr_key_u32(key, ranges[r].offset);
      pvr_key_u32(key, ranges[r].size);
      pvr_key_u32(key, ranges[r].stageFlags);
   }

   return true;
}
