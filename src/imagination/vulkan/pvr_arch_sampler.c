/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_sampler.h"

#include "vk_log.h"
#include "util/u_math.h"

#include "pvr_border.h"
#include "pvr_csb.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_physical_device.h"

static uint32_t
pvr_sampler_get_hw_filter_from_vk(const struct pvr_device_info *dev_info,
                                  VkFilter filter)
{
   switch (filter) {
   case VK_FILTER_NEAREST:
      return ROGUE_TEXSTATE_FILTER_POINT;
   case VK_FILTER_LINEAR:
      return ROGUE_TEXSTATE_FILTER_LINEAR;
   default:
      UNREACHABLE("Unknown filter type.");
   }
}

static uint32_t
pvr_sampler_get_hw_addr_mode_from_vk(VkSamplerAddressMode addr_mode)
{
   switch (addr_mode) {
   case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_REPEAT;
   case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   case VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP_ONCE_THEN_CLAMP;
   case VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   default:
      UNREACHABLE("Invalid sampler address mode.");
   }
}

static bool
pvr_sampler_cache_key_supported(const VkSamplerCreateInfo *info)
{
   if (info->flags & ~VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT)
      return false;

   if (vk_border_color_is_custom(info->borderColor))
      return false;

   for (const VkBaseInStructure *ext = info->pNext; ext; ext = ext->pNext) {
      switch (ext->sType) {
      case VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO:
      case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO:
         break;
      default:
         return false;
      }
   }

   const VkSamplerReductionModeCreateInfo *reduction =
      vk_find_struct_const(info->pNext, SAMPLER_REDUCTION_MODE_CREATE_INFO);
   if (reduction) {
      switch (reduction->reductionMode) {
      case VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE:
      case VK_SAMPLER_REDUCTION_MODE_MIN:
      case VK_SAMPLER_REDUCTION_MODE_MAX:
         break;
      default:
         return false;
      }
   }

   return true;
}

VkResult PVR_PER_ARCH(CreateSampler)(VkDevice _device,
                                     const VkSamplerCreateInfo *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     VkSampler *pSampler)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   struct pvr_sampler *sampler;
   float lod_rounding_bias;
   VkFilter min_filter;
   VkFilter mag_filter;
   VkResult result;
   float min_lod;
   float max_lod;

   sampler =
      vk_sampler_create(&device->vk, pCreateInfo, pAllocator, sizeof(*sampler));
   if (!sampler) {
      result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_out;
   }

   mag_filter = pCreateInfo->magFilter;
   min_filter = pCreateInfo->minFilter;

   result = pvr_arch_border_color_table_get_or_create_entry(
      device,
      sampler,
      device->border_color_table,
      &sampler->border_color_table_index);
   if (result != VK_SUCCESS)
      goto err_free_sampler;

   if (PVR_HAS_QUIRK(&device->pdevice->dev_info, 51025)) {
      /* The min/mag filters may need adjustment here, the GPU should decide
       * which of the two filters to use based on the clamped LOD value: LOD
       * <= 0 implies magnification, while LOD > 0 implies minification.
       *
       * As a workaround, we override magFilter with minFilter if we know that
       * the magnification filter will never be used due to clamping anyway
       * (i.e. minLod > 0). Conversely, we override minFilter with magFilter
       * if maxLod <= 0.
       */
      if (pCreateInfo->minLod > 0.0f) {
         /* The clamped LOD will always be positive => always minify. */
         mag_filter = pCreateInfo->minFilter;
      }

      if (pCreateInfo->maxLod <= 0.0f) {
         /* The clamped LOD will always be negative or zero => always
          * magnify.
          */
         min_filter = pCreateInfo->magFilter;
      }
   }

   if (pCreateInfo->compareEnable) {
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         pCreateInfo->compareOp;
   } else {
      sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] =
         VK_COMPARE_OP_NEVER;
   }

   /* GE8320 has no enhanced TPU border colour table, so its compressed
    * border entry stores a raw ETC2 block.  An ETC2 RGB8A1 punchthrough block
    * can only decode transparent texels as (0, 0, 0, 0), and ETC2 gather taps
    * on border lanes lose custom border values.  Pass the linear clamped RGB
    * bits (and quantized alpha for gather) through the sampler metadata dwords
    * so the shader can apply additive punchthrough correction or gather lane
    * replacement.
    */
   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, sampler_etc2_border_meta) &&
       pCreateInfo->borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) {
      const float r = CLAMP(sampler->vk.border_color_value.float32[0], 0.0f, 1.0f);
      const float g = CLAMP(sampler->vk.border_color_value.float32[1], 0.0f, 1.0f);
      const float b = CLAMP(sampler->vk.border_color_value.float32[2], 0.0f, 1.0f);

      bool punchthrough = sampler->vk.border_color_value.float32[3] < 0.5f &&
          (sampler->vk.border_color_value.float32[0] != 0.0f ||
           sampler->vk.border_color_value.float32[1] != 0.0f ||
           sampler->vk.border_color_value.float32[2] != 0.0f);
      bool gather = sampler->vk.format == VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK ||
                    sampler->vk.format == VK_FORMAT_ETC2_R8G8B8A1_UNORM_BLOCK ||
                    sampler->vk.format == VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK;

      if (punchthrough || gather) {
         sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_R] = fui(r);
         sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_G] = fui(g);
         sampler->descriptor.meta[PCO_SAMPLER_META_BORDER_B] = fui(b);
         if (punchthrough)
            sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] |=
               PCO_SAMPLER_BORDER_PUNCHTHROUGH;
         if (gather) {
            unsigned alpha = float_to_ubyte(sampler->vk.border_color_value.float32[3]);
            sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] |=
               PCO_SAMPLER_BORDER_GATHER |
               (alpha << PCO_SAMPLER_BORDER_ALPHA_SHIFT);
         }
      }
   }

   pvr_csb_pack (&sampler->descriptor.words[0], TEXSTATE_SAMPLER_WORD0, word) {
      const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
      const float lod_clamp_max = (float)ROGUE_TEXSTATE_CLAMP_MAX /
                                  (1 << ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);
      const float max_dadjust = ((float)(ROGUE_TEXSTATE_DADJUST_MAX_UINT -
                                         ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
                                (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);
      const float min_dadjust = ((float)(ROGUE_TEXSTATE_DADJUST_MIN_UINT -
                                         ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
                                (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);

      word.magfilter = pvr_sampler_get_hw_filter_from_vk(dev_info, mag_filter);
      word.minfilter = pvr_sampler_get_hw_filter_from_vk(dev_info, min_filter);

      if (pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR)
         word.mipfilter = true;

      word.addrmode_u =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeU);
      word.addrmode_v =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeV);
      word.addrmode_w =
         pvr_sampler_get_hw_addr_mode_from_vk(pCreateInfo->addressModeW);

      /* The Vulkan 1.0.205 spec says:
       *
       *    The absolute value of mipLodBias must be less than or equal to
       *    VkPhysicalDeviceLimits::maxSamplerLodBias.
       */
      word.dadjust =
         ROGUE_TEXSTATE_DADJUST_ZERO_UINT +
         util_signed_fixed(
            CLAMP(pCreateInfo->mipLodBias, min_dadjust, max_dadjust),
            ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);

      word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_DISABLED;
      if (pCreateInfo->anisotropyEnable) {
         if (pCreateInfo->maxAnisotropy >= 16.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X16;
         else if (pCreateInfo->maxAnisotropy >= 8.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X8;
         else if (pCreateInfo->maxAnisotropy >= 4.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X4;
         else if (pCreateInfo->maxAnisotropy >= 2.0f)
            word.anisoctl = ROGUE_TEXSTATE_ANISOCTL_X2;
      }

      if (PVR_HAS_QUIRK(&device->pdevice->dev_info, 51025) &&
          pCreateInfo->mipmapMode == VK_SAMPLER_MIPMAP_MODE_NEAREST) {
         /* When MIPMAP_MODE_NEAREST is enabled, the LOD level should be
          * selected by adding 0.5 and then truncating the input LOD value.
          * This hardware adds the 0.5 bias before clamping against
          * lodmin/lodmax, while Vulkan specifies the bias to be added after
          * clamping. We compensate for this difference by adding the 0.5
          * bias to the LOD bounds, too.
          */
         lod_rounding_bias = 0.5f;
      } else {
         lod_rounding_bias = 0.0f;
      }

      min_lod = pCreateInfo->minLod + lod_rounding_bias;
      word.minlod = util_unsigned_fixed(CLAMP(min_lod, 0.0f, lod_clamp_max),
                                        ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

      max_lod = pCreateInfo->maxLod + lod_rounding_bias;
      word.maxlod = util_unsigned_fixed(CLAMP(max_lod, 0.0f, lod_clamp_max),
                                        ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

      word.bordercolor_index = sampler->border_color_table_index;

      if (pCreateInfo->unnormalizedCoordinates)
         word.non_normalized_coords = true;

      /* These fields overlap with plane addresses on rogue */
      if (sampler->vk.ycbcr_conversion) {
         word.bordercolor_index = 0;
         word.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_REPEAT;
      }
   }

   pvr_csb_pack (&sampler->descriptor.words[1], TEXSTATE_SAMPLER_WORD1, word) {
      word.cemedge_dontfilter =
         (pCreateInfo->flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT);
   }

   /* Cache the GE8320 workaround eligibility predicates in the sampler meta
    * word so shaders don't have to decode the full descriptor per fragment.
    */
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 hw_word0;
   uint32_t meta = sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP];
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0],
                                       &hw_word0);

   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, sampler_snorm_raw_filter)) {
      bool normalized = !hw_word0.non_normalized_coords;
      bool addr_u_ok = hw_word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_REPEAT ||
                       hw_word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_FLIP ||
                       hw_word0.addrmode_u ==
                          ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
      bool addr_v_ok = hw_word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_REPEAT ||
                       hw_word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_FLIP ||
                       hw_word0.addrmode_v ==
                          ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;

      if (normalized)
         meta |= PCO_SAMPLER_NORMALIZED;
      if (hw_word0.anisoctl == ROGUE_TEXSTATE_ANISOCTL_DISABLED &&
          hw_word0.magfilter == ROGUE_TEXSTATE_FILTER_LINEAR &&
          hw_word0.minfilter == ROGUE_TEXSTATE_FILTER_LINEAR &&
          (normalized ? addr_u_ok && addr_v_ok
                      : hw_word0.addrmode_u ==
                              ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE &&
                           hw_word0.addrmode_v ==
                              ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE))
         meta |= PCO_SAMPLER_SNORM_RAW_FILTER;
   }

   if (PVR_HAS_FEATURE(&device->pdevice->dev_info, sampler_etc2_border_meta)) {
      if ((meta & PCO_SAMPLER_BORDER_PUNCHTHROUGH) &&
          (hw_word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER ||
           hw_word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER) &&
          hw_word0.anisoctl == ROGUE_TEXSTATE_ANISOCTL_DISABLED &&
          hw_word0.magfilter == hw_word0.minfilter)
         meta |= PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK;
      if (!hw_word0.mipfilter)
         meta |= PCO_SAMPLER_MIPFILTER_POINT;
      if (hw_word0.maxlod < 32)
         meta |= PCO_SAMPLER_MAXLOD_LT_HALF;
   }

   if (meta & (PCO_SAMPLER_SNORM_RAW_FILTER |
               PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK))
      meta |= PCO_GE8320_TEX_FIXUP;

   sampler->descriptor.meta[PCO_SAMPLER_META_COMPARE_OP] = meta;

#ifndef NDEBUG
   /* YUV plane addresses are stored in the sampler on rogue. We need to add
    * them whilst writing descriptor sets. We assert here that none of the
    * bits that overlap with plane addresses are set.
    */
   if (sampler->vk.ycbcr_conversion) {
      uint64_t yuv_word0_addr_mask = 0;
      pvr_csb_pack (&yuv_word0_addr_mask, TEXSTATE_SAMPLER_WORD0, word) {
         word.texaddr_plane2_lo = PVR_DEV_ADDR(~0);
      }
      assert(!(sampler->descriptor.words[0] & yuv_word0_addr_mask));
   }
#endif

   /* Setup gather sampler. */

   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0 = hw_word0;
   word0.mipfilter = false;
   word0.minfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   word0.magfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.gather_words[0],
                                     &word0);

   memcpy(&sampler->descriptor.gather_words[1],
          &sampler->descriptor.words[1],
          sizeof(sampler->descriptor.words[1]));

   /* Face-local non-seamless cube sampling needs the original minification
    * filter even if the native sampler's LOD clamp selected magnification. */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->descriptor.words[0], &word0);
   word0.minfilter = pvr_sampler_get_hw_filter_from_vk(
      &device->pdevice->dev_info, pCreateInfo->minFilter);
   word0.magfilter = word0.minfilter;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->descriptor.min_words[0], &word0);
   memcpy(&sampler->descriptor.min_words[1], &sampler->descriptor.words[1],
          sizeof(sampler->descriptor.words[1]));

   sampler->cache_key_supported = pvr_sampler_cache_key_supported(pCreateInfo);

   *pSampler = pvr_sampler_to_handle(sampler);

   return VK_SUCCESS;

err_free_sampler:
   vk_object_free(&device->vk, pAllocator, sampler);

err_out:
   return result;
}

void PVR_PER_ARCH(DestroySampler)(VkDevice _device,
                                  VkSampler _sampler,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(pvr_device, device, _device);
   VK_FROM_HANDLE(pvr_sampler, sampler, _sampler);

   if (!sampler)
      return;

   pvr_arch_border_color_table_release_entry(device->border_color_table,
                                             sampler->border_color_table_index);

   vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}
