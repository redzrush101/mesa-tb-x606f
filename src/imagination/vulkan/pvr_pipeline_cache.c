/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_pipeline_cache.h"

#include <limits.h>
#include <string.h>

#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline_cache_key.h"
#include "pvr_pipeline_cache_version.h"
#include "pvr_sampler.h"

#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"

#include "vk_alloc.h"
#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"
#include "vk_physical_device.h"

#include "util/log.h"
#include "util/macros.h"
#include "util/u_math.h"

#include "vulkan/runtime/vk_pipeline.h"

/* "PVPC" */
#define PVR_WIRE_MAGIC UINT32_C(0x43505650)
#define PVR_WIRE_VERSION 1u
#define PVR_WIRE_KEY_SCHEMA PVR_PIPELINE_CACHE_VERSION
#define PVR_WIRE_HEADER_SIZE 24u
#define PVR_WIRE_SLOT_HEADER_SIZE 16u
#define PVR_WIRE_STATS_WORDS 10u

#define PVR_WIRE_MAX_PAYLOAD (16u * 1024u * 1024u)
#define PVR_WIRE_MAX_BINARY (4u * 1024u * 1024u)
#define PVR_WIRE_MAX_ARENA (32u * 1024u * 1024u)
#define PVR_WIRE_MAX_BINDINGS (PVR_MAX_DESCRIPTOR_SETS * 4096u)

#define PVR_WIRE_MEMORY_KEY_PREFIX 0x4du

/* -------------------------------------------------------------------------
 * Byte-oriented blob helpers
 * ------------------------------------------------------------------------- */

static bool
wire_u32(struct blob *blob, uint32_t word)
{
   const uint8_t bytes[4] = {
      word & 0xffu,
      (word >> 8) & 0xffu,
      (word >> 16) & 0xffu,
      word >> 24,
   };

   return blob_write_bytes(blob, bytes, sizeof(bytes));
}

static bool
wire_u64(struct blob *blob, uint64_t value)
{
   return wire_u32(blob, (uint32_t)value) &&
          wire_u32(blob, (uint32_t)(value >> 32));
}

static bool
wire_bool(struct blob *blob, bool value)
{
   return wire_u32(blob, value ? 1u : 0u);
}

static bool
wire_bytes(struct blob *blob, const void *data, size_t size)
{
   return blob_write_bytes(blob, data, size);
}

static bool
wire_read_u32(struct blob_reader *reader, uint32_t *word)
{
   uint8_t bytes[4];

   if (reader->overrun || reader->current > reader->end ||
       (size_t)(reader->end - reader->current) < sizeof(bytes))
      return false;

   const void *read = blob_read_bytes(reader, sizeof(bytes));
   if (!read || reader->overrun)
      return false;
   memcpy(bytes, read, sizeof(bytes));

   *word = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
           ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
   return true;
}

static bool
wire_read_u64(struct blob_reader *reader, uint64_t *value)
{
   uint32_t low, high;

   if (!wire_read_u32(reader, &low) || !wire_read_u32(reader, &high))
      return false;

   *value = (uint64_t)low | ((uint64_t)high << 32);
   return true;
}

static bool
wire_read_bool(struct blob_reader *reader, bool *value)
{
   uint32_t word;

   if (!wire_read_u32(reader, &word) || word > 1)
      return false;

   *value = word != 0;
   return true;
}

/* Reads a length-inclusive record.  The caller has already consumed the
 * leading length word from \parent; \length is the value it read and the
 * child covers the remaining length - 4 bytes.
 */
static bool
wire_take_record(struct blob_reader *parent, uint32_t length,
                 uint32_t min_length, struct blob_reader *child)
{
   if (parent->overrun || length < sizeof(uint32_t) ||
       length - sizeof(uint32_t) < min_length ||
       length - sizeof(uint32_t) > (size_t)(parent->end - parent->current))
      return false;

   const void *bytes = blob_read_bytes(parent, length - sizeof(uint32_t));
   if (!bytes || parent->overrun)
      return false;

   blob_reader_init(child, bytes, length - sizeof(uint32_t));
   return true;
}

static bool
wire_range(struct blob *blob, pco_range range, bool has_stride)
{
   return wire_u32(blob, range.start) &&
          wire_u32(blob, range.count) &&
          wire_u32(blob, has_stride ? range.stride : 0u);
}

static bool
wire_read_range(struct blob_reader *reader, pco_range *range, bool has_stride)
{
   uint32_t start, count, aux;

   if (!wire_read_u32(reader, &start) ||
       !wire_read_u32(reader, &count) ||
       !wire_read_u32(reader, &aux))
      return false;

   if (!has_stride && aux != 0)
      return false;

   *range = (pco_range){
      .start = start,
      .count = count,
      .stride = aux,
   };
   return true;
}

/* -------------------------------------------------------------------------
 * Bit packing helpers
 * ------------------------------------------------------------------------- */

#define WIRE_PACK_BIT(word, bit, value) \
   ((word) |= (uint32_t)(value) << (bit))

#define WIRE_UNPACK_BIT(word, bit) (((word) >> (bit)) & 1u)

#define WIRE_PACK_MASK(word, mask, shift, value) \
   ((word) |= ((uint32_t)(value) & (mask)) << (shift))

#define WIRE_UNPACK_MASK(word, mask, shift) \
   (((word) >> (shift)) & (mask))

/* -------------------------------------------------------------------------
 * Entry ownership and arena planning
 * ------------------------------------------------------------------------- */

struct pvr_cache_stage_tail {
   size_t binary, bindings, xfb;
};

/* The entry owns all variable-length data, with offsets calculated before
 * allocating. The packed descriptor sets all have the same element alignment.
 */
static bool
pvr_cache_reserve(size_t *end, size_t count, size_t size, size_t align,
                  size_t *offset)
{
   size_t padded, bytes;

   if (__builtin_add_overflow(*end, align - 1, &padded) ||
       __builtin_mul_overflow(count, size, &bytes))
      return false;

   *offset = padded & ~(align - 1);
   return !__builtin_add_overflow(*offset, bytes, end);
}

static bool
pvr_cache_reserve_stage(size_t *end,
                        struct pvr_cache_stage_tail *tail,
                        size_t binary_bytes,
                        size_t binding_total,
                        bool xfb_present,
                        size_t xfb_output_count)
{
   const size_t xfb_bytes = sizeof(nir_xfb_info) +
                            xfb_output_count * sizeof(nir_xfb_output_info);

   return pvr_cache_reserve(end, binary_bytes, 1, 8, &tail->binary) &&
          pvr_cache_reserve(end, binding_total, sizeof(pco_binding_data),
                            alignof(pco_binding_data), &tail->bindings) &&
          (!xfb_present ||
           pvr_cache_reserve(end, xfb_bytes, 1, alignof(nir_xfb_info),
                             &tail->xfb));
}

static unsigned
pvr_cache_binding_total(const pco_descriptor_set_data *set)
{
   unsigned total = 0;

   for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
      if (__builtin_add_overflow(total, set[i].binding_count, &total))
         return UINT_MAX;
   }

   return total;
}

static bool
pvr_cache_plan_entry(size_t *size_out,
                     size_t *fs_offset_out,
                     struct pvr_cache_stage_tail tails[],
                     const struct pvr_stage_view *stages,
                     const struct pvr_cache_fs_info *fs,
                     enum pvr_cache_domain domain,
                     unsigned mask,
                     unsigned native_count)
{
   size_t size = offsetof(struct pvr_pipeline_cache_entry, stages) +
                 util_bitcount(mask) * sizeof(struct pvr_stage_payload);
   size_t fs_offset = 0;

   if (fs &&
       !pvr_cache_reserve(&size, 1,
                          sizeof(*fs) +
                             native_count * sizeof(struct pvr_native_fs_info),
                          alignof(struct pvr_cache_fs_info), &fs_offset))
      return false;

   u_foreach_bit(slot, mask) {
      const struct pvr_stage_view *view = &stages[slot];
      const bool is_vertex =
         domain == PVR_CACHE_GFX && slot == PVR_CACHE_VS_SLOT;
      const nir_xfb_info *xfb =
         is_vertex ? view->data->vs.xfb_info : NULL;

      if (!pvr_cache_reserve_stage(&size, &tails[slot], view->binary_size,
                                   pvr_cache_binding_total(
                                      view->data->common.desc_sets),
                                   xfb != NULL,
                                   xfb ? xfb->output_count : 0))
         return false;
   }

   *size_out = size;
   if (fs_offset_out)
      *fs_offset_out = fs_offset;
   return true;
}

/* -------------------------------------------------------------------------
 * Wire writer
 * ------------------------------------------------------------------------- */

struct pvr_wire_encode {
   const struct pvr_stage_view *stages;
   const struct pvr_cache_fs_info *fs;
   const struct pvr_native_fs_info *native;
   enum pvr_cache_domain domain;
   unsigned mask;
   unsigned native_mask;
   bool stats_present;
};

static bool
wire_common(struct blob *blob, const pco_common_data *common)
{
   uint32_t uses = 0, features = 0;

   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++) {
      if (!wire_range(blob, common->sys_vals[i], false))
         return false;
   }

   for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
      const pco_descriptor_set_data *set = &common->desc_sets[i];

      if (!wire_range(blob, set->range, false) ||
          !wire_range(blob, set->dynamic_range, false) ||
          !wire_bool(blob, set->used) ||
          !wire_u32(blob, set->binding_count))
         return false;

      for (unsigned j = 0; j < set->binding_count; j++) {
         const pco_binding_data *binding = &set->bindings[j];

         if (!wire_range(blob, binding->range, true) ||
             !wire_bool(blob, binding->used) ||
             !wire_bool(blob, binding->is_img_smp) ||
             !wire_bool(blob, binding->is_inline_ubo))
            return false;
      }
   }

   WIRE_PACK_BIT(uses, 0, common->uses.atomics);
   WIRE_PACK_BIT(uses, 1, common->uses.barriers);
   WIRE_PACK_BIT(uses, 2, common->uses.side_effects);
   WIRE_PACK_BIT(uses, 3, common->uses.empty);
   WIRE_PACK_BIT(uses, 4, common->uses.point_sampler);
   WIRE_PACK_BIT(uses, 5, common->uses.ia_sampler);
   WIRE_PACK_BIT(uses, 6, common->uses.usclib);
   WIRE_PACK_BIT(uses, 7, common->uses.preamble);

   WIRE_PACK_BIT(features, 0, common->robust_buffer_access);
   WIRE_PACK_BIT(features, 1, common->null_descriptor);
   WIRE_PACK_BIT(features, 2, common->image_2d_view_of_3d);
   WIRE_PACK_BIT(features, 3, common->sampler_2d_view_of_3d);
   WIRE_PACK_BIT(features, 4, common->image_sliced_view_of_3d);
   WIRE_PACK_BIT(features, 5, common->multiview);

   return wire_range(blob, common->push_consts.range, false) &&
          wire_u32(blob, common->push_consts.used) &&
          wire_range(blob, common->point_sampler, false) &&
          wire_range(blob, common->ia_sampler, false) &&
          wire_u32(blob, common->temps) &&
          wire_u32(blob, common->vtxins) &&
          wire_u32(blob, common->interns) &&
          wire_u32(blob, common->preamble_temps) &&
          wire_u32(blob, common->spilled_temps) &&
          wire_range(blob, common->spill_info, false) &&
          wire_u32(blob, common->scratch) &&
          wire_range(blob, common->scratch_info, false) &&
          wire_u32(blob, common->coeffs) &&
          wire_u32(blob, common->shareds) &&
          wire_u32(blob, common->entry_offset) &&
          wire_u32(blob, common->preamble_offset) &&
          wire_range(blob, common->preamble, false) &&
          wire_u32(blob, uses) &&
          wire_u32(blob, features);
}

static bool
wire_cs(struct blob *blob, const pco_cs_data *cs)
{
   return wire_u32(blob, cs->workgroup_size[0]) &&
          wire_u32(blob, cs->workgroup_size[1]) &&
          wire_u32(blob, cs->workgroup_size[2]) &&
          wire_range(blob, cs->shmem, false) &&
          wire_bool(blob, cs->zero_shmem) &&
          wire_bool(blob, cs->global_shmem);
}

static bool
wire_xfb(struct blob *blob, const nir_xfb_info *xfb)
{
   if (xfb->output_count > PVR_XFB_MAX_TOTAL_VARYINGS)
      return false;

   if (!wire_u32(blob, xfb->buffers_written) ||
       !wire_u32(blob, xfb->streams_written))
      return false;

   for (unsigned i = 0; i < NIR_MAX_XFB_BUFFERS; i++) {
      if (!wire_u32(blob, xfb->buffers[i].stride) ||
          !wire_u32(blob, xfb->buffers[i].varying_count) ||
          !wire_u32(blob, xfb->buffer_to_stream[i]))
         return false;
   }

   if (!wire_u32(blob, xfb->output_count))
      return false;

   for (unsigned i = 0; i < xfb->output_count; i++) {
      const nir_xfb_output_info *output = &xfb->outputs[i];

      if (!wire_u32(blob, output->buffer) ||
          !wire_u32(blob, output->offset) ||
          !wire_u32(blob, output->location) ||
          !wire_bool(blob, output->data_is_16bit) ||
          !wire_bool(blob, output->high_16bits) ||
          !wire_bool(blob, output->mediump) ||
          !wire_u32(blob, output->mediump_upconvert_type) ||
          !wire_u32(blob, output->component_mask) ||
          !wire_u32(blob, output->component_offset))
         return false;
   }

   return true;
}

static bool
wire_vs(struct blob *blob, const pco_vs_data *vs)
{
   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
      if (!wire_range(blob, vs->attribs[i], false))
         return false;
   }

   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
      if (!wire_u32(blob, vs->attrib_formats[i]))
         return false;
   }

   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      if (!wire_range(blob, vs->varyings[i], false))
         return false;
   }

   if (!wire_u32(blob, vs->clip_count) ||
       !wire_u32(blob, vs->cull_count) ||
       !wire_bool(blob, vs->xfb_info != NULL))
      return false;

   if (vs->xfb_info && !wire_xfb(blob, vs->xfb_info))
      return false;

   return wire_u32(blob, vs->f32_smooth) &&
          wire_u32(blob, vs->f32_flat) &&
          wire_u32(blob, vs->f32_npc) &&
          wire_u32(blob, vs->f16_smooth) &&
          wire_u32(blob, vs->f16_flat) &&
          wire_u32(blob, vs->f16_npc) &&
          wire_u32(blob, vs->vtxouts);
}

static bool
wire_fs(struct blob *blob, const pco_fs_data *fs)
{
   uint32_t uses = 0, meta = 0;

   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      if (!wire_range(blob, fs->varyings[i], false))
         return false;
   }

   for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
      if (!wire_range(blob, fs->outputs[i], false))
         return false;
   }

   if (!wire_u32(blob, fs->output_tile_buffers))
      return false;

   for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
      if (!wire_u32(blob, fs->output_formats[i]))
         return false;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(fs->ias_onchip); i++) {
      if (!wire_range(blob, fs->ias_onchip[i], false))
         return false;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(fs->ia_formats); i++) {
      if (!wire_u32(blob, fs->ia_formats[i]))
         return false;
   }

   WIRE_PACK_BIT(uses, 0, fs->uses.w);
   WIRE_PACK_BIT(uses, 1, fs->uses.z);
   WIRE_PACK_BIT(uses, 2, fs->uses.pntc);
   WIRE_PACK_BIT(uses, 3, fs->uses.phase_change);
   WIRE_PACK_BIT(uses, 4, fs->uses.fbfetch);
   WIRE_PACK_BIT(uses, 5, fs->uses.depth_feedback);
   WIRE_PACK_BIT(uses, 6, fs->uses.depth_clamp);
   WIRE_PACK_BIT(uses, 7, fs->uses.discard);
   WIRE_PACK_BIT(uses, 8, fs->uses.sample_shading);
   WIRE_PACK_BIT(uses, 9, fs->uses.sample_locations);
   WIRE_PACK_BIT(uses, 10, fs->uses.alpha_to_coverage);
   WIRE_PACK_BIT(uses, 11, fs->uses.olchk_skip);

   WIRE_PACK_BIT(meta, 0, fs->meta_present.color_write_enable);

   return wire_u32(blob, fs->ia_tile_buffers) &&
          wire_u32(blob, fs->ia_has_stencil) &&
          wire_u32(blob, fs->num_tile_buffers) &&
          wire_range(blob, fs->meta, false) &&
          wire_u32(blob, (uint32_t)fs->z_replicate) &&
          wire_range(blob, fs->blend_consts, false) &&
          wire_u32(blob, fs->blend_consts_needed) &&
          wire_u32(blob, fs->rasterization_samples) &&
          wire_range(blob, fs->tile_buffers, true) &&
          wire_range(blob, fs->sample_locations, false) &&
          wire_u32(blob, (uint32_t)fs->view_index_slot) &&
          wire_range(blob, fs->depth_clamp, false) &&
          wire_u32(blob, uses) &&
          wire_u32(blob, meta);
}

static bool
wire_stats(struct blob *blob, const struct pvr_stats *stats)
{
   if (stats->isa != PVR_STAT_ROGUE)
      return false;

   return wire_u32(blob, stats->rogue.code_size) &&
          wire_u32(blob, stats->rogue.scratch_size) &&
          wire_u32(blob, stats->rogue.spill_count) &&
          wire_u32(blob, stats->rogue.temp_count) &&
          wire_u32(blob, stats->rogue.vtxin_count) &&
          wire_u32(blob, stats->rogue.loop_count) &&
          wire_u32(blob, stats->rogue.inst_group_count) &&
          wire_u32(blob, stats->rogue.main_inst_group_count) &&
          wire_u32(blob, stats->rogue.bitwise_inst_group_count) &&
          wire_u32(blob, stats->rogue.control_inst_group_count);
}

static bool
wire_varyings(struct blob *blob, const struct pvr_varying_state *varyings)
{
   uint32_t mask = 0;

   if (varyings->num_iterations > PVR_MAXIMUM_ITERATIONS)
      return false;

   WIRE_PACK_BIT(mask, 0, varyings->has_z);
   WIRE_PACK_BIT(mask, 1, varyings->has_w);
   WIRE_PACK_BIT(mask, 2, varyings->has_pntc);

   if (!wire_u32(blob, varyings->num_iterations) ||
       !wire_u32(blob, mask))
      return false;

   for (unsigned i = 0; i < varyings->num_iterations; i++) {
      const struct pdsc_douti_src0 *douti = &varyings->douti[i];

      if (!wire_bool(blob, douti->last_issue) ||
          !wire_u32(blob, douti->dest) ||
          !wire_bool(blob, douti->depth_bias) ||
          !wire_bool(blob, douti->primitive_id) ||
          !wire_u32(blob, douti->shademodel) ||
          !wire_bool(blob, douti->point_sprite) ||
          !wire_bool(blob, douti->wrap_u) ||
          !wire_bool(blob, douti->wrap_v) ||
          !wire_bool(blob, douti->wrap_s) ||
          !wire_u32(blob, douti->size) ||
          !wire_bool(blob, douti->f16) ||
          !wire_bool(blob, douti->perspective) ||
          !wire_u32(blob, douti->f32_offset) ||
          !wire_u32(blob, douti->f16_offset))
         return false;
   }

   return true;
}

static bool
wire_checks(struct blob *blob, const struct pvr_tex_fastpath_checks *checks)
{
   if (checks->count > ARRAY_SIZE(checks->refs))
      return false;

   if (!wire_u32(blob, checks->set_mask) || !wire_u32(blob, checks->count))
      return false;

   for (unsigned i = 0; i < checks->count; i++) {
      const struct pvr_tex_fastpath_ref *ref = &checks->refs[i];

      if (!wire_u32(blob, ref->set) ||
          !wire_u32(blob, ref->binding) ||
          !wire_u32(blob, ref->element) ||
          !wire_u32(blob, ref->offset) ||
          !wire_u32(blob, ref->fixups))
         return false;
   }

   return true;
}

static bool
wire_stage_body(struct blob *blob,
                const struct pvr_wire_encode *encode,
                unsigned slot)
{
   const struct pvr_stage_view *view = &encode->stages[slot];
   const pco_data *data = view->data;

   if (encode->stats_present && slot < PVR_CACHE_NATIVE_SLOT &&
       !wire_stats(blob, view->stats))
      return false;

   if (!wire_common(blob, &data->common))
      return false;

   if (encode->domain == PVR_CACHE_CS)
      return wire_cs(blob, &data->cs);

   if (slot == PVR_CACHE_VS_SLOT)
      return wire_vs(blob, &data->vs);

   return wire_fs(blob, &data->fs);
}

static bool
wire_slot(struct blob *blob, const struct pvr_wire_encode *encode, unsigned slot)
{
   struct blob measure;
   uint32_t slot_bytes;

   blob_init_fixed(&measure, NULL, SIZE_MAX);
   if (!wire_stage_body(&measure, encode, slot) ||
       measure.out_of_memory ||
       measure.size + encode->stages[slot].binary_size >
          UINT32_MAX - PVR_WIRE_SLOT_HEADER_SIZE)
      return false;

   slot_bytes = PVR_WIRE_SLOT_HEADER_SIZE + measure.size +
                encode->stages[slot].binary_size;

   return wire_u32(blob, slot_bytes) &&
          wire_u32(blob, slot) &&
          wire_u32(blob, encode->stages[slot].binary_size) &&
          wire_bool(blob, encode->stats_present) &&
          wire_stage_body(blob, encode, slot) &&
          wire_bytes(blob, encode->stages[slot].binary,
                     encode->stages[slot].binary_size);
}

static bool
wire_tail_body(struct blob *blob, const struct pvr_wire_encode *encode)
{
   if (!wire_bool(blob, encode->fs ? encode->fs->is_passthrough : false))
      return false;

   if (!encode->fs)
      return true;

   if (!wire_varyings(blob, &encode->fs->varyings))
      return false;

   u_foreach_bit(slot, encode->native_mask >> PVR_CACHE_NATIVE_SLOT) {
      if (!wire_varyings(blob, &encode->native[slot].varyings) ||
          !wire_checks(blob, &encode->native[slot].checks))
         return false;
   }

   return true;
}

static bool
wire_tail(struct blob *blob, const struct pvr_wire_encode *encode)
{
   struct blob measure;
   uint32_t tail_bytes;

   blob_init_fixed(&measure, NULL, SIZE_MAX);
   if (!wire_tail_body(&measure, encode) ||
       measure.out_of_memory ||
       measure.size > UINT32_MAX - sizeof(uint32_t))
      return false;

   tail_bytes = sizeof(uint32_t) + measure.size;

   return wire_u32(blob, tail_bytes) &&
          wire_tail_body(blob, encode);
}

static bool
wire_payload(struct blob *blob, const struct pvr_wire_encode *encode)
{
   if (!wire_bytes(blob, "PVPC", 4) ||
       !wire_u32(blob, PVR_WIRE_VERSION) ||
       !wire_u32(blob, PVR_WIRE_KEY_SCHEMA) ||
       !wire_u32(blob, (uint32_t)encode->domain) ||
       !wire_u32(blob, encode->mask) ||
       !wire_u32(blob, 0)) /* total_bytes, patched by the caller */
      return false;

   u_foreach_bit(slot, encode->mask) {
      if (!wire_slot(blob, encode, slot))
         return false;
   }

   if (encode->domain == PVR_CACHE_GFX && !wire_tail(blob, encode))
      return false;

   return true;
}

static bool
wire_payload_measure(const struct pvr_wire_encode *encode, size_t *size)
{
   struct blob measure;

   blob_init_fixed(&measure, NULL, SIZE_MAX);
   if (!wire_payload(&measure, encode) || measure.out_of_memory) {
      blob_finish(&measure);
      return false;
   }

   *size = measure.size;
   blob_finish(&measure);
   return true;
}

/* -------------------------------------------------------------------------
 * Ops
 * ------------------------------------------------------------------------- */

static void
pvr_pipeline_cache_destroy(struct vk_device *device,
                           struct vk_pipeline_cache_object *object)
{
   struct pvr_pipeline_cache_entry *entry =
      container_of(object, struct pvr_pipeline_cache_entry, base);

   vk_free(&device->alloc, entry);
}

static bool
pvr_pipeline_cache_object_serialize_impl(struct vk_pipeline_cache_object *object,
                                         struct blob *blob)
{
   struct pvr_pipeline_cache_entry *entry =
      container_of(object, struct pvr_pipeline_cache_entry, base);
   const struct pvr_stage_view stages[PVR_CACHE_GFX_SLOTS] = {
      [PVR_CACHE_VS_SLOT] = pvr_pipeline_cache_stage(entry, PVR_CACHE_VS_SLOT),
      [PVR_CACHE_FS_SLOT] = pvr_pipeline_cache_stage(entry, PVR_CACHE_FS_SLOT),
      [PVR_CACHE_NATIVE_SLOT] =
         pvr_pipeline_cache_stage(entry, PVR_CACHE_NATIVE_SLOT),
      [PVR_CACHE_NATIVE_SLOT + 1] =
         pvr_pipeline_cache_stage(entry, PVR_CACHE_NATIVE_SLOT + 1),
   };
   const struct pvr_wire_encode encode = {
      .stages = stages,
      .fs = entry->fs,
      .native = entry->fs ? entry->fs->native : NULL,
      .domain = entry->domain,
      .mask = entry->mask,
      .native_mask = entry->mask >> PVR_CACHE_NATIVE_SLOT,
      .stats_present =
         entry->mask & BITFIELD_BIT(PVR_CACHE_CS_SLOT) &&
            entry->stages[0].stats_present,
   };
   size_t size;

   if (!wire_payload_measure(&encode, &size) || size > PVR_WIRE_MAX_PAYLOAD)
      return false;

   const size_t start = blob->size;
   if (!wire_payload(blob, &encode) || blob->out_of_memory)
      return false;

   /* Patch total_bytes now that the exact size is known. */
   const uint32_t total_bytes = size;
   return blob_overwrite_bytes(blob, start + 20,
                               (const uint8_t[4]){
                                  total_bytes & 0xffu,
                                  (total_bytes >> 8) & 0xffu,
                                  (total_bytes >> 16) & 0xffu,
                                  total_bytes >> 24,
                               },
                               4);
}

bool
pvr_pipeline_cache_object_serialize(struct vk_pipeline_cache_object *object,
                                    struct blob *blob)
{
   return pvr_pipeline_cache_object_serialize_impl(object, blob);
}

struct pvr_stage_view
pvr_pipeline_cache_stage(const struct pvr_pipeline_cache_entry *entry,
                         unsigned slot)
{
   if (!(entry->mask & BITFIELD_BIT(slot)))
      return (struct pvr_stage_view){ 0 };

   const struct pvr_stage_payload *payload =
      &entry->stages[util_bitcount(entry->mask & BITFIELD_MASK(slot))];

   return (struct pvr_stage_view){
      .data = &payload->data,
      .binary = payload->binary,
      .binary_size = payload->binary_size,
      .stats = payload->stats_present ? &payload->stats : NULL,
   };
}

static const struct vk_pipeline_cache_object_ops pvr_pipeline_cache_memory_ops = {
   .destroy = pvr_pipeline_cache_destroy,
};

static const struct vk_pipeline_cache_object_ops pvr_pipeline_cache_portable_ops = {
   .serialize = pvr_pipeline_cache_object_serialize,
   .deserialize = pvr_pipeline_cache_object_deserialize,
   .destroy = pvr_pipeline_cache_destroy,
};

/* -------------------------------------------------------------------------
 * Wire reader
 * ------------------------------------------------------------------------- */

struct pvr_wire_stage {
   pco_data data;
   const void *binary;
   uint32_t binary_size;
   bool stats_present;
   struct pvr_stats stats;
};

struct pvr_wire_decoded {
   enum pvr_cache_domain domain;
   unsigned mask;
   unsigned native_mask;
   struct pvr_wire_stage stages[PVR_CACHE_GFX_SLOTS];
   struct pvr_varying_state fs_varyings;
   bool is_passthrough;
   struct pvr_native_fs_info native[PVR_NATIVE_FS_COUNT];
};

static void
pvr_wire_decoded_fini(struct pvr_wire_decoded *decoded)
{
   for (unsigned slot = 0; slot < PVR_CACHE_GFX_SLOTS; slot++) {
      pco_data *data = &decoded->stages[slot].data;

      for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
         free(data->common.desc_sets[i].bindings);
         data->common.desc_sets[i].bindings = NULL;
      }

      if (slot == PVR_CACHE_VS_SLOT) {
         free(data->vs.xfb_info);
         data->vs.xfb_info = NULL;
      }
   }
}

static bool
read_common(struct blob_reader *reader, pco_common_data *common)
{
   uint32_t uses, features;

   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++) {
      if (!wire_read_range(reader, &common->sys_vals[i], false))
         return false;
   }

   for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
      pco_descriptor_set_data *set = &common->desc_sets[i];

      if (!wire_read_range(reader, &set->range, false) ||
          !wire_read_range(reader, &set->dynamic_range, false) ||
          !wire_read_bool(reader, &set->used) ||
          !wire_read_u32(reader, &set->binding_count))
         return false;

      if (set->binding_count > PVR_WIRE_MAX_BINDINGS)
         return false;
      if (!set->binding_count)
         continue;

      set->bindings = calloc(set->binding_count, sizeof(*set->bindings));
      if (!set->bindings)
         return false;

      for (unsigned j = 0; j < set->binding_count; j++) {
         pco_binding_data *binding = &set->bindings[j];

         if (!wire_read_range(reader, &binding->range, true) ||
             !wire_read_bool(reader, &binding->used) ||
             !wire_read_bool(reader, &binding->is_img_smp) ||
             !wire_read_bool(reader, &binding->is_inline_ubo))
            return false;
         binding->no_ubo_vectorize = false;
      }
   }

   if (!wire_read_range(reader, &common->push_consts.range, false) ||
       !wire_read_u32(reader, &common->push_consts.used) ||
       !wire_read_range(reader, &common->point_sampler, false) ||
       !wire_read_range(reader, &common->ia_sampler, false) ||
       !wire_read_u32(reader, &common->temps) ||
       !wire_read_u32(reader, &common->vtxins) ||
       !wire_read_u32(reader, &common->interns) ||
       !wire_read_u32(reader, &common->preamble_temps) ||
       !wire_read_u32(reader, &common->spilled_temps) ||
       !wire_read_range(reader, &common->spill_info, false) ||
       !wire_read_u32(reader, &common->scratch) ||
       !wire_read_range(reader, &common->scratch_info, false) ||
       !wire_read_u32(reader, &common->coeffs) ||
       !wire_read_u32(reader, &common->shareds) ||
       !wire_read_u32(reader, &common->entry_offset) ||
       !wire_read_u32(reader, &common->preamble_offset) ||
       !wire_read_range(reader, &common->preamble, false) ||
       !wire_read_u32(reader, &uses) ||
       !wire_read_u32(reader, &features))
      return false;

   if (uses & ~UINT32_C(0xff) || features & ~UINT32_C(0x3f))
      return false;

   common->uses.atomics = WIRE_UNPACK_BIT(uses, 0);
   common->uses.barriers = WIRE_UNPACK_BIT(uses, 1);
   common->uses.side_effects = WIRE_UNPACK_BIT(uses, 2);
   common->uses.empty = WIRE_UNPACK_BIT(uses, 3);
   common->uses.point_sampler = WIRE_UNPACK_BIT(uses, 4);
   common->uses.ia_sampler = WIRE_UNPACK_BIT(uses, 5);
   common->uses.usclib = WIRE_UNPACK_BIT(uses, 6);
   common->uses.preamble = WIRE_UNPACK_BIT(uses, 7);

   common->robust_buffer_access = WIRE_UNPACK_BIT(features, 0);
   common->null_descriptor = WIRE_UNPACK_BIT(features, 1);
   common->image_2d_view_of_3d = WIRE_UNPACK_BIT(features, 2);
   common->sampler_2d_view_of_3d = WIRE_UNPACK_BIT(features, 3);
   common->image_sliced_view_of_3d = WIRE_UNPACK_BIT(features, 4);
   common->multiview = WIRE_UNPACK_BIT(features, 5);
   common->native_image_slots = 0;
   common->native_image_mask = 0;

   return true;
}

static bool
read_cs(struct blob_reader *reader, pco_cs_data *cs)
{
   return wire_read_u32(reader, &cs->workgroup_size[0]) &&
          wire_read_u32(reader, &cs->workgroup_size[1]) &&
          wire_read_u32(reader, &cs->workgroup_size[2]) &&
          wire_read_range(reader, &cs->shmem, false) &&
          wire_read_bool(reader, &cs->zero_shmem) &&
          wire_read_bool(reader, &cs->global_shmem);
}

static nir_xfb_info *
read_xfb(struct blob_reader *reader)
{
   nir_xfb_info *xfb;
   uint32_t output_count;

   xfb = calloc(1, sizeof(*xfb));
   if (!xfb)
      return NULL;

   uint32_t buffers_written, streams_written;
   if (!wire_read_u32(reader, &buffers_written) ||
       !wire_read_u32(reader, &streams_written))
      goto fail;
   if (buffers_written > UINT8_MAX || streams_written > UINT8_MAX)
      goto fail;
   xfb->buffers_written = buffers_written;
   xfb->streams_written = streams_written;

   for (unsigned i = 0; i < NIR_MAX_XFB_BUFFERS; i++) {
      uint32_t stride, varying_count, stream;

      if (!wire_read_u32(reader, &stride) ||
          !wire_read_u32(reader, &varying_count) ||
          !wire_read_u32(reader, &stream))
         goto fail;

      xfb->buffers[i].stride = stride;
      xfb->buffers[i].varying_count = varying_count;
      xfb->buffer_to_stream[i] = stream;
   }

   if (!wire_read_u32(reader, &output_count) ||
       output_count > PVR_XFB_MAX_TOTAL_VARYINGS)
      goto fail;

   nir_xfb_info *grown = realloc(xfb, nir_xfb_info_size(output_count));
   if (!grown)
      goto fail;
   xfb = grown;

   for (unsigned i = 0; i < output_count; i++) {
      nir_xfb_output_info *output = &xfb->outputs[i];
      uint32_t buffer, offset, location, component_mask, component_offset;
      uint32_t mediump_type;
      bool data_is_16bit, high_16bits, mediump;

      if (!wire_read_u32(reader, &buffer) ||
          !wire_read_u32(reader, &offset) ||
          !wire_read_u32(reader, &location) ||
          !wire_read_bool(reader, &data_is_16bit) ||
          !wire_read_bool(reader, &high_16bits) ||
          !wire_read_bool(reader, &mediump) ||
          !wire_read_u32(reader, &mediump_type) ||
          !wire_read_u32(reader, &component_mask) ||
          !wire_read_u32(reader, &component_offset))
         goto fail;

      if (buffer > UINT8_MAX || offset > UINT16_MAX || location > UINT8_MAX ||
          component_mask > UINT8_MAX || component_offset > UINT8_MAX)
         goto fail;

      output->buffer = buffer;
      output->offset = offset;
      output->location = location;
      output->data_is_16bit = data_is_16bit;
      output->high_16bits = high_16bits;
      output->mediump = mediump;
      output->mediump_upconvert_type = mediump_type;
      output->component_mask = component_mask;
      output->component_offset = component_offset;
   }

   xfb->output_count = output_count;
   return xfb;

fail:
   free(xfb);
   return NULL;
}

static bool
read_vs(struct blob_reader *reader, pco_vs_data *vs)
{
   bool xfb_present;

   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
      if (!wire_read_range(reader, &vs->attribs[i], false))
         return false;
   }

   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
      uint32_t format;

      if (!wire_read_u32(reader, &format))
         return false;
      vs->attrib_formats[i] = format;
   }

   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      if (!wire_read_range(reader, &vs->varyings[i], false))
         return false;
   }

   if (!wire_read_u32(reader, &vs->clip_count) ||
       !wire_read_u32(reader, &vs->cull_count) ||
       !wire_read_bool(reader, &xfb_present))
      return false;

   vs->xfb_info = xfb_present ? read_xfb(reader) : NULL;
   if (xfb_present && !vs->xfb_info)
      return false;

   return wire_read_u32(reader, &vs->f32_smooth) &&
          wire_read_u32(reader, &vs->f32_flat) &&
          wire_read_u32(reader, &vs->f32_npc) &&
          wire_read_u32(reader, &vs->f16_smooth) &&
          wire_read_u32(reader, &vs->f16_flat) &&
          wire_read_u32(reader, &vs->f16_npc) &&
          wire_read_u32(reader, &vs->vtxouts);
}

static bool
read_fs(struct blob_reader *reader, pco_fs_data *fs)
{
   uint32_t uses, meta, z_replicate, view_index_slot;

   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      if (!wire_read_range(reader, &fs->varyings[i], false))
         return false;
   }

   for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
      if (!wire_read_range(reader, &fs->outputs[i], false))
         return false;
   }

   uint32_t output_tile_buffers, ia_tile_buffers, ia_has_stencil, num_tile_buffers;
   uint32_t blend_consts_needed, rasterization_samples;
   if (!wire_read_u32(reader, &output_tile_buffers) || output_tile_buffers > UINT8_MAX)
      return false;
   fs->output_tile_buffers = output_tile_buffers;

   for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
      uint32_t format;

      if (!wire_read_u32(reader, &format))
         return false;
      fs->output_formats[i] = format;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(fs->ias_onchip); i++) {
      if (!wire_read_range(reader, &fs->ias_onchip[i], false))
         return false;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(fs->ia_formats); i++) {
      uint32_t format;

      if (!wire_read_u32(reader, &format))
         return false;
      fs->ia_formats[i] = format;
   }

   if (!wire_read_u32(reader, &ia_tile_buffers) ||
       !wire_read_u32(reader, &ia_has_stencil) ||
       !wire_read_u32(reader, &num_tile_buffers) ||
       !wire_read_range(reader, &fs->meta, false) ||
       !wire_read_u32(reader, &z_replicate) ||
       !wire_read_range(reader, &fs->blend_consts, false) ||
       !wire_read_u32(reader, &blend_consts_needed) ||
       !wire_read_u32(reader, &rasterization_samples) ||
       !wire_read_range(reader, &fs->tile_buffers, true) ||
       !wire_read_range(reader, &fs->sample_locations, false) ||
       !wire_read_u32(reader, &view_index_slot) ||
       !wire_read_range(reader, &fs->depth_clamp, false) ||
       !wire_read_u32(reader, &uses) ||
       !wire_read_u32(reader, &meta))
      return false;

   if (uses & ~UINT32_C(0xfff) || meta & ~UINT32_C(0x1))
      return false;
   if (ia_tile_buffers > UINT8_MAX || ia_has_stencil > UINT8_MAX ||
       num_tile_buffers > UINT8_MAX || blend_consts_needed > UINT8_MAX ||
       rasterization_samples > UINT16_MAX)
      return false;

   fs->ia_tile_buffers = ia_tile_buffers;
   fs->ia_has_stencil = ia_has_stencil;
   fs->num_tile_buffers = num_tile_buffers;
   fs->blend_consts_needed = blend_consts_needed;
   fs->rasterization_samples = rasterization_samples;

   fs->uses.w = WIRE_UNPACK_BIT(uses, 0);
   fs->uses.z = WIRE_UNPACK_BIT(uses, 1);
   fs->uses.pntc = WIRE_UNPACK_BIT(uses, 2);
   fs->uses.phase_change = WIRE_UNPACK_BIT(uses, 3);
   fs->uses.fbfetch = WIRE_UNPACK_BIT(uses, 4);
   fs->uses.depth_feedback = WIRE_UNPACK_BIT(uses, 5);
   fs->uses.depth_clamp = WIRE_UNPACK_BIT(uses, 6);
   fs->uses.discard = WIRE_UNPACK_BIT(uses, 7);
   fs->uses.sample_shading = WIRE_UNPACK_BIT(uses, 8);
   fs->uses.sample_locations = WIRE_UNPACK_BIT(uses, 9);
   fs->uses.alpha_to_coverage = WIRE_UNPACK_BIT(uses, 10);
   fs->uses.olchk_skip = WIRE_UNPACK_BIT(uses, 11);

   fs->z_replicate = z_replicate;
   fs->view_index_slot = view_index_slot;
   fs->meta_present.color_write_enable = WIRE_UNPACK_BIT(meta, 0);

   return true;
}

static bool
read_stats(struct blob_reader *reader, struct pvr_stats *stats)
{
   uint32_t words[PVR_WIRE_STATS_WORDS];

   for (unsigned i = 0; i < ARRAY_SIZE(words); i++) {
      if (!wire_read_u32(reader, &words[i]))
         return false;
   }

   stats->isa = PVR_STAT_ROGUE;
   stats->rogue.code_size = words[0];
   stats->rogue.scratch_size = words[1];
   stats->rogue.spill_count = words[2];
   stats->rogue.temp_count = words[3];
   stats->rogue.vtxin_count = words[4];
   stats->rogue.loop_count = words[5];
   stats->rogue.inst_group_count = words[6];
   stats->rogue.main_inst_group_count = words[7];
   stats->rogue.bitwise_inst_group_count = words[8];
   stats->rogue.control_inst_group_count = words[9];
   return true;
}

static bool
read_varyings(struct blob_reader *reader, struct pvr_varying_state *varyings)
{
   uint32_t mask;

   if (!wire_read_u32(reader, &varyings->num_iterations) ||
       !wire_read_u32(reader, &mask))
      return false;

   if (varyings->num_iterations > PVR_MAXIMUM_ITERATIONS || mask & ~UINT32_C(0x7))
      return false;

   varyings->has_z = WIRE_UNPACK_BIT(mask, 0);
   varyings->has_w = WIRE_UNPACK_BIT(mask, 1);
   varyings->has_pntc = WIRE_UNPACK_BIT(mask, 2);
   varyings->p = NULL;

   for (unsigned i = 0; i < varyings->num_iterations; i++) {
      struct pdsc_douti_src0 *douti = &varyings->douti[i];
      uint32_t dest, shademodel, size, f32_offset, f16_offset;

      if (!wire_read_bool(reader, &douti->last_issue) ||
          !wire_read_u32(reader, &dest) ||
          !wire_read_bool(reader, &douti->depth_bias) ||
          !wire_read_bool(reader, &douti->primitive_id) ||
          !wire_read_u32(reader, &shademodel) ||
          !wire_read_bool(reader, &douti->point_sprite) ||
          !wire_read_bool(reader, &douti->wrap_u) ||
          !wire_read_bool(reader, &douti->wrap_v) ||
          !wire_read_bool(reader, &douti->wrap_s) ||
          !wire_read_u32(reader, &size) ||
          !wire_read_bool(reader, &douti->f16) ||
          !wire_read_bool(reader, &douti->perspective) ||
          !wire_read_u32(reader, &f32_offset) ||
          !wire_read_u32(reader, &f16_offset))
         return false;

      if (dest > UINT8_MAX || f32_offset > UINT8_MAX || f16_offset > UINT8_MAX)
         return false;

      douti->dest = dest;
      douti->shademodel = shademodel;
      douti->size = size;
      douti->f32_offset = f32_offset;
      douti->f16_offset = f16_offset;
   }

   return true;
}

static bool
read_checks(struct blob_reader *reader, struct pvr_tex_fastpath_checks *checks)
{
   if (!wire_read_u32(reader, &checks->set_mask) ||
       !wire_read_u32(reader, &checks->count))
      return false;

   if (checks->count > ARRAY_SIZE(checks->refs))
      return false;

   for (unsigned i = 0; i < checks->count; i++) {
      struct pvr_tex_fastpath_ref *ref = &checks->refs[i];

      if (!wire_read_u32(reader, &ref->set) ||
          !wire_read_u32(reader, &ref->binding) ||
          !wire_read_u32(reader, &ref->element) ||
          !wire_read_u32(reader, &ref->offset) ||
          !wire_read_u32(reader, &ref->fixups))
         return false;
   }

   return true;
}

/* -------------------------------------------------------------------------
 * Semantic validation
 * ------------------------------------------------------------------------- */

static bool
range_in(pco_range range, uint32_t limit)
{
   return range.start <= limit && range.count <= limit - range.start;
}

static bool
pvr_cache_portable_profile(const struct pvr_device *device)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;

   return dev_info->ident.arch == PVR_DEVICE_ARCH_ROGUE &&
          pvr_get_packed_bvnc(dev_info) == PVR_BVNC_PACK(22, 87, 104, 18);
}

/* Bounded structural scan of the USC binary.
 *
 * The compiler emits groups of 2-byte units with a 2- or 3-byte header. This
 * checks that the group lengths partition the binary exactly and that each
 * header fits its group. The full instruction/variant decoder that would
 * verify the decode-assist field and branch targets is not implemented yet,
 * so control groups with a branch payload stay out of portable admission.
 */
static bool
pvr_rogue_binary_scan(const void *binary, uint32_t size)
{
   const uint8_t *bytes = binary;
   uint32_t position = 0;

   if (!size || !binary || size > PVR_WIRE_MAX_BINARY ||
       size % ROGUE_ICACHE_ALIGN)
      return false;

   while (position < size) {
      if (size - position < 2)
         return false;

      const uint8_t byte0 = bytes[position];
      const uint8_t byte1 = bytes[position + 1];
      const unsigned units = byte0 & 0xfu;
      const unsigned length = 2u * (units ? units : 16u);
      const bool ext = byte1 & 0x80u;
      const unsigned header = ext ? 3u : 2u;

      if (length < header || length > size - position)
         return false;

      if (ext) {
         const uint8_t byte2 = bytes[position + 2];
         const unsigned alutype = (byte2 >> 5) & 0x3u;

         /* ALU type 1 is not produced; bit 4 is reserved on main/bitwise. */
         if (alutype == 1)
            return false;
         if ((alutype == 0 || alutype == 2) && (byte2 & 0x10u))
            return false;

         /* Control groups carry branch payloads whose targets cannot be
          * verified here yet.
          */
         if (alutype == 3)
            return false;
      }

      position += length;
   }

   return position == size;
}

static bool
pvr_cache_stats_valid(const struct pvr_wire_stage *stage)
{
   const struct pvr_stats *stats = &stage->stats;
   const pco_data *data = &stage->data;
   const uint64_t classes =
      (uint64_t)stats->rogue.main_inst_group_count +
      stats->rogue.bitwise_inst_group_count +
      stats->rogue.control_inst_group_count;

   if (!stage->stats_present)
      return true;

   return stats->isa == PVR_STAT_ROGUE &&
          stats->rogue.code_size == stage->binary_size &&
          stats->rogue.scratch_size == data->common.scratch &&
          stats->rogue.spill_count == data->common.spilled_temps &&
          stats->rogue.temp_count == data->common.temps &&
          stats->rogue.vtxin_count == data->common.vtxins &&
          classes == stats->rogue.inst_group_count;
}

static bool
pvr_cache_common_valid(struct pvr_device *device,
                       const pco_common_data *common,
                       const pco_data *data,
                       enum pvr_cache_domain domain,
                       unsigned slot)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const bool is_cs = domain == PVR_CACHE_CS;
   const bool is_vs = domain == PVR_CACHE_GFX && slot == PVR_CACHE_VS_SLOT;
   const bool is_fs = domain == PVR_CACHE_GFX && slot >= PVR_CACHE_FS_SLOT;

   /* Preamble and relocation-bearing scratch/spill data are out of the v1
    * admission profile.
    */
   if (common->entry_offset || common->preamble_offset ||
       common->uses.preamble || common->preamble.count ||
       common->preamble_temps || common->spilled_temps ||
       common->scratch || common->scratch_info.count ||
       common->spill_info.count != 3 || common->interns > 8)
      return false;

   if (common->temps > rogue_get_temps(dev_info) ||
       common->preamble_temps > rogue_get_temps(dev_info))
      return false;

   /* System values must stay inside the allocation they consume and only the
    * slots the producer emits may be active.
    */
   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++) {
      const pco_range range = common->sys_vals[i];
      bool active = range.count != 0;

      if (!active)
         continue;

      if (is_fs) {
         if (i != SYSTEM_VALUE_FRONT_FACE)
            return false;
         if (!range_in(range, common->shareds))
            return false;
      } else if (is_vs) {
         if (i != SYSTEM_VALUE_VERTEX_ID && i != SYSTEM_VALUE_INSTANCE_ID &&
             i != SYSTEM_VALUE_BASE_INSTANCE && i != SYSTEM_VALUE_BASE_VERTEX &&
             i != SYSTEM_VALUE_DRAW_ID && i != SYSTEM_VALUE_VIEW_INDEX)
            return false;
         if (!range_in(range, common->vtxins))
            return false;
      } else if (is_cs) {
         if (i == SYSTEM_VALUE_LOCAL_INVOCATION_INDEX) {
            if (!range_in(range, common->vtxins))
               return false;
         } else if (i == SYSTEM_VALUE_WORKGROUP_ID ||
                    i == SYSTEM_VALUE_NUM_WORKGROUPS) {
            if (!range_in(range, common->coeffs) || (range.start & 1))
               return false;
         } else {
            return false;
         }
      }
   }

   /* Descriptor sets only carry DMA ranges while used, and the push extent
    * is either the static unsigned extent or the live dynamic maximum.
    */
   for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
      const pco_descriptor_set_data *set = &common->desc_sets[i];

      if (!set->used && (set->range.count || set->dynamic_range.count))
         return false;

      for (unsigned j = 0; j < set->binding_count; j++) {
         const pco_binding_data *binding = &set->bindings[j];

         if (binding->used && !set->used)
            return false;
         if (binding->is_img_smp && binding->is_inline_ubo)
            return false;
      }
   }

   if (common->push_consts.range.count > PVR_MAX_PUSH_CONSTANTS_SIZE / 4)
      return false;
   if (common->push_consts.used == 0 && common->push_consts.range.count)
      return false;
   if (common->push_consts.used != 0 &&
       common->push_consts.used != UINT32_MAX &&
       common->push_consts.used != common->push_consts.range.count)
      return false;

   if (common->uses.point_sampler) {
      if (common->point_sampler.count != ROGUE_NUM_TEXSTATE_DWORDS ||
          (common->point_sampler.start & 3) ||
          !range_in(common->point_sampler, common->shareds))
         return false;
   } else if (common->point_sampler.count) {
      return false;
   }

   if (common->uses.ia_sampler) {
      if (common->ia_sampler.count != ROGUE_NUM_TEXSTATE_DWORDS ||
          (common->ia_sampler.start & 3) ||
          !range_in(common->ia_sampler, common->shareds))
         return false;
   } else if (common->ia_sampler.count) {
      return false;
   }

   if (is_fs) {
      if (common->shareds > ROGUE_MAX_PIXEL_SHARED_REGISTERS)
         return false;
      if (common->coeffs >
          MIN2(256u * ROGUE_USC_COEFFICIENT_SET_SIZE, 63u * 16u))
         return false;
   } else if (is_vs) {
      if (common->coeffs || common->shareds > ROGUE_MAX_VERTEX_SHARED_REGISTERS)
         return false;
   } else if (is_cs) {
      if (common->coeffs + common->shareds >
          device->pdevice->dev_runtime_info.cdm_max_local_mem_size_regs)
         return false;
      if (common->shareds > rogue_max_compute_shared_registers(dev_info))
         return false;
   }

   (void)data;
   return true;
}

static bool
pvr_cache_xfb_valid(const nir_xfb_info *xfb, const pco_vs_data *vs)
{
   uint32_t emitted[NIR_MAX_XFB_BUFFERS] = { 0 };
   uint32_t stream_bytes[NIR_MAX_XFB_STREAMS] = { 0 };

   if (!xfb)
      return true;

   if (xfb->output_count > PVR_XFB_MAX_TOTAL_VARYINGS ||
       xfb->streams_written & ~BITFIELD_MASK(PVR_XFB_MAX_STREAMS) ||
       xfb->buffers_written & ~BITFIELD_MASK(PVR_XFB_MAX_BUFFERS))
      return false;

   for (unsigned i = 0; i < NIR_MAX_XFB_BUFFERS; i++) {
      const bool written = xfb->buffers_written & BITFIELD_BIT(i);

      if (xfb->buffer_to_stream[i] >= PVR_XFB_MAX_STREAMS &&
          xfb->buffer_to_stream[i] >= NIR_MAX_XFB_STREAMS)
         return false;

      if (!written) {
         if (xfb->buffers[i].stride || xfb->buffers[i].varying_count)
            return false;
         continue;
      }

      if (xfb->buffers[i].stride > PVR_XFB_MAX_DATA_STRIDE ||
          (xfb->buffers[i].stride & 3))
         return false;
   }

   for (unsigned i = 0; i < xfb->output_count; i++) {
      const nir_xfb_output_info *output = &xfb->outputs[i];
      const unsigned count = util_bitcount(output->component_mask);

      if (output->buffer >= PVR_XFB_MAX_BUFFERS ||
          !(xfb->buffers_written & BITFIELD_BIT(output->buffer)))
         return false;
      if (xfb->buffer_to_stream[output->buffer] != 0)
         return false;
      if (output->location >= VARYING_SLOT_MAX)
         return false;
      if (!output->component_mask || output->component_mask > 0xf ||
          output->component_offset >= 4)
         return false;
      if ((uint64_t)output->component_offset + count >
          vs->varyings[output->location].count)
         return false;
      if ((output->offset & 3) ||
          output->offset + 4 * count > xfb->buffers[output->buffer].stride ||
          output->offset + 4 * count > PVR_XFB_MAX_DATA_SIZE)
         return false;

      const uint32_t bytes = 4 * count;
      if (emitted[output->buffer] & BITFIELD_RANGE(output->offset / 4, count))
         return false;
      emitted[output->buffer] |= BITFIELD_RANGE(output->offset / 4, count);
      if (__builtin_add_overflow(emitted[output->buffer], 0, &emitted[output->buffer]) ||
          __builtin_add_overflow(stream_bytes[0], bytes, &stream_bytes[0]))
         return false;
   }

   for (unsigned i = 0; i < NIR_MAX_XFB_BUFFERS; i++) {
      if (xfb->buffers_written & BITFIELD_BIT(i)) {
         /* Count sums are bounded by the per-stream cap, not by equality with
          * NIR's varying_count.
          */
         if (xfb->buffers[i].varying_count > xfb->output_count)
            return false;
      }
   }

   return stream_bytes[0] <= PVR_XFB_MAX_DATA_SIZE;
}

static bool
pvr_cache_stage_valid(struct pvr_device *device,
                      enum pvr_cache_domain domain,
                      unsigned slot,
                      const struct pvr_wire_stage *stage)
{
   const struct pvr_device_info *dev_info = &device->pdevice->dev_info;
   const pco_data *data = &stage->data;
   const bool is_cs = domain == PVR_CACHE_CS;
   const bool is_vs = domain == PVR_CACHE_GFX && slot == PVR_CACHE_VS_SLOT;
   const bool is_fs = domain == PVR_CACHE_GFX && slot >= PVR_CACHE_FS_SLOT;

   if (!stage->binary || !stage->binary_size ||
       stage->binary_size > PVR_WIRE_MAX_BINARY ||
       !pvr_rogue_binary_scan(stage->binary, stage->binary_size))
      return false;

   if (slot >= PVR_CACHE_NATIVE_SLOT && stage->stats_present)
      return false;
   if (!pvr_cache_stats_valid(stage))
      return false;

   if (!pvr_cache_common_valid(device, &data->common, data, domain, slot))
      return false;

   if (is_cs) {
      const pco_cs_data *cs = &data->cs;
      const uint64_t product = (uint64_t)cs->workgroup_size[0] *
                               cs->workgroup_size[1] *
                               cs->workgroup_size[2];

      if (!cs->workgroup_size[0] || !cs->workgroup_size[1] ||
          !cs->workgroup_size[2])
         return false;
      for (unsigned i = 0; i < 3; i++) {
         if (cs->workgroup_size[i] >
             device->pdevice->vk.properties.maxComputeWorkGroupSize[i])
            return false;
      }
      if (product >
          device->pdevice->vk.properties.maxComputeWorkGroupInvocations)
         return false;
      if (cs->global_shmem || cs->zero_shmem || data->common.uses.barriers)
         return false;
      if (data->common.temps >
          rogue_max_wg_temps(dev_info, data->common.temps, product, false))
         return false;
      if (cs->shmem.stride != 0 ||
          4u * (uint64_t)cs->shmem.count >
             device->pdevice->vk.properties.maxComputeSharedMemorySize ||
          !range_in(cs->shmem, data->common.coeffs))
         return false;
   } else if (is_vs) {
      const pco_vs_data *vs = &data->vs;
      uint64_t interp = 0;

      for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
         if (!range_in(vs->attribs[i], data->common.vtxins))
            return false;
         if (vs->attrib_formats[i] != PIPE_FORMAT_NONE &&
             (vs->attrib_formats[i] >= PIPE_FORMAT_COUNT ||
              !util_format_description(vs->attrib_formats[i])))
            return false;
      }
      for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
         if (!range_in(vs->varyings[i], vs->vtxouts))
            return false;
      }
      if (vs->vtxouts >
          pvr_get_max_user_vertex_output_components(dev_info))
         return false;
      if (vs->clip_count >
             device->pdevice->vk.properties.maxClipDistances ||
          vs->cull_count >
             device->pdevice->vk.properties.maxCullDistances)
         return false;
      interp = (uint64_t)vs->f32_smooth + vs->f32_flat + vs->f32_npc +
               vs->f16_smooth + vs->f16_flat + vs->f16_npc;
      if (interp > vs->vtxouts)
         return false;
      if (!pvr_cache_xfb_valid(vs->xfb_info, vs))
         return false;
   } else if (is_fs) {
      const pco_fs_data *fs = &data->fs;

      for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
         if (!range_in(fs->varyings[i], data->common.coeffs) ||
             (fs->varyings[i].count % ROGUE_USC_COEFFICIENT_SET_SIZE))
            return false;
      }
      for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
         if (fs->output_formats[i] != PIPE_FORMAT_NONE &&
             (fs->output_formats[i] >= PIPE_FORMAT_COUNT ||
              !util_format_description(fs->output_formats[i])))
            return false;
      }
      for (unsigned i = 0; i < ARRAY_SIZE(fs->ia_formats); i++) {
         if (fs->ia_formats[i] != PIPE_FORMAT_NONE &&
             (fs->ia_formats[i] >= PIPE_FORMAT_COUNT ||
              !util_format_description(fs->ia_formats[i])))
            return false;
      }
      if (fs->num_tile_buffers > PVR_MAX_TILE_BUFFER_COUNT)
         return false;
      if (fs->num_tile_buffers) {
         if (fs->tile_buffers.count != 2 * fs->num_tile_buffers ||
             fs->tile_buffers.stride != 2 ||
             !range_in(fs->tile_buffers, data->common.shareds))
            return false;
      } else if (fs->tile_buffers.count) {
         return false;
      }
      if (fs->meta.count != 1 ||
          fs->blend_consts.count != util_bitcount(fs->blend_consts_needed & 0xf) ||
          fs->depth_clamp.count != (fs->uses.depth_clamp ? 2 : 0) ||
          fs->sample_locations.count != (fs->uses.sample_locations ? 4 : 0))
         return false;
      if (fs->rasterization_samples > UINT16_MAX ||
          (fs->rasterization_samples &&
           !util_is_power_of_two_nonzero(fs->rasterization_samples)))
         return false;
      if (fs->z_replicate != (gl_frag_result)UINT32_MAX &&
          (fs->z_replicate < FRAG_RESULT_DATA0 || fs->z_replicate > FRAG_RESULT_MAX))
         return false;
      if (fs->view_index_slot != 0 &&
          (fs->view_index_slot < VARYING_SLOT_VAR0 ||
           fs->view_index_slot >= VARYING_SLOT_MAX))
         return false;
   }

   return true;
}

static bool
pvr_cache_varyings_valid(const struct pvr_varying_state *varyings)
{
   if (varyings->num_iterations > PVR_MAXIMUM_ITERATIONS)
      return false;

   for (unsigned i = 0; i < varyings->num_iterations; i++) {
      const struct pdsc_douti_src0 *douti = &varyings->douti[i];

      if (douti->last_issue != (i == varyings->num_iterations - 1))
         return false;
      if (douti->shademodel > 3 || douti->size > 3)
         return false;
   }

   return true;
}

static bool
pvr_cache_checks_valid(const struct pvr_tex_fastpath_checks *checks)
{
   uint32_t set_mask = 0;
   uint32_t seen[PVR_MAX_TEX_FASTPATH_REFS] = { 0 };

   if (!checks->count || checks->count > ARRAY_SIZE(checks->refs))
      return false;

   for (unsigned i = 0; i < checks->count; i++) {
      const struct pvr_tex_fastpath_ref *ref = &checks->refs[i];
      const uint32_t id = ref->set | (ref->binding << 8) | (ref->element < 4);

      if (ref->set >= PVR_MAX_DESCRIPTOR_SETS || ref->binding >= 4096)
         return false;
      if (ref->fixups &
          ~(PCO_TEX_FIXUP_FILTERED | PCO_TEX_FIXUP_GATHER_MIRRORED |
            PCO_TEX_FIXUP_GATHER_BORDER | PCO_TEX_FIXUP_NONSEAMLESS_CUBE |
            PCO_TEX_FIXUP_SHADOW_DREF))
         return false;

      for (unsigned j = 0; j < i; j++) {
         if (checks->refs[j].set == ref->set &&
             checks->refs[j].binding == ref->binding &&
             checks->refs[j].element == ref->element)
            return false;
      }

      set_mask |= BITFIELD_BIT(ref->set);
      (void)seen;
      (void)id;
   }

   return set_mask == checks->set_mask;
}

/* -------------------------------------------------------------------------
 * Decoder
 * ------------------------------------------------------------------------- */

static bool
read_slot(struct blob_reader *parent,
          struct pvr_wire_decoded *decoded,
          struct pvr_device *device,
          enum pvr_cache_domain domain,
          unsigned slot)
{
   struct blob_reader child, scalar;
   struct pvr_wire_stage *stage = &decoded->stages[slot];
   pco_data *data = &stage->data;
   uint32_t slot_bytes, slot_id, binary_bytes;
   bool stats_present;

   if (!wire_read_u32(parent, &slot_bytes) ||
       slot_bytes < PVR_WIRE_SLOT_HEADER_SIZE)
      return false;
   if (!wire_take_record(parent, slot_bytes, PVR_WIRE_SLOT_HEADER_SIZE - 4,
                         &child))
      return false;
   if (!wire_read_u32(&child, &slot_id) || slot_id != slot)
      return false;
   if (!wire_read_u32(&child, &binary_bytes) ||
       binary_bytes > PVR_WIRE_MAX_BINARY ||
       binary_bytes > (size_t)(child.end - child.current))
      return false;
   if (!wire_read_bool(&child, &stats_present))
      return false;

   /* Fence the scalar payload before reading metadata; the binary is only the
    * final span of the already-bounded slot record.
    */
   const size_t scalar_size = (size_t)(child.end - child.current) - binary_bytes;
   blob_reader_init(&scalar, child.current, scalar_size);

   if (stats_present && !read_stats(&scalar, &stage->stats))
      return false;
   if (!read_common(&scalar, &data->common))
      return false;

   if (domain == PVR_CACHE_CS) {
      if (!read_cs(&scalar, &data->cs))
         return false;
   } else if (slot == PVR_CACHE_VS_SLOT) {
      if (!read_vs(&scalar, &data->vs))
         return false;
   } else if (!read_fs(&scalar, &data->fs)) {
      return false;
   }

   if (scalar.overrun || scalar.current != scalar.end)
      return false;

   stage->binary = scalar.end;
   stage->binary_size = binary_bytes;
   stage->stats_present = stats_present;

   if (!pvr_cache_stage_valid(device, domain, slot, stage))
      return false;

   decoded->mask |= BITFIELD_BIT(slot);
   return true;
}

static bool
read_tail(struct blob_reader *parent, struct pvr_wire_decoded *decoded)
{
   struct blob_reader child;
   uint32_t tail_bytes;
   bool is_passthrough;

   if (!wire_read_u32(parent, &tail_bytes) ||
       tail_bytes < 2 * sizeof(uint32_t))
      return false;
   if (!wire_take_record(parent, tail_bytes, sizeof(uint32_t), &child))
      return false;
   if (!wire_read_bool(&child, &is_passthrough) || is_passthrough)
      return false;

   decoded->is_passthrough = false;

   if (!read_varyings(&child, &decoded->fs_varyings) ||
       !pvr_cache_varyings_valid(&decoded->fs_varyings))
      return false;

   for (unsigned slot = 0; slot < PVR_NATIVE_FS_COUNT; slot++) {
      struct pvr_native_fs_info *native;

      if (!(decoded->native_mask & BITFIELD_BIT(slot)))
         continue;

      native = &decoded->native[slot];
      if (!read_varyings(&child, &native->varyings) ||
          !pvr_cache_varyings_valid(&native->varyings) ||
          !read_checks(&child, &native->checks) ||
          !pvr_cache_checks_valid(&native->checks))
         return false;
   }

   return !child.overrun && child.current == child.end;
}

static bool
read_payload(struct blob_reader *reader,
             struct pvr_wire_decoded *decoded,
             struct pvr_device *device)
{
   uint8_t magic[4];
   uint32_t wire_version, schema, domain, mask, total_bytes;

   if (reader->overrun || reader->current > reader->end ||
       (size_t)(reader->end - reader->current) < PVR_WIRE_HEADER_SIZE ||
       (size_t)(reader->end - reader->current) > PVR_WIRE_MAX_PAYLOAD)
      return false;

   const void *magic_read = blob_read_bytes(reader, sizeof(magic));
   if (!magic_read)
      return false;
   memcpy(magic, magic_read, sizeof(magic));
   if (memcmp(magic, "PVPC", sizeof(magic)) ||
       !wire_read_u32(reader, &wire_version) ||
       wire_version != PVR_WIRE_VERSION ||
       !wire_read_u32(reader, &schema) || schema != PVR_WIRE_KEY_SCHEMA ||
       !wire_read_u32(reader, &domain) || domain > PVR_CACHE_GFX ||
       !wire_read_u32(reader, &mask) ||
       !wire_read_u32(reader, &total_bytes))
      return false;

   if (total_bytes !=
       (size_t)(reader->end - reader->current) + PVR_WIRE_HEADER_SIZE)
      return false;

   if (domain == PVR_CACHE_CS) {
      if (mask != BITFIELD_BIT(PVR_CACHE_CS_SLOT))
         return false;
   } else if ((mask & 0x3) != 0x3 ||
              (mask & ~(unsigned)BITFIELD_MASK(PVR_CACHE_GFX_SLOTS))) {
      return false;
   }

   decoded->domain = (enum pvr_cache_domain)domain;
   decoded->native_mask = mask >> PVR_CACHE_NATIVE_SLOT;

   /* u_foreach_bit visits in ascending order, which is the required slot
    * order; each slot record is length-framed.
    */
   u_foreach_bit (slot, mask) {
      if (!read_slot(reader, decoded, device, (enum pvr_cache_domain)domain,
                     slot))
         return false;
   }

   if (domain == PVR_CACHE_GFX && !read_tail(reader, decoded))
      return false;

   return !reader->overrun && reader->current == reader->end;
}

static struct pvr_pipeline_cache_entry *
pvr_cache_entry_from_decoded(struct vk_pipeline_cache *cache,
                             const struct pvr_wire_decoded *decoded,
                             const void *key_data,
                             size_t key_size)
{
   struct vk_device *vk = cache->base.device;
   struct pvr_stage_view views[PVR_CACHE_GFX_SLOTS] = { 0 };
   struct pvr_cache_stage_tail tails[PVR_CACHE_GFX_SLOTS] = { 0 };
   struct pvr_cache_fs_info fs = {
      .varyings = decoded->fs_varyings,
      .is_passthrough = false,
   };
   const unsigned native_count = util_bitcount(decoded->native_mask);
   struct pvr_pipeline_cache_entry *entry;
   size_t size, fs_offset;
   uint8_t *base;

   for (unsigned slot = 0; slot < PVR_CACHE_GFX_SLOTS; slot++) {
      if (!(decoded->mask & BITFIELD_BIT(slot)))
         continue;

      views[slot] = (struct pvr_stage_view){
         .data = &decoded->stages[slot].data,
         .binary = decoded->stages[slot].binary,
         .binary_size = decoded->stages[slot].binary_size,
         .stats = decoded->stages[slot].stats_present
                     ? &decoded->stages[slot].stats
                     : NULL,
      };
   }

   if (!pvr_cache_plan_entry(&size, &fs_offset, tails, views,
                             (decoded->mask & BITFIELD_BIT(PVR_CACHE_FS_SLOT))
                                ? &fs
                                : NULL,
                             decoded->domain, decoded->mask, native_count) ||
       size > PVR_WIRE_MAX_ARENA)
      return NULL;

   entry = vk_zalloc(&vk->alloc, size,
                     MAX2(8, alignof(struct pvr_pipeline_cache_entry)),
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!entry)
      return NULL;

   base = (void *)entry;
   entry->domain = decoded->domain;
   entry->mask = decoded->mask;
   entry->fs = NULL;

   unsigned i = 0;
   u_foreach_bit (slot, decoded->mask) {
      struct pvr_stage_payload *payload = &entry->stages[i++];
      const struct pvr_wire_stage *stage = &decoded->stages[slot];
      const pco_data *data = &stage->data;

      payload->data = *data;
      payload->binary = memcpy(base + tails[slot].binary, stage->binary,
                               stage->binary_size);
      payload->binary_size = stage->binary_size;
      payload->stats_present = stage->stats_present;
      payload->stats = stage->stats;

      pco_binding_data *bindings = (void *)(base + tails[slot].bindings);
      for (unsigned s = 0; s < PVR_MAX_DESCRIPTOR_SETS; s++) {
         pco_descriptor_set_data *set = &payload->data.common.desc_sets[s];

         if (!set->binding_count) {
            set->bindings = NULL;
            continue;
         }

         set->bindings = memcpy(bindings, set->bindings,
                                set->binding_count * sizeof(*bindings));
         bindings += set->binding_count;
      }

      if (slot == PVR_CACHE_VS_SLOT && data->vs.xfb_info) {
         const nir_xfb_info *xfb = data->vs.xfb_info;
         payload->data.vs.xfb_info =
            memcpy(base + tails[slot].xfb, xfb,
                   nir_xfb_info_size(xfb->output_count));
      }
   }

   if (decoded->mask & BITFIELD_BIT(PVR_CACHE_FS_SLOT)) {
      entry->fs = (void *)(base + fs_offset);
      *entry->fs = fs;
      entry->fs->varyings.p = NULL;

      unsigned j = 0;
      u_foreach_bit (slot, decoded->native_mask) {
         entry->fs->native[j] = decoded->native[slot];
         entry->fs->native[j++].varyings.p = NULL;
      }
   }

   memcpy(entry->key, key_data, key_size);
   vk_pipeline_cache_object_init(vk, &entry->base,
                                 &pvr_pipeline_cache_portable_ops,
                                 entry->key, key_size);
   return entry;
}

struct vk_pipeline_cache_object *
pvr_pipeline_cache_object_deserialize(struct vk_pipeline_cache *cache,
                                      const void *key_data,
                                      size_t key_size,
                                      struct blob_reader *blob)
{
   struct vk_device *vk;
   struct pvr_device *device;
   struct pvr_wire_decoded decoded = { 0 };
   struct pvr_pipeline_cache_entry *entry;

   if (!cache || !key_data || key_size != BLAKE3_KEY_LEN)
      return NULL;

   vk = cache->base.device;
   device = container_of(vk, struct pvr_device, vk);

   if (!pvr_cache_portable_profile(device) ||
       !read_payload(blob, &decoded, device)) {
      pvr_wire_decoded_fini(&decoded);
      return NULL;
   }

   entry = pvr_cache_entry_from_decoded(cache, &decoded, key_data, key_size);
   pvr_wire_decoded_fini(&decoded);

   return entry ? &entry->base : NULL;
}

/* -------------------------------------------------------------------------
 * Live attach
 * ------------------------------------------------------------------------- */

static bool
pvr_cache_entry_slots_valid(const struct pvr_pipeline_cache_entry *entry)
{
   if (entry->domain == PVR_CACHE_CS)
      return entry->mask == BITFIELD_BIT(PVR_CACHE_CS_SLOT);

   return (entry->mask & 0x3) == 0x3 &&
          !(entry->mask & ~(unsigned)BITFIELD_MASK(PVR_CACHE_GFX_SLOTS)) &&
          entry->fs != NULL;
}

static VkShaderStageFlagBits
pvr_cache_stage_vk_flag(enum pvr_cache_domain domain, unsigned slot)
{
   if (domain == PVR_CACHE_CS)
      return VK_SHADER_STAGE_COMPUTE_BIT;

   return slot == PVR_CACHE_VS_SLOT ? VK_SHADER_STAGE_VERTEX_BIT
                                   : VK_SHADER_STAGE_FRAGMENT_BIT;
}

static mesa_shader_stage
pvr_cache_stage_mesa(enum pvr_cache_domain domain, unsigned slot)
{
   if (domain == PVR_CACHE_CS)
      return MESA_SHADER_COMPUTE;

   return slot == PVR_CACHE_VS_SLOT ? MESA_SHADER_VERTEX
                                   : MESA_SHADER_FRAGMENT;
}

/* Key match is necessary but not sufficient: decoded metadata must also agree
 * with the live layout, features and flags before anything is uploaded.
 */
/* Same predicate as pvr_tex_fastpath_binding(), which is per-arch only. */
static const struct pvr_descriptor_set_layout_binding *
pvr_cache_tex_binding(const struct pvr_descriptor_set_layout *layout,
                      unsigned binding,
                      unsigned element)
{
   const struct pvr_descriptor_set_layout_binding *b;

   if (layout->flags || layout->dynamic_buffer_count ||
       binding >= layout->binding_count)
      return NULL;

   b = &layout->bindings[binding];
   if (b->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || b->flags ||
       b->immutable_sampler_count || element >= b->descriptor_count)
      return NULL;

   return b;
}

static bool
pvr_cache_entry_attached(struct pvr_device *device,
                         const struct pvr_pipeline_cache_entry *entry,
                         const struct vk_pipeline_layout *layout,
                         bool capture_stats)
{
   if (!layout || !pvr_cache_entry_slots_valid(entry))
      return false;

   u_foreach_bit (slot, entry->mask) {
      const struct pvr_stage_view view = pvr_pipeline_cache_stage(entry, slot);
      const pco_data *data = view.data;
      const mesa_shader_stage mesa_stage =
         pvr_cache_stage_mesa(entry->domain, slot);
      const VkShaderStageFlags vk_stage =
         pvr_cache_stage_vk_flag(entry->domain, slot);
      const struct vk_features *features = &device->vk.enabled_features;
      const pco_common_data *common = &data->common;

      if (slot >= PVR_CACHE_NATIVE_SLOT) {
         if (view.stats)
            return false;
      } else if ((view.stats != NULL) != capture_stats) {
         return false;
      }

      if (common->robust_buffer_access != features->robustBufferAccess ||
          common->null_descriptor != features->nullDescriptor ||
          common->image_2d_view_of_3d != features->image2DViewOf3D ||
          common->sampler_2d_view_of_3d != features->sampler2DViewOf3D ||
          common->image_sliced_view_of_3d != features->imageSlicedViewOf3D)
         return false;

      if (entry->domain == PVR_CACHE_CS && common->multiview)
         return false;

      for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
         const pco_descriptor_set_data *set = &common->desc_sets[i];
         const struct pvr_descriptor_set_layout *set_layout;
         bool visible;

         if (i >= layout->set_count || !layout->set_layouts[i]) {
            if (set->used || set->binding_count || set->range.count ||
                set->dynamic_range.count)
               return false;
            continue;
         }

         set_layout = vk_to_pvr_descriptor_set_layout(
            (struct vk_descriptor_set_layout *)layout->set_layouts[i]);
         visible = set_layout->stage_flags & BITFIELD_BIT(mesa_stage);

         if (!visible) {
            if (set->used || set->binding_count || set->range.count ||
                set->dynamic_range.count)
               return false;
            continue;
         }

         if (set->binding_count != set_layout->binding_count)
            return false;

         if (!set->used)
            continue;

         if (set->range.count != set_layout->size / 4 ||
             set->dynamic_range.count !=
                set_layout->dynamic_buffer_count *
                   sizeof(struct pvr_buffer_descriptor) / 4)
            return false;

         for (unsigned b = 0; b < set_layout->binding_count; b++) {
            const struct pvr_descriptor_set_layout_binding *lb =
               &set_layout->bindings[b];
            const pco_binding_data *binding = &set->bindings[b];
            uint32_t expected_start;

            if (!lb->descriptor_count) {
               if (binding->used || binding->range.count)
                  return false;
               continue;
            }

            if (binding->is_img_smp !=
                   (lb->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) ||
                binding->is_inline_ubo !=
                   (lb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK))
               return false;

            if (binding->range.stride != lb->stride / 4 ||
                binding->range.count != (lb->stride * lb->descriptor_count) / 4)
               return false;

            if (lb->offset != UINT32_MAX) {
               expected_start = set->range.start + lb->offset / 4;
            } else {
               expected_start =
                  set->dynamic_range.start +
                  (lb->dynamic_buffer_idx * sizeof(struct pvr_buffer_descriptor)) /
                     4;
            }
            if (binding->range.start != expected_start)
               return false;
         }

         if (set->range.start > common->shareds ||
             set->range.count > common->shareds - set->range.start ||
             set->dynamic_range.start > common->shareds ||
             set->dynamic_range.count >
                common->shareds - set->dynamic_range.start)
            return false;
      }

      if (common->push_consts.used) {
         uint32_t extent = common->push_consts.used;

         if (extent == UINT32_MAX) {
            extent = 0;
            for (unsigned r = 0; r < layout->push_range_count; r++) {
               const VkPushConstantRange *range = &layout->push_ranges[r];

               if (!(range->stageFlags & vk_stage))
                  continue;
               extent = MAX2(extent, range->offset + range->size);
            }
            extent /= 4;
         }

         if (common->push_consts.range.count != extent)
            return false;
      }

      if ((common->uses.point_sampler &&
           common->point_sampler.count != ROGUE_NUM_TEXSTATE_DWORDS) ||
          (common->uses.ia_sampler &&
           common->ia_sampler.count != ROGUE_NUM_TEXSTATE_DWORDS))
         return false;
   }

   if (entry->domain == PVR_CACHE_GFX) {
      const struct pvr_stage_view fs_view =
         pvr_pipeline_cache_stage(entry, PVR_CACHE_FS_SLOT);

      if (!pvr_cache_varyings_valid(&entry->fs->varyings) ||
          entry->fs->varyings.has_z != fs_view.data->fs.uses.z ||
          entry->fs->varyings.has_w != fs_view.data->fs.uses.w ||
          entry->fs->varyings.has_pntc != fs_view.data->fs.uses.pntc)
         return false;

      unsigned j = 0;
      u_foreach_bit (slot, entry->mask >> PVR_CACHE_NATIVE_SLOT) {
         const struct pvr_native_fs_info *native = &entry->fs->native[j++];

         (void)slot;
         if (!native->checks.count)
            return false;

         for (unsigned i = 0; i < native->checks.count; i++) {
            const struct pvr_tex_fastpath_ref *ref = &native->checks.refs[i];
            const struct pvr_descriptor_set_layout *set_layout;
            const struct pvr_descriptor_set_layout_binding *binding;
            uint64_t offset;

            if (ref->set >= layout->set_count ||
                !layout->set_layouts[ref->set] ||
                ref->set == layout->push_descriptor_idx)
               return false;

            set_layout = vk_to_pvr_descriptor_set_layout(
               (struct vk_descriptor_set_layout *)layout->set_layouts[ref->set]);
            if (ref->binding >= set_layout->binding_count)
               return false;

            binding = &set_layout->bindings[ref->binding];
            if (ref->element >= binding->descriptor_count ||
                !pvr_cache_tex_binding(set_layout, ref->binding, ref->element))
               return false;

            if (binding->stride !=
                sizeof(struct pvr_combined_image_sampler_descriptor))
               return false;

            offset = (uint64_t)binding->offset +
                     (uint64_t)ref->element * binding->stride;
            if (offset != ref->offset ||
                offset + binding->stride > set_layout->size)
               return false;
         }
      }
   }

   return true;
}

/* -------------------------------------------------------------------------
 * Cache entry creation from cold compilation
 * ------------------------------------------------------------------------- */

static bool
pvr_cache_insert_portable(struct pvr_device *device,
                          enum pvr_cache_domain domain,
                          const struct pvr_stage_view *stages,
                          const struct pvr_cache_fs_info *fs,
                          const struct pvr_native_fs_info *native,
                          unsigned mask,
                          unsigned native_mask)
{
   bool stats_present = false, stats_seen = false;

   if (!pvr_cache_portable_profile(device))
      return false;

   if (domain == PVR_CACHE_CS) {
      if (mask != BITFIELD_BIT(PVR_CACHE_CS_SLOT))
         return false;
   } else if ((mask & 0x3) != 0x3 ||
              (mask & ~(unsigned)BITFIELD_MASK(PVR_CACHE_GFX_SLOTS)) || !fs) {
      return false;
   }

   u_foreach_bit (slot, mask) {
      struct pvr_wire_stage stage = {
         .data = *stages[slot].data,
         .binary = stages[slot].binary,
         .binary_size = stages[slot].binary_size,
         .stats_present = stages[slot].stats != NULL,
      };

      if (stages[slot].stats)
         stage.stats = *stages[slot].stats;

      if (slot < PVR_CACHE_NATIVE_SLOT) {
         if (stats_seen && stats_present != stage.stats_present)
            return false;
         stats_seen = true;
         stats_present = stage.stats_present;
      } else if (stage.stats_present) {
         return false;
      }

      if (!pvr_cache_stage_valid(device, domain, slot, &stage))
         return false;
   }

   if (domain == PVR_CACHE_GFX) {
      if (!pvr_cache_varyings_valid(&fs->varyings) || fs->is_passthrough)
         return false;

      u_foreach_bit (slot, native_mask >> PVR_CACHE_NATIVE_SLOT) {
         if (!pvr_cache_varyings_valid(&native[slot].varyings) ||
             !pvr_cache_checks_valid(&native[slot].checks))
            return false;
      }
   }

   return true;
}

static void
pvr_cache_pack_stage(uint8_t *base,
                     struct pvr_stage_payload *payload,
                     const struct pvr_cache_stage_tail *tail,
                     struct pvr_stage_view view,
                     bool is_vertex)
{
   payload->data = *view.data;
   payload->binary = memcpy(base + tail->binary, view.binary, view.binary_size);
   payload->binary_size = view.binary_size;
   payload->stats_present = view.stats != NULL;
   payload->stats = view.stats ? *view.stats : (struct pvr_stats){ 0 };

   pco_binding_data *bindings = (void *)(base + tail->bindings);
   for (unsigned i = 0; i < PVR_MAX_DESCRIPTOR_SETS; i++) {
      pco_descriptor_set_data *set = &payload->data.common.desc_sets[i];

      if (!set->binding_count) {
         set->bindings = NULL;
         continue;
      }

      set->bindings = memcpy(bindings, set->bindings,
                             set->binding_count * sizeof(*bindings));
      bindings += set->binding_count;
   }

   if (is_vertex && view.data->vs.xfb_info) {
      const nir_xfb_info *xfb = view.data->vs.xfb_info;
      payload->data.vs.xfb_info =
         memcpy(base + tail->xfb, xfb, nir_xfb_info_size(xfb->output_count));
   }
}

void
pvr_pipeline_cache_insert(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const blake3_hash *key,
                          enum pvr_cache_domain domain,
                          const struct pvr_stage_view *stages,
                          const struct pvr_cache_fs_info *fs,
                          const struct pvr_native_fs_info *native,
                          bool portable_blocked)
{
   struct pvr_cache_stage_tail tails[PVR_CACHE_GFX_SLOTS] = { 0 };
   struct pvr_pipeline_cache_entry *entry;
   struct vk_pipeline_cache_object *winner;
   struct vk_device *vk;
   const unsigned slots = domain == PVR_CACHE_CS ? 1 : PVR_CACHE_GFX_SLOTS;
   const struct vk_pipeline_cache_object_ops *ops;
   size_t size, fs_offset, key_size;
   unsigned mask = 0, native_mask;
   uint8_t *base;

   if (!cache)
      return;

   for (unsigned slot = 0; slot < slots; slot++) {
      if (stages[slot].data)
         mask |= BITFIELD_BIT(slot);
   }
   if (!mask || !key)
      return;

   native_mask = mask >> PVR_CACHE_NATIVE_SLOT;
   if ((native_mask && !native) ||
       ((mask & BITFIELD_BIT(PVR_CACHE_FS_SLOT)) && !fs))
      return;

   const bool portable = !portable_blocked &&
                         pvr_cache_insert_portable(device, domain, stages, fs,
                                                   native, mask, native_mask);

   if (!pvr_cache_plan_entry(&size, &fs_offset, tails, stages, fs, domain,
                             mask, util_bitcount(native_mask)))
      return;

   vk = &device->vk;
   entry = vk_alloc(&vk->alloc, size,
                    MAX2(8, alignof(struct pvr_pipeline_cache_entry)),
                    VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!entry)
      return;

   base = (void *)entry;
   entry->domain = domain;
   entry->mask = mask;
   entry->fs = NULL;

   unsigned i = 0;
   u_foreach_bit (slot, mask) {
      pvr_cache_pack_stage(base, &entry->stages[i++], &tails[slot],
                           stages[slot],
                           domain == PVR_CACHE_GFX &&
                              slot == PVR_CACHE_VS_SLOT);
   }

   if (fs) {
      entry->fs = (void *)(base + fs_offset);
      *entry->fs = *fs;
      entry->fs->varyings.p = NULL;

      unsigned j = 0;
      u_foreach_bit (slot, native_mask) {
         entry->fs->native[j] = native[slot];
         entry->fs->native[j++].varyings.p = NULL;
      }
   }

   if (portable) {
      memcpy(entry->key, *key, BLAKE3_KEY_LEN);
      key_size = BLAKE3_KEY_LEN;
      ops = &pvr_pipeline_cache_portable_ops;
   } else {
      entry->key[0] = PVR_WIRE_MEMORY_KEY_PREFIX;
      memcpy(&entry->key[1], *key, BLAKE3_KEY_LEN);
      key_size = BLAKE3_KEY_LEN + 1;
      ops = &pvr_pipeline_cache_memory_ops;
   }

   vk_pipeline_cache_object_init(vk, &entry->base, ops, entry->key, key_size);

   /* A concurrent insertion can replace our object with the existing winner. */
   winner = vk_pipeline_cache_add_object(cache, &entry->base);
   vk_pipeline_cache_object_unref(vk, winner);
}

struct pvr_pipeline_cache_entry *
pvr_pipeline_cache_lookup(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const blake3_hash *key,
                          enum pvr_cache_domain domain,
                          const struct vk_pipeline_layout *layout,
                          bool capture_stats,
                          bool *portable_blocked)
{
   uint8_t memory_key[BLAKE3_KEY_LEN + 1] = { PVR_WIRE_MEMORY_KEY_PREFIX };

   *portable_blocked = false;
   if (!cache || !key)
      return NULL;

   if (pvr_cache_portable_profile(device)) {
      struct vk_pipeline_cache_object *object =
         vk_pipeline_cache_lookup_object(cache, key, BLAKE3_KEY_LEN,
                                         &pvr_pipeline_cache_portable_ops, NULL);

      if (object) {
         struct pvr_pipeline_cache_entry *entry =
            container_of(object, struct pvr_pipeline_cache_entry, base);

         if (entry->domain == domain &&
             pvr_cache_entry_attached(device, entry, layout, capture_stats))
            return entry;

         vk_pipeline_cache_object_unref(&device->vk, object);
         *portable_blocked = true;
      }
   }

   memcpy(&memory_key[1], key, BLAKE3_KEY_LEN);

   struct vk_pipeline_cache_object *object =
      vk_pipeline_cache_lookup_object(cache, memory_key, sizeof(memory_key),
                                      &pvr_pipeline_cache_memory_ops, NULL);
   if (!object)
      return NULL;

   struct pvr_pipeline_cache_entry *entry =
      container_of(object, struct pvr_pipeline_cache_entry, base);
   if (entry->domain != domain ||
       !pvr_cache_entry_attached(device, entry, layout, capture_stats)) {
      vk_pipeline_cache_object_unref(&device->vk, object);
      return NULL;
   }

   return entry;
}
