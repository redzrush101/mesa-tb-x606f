/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_draw.h"

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "indices/u_primconvert.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/u_sample_positions.h"
#include "util/u_math.h"
#include "util/u_upload_mgr.h"

#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "common/pvr_rogue_render.h"
#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/pds.h"
#include "csbgen/rogue/ppp.h"
#include "csbgen/rogue/texstate.h"
#include "csbgen/rogue/vdm.h"
#include "hwdef/rogue_hw_defs.h"
#include "pco/pco_data.h"
#include "pco/pvr_rogue_usc.h"
#include "pco_uscgen_programs.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_coeff.h"
#include "pdsc/programs/pdsc_descriptor.h"
#include "pdsc/programs/pdsc_kick_usc.h"
#include "pdsc/programs/pdsc_vertex.h"
#include "pds/pvr_pds.h"
#include "winsys/pvr_drm.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_fb.h"
#include "powervr_format.h"
#include "powervr_ppp.h"
#include "powervr_query.h"
#include "powervr_xfb.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_state.h"
#include "powervr_vdm.h"
#include "powervr_vs_pds.h"

struct powervr_draw_params {
   struct powervr_vdm_index index;
   enum mesa_prim prim;

   uint32_t base_instance;
   uint32_t base_vertex;

   /* Inclusive, after index bias. Negative when the bound is unknown. */
   int64_t last_vertex;

   /* Complete primitives this logical draw assembles, for XFB accounting
    * and queries even when nothing is captured.
    */
   uint64_t xfb_generated;
};

static bool
powervr_upload_user_data(struct powervr_context *ctx,
                         struct powervr_batch *batch,
                         const void *data,
                         unsigned size,
                         unsigned alignment,
                         pvr_dev_addr_t *addr_out,
                         struct pipe_resource **buf_out)
{
   struct pipe_resource *buf = NULL, *releasebuf = NULL;
   unsigned offset;
   void *ptr;

   const bool recording = batch && batch == ctx->recording;
   u_upload_alloc(ctx->base.stream_uploader,
                  0,
                  MAX2(size, 4),
                  alignment,
                  &offset,
                  &buf,
                  &releasebuf,
                  &ptr);
   /* The uploader can map synchronously and submit the old owner. A
    * separate CDM batch, on the other hand, is not ctx->recording.
    */
   if (!ptr || (recording && batch != ctx->recording) ||
       (batch && ((releasebuf && !powervr_batch_add_resource(batch, releasebuf)) ||
                  !powervr_batch_add_resource(batch, buf)))) {
      pipe_resource_reference(&releasebuf, NULL);
      return false;
   }
   memcpy(ptr, data, size);
   pipe_resource_reference(buf_out, buf);
   *addr_out = PVR_DEV_ADDR_OFFSET(powervr_resource(buf)->dev_addr, offset);
   pipe_resource_reference(&releasebuf, NULL);

   return true;
}

/* Upload the image/sampler records of descriptor set 2 and the internal point
 * sampler, appending their DMA entries to the descriptor program arguments.
 */
bool
powervr_emit_texture_state(struct powervr_batch *batch,
                           pco_data *data,
                           mesa_shader_stage stage,
                           struct pdsc_descriptor_arguments *args,
                           unsigned *buffer)
{
   struct powervr_context *ctx = batch->ctx;
   pco_descriptor_set_data *set = &data->common.desc_sets[2];

   if (set->used && set->range.count) {
      struct powervr_pool_alloc alloc;
      const unsigned dwords = set->range.count;
      uint32_t *map = powervr_batch_upload(batch,
                                           &ctx->screen->general_pool,
                                           dwords * sizeof(uint32_t),
                                           16,
                                           &alloc);
      if (!map)
         return false;

      memset(map, 0, dwords * sizeof(uint32_t));

      for (unsigned i = 0; i < POWERVR_MAX_TEXTURE_UNITS; i++) {
         struct powervr_sampler_view *view;
         unsigned offset;

         if (!set->bindings[i].used)
            continue;

         view = (struct powervr_sampler_view *)ctx->sampler_views[stage][i];
         if (!view)
            view = (struct powervr_sampler_view *)ctx->dummy_view;

         offset = set->bindings[i].range.start - set->range.start;
         powervr_fill_image_record(map + offset, view);
         /* The VMA and BO belong to the resource, so keep the resource
          * itself alive, not only its BO: a replaced binding can drop the
          * last reference while this batch is still in flight.
          */
         if (!powervr_batch_add_resource(batch, view->base.texture))
            return false;
      }

      for (unsigned j = 0; j < POWERVR_MAX_TEXTURE_UNITS; j++) {
         struct powervr_sampler_state *sampler;
         unsigned offset;

         if (!set->bindings[POWERVR_MAX_TEXTURE_UNITS + j].used)
            continue;

         sampler =
            (struct powervr_sampler_state *)ctx->sampler_states[stage][j];
         if (!sampler)
            sampler = (struct powervr_sampler_state *)ctx->dummy_sampler_state;

         offset = set->bindings[POWERVR_MAX_TEXTURE_UNITS + j].range.start -
                  set->range.start;
         powervr_fill_sampler_record(map + offset, sampler);
      }

      if (*buffer >= PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS)
         return false;
      args->buffer[*buffer].start = set->range.start;
      args->buffer[*buffer].count = set->range.count;
      args->buffer[*buffer].addr = alloc.dev_addr.addr;
      (*buffer)++;
   }

   if (data->common.uses.point_sampler) {
      uint32_t point_words[ROGUE_NUM_TEXSTATE_DWORDS];
      struct powervr_pool_alloc alloc;
      void *map;

      powervr_pack_point_sampler(point_words);

      map = powervr_batch_upload(batch,
                                 &ctx->screen->general_pool,
                                 sizeof(point_words),
                                 16,
                                 &alloc);
      if (!map)
         return false;

      memcpy(map, point_words, sizeof(point_words));

      if (*buffer >= PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS)
         return false;
      args->buffer[*buffer].start = data->common.point_sampler.start;
      args->buffer[*buffer].count = data->common.point_sampler.count;
      args->buffer[*buffer].addr = alloc.dev_addr.addr;
      (*buffer)++;
   }

   return true;
}

/* Validated user constant-buffer origin. The caller still owns the span of
 * buffer_size bytes starting there.
 */
static bool
powervr_user_cb_ptr(const struct pipe_constant_buffer *cb,
                    const uint8_t **ptr_out)
{
   const uintptr_t base = (uintptr_t)cb->user_buffer;

   if (!base || base > UINTPTR_MAX - cb->buffer_offset)
      return false;

   *ptr_out = (const uint8_t *)cb->user_buffer + cb->buffer_offset;
   return true;
}

/* Resolve a constant buffer to a GPU address and the logical byte size of
 * the backing it came from. User data is uploaded through the stream
 * uploader; a resource is pinned by the batch and addressed directly, with no
 * CPU wait or map.
 */
static bool
powervr_constant_buffer_addr(struct powervr_context *ctx,
                             struct powervr_batch *batch,
                             const struct pipe_constant_buffer *cb,
                             pvr_dev_addr_t *addr_out,
                             uint64_t *resource_size_out)
{
   if (cb->buffer && cb->user_buffer)
      return false;

   if (cb->user_buffer) {
      struct pipe_resource *upload = NULL;
      const uint8_t *data;
      pvr_dev_addr_t addr;

      if (!powervr_user_cb_ptr(cb, &data))
         return false;

      if (!powervr_upload_user_data(ctx, batch, data, cb->buffer_size, 16,
                                    &addr, &upload))
         return false;

      pipe_resource_reference(&upload, NULL);
      *addr_out = addr;
      *resource_size_out = cb->buffer_size;
      return true;
   }

   if (!cb->buffer)
      return false;

   /* The shader reads this buffer and a rebind can drop the application
    * reference before the batch runs: hold the resource (and its BO) until
    * completion before publishing the address.
    */
   if (!powervr_batch_add_resource(batch, cb->buffer))
      return false;

   *addr_out = powervr_resource(cb->buffer)->dev_addr;
   *resource_size_out = cb->buffer->width0;
   return true;
}

/* Append one descriptor DMA span. The descriptor program has a fixed number
 * of DOUTD entries; every append is bounds-checked so a larger bank can never
 * run into the following argument fields.
 */
static bool
powervr_emit_desc_buffer(struct pdsc_descriptor_arguments *args,
                         unsigned *buffer,
                         uint32_t start,
                         uint32_t count,
                         uint64_t addr)
{
   if (!count)
      return true;

   if (*buffer >= PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS) {
      assert(!"descriptor DMA span overflow");
      return false;
   }

   args->buffer[*buffer].start = start;
   args->buffer[*buffer].count = count;
   args->buffer[*buffer].addr = addr;
   (*buffer)++;

   return true;
}

static pco_data *
powervr_stage_data(struct powervr_variant *variant, mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
      return &variant->vs_data;
   case MESA_SHADER_FRAGMENT:
      return &variant->fs_data;
   case MESA_SHADER_COMPUTE:
      return &variant->cs_data;
   default:
      UNREACHABLE("unsupported shader stage");
   }
}

/* Upload the set-0 register bank: the ordinary UBO0 (inline data or one
 * address record) followed by the 12 explicit UBO records at a 4-dword
 * stride. A single DMA span copies the whole set range in shared-register
 * order. Explicit records are {addr_lo, addr_hi, size_B, dyn_offset_B}.
 */
bool
powervr_emit_desc_set0(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       mesa_shader_stage stage,
                       bool inline_ubo,
                       struct pdsc_descriptor_arguments *args,
                       unsigned *buffer)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   pco_descriptor_set_data *set =
      &powervr_stage_data(variant, stage)->common.desc_sets[0];
   struct pipe_constant_buffer *cbs = ctx->stage[stage].const_bufs;
   struct powervr_pool_alloc alloc;
   uint32_t *map;
   unsigned pos = 0;

   if (!set->used || !set->range.count)
      return true;

   map = powervr_batch_upload(batch, &screen->general_pool,
                              set->range.count * 4, 16, &alloc);
   if (!map)
      return false;

   /* Unbound records must never hand the shader an uninitialized address. */
   memset(map, 0, set->range.count * 4);

   if (set->bindings[0].range.count) {
      const struct pipe_constant_buffer *cb = &cbs[0];
      const unsigned count = set->bindings[0].range.count;

      if (!inline_ubo) {
         if (cb->buffer || cb->user_buffer) {
            pvr_dev_addr_t va;
            uint64_t resource_size;
            uint64_t record_offset = 0;

            /* Native CB0 is 4096 bytes on every stage. */
            if (cb->buffer_size > 4096)
               return false;

            if (!powervr_constant_buffer_addr(ctx, batch, cb, &va,
                                              &resource_size))
               return false;

            if (cb->buffer)
               record_offset = cb->buffer_offset;

            if (!powervr_pack_cb_address_record(&map[0], va, resource_size,
                                                record_offset,
                                                cb->buffer_size))
               return false;
         }
      } else if (cb->user_buffer || cb->buffer) {
         /* Inline mode is user data only: a resource-backed CB0 always takes
          * the address record. Reject an ambiguous dual-source binding.
          */
         const uint8_t *src;
         uint64_t copy = MIN2((uint64_t)cb->buffer_size,
                              (uint64_t)count * sizeof(uint32_t));

         if (cb->buffer || !powervr_user_cb_ptr(cb, &src))
            return false;

         if (copy > UINTPTR_MAX - (uintptr_t)src)
            return false;

         memcpy(map, src, copy);
      }

      pos += count;
   }

   if (set->bindings[1].range.count) {
      assert(set->bindings[1].range.count == POWERVR_EXPLICIT_UBO_COUNT * 4);

      for (unsigned i = 0; i < POWERVR_EXPLICIT_UBO_COUNT; i++) {
         const struct pipe_constant_buffer *cb = &cbs[1 + i];

         if (cb->buffer || cb->user_buffer) {
            pvr_dev_addr_t va;
            uint64_t resource_size;
            uint64_t record_offset = 0;

            if (!powervr_constant_buffer_addr(ctx, batch, cb, &va,
                                              &resource_size))
               return false;

            if (cb->buffer)
               record_offset = cb->buffer_offset;

            if (!powervr_pack_cb_address_record(&map[pos], va, resource_size,
                                                record_offset,
                                                cb->buffer_size))
               return false;
         }

         pos += 4;
      }
   }

   assert(pos == set->range.count);

   return powervr_emit_desc_buffer(args, buffer, set->range.start,
                                   set->range.count, alloc.dev_addr.addr);
}

/* Upload the set-1 register bank of SSBO and atomic-counter records. Each
 * record is {addr_lo, addr_hi, size_B, dyn_offset_B}; the buffer offset is
 * folded into the address exactly once and the shader-side byte offset stays
 * in the intrinsic.
 */
bool
powervr_emit_desc_set1(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       mesa_shader_stage stage,
                       struct pdsc_descriptor_arguments *args,
                       unsigned *buffer)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   pco_descriptor_set_data *set =
      &powervr_stage_data(variant, stage)->common.desc_sets[1];
   struct powervr_stage_state *st = &ctx->stage[stage];
   struct powervr_pool_alloc alloc;
   uint32_t *map;
   unsigned base;

   if (!set->used || !set->range.count)
      return true;

   map = powervr_batch_upload(batch,
                              &screen->general_pool,
                              set->range.count * 4,
                              16,
                              &alloc);
   if (!map)
      return false;

   memset(map, 0, set->range.count * 4);

   /* Only the bank the program actually allocated may be written: visiting
    * every bound slot would run past the compact range into other live pool
    * data. One SSBO record is four dwords.
    */
   if (set->bindings[0].range.start < set->range.start)
      return false;

   base = set->bindings[0].range.start - set->range.start;
   if (base > set->range.count)
      return false;

   const unsigned bank_slots = (set->range.count - base) / 4;

   for (unsigned i = 0; i < MIN2(POWERVR_MAX_SHADER_BUFFERS, bank_slots); i++) {
      const struct pipe_shader_buffer *sb = &st->shader_buffers[i];
      struct powervr_resource *res;
      pvr_dev_addr_t va;

      if (!sb->buffer)
         continue;

      res = powervr_resource(sb->buffer);
      va = PVR_DEV_ADDR_OFFSET(res->dev_addr, sb->buffer_offset);

      map[base + 4 * i + 0] = (uint32_t)va.addr;
      map[base + 4 * i + 1] = (uint32_t)(va.addr >> 32);
      map[base + 4 * i + 2] = sb->buffer_size;
      map[base + 4 * i + 3] = 0;

      const bool write = st->shader_buffer_writable_mask & BITFIELD_BIT(i);
      if (!powervr_batch_add_resource(batch, sb->buffer) ||
          !powervr_batch_add_bo(batch, res->bo, write))
         return false;
      batch->non_pbe_write |= write;
   }

   return powervr_emit_desc_buffer(args, buffer, set->range.start,
                                   set->range.count, alloc.dev_addr.addr);
}

/* Upload the set-3 register bank of storage-image records. */
bool
powervr_emit_desc_set3(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       mesa_shader_stage stage,
                       struct pdsc_descriptor_arguments *args,
                       unsigned *buffer)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   const pco_common_data *common = &powervr_stage_data(variant, stage)->common;
   const pco_descriptor_set_data *set = &common->desc_sets[3];
   struct powervr_stage_state *st = &ctx->stage[stage];
   struct powervr_pool_alloc alloc;
   uint32_t *map;
   unsigned base;

   if (!set->used || !set->range.count)
      return true;

   map = powervr_batch_upload(batch,
                              &screen->general_pool,
                              set->range.count * 4,
                              16,
                              &alloc);
   if (!map)
      return false;

   memset(map, 0, set->range.count * 4);

   /* Bound the walk to the allocated image bank; one record is 12 dwords. */
   if (set->bindings[0].range.start < set->range.start)
      return false;

   base = set->bindings[0].range.start - set->range.start;
   if (base > set->range.count)
      return false;

   const unsigned bank_slots = (set->range.count - base) / 12;

   for (unsigned i = 0; i < MIN2(POWERVR_MAX_SHADER_IMAGES, bank_slots); i++) {
      const struct pipe_image_view *iv = &st->images[i];
      struct powervr_resource *res;

      /* A sparse bank can include stale bindings below the highest unit. */
      if (!(common->native_image_mask & BITFIELD_BIT(i)) || !iv->resource)
         continue;

      if (!powervr_pack_image_record(map + base + 12 * i, iv, dev_info))
         return false;

      res = powervr_resource(iv->resource);
      const bool write = iv->access & PIPE_IMAGE_ACCESS_WRITE;
      if (!powervr_batch_add_resource(batch, iv->resource) ||
          !powervr_batch_add_bo(batch, res->bo, write))
         return false;
      batch->non_pbe_write |= write;
   }

   return powervr_emit_desc_buffer(args, buffer, set->range.start,
                                   set->range.count, alloc.dev_addr.addr);
}

bool
powervr_vs_pds_key_equal(const struct powervr_vs_pds_key *a,
                         const struct powervr_vs_pds_key *b)
{
   if (a->doutu_control != b->doutu_control ||
       a->flags != b->flags ||
       a->dma_count != b->dma_count ||
       a->vertex_id_register != b->vertex_id_register ||
       a->instance_id_register != b->instance_id_register ||
       a->base_instance_register != b->base_instance_register ||
       a->base_vertex_register != b->base_vertex_register ||
       a->draw_index_register != b->draw_index_register ||
       a->view_index_register != b->view_index_register)
      return false;

   for (uint32_t i = 0; i < a->dma_count; i++) {
      const struct powervr_vs_pds_dma *da = &a->dma[i];
      const struct powervr_vs_pds_dma *db = &b->dma[i];

      if (da->offset != db->offset || da->stride != db->stride ||
          da->flags != db->flags ||
          da->size_in_dwords != db->size_in_dwords ||
          da->attrib_size_in_bytes != db->attrib_size_in_bytes ||
          da->destination != db->destination ||
          da->binding_index != db->binding_index ||
          da->divisor != db->divisor)
         return false;
   }

   return true;
}

struct powervr_vs_pds_entry *
powervr_vs_pds_cache_find(struct powervr_vs_pds_cache *cache,
                          const struct powervr_vs_pds_key *key)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->entry); i++) {
      struct powervr_vs_pds_entry *entry = &cache->entry[i];

      if (!entry->valid)
         continue;

      if (!powervr_vs_pds_key_equal(&entry->key, key))
         continue;

      entry->last_use = ++cache->clock;
      return entry;
   }

   return NULL;
}

void
powervr_vs_pds_cache_fini(struct powervr_vs_pds_cache *cache)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->entry); i++) {
      struct powervr_vs_pds_entry *entry = &cache->entry[i];

      FREE(entry->t);
      FREE(entry->code);
      memset(entry, 0, sizeof(*entry));
   }
}

struct powervr_vs_pds_entry *
powervr_vs_pds_cache_insert(struct powervr_vs_pds_cache *cache,
                            const struct powervr_vs_pds_key *key,
                            struct pvr_vs_template *t,
                            uint32_t *code)
{
   struct powervr_vs_pds_entry *slot = NULL;

   if (!t || !code)
      return NULL;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entry); i++) {
      if (!cache->entry[i].valid) {
         slot = &cache->entry[i];
         break;
      }

      if (!slot || cache->entry[i].last_use < slot->last_use)
         slot = &cache->entry[i];
   }

   if (!slot)
      return NULL;

   /* The replacement is already fully constructed: eviction cannot fail. */
   FREE(slot->t);
   FREE(slot->code);
   memset(slot, 0, sizeof(*slot));

   slot->key = *key;
   slot->last_use = ++cache->clock;
   slot->t = t;
   slot->code = code;
   slot->valid = true;

   return slot;
}

static bool
powervr_vs_pds_upload(struct powervr_batch *batch,
                      const struct pvr_vs_template *t,
                      const uint32_t *code,
                      struct powervr_pds_raw *raw)
{
   if (!powervr_batch_pds_raw_upload(batch,
                                     NULL,
                                     PVR_DW_TO_BYTES(t->data_dwords),
                                     NULL,
                                     PVR_DW_TO_BYTES(t->code_dwords),
                                     raw))
      return false;

   /* Recheck the layout rather than trusting that the pool rounded the same
    * way.
    */
   if (raw->data_dwords != t->data_dwords ||
       raw->code_dwords != t->code_dwords ||
       raw->code_offset % sizeof(uint32_t) != 0 ||
       raw->code_offset < raw->data_offset ||
       raw->code_offset - raw->data_offset +
             PVR_DW_TO_BYTES(raw->code_dwords) >
          raw->total_bytes)
      return false;

   memcpy((uint8_t *)raw->map + PVR_DW_TO_BYTES(raw->data_dwords), code,
          PVR_DW_TO_BYTES(t->code_dwords));

   return true;
}

static bool
powervr_emit_vs_attrib(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       const struct powervr_draw_params *params,
                       struct powervr_prepared_draw *p)
{
   struct powervr_vs_pds_out *out = &p->vs;
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct pvr_pds_vertex_primary_program_input input = { 0 };
   struct pvr_pds_vertex_dma dmas[PIPE_MAX_ATTRIBS];
   struct powervr_vs_pds_key key = { 0 };
   struct powervr_vs_pds_entry *entry;
   struct pvr_vs_binding bindings[PIPE_MAX_ATTRIBS] = { 0 };
   unsigned upload_sizes[PIPE_MAX_ATTRIBS] = { 0 };
   struct pvr_vs_template_sizes sizes;
   struct pvr_vs_template *t;
   uint32_t *code;
   struct powervr_pds_raw raw;
   pco_vs_data *vs_data = &variant->vs_data.vs;
   pco_common_data *common = &variant->vs_data.common;
   const uint64_t usc_addr =
      variant->vs_usc.dev_addr.addr + variant->vs_entry;
   struct pvr_drm_heap *usc_heap =
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_USC_CODE);
   struct pvr_vs_patch_args args = {
      .bindings = bindings,
      .base_instance = params->base_instance,
      .base_vertex = params->base_vertex,
      .usc_addr = usc_addr,
      .usc_heap_base = pvr_drm_heap_base_addr(usc_heap).addr,
      .usc_heap_size = pvr_drm_heap_size(usc_heap),
   };
   uint32_t dma_count = 0;
   uint32_t binding_count = 0;

   pvr_pds_setup_doutu(&input.usc_task_control,
                        0,
                        common->temps,
                        ROGUE_PDSINST_DOUTU_SAMPLE_RATE_INSTANCE,
                        false);

   for (unsigned i = 0; ctx->velems && i < ctx->velems->count; i++) {
      const struct pipe_vertex_element *elem = &ctx->velems->elements[i];
      const struct util_format_description *desc =
         util_format_description(elem->src_format);
      struct pvr_pds_vertex_dma *dma;
      const pco_range *attrib_range;
      unsigned location = VERT_ATTRIB_GENERIC0 + i;

      if (location >= VERT_ATTRIB_MAX)
         continue;

      attrib_range = &vs_data->attribs[location];
      if (!attrib_range->count)
         continue;

      const unsigned b = elem->vertex_buffer_index;
      if (b >= ctx->num_vbufs || b >= ARRAY_SIZE(bindings) ||
          elem->src_stride > UINT16_MAX)
         return false;

      const struct pipe_vertex_buffer *vb = &ctx->vbufs[b];
      if (vb->is_user_buffer) {
         /* Copy through the last active attribute, not a whole extra
          * stride. A binding can mix strides, offsets and divisors.
          */
         uint64_t last = 0;
         if (elem->src_stride) {
            if (elem->instance_divisor) {
               last = (uint64_t)params->base_instance +
                      (params->index.instance_count - 1) / elem->instance_divisor;
            } else {
               if (params->last_vertex < 0)
                  return false;
               last = params->last_vertex;
            }
         }
         const unsigned bytes = desc->block.bits / 8;
         const uint64_t end = last * elem->src_stride + elem->src_offset + bytes;
         if (!vb->buffer.user || attrib_range->count > bytes / 4 ||
             end > INT32_MAX || end > SIZE_MAX - vb->buffer_offset)
            return false;
         upload_sizes[b] = MAX2(upload_sizes[b], (unsigned)end);
      } else if (!bindings[b].bound) {
         /* Resource VMAs (including PRIME mappings) are immutable for
          * their pinned lifetime. A new shader can activate another slot.
          */
         if (!(p->resolved & BITFIELD_BIT(b))) {
            struct pipe_resource *res = vb->buffer.resource;
            if (!res || !powervr_resource(res)->dev_addr.addr ||
                powervr_resource(res)->dev_addr.addr > UINT64_MAX - vb->buffer_offset ||
                !powervr_batch_add_resource(batch, res))
               return false;
            p->bases[b] = PVR_DEV_ADDR_OFFSET(powervr_resource(res)->dev_addr,
                                               vb->buffer_offset);
            p->resolved |= BITFIELD_BIT(b);
         }
         bindings[b].addr = p->bases[b];
         bindings[b].bound = true;
      }

      dma = &dmas[dma_count++];
      *dma = (struct pvr_pds_vertex_dma){
         .offset = elem->src_offset,
         .stride = elem->src_stride,
         .size_in_dwords = attrib_range->count,
         .attrib_size_in_bytes = desc->block.bits / 8,
         .destination = attrib_range->start,
         .binding_index = elem->vertex_buffer_index,
         .divisor = elem->instance_divisor ? elem->instance_divisor : 1,
      };

      if (elem->instance_divisor)
         dma->flags |= PVR_PDS_VERTEX_DMA_FLAGS_INSTANCE_RATE;
   }

   input.dma_list = dmas;
   input.dma_count = dma_count;

   if (common->sys_vals[SYSTEM_VALUE_VERTEX_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_VERTEX_ID_REQUIRED;
      input.vertex_id_register =
         common->sys_vals[SYSTEM_VALUE_VERTEX_ID].start;
   }

   if (common->sys_vals[SYSTEM_VALUE_INSTANCE_ID].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_INSTANCE_ID_REQUIRED;
      input.instance_id_register =
         common->sys_vals[SYSTEM_VALUE_INSTANCE_ID].start;
   }

   if (common->sys_vals[SYSTEM_VALUE_BASE_INSTANCE].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_INSTANCE_REQUIRED;
      input.base_instance_register =
         common->sys_vals[SYSTEM_VALUE_BASE_INSTANCE].start;
      input.base_instance = params->base_instance;
   }

   if (common->sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_VERTEX_REQUIRED;
      input.base_vertex_register =
         common->sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   }

   key = (struct powervr_vs_pds_key){
      .doutu_control = input.usc_task_control.src0,
      .flags = input.flags,
      .dma_count = dma_count,
      .vertex_id_register = input.vertex_id_register,
      .instance_id_register = input.instance_id_register,
      .base_instance_register = input.base_instance_register,
      .base_vertex_register = input.base_vertex_register,
      .draw_index_register = input.draw_index_register,
      .view_index_register = input.view_index_register,
   };

   for (uint32_t i = 0; i < dma_count; i++) {
      key.dma[i] = (struct powervr_vs_pds_dma){
         .offset = dmas[i].offset,
         .stride = dmas[i].stride,
         .flags = dmas[i].flags,
         .size_in_dwords = dmas[i].size_in_dwords,
         .attrib_size_in_bytes = dmas[i].attrib_size_in_bytes,
         .destination = dmas[i].destination,
         .binding_index = dmas[i].binding_index,
         .divisor = dmas[i].divisor,
      };

      binding_count = MAX2(binding_count, (uint32_t)dmas[i].binding_index + 1);
   }

   for (uint32_t i = 0; i < binding_count; i++) {
      if (!upload_sizes[i])
         continue;

      const struct pipe_vertex_buffer *vb = &ctx->vbufs[i];
      const uint8_t *data = vb->buffer.user;
      struct pipe_resource *upload = NULL;
      if (!powervr_upload_user_data(ctx, batch, data + vb->buffer_offset,
                                    upload_sizes[i], 4, &bindings[i].addr,
                                    &upload))
         return false;
      /* The batch retains the upload, never the client pointer. */
      pipe_resource_reference(&upload, NULL);
      bindings[i].bound = true;
   }

   args.binding_count = binding_count;

   entry = powervr_vs_pds_cache_find(&ctx->vs_pds_cache, &key);
   if (entry) {
      t = entry->t;
      code = entry->code;
   } else {
      if (!pvr_vs_template_measure(&input, false, false, binding_count,
                                   dev_info, &sizes))
         return false;

      t = MALLOC(sizes.template_bytes);
      code = MALLOC(PVR_DW_TO_BYTES(sizes.code_dwords));
      if (!t || !code) {
         FREE(t);
         FREE(code);
         return false;
      }

      if (!pvr_vs_template_emit(&input, false, false, binding_count, dev_info,
                                &sizes, t, sizes.template_bytes, code,
                                sizes.code_dwords)) {
         FREE(t);
         FREE(code);
         return false;
      }

      /* Pin the template first: a later failure leaves it owned by the
       * cache, not by this draw.
       */
      if (!powervr_vs_pds_cache_insert(&ctx->vs_pds_cache, &key, t, code)) {
         FREE(t);
         FREE(code);
         return false;
      }
   }

   if (!powervr_vs_pds_upload(batch, t, code, &raw))
      return false;

   if (!pvr_vs_template_patch(t, &args, raw.map, raw.data_dwords))
      return false;

   out->data_offset = raw.data_offset;
   out->code_offset = raw.code_offset;
   out->data_dwords = raw.data_dwords;
   out->temps = t->temps;
   return true;
}

/* Descriptor DMA program for the vertex stage (UBO0).
 *
 * Returns false only on failure. *emitted_out distinguishes "the vertex
 * shader needs no descriptor program", which is a successful no-op, from
 * "one was needed and is ready to be recorded": the caller must not treat an
 * absent program as a failed upload, nor silently skip a failed one.
 */
static bool
powervr_emit_vs_descriptor(struct powervr_batch *batch,
                           struct powervr_variant *variant,
                           bool xfb_active,
                           bool *emitted_out,
                           uint32_t *state0_out,
                           uint32_t *state1_out,
                           uint32_t *state2_out)
{
   pco_data *vs_data = &variant->vs_data;
   struct powervr_pds_upload descriptor;
   pdsc_program *p;
   struct pdsc_descriptor_arguments args = { 0 };
   uint32_t shared_regs = 0;
   unsigned buffer = 0;
   const bool has_desc0 = vs_data->common.desc_sets[0].used &&
                          vs_data->common.desc_sets[0].range.count;

   *emitted_out = false;

   /* Stream-out needs its PDS chain even when the VS has no descriptors. */
   if (!xfb_active && !has_desc0 && !vs_data->common.desc_sets[2].used &&
       !vs_data->common.desc_sets[1].used &&
       !vs_data->common.desc_sets[3].used &&
       !vs_data->common.uses.point_sampler)
      return true;

   if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_DESCRIPTOR, 0,
                                   0, &descriptor, &p))
      return false;

   if (!powervr_emit_desc_set0(batch, variant, MESA_SHADER_VERTEX,
                                variant->key.vs_ubo_inline, &args, &buffer))
      return false;

   if (!powervr_emit_texture_state(batch, vs_data, MESA_SHADER_VERTEX,
                                    &args, &buffer))
      return false;

   if (!powervr_emit_desc_set1(batch, variant, MESA_SHADER_VERTEX,
                                &args, &buffer) ||
       !powervr_emit_desc_set3(batch, variant, MESA_SHADER_VERTEX,
                                &args, &buffer))
      return false;

   args.sec_shader_addr = 0;
   pdsc_patch_descriptor(p, &args, descriptor.map);

   shared_regs = vs_data->common.shareds;

   {
      struct ROGUE_VDMCTRL_PDS_STATE0 state0 = {
         ROGUE_VDMCTRL_PDS_STATE0_header
      };
      struct ROGUE_VDMCTRL_PDS_STATE1 state1 = {
         ROGUE_VDMCTRL_PDS_STATE1_header
      };
      struct ROGUE_VDMCTRL_PDS_STATE2 state2 = {
         ROGUE_VDMCTRL_PDS_STATE2_header
      };

      state0.dm_target = ROGUE_VDMCTRL_DM_TARGET_VDM;
      state0.usc_target = ROGUE_VDMCTRL_USC_TARGET_ALL;
      state0.usc_common_size = DIV_ROUND_UP(
         shared_regs * 4, ROGUE_VDMCTRL_PDS_STATE0_USC_COMMON_SIZE_UNIT_SIZE);
      state0.usc_unified_size = 0;
      state0.pds_temp_size = DIV_ROUND_UP(
         PVR_DW_TO_BYTES(pdsc_program_temps_used(p)),
         ROGUE_VDMCTRL_PDS_STATE0_PDS_TEMP_SIZE_UNIT_SIZE);
      state0.pds_data_size = DIV_ROUND_UP(
         PVR_DW_TO_BYTES(descriptor.data_size),
         ROGUE_VDMCTRL_PDS_STATE0_PDS_DATA_SIZE_UNIT_SIZE);
      ROGUE_VDMCTRL_PDS_STATE0_pack(state0_out, &state0);

      state1.pds_data_addr = PVR_DEV_ADDR(descriptor.data_offset);
      if (xfb_active) {
         /* The stream-out PDS program follows the descriptor program. */
         state1.sd_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
         state1.sd_next_type = ROGUE_VDMCTRL_SD_TYPE_PDS;
      } else {
         state1.sd_type = ROGUE_VDMCTRL_SD_TYPE_NONE;
         state1.sd_next_type = ROGUE_VDMCTRL_SD_TYPE_NONE;
      }
      ROGUE_VDMCTRL_PDS_STATE1_pack(state1_out, &state1);

      state2.pds_code_addr = PVR_DEV_ADDR(descriptor.code_offset);
      ROGUE_VDMCTRL_PDS_STATE2_pack(state2_out, &state2);
   }

   *emitted_out = true;
   return true;
}

/* Fragment shader metadata: sample mask, per-target color write enables and
 * the alpha-to-coverage/one modes. */
static uint32_t
powervr_fs_meta(struct powervr_context *ctx,
                const pco_data *fs_data,
                unsigned samples)
{
   uint32_t mask = ctx->sample_mask;
   uint32_t color_writes = 0;
   uint32_t meta;

   if (samples > 1) {
      const uint32_t legal = BITFIELD_MASK(samples);
      const unsigned bits = (unsigned)(ctx->sample_coverage * samples + 0.5f);
      uint32_t coverage = BITFIELD_MASK(MIN2(bits, samples));
      if (ctx->sample_coverage_invert)
         coverage ^= legal;
      mask &= coverage;
   } else {
      /* The sample mask does not apply to single-sample rendering. */
      mask = 1;
   }

   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; i++) {
      if (fs_data->fs.blend_opts.rt[i].colormask)
         color_writes |= BITFIELD_BIT(i);
   }

   meta = (mask << PVR_FS_META_SAMPLE_MASK_OFFSET) |
          (color_writes << PVR_FS_META_COLOR_WRITE_ENABLE_OFFSET);

   if (samples > 1 && (fs_data->fs.uses.sample_shading || ctx->min_samples > 1))
      meta |= BITFIELD_BIT(PVR_FS_META_SAMPLE_SHADING);

   if (ctx->blend) {
      if (ctx->blend->base.alpha_to_one)
         meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_ONE_OFFSET);
      if (ctx->blend->base.alpha_to_coverage)
         meta |= BITFIELD_BIT(PVR_FS_META_ALPHA_TO_COVERAGE_OFFSET);
   }

   return meta;
}

static bool
powervr_emit_fs_pds(struct powervr_batch *batch,
                    struct powervr_variant *variant,
                    uint32_t fs_meta,
                    uint32_t ff_op,
                    uint32_t flat_shademodel,
                    bool depth_bias,
                    struct powervr_fs_pds *out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   pco_data *fs_data = &variant->fs_data;
   struct powervr_pds_upload kick, coeff, descriptor;
   unsigned desc_temps;

   /* FS kick: data at 0, code at +32. */
   {
      struct pvr_drm_heap *usc_heap =
         pvr_drm_heap(screen->drm, DRM_PVR_HEAP_USC_CODE);
      const uint64_t base = pvr_drm_heap_base_addr(usc_heap).addr;
      const uint64_t addr = variant->fs_usc.dev_addr.addr + variant->fs_entry;
      pdsc_program *p;

      /* DOUTU takes the low 32 bits of an aligned USC address, in the
       * same 4 GiB window as the heap base (as for the VS kick).
       */
      if (addr < base || addr - base >= pvr_drm_heap_size(usc_heap) ||
          (addr >> 32) != (base >> 32) || (addr & 3))
         return false;

      if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_KICK, 0, 32,
                                      &kick, &p))
         return false;

      struct pdsc_doutu_src0 doutu = {
         .exe_off = (uint32_t)addr,
         .temps = fs_data->common.temps,
         .sample_rate = batch->fb->base.samples > 1
                           ? PDSC_DOUTU_SAMPLE_RATE_FULL
                           : PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
         .dual_phase = fs_data->fs.uses.phase_change,
      };
      pdsc_patch_kick_usc(p, &doutu, kick.map);
   }

   /* Coefficient loading program. */
   {
      unsigned num_iterations = 0;
      struct pdsc_douti_src0 doutis[PVR_MAXIMUM_ITERATIONS];
      unsigned dest = 0;

      if (fs_data->fs.uses.z) {
         doutis[num_iterations++] = (struct pdsc_douti_src0){
            .f32_offset = fs_data->fs.uses.w ? sizeof(uint16_t) : 0,
            .f16_offset = fs_data->fs.uses.w ? sizeof(uint16_t) : 0,
            .shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD,
            .size = PDSC_DOUTI_SIZE_1D,
            .dest = dest++,
            .depth_bias = depth_bias,
         };
      }

      if (fs_data->fs.uses.w) {
         doutis[num_iterations++] = (struct pdsc_douti_src0){
            .shademodel = PDSC_DOUTI_SHADEMODEL_GOURAUD,
            .size = PDSC_DOUTI_SIZE_1D,
            .dest = dest++,
         };
      }

      for (unsigned varying = VARYING_SLOT_VAR0;
           varying < VARYING_SLOT_VAR0 + MAX_VARYING; varying++) {
         pco_range fs_range = fs_data->fs.varyings[varying];
         pco_range vs_range = variant->vs_data.vs.varyings[varying];
         enum glsl_interp_mode interp = variant->fs_interp[varying];
         unsigned count, vtxout;

         if (!fs_range.count || !vs_range.count)
            continue;

         count = fs_range.count / ROGUE_USC_COEFFICIENT_SET_SIZE;
         vtxout = vs_range.start - 2;

         if (!fs_data->fs.uses.z)
            vtxout -= 1;
         if (!fs_data->fs.uses.w)
            vtxout -= 1;

         doutis[num_iterations++] = (struct pdsc_douti_src0){
            .f32_offset = vtxout * sizeof(uint16_t),
            .f16_offset = vtxout * sizeof(uint16_t),
            .shademodel =
               interp == INTERP_MODE_FLAT
                  ? (enum pdsc_douti_shademodel)flat_shademodel
                  : PDSC_DOUTI_SHADEMODEL_GOURAUD,
            .size = PDSC_DOUTI_SIZE_1D + count - 1,
            .dest = fs_range.start / ROGUE_USC_COEFFICIENT_SET_SIZE,
            .perspective =
               interp != INTERP_MODE_FLAT && interp != INTERP_MODE_NOPERSPECTIVE,
            .last_issue = false,
         };
      }

      if (num_iterations)
         doutis[num_iterations - 1].last_issue = true;

      pdsc_program *p;

      if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_COEFF,
                                      num_iterations, 0, &coeff, &p))
         return false;

      pdsc_patch_coeff_loading(p, coeff.map, num_iterations, doutis);
   }

   /* Descriptor program: meta + UBO. */
   {
      pdsc_program *p;
      struct pdsc_descriptor_arguments args = { 0 };
      unsigned buffer = 0;

      if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_DESCRIPTOR,
                                      0, 0, &descriptor, &p))
         return false;

      /* Meta word. */
      {
         struct powervr_pool_alloc meta_alloc;
         /* Standard packed 2x and 4x sample locations, as in Vulkan. */
         const uint32_t words[] = { fs_meta, 0x000044cc, 0xeaa26e26 };
         const unsigned count = 1 + fs_data->fs.sample_locations.count;
         if (count > ARRAY_SIZE(words) ||
             (count > 1 && fs_data->fs.sample_locations.start !=
                              fs_data->fs.meta.start + 1))
            return false;
         void *map = powervr_batch_upload(batch, &screen->general_pool,
                                          count * sizeof(*words), 4, &meta_alloc);
         if (!map) {
            return false;
         }

         memcpy(map, words, count * sizeof(*words));

         if (!powervr_emit_desc_buffer(&args, &buffer,
                                        fs_data->fs.meta.start,
                                        count,
                                        meta_alloc.dev_addr.addr)) {
            return false;
         }
      }

      if (!powervr_emit_desc_set0(batch, variant, MESA_SHADER_FRAGMENT,
                                   variant->key.fs_ubo_inline,
                                   &args, &buffer)) {
         return false;
      }

      if (!powervr_emit_texture_state(batch, fs_data, MESA_SHADER_FRAGMENT,
                                       &args, &buffer)) {
         return false;
      }

      if (!powervr_emit_desc_set1(batch, variant, MESA_SHADER_FRAGMENT,
                                   &args, &buffer) ||
          !powervr_emit_desc_set3(batch, variant, MESA_SHADER_FRAGMENT,
                                   &args, &buffer)) {
         return false;
      }

      /* Blend constants: pack only the components the lowered shader reads,
       * in the canonical ascending order used by PCO's offset computation.
       */
      if (fs_data->fs.blend_consts.count) {
         struct powervr_pool_alloc blend_alloc;
         const unsigned count = fs_data->fs.blend_consts.count;
         float *packed = powervr_batch_upload(batch,
                                              &screen->general_pool,
                                              count * sizeof(float),
                                              4,
                                              &blend_alloc);
         unsigned idx = 0;

         if (!packed) {
            return false;
         }

         for (unsigned i = 0; i < 4; i++) {
            if (fs_data->fs.blend_consts_needed & BITFIELD_BIT(i))
               packed[idx++] = ctx->blend_color.color[i];
         }

         if (!powervr_emit_desc_buffer(&args, &buffer,
                                        fs_data->fs.blend_consts.start,
                                        count,
                                        blend_alloc.dev_addr.addr)) {
            return false;
         }
      }

      /* Front-facing shared op: PCO lowers gl_FrontFacing to a select on
       * this value, so it must be uploaded whenever the sysval is read.
       */
      if (fs_data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count) {
         struct powervr_pool_alloc ff_alloc;
         void *map = powervr_batch_upload(batch,
                                           &screen->general_pool,
                                           sizeof(ff_op),
                                           4,
                                           &ff_alloc);
         if (!map) {
            return false;
         }

         memcpy(map, &ff_op, sizeof(ff_op));

         if (!powervr_emit_desc_buffer(
                &args, &buffer,
                fs_data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].start,
                fs_data->common.sys_vals[SYSTEM_VALUE_FRONT_FACE].count,
                ff_alloc.dev_addr.addr)) {
            return false;
         }
      }

      args.sec_shader_addr = 0;
      pdsc_patch_descriptor(p, &args, descriptor.map);
      desc_temps = pdsc_program_temps_used(p);
   }

   out->kick_data = kick.data_offset;
   out->coeff_data = coeff.data_offset;
   out->desc_code = descriptor.code_offset;
   out->desc_data = descriptor.data_offset;

   {
      struct ROGUE_TA_STATE_PDS_SIZEINFO1 info1 = {
         ROGUE_TA_STATE_PDS_SIZEINFO1_header
      };
      struct ROGUE_TA_STATE_PDS_SIZEINFO2 info2 = {
         ROGUE_TA_STATE_PDS_SIZEINFO2_header
      };

      info1.pds_uniformsize = DIV_ROUND_UP(
         descriptor.data_size,
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_UNIFORMSIZE_UNIT_SIZE);
      info1.pds_texturestatesize = 0;
      info1.pds_varyingsize = DIV_ROUND_UP(
         coeff.data_size,
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_VARYINGSIZE_UNIT_SIZE);
      info1.usc_varyingsize = DIV_ROUND_UP(
         fs_data->common.coeffs,
         ROGUE_TA_STATE_PDS_SIZEINFO1_USC_VARYINGSIZE_UNIT_SIZE);
      info1.pds_tempsize = DIV_ROUND_UP(
         desc_temps,
         ROGUE_TA_STATE_PDS_SIZEINFO1_PDS_TEMPSIZE_UNIT_SIZE);

      info2.usc_sharedsize = DIV_ROUND_UP(
         fs_data->common.shareds,
         ROGUE_TA_STATE_PDS_SIZEINFO2_USC_SHAREDSIZE_UNIT_SIZE);
      info2.pds_tri_merge_disable = true;

      ROGUE_TA_STATE_PDS_SIZEINFO1_pack(&out->sizeinfo1, &info1);
      ROGUE_TA_STATE_PDS_SIZEINFO2_pack(&out->sizeinfo2, &info2);
   }

   return true;
}

static uint32_t
powervr_cmpmode(enum pipe_compare_func func)
{
   switch (func) {
   case PIPE_FUNC_NEVER:
      return ROGUE_TA_CMPMODE_NEVER;
   case PIPE_FUNC_LESS:
      return ROGUE_TA_CMPMODE_LESS;
   case PIPE_FUNC_EQUAL:
      return ROGUE_TA_CMPMODE_EQUAL;
   case PIPE_FUNC_LEQUAL:
      return ROGUE_TA_CMPMODE_LESS_OR_EQUAL;
   case PIPE_FUNC_GREATER:
      return ROGUE_TA_CMPMODE_GREATER;
   case PIPE_FUNC_NOTEQUAL:
      return ROGUE_TA_CMPMODE_NOT_EQUAL;
   case PIPE_FUNC_GEQUAL:
      return ROGUE_TA_CMPMODE_GREATER_OR_EQUAL;
   case PIPE_FUNC_ALWAYS:
   default:
      return ROGUE_TA_CMPMODE_ALWAYS;
   }
}

static uint32_t
powervr_stencil_op(enum pipe_stencil_op op)
{
   switch (op) {
   case PIPE_STENCIL_OP_KEEP:
      return ROGUE_TA_ISPB_STENCILOP_KEEP;
   case PIPE_STENCIL_OP_ZERO:
      return ROGUE_TA_ISPB_STENCILOP_ZERO;
   case PIPE_STENCIL_OP_REPLACE:
      return ROGUE_TA_ISPB_STENCILOP_REPLACE;
   case PIPE_STENCIL_OP_INCR:
      return ROGUE_TA_ISPB_STENCILOP_INCREMENT_SATURATE;
   case PIPE_STENCIL_OP_DECR:
      return ROGUE_TA_ISPB_STENCILOP_DECREMENT_SATURATE;
   case PIPE_STENCIL_OP_INVERT:
      return ROGUE_TA_ISPB_STENCILOP_INVERT;
   case PIPE_STENCIL_OP_INCR_WRAP:
      return ROGUE_TA_ISPB_STENCILOP_INCREMENT;
   case PIPE_STENCIL_OP_DECR_WRAP:
      return ROGUE_TA_ISPB_STENCILOP_DECREMENT;
   default:
      return ROGUE_TA_ISPB_STENCILOP_KEEP;
   }
}

static struct powervr_ppp_face
powervr_stencil_off_face(void)
{
   return (struct powervr_ppp_face){
      .scmpmode = ROGUE_TA_CMPMODE_ALWAYS,
      .sop1 = ROGUE_TA_ISPB_STENCILOP_KEEP,
      .sop2 = ROGUE_TA_ISPB_STENCILOP_KEEP,
      .sop3 = ROGUE_TA_ISPB_STENCILOP_KEEP,
   };
}

static struct powervr_ppp_face
powervr_stencil_face(const struct pipe_stencil_state *st, uint32_t sref)
{
   return (struct powervr_ppp_face){
      .sref = sref,
      .scmpmode = powervr_cmpmode(st->func),
      .sop1 = powervr_stencil_op(st->fail_op),
      .sop2 = powervr_stencil_op(st->zfail_op),
      .sop3 = powervr_stencil_op(st->zpass_op),
      .swmask = st->writemask,
      .scmpmask = st->valuemask,
   };
}

static bool
powervr_face_equal(const struct powervr_ppp_face *a,
                   const struct powervr_ppp_face *b)
{
   return a->sref == b->sref && a->scmpmode == b->scmpmode &&
          a->sop1 == b->sop1 && a->sop2 == b->sop2 && a->sop3 == b->sop3 &&
          a->swmask == b->swmask && a->scmpmask == b->scmpmask;
}

static void
powervr_dsa_params(struct powervr_context *ctx,
                   struct powervr_ppp_params *params)
{
   const struct pipe_depth_stencil_alpha_state *dsa =
      ctx->dsa ? &ctx->dsa->base : NULL;
   const struct pipe_rasterizer_state *rast =
      ctx->rasterizer ? &ctx->rasterizer->base : NULL;
   const bool depth_test = dsa && dsa->depth_enabled;
   const bool depth_write = depth_test && dsa->depth_writemask;
   const bool stencil_front = dsa && dsa->stencil[0].enabled;
   const bool stencil_back = dsa && dsa->stencil[1].enabled;
   const struct powervr_ppp_face off = powervr_stencil_off_face();
   bool pres_fb = false, pres_ba = false, pres_bb = false;
   bool two_sided = false;

   params->dcmpmode = depth_test ? powervr_cmpmode(dsa->depth_func)
                                 : ROGUE_TA_CMPMODE_ALWAYS;
   params->dwritedisable = !depth_write;

   params->face[0] = stencil_front
                        ? powervr_stencil_face(&dsa->stencil[0],
                                               ctx->stencil_ref.ref_value[0])
                        : off;
   params->face[1] = stencil_back
                        ? powervr_stencil_face(&dsa->stencil[1],
                                               ctx->stencil_ref.ref_value[1])
                        : off;

   /* Points and lines are always front-facing and can't be culled. For
    * triangles with one-sided stencil, GL applies the front state to both.
    */
   if (!stencil_back || params->objtype != ROGUE_TA_OBJTYPE_TRIANGLE)
      params->face[1] = params->face[0];

   if (!powervr_face_equal(&params->face[0], &params->face[1])) {
      const unsigned cull_face = rast ? rast->cull_face : PIPE_FACE_NONE;
      const bool front_ccw = !rast || rast->front_ccw;

      if (cull_face == PIPE_FACE_BACK) {
         /* Only front-facing primitives survive: keep the front state. */
         params->face[1] = params->face[0];
      } else if (cull_face == PIPE_FACE_FRONT) {
         /* Only back-facing primitives survive. */
         params->face[0] = params->face[1];
      } else {
         two_sided = true;
         pres_ba = true;

         /* FA/FB apply to clockwise primitives, so swap when CCW is the
          * GL front face.
          */
         if (front_ccw) {
            const struct powervr_ppp_face tmp = params->face[0];

            params->face[0] = params->face[1];
            params->face[1] = tmp;
         }

         if (!powervr_face_equal(&params->face[1], &off)) {
            pres_fb = true;
            pres_bb = true;
         }
      }
   }

   /* The ISP state words come in pairs: FB accompanies FA and BB accompanies
    * BA, so a present BB also requires FB.
    */
   if (!powervr_face_equal(&params->face[0], &off) || pres_bb)
      pres_fb = true;

   params->pres_ispctl_fb = pres_fb;
   params->pres_ispctl_ba = pres_ba;
   params->pres_ispctl_bb = pres_bb;
   params->two_sided = two_sided;
   params->bpres = pres_fb || pres_bb;
}

static bool
powervr_fs_writes_color(const struct powervr_variant *variant,
                        const struct powervr_framebuffer_state *fb,
                        bool blend_only)
{
   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present && (variant->fs_rt_mask & BITFIELD_BIT(i)) &&
          variant->fs_data.fs.blend_opts.rt[i].colormask &&
          (!blend_only || variant->key.logicop_enable ||
           variant->key.blend_rt[i].blend_enable))
         return true;
   }

   return false;
}

bool
powervr_draw_disables_pixel_merge(const struct powervr_variant *variant,
                                   const struct powervr_framebuffer_state *fb)
{
   /* Keep explicit destination reads, including masked writes and reads
    * without writes. Raw blend state only matters for live color outputs.
    */
   return variant->fs_data.fs.uses.fbfetch ||
          powervr_fs_writes_color(variant, fb, true);
}

static bool
powervr_prepare_ppp(struct powervr_batch *batch,
                    struct powervr_prepared_draw *p,
                    uint32_t objtype,
                    uint32_t bias_index,
                    unsigned scindex,
                    uint32_t cullmode,
                    uint32_t flatshade_vtx,
                    const struct pipe_scissor_state *rect,
                    const struct powervr_ppp_stream_out *so)
{
   struct powervr_variant *variant = p->variant;
   const struct powervr_fs_pds *fs = &p->fs;
   struct powervr_context *ctx = batch->ctx;
   struct powervr_framebuffer_state *fb = batch->fb;
   struct powervr_pool_alloc ppp_alloc;
   uint32_t *ppp;
   uint32_t tx = DIV_ROUND_UP(fb->base.width, 16);
   uint32_t ty = DIV_ROUND_UP(fb->base.height, 16);
   struct powervr_ppp_params params = { 0 };
   uint32_t word_count;
   uint32_t m2 = fui(ctx->viewport.scale[2]);
   uint32_t a2 = fui(ctx->viewport.translate[2]);
   ppp = powervr_batch_upload(batch,
                              &ctx->screen->general_pool,
                              40 * sizeof(uint32_t),
                              4,
                              &ppp_alloc);
   if (!ppp)
      return false;

   if (!p->clip_halfz) {
      /* The shader was normalized to 0<=z<=w; compensate the window
       * transform.
       */
      m2 = fui(2.0f * ctx->viewport.scale[2]);
      a2 = fui(ctx->viewport.translate[2] - ctx->viewport.scale[2]);
   }

   params = (struct powervr_ppp_params){
      .tx = tx,
      .ty = ty,
      .objtype = objtype,
      .cullmode = cullmode,
      .flatshade_vtx = flatshade_vtx,
      .region_left = rect->minx / 16,
      .region_right = DIV_ROUND_UP(MAX2(rect->maxx, 1), 16) - 1,
      .region_top = rect->miny / 16,
      .region_bottom = DIV_ROUND_UP(MAX2(rect->maxy, 1), 16) - 1,
      .scindex = scindex,
      .dbenable = bias_index != UINT32_MAX,
      .dbindex = bias_index != UINT32_MAX ? bias_index : 0,
      .viewport = {
         fui(ctx->viewport.translate[0]),
         fui(ctx->viewport.scale[0]),
         fui(ctx->viewport.translate[1]),
         fui(ctx->viewport.scale[1]),
         a2,
         m2,
      },
      .pds_shader_base = fs->kick_data,
      .pds_texunicode_base = fs->desc_code,
      .pds_varying_base = fs->coeff_data,
      .pds_uniform_base = fs->desc_data,
      .pds_sizeinfo1 = fs->sizeinfo1,
      .pds_sizeinfo2 = fs->sizeinfo2,
      .vtxsize = variant->vs_data.vs.vtxouts,
      .varying_f32_linear = variant->vs_data.vs.f32_smooth,
      .varying_f32_flat = variant->vs_data.vs.f32_flat,
      .varying_f32_npc = variant->vs_data.vs.f32_npc,
      .fs_passtype = powervr_ppp_fs_passtype(&variant->fs_data.fs),
      .fs_uses_z = variant->fs_data.fs.uses.z,
      .fs_uses_w = variant->fs_data.fs.uses.w,
      .has_psiz = variant->vs_data.vs.varyings[VARYING_SLOT_PSIZ].count > 0,
   };

   powervr_dsa_params(ctx, &params);

   /* Skipping the FS is only safe when it cannot produce an observable
    * effect beyond color writes: discard, depth feedback, framebuffer
    * fetches, side effects, sample-mask writes (lowered to discards) and
    * alpha-to-coverage all keep it running. Depth/stencil updates are
    * independent of the tag write and stay active.
    */
   {
      const bool a2c = ctx->blend && ctx->blend->base.alpha_to_coverage;
      const bool skip_fs =
         fb->base.samples <= 1 && !a2c &&
         !variant->fs_data.fs.uses.discard &&
         !variant->fs_data.fs.uses.depth_feedback &&
         !variant->fs_data.fs.uses.fbfetch &&
         !variant->fs_data.common.uses.side_effects;

      params.tagwrite_disable =
         skip_fs && !powervr_fs_writes_color(variant, fb, false);
   }

   params.so = *so;

   {
      uint32_t vis_slot;

      if (!powervr_query_prepare_batch(ctx, batch, &vis_slot))
         return false;

      params.visreg = vis_slot;
      params.vistest = vis_slot != UINT32_MAX;
      /* The 14-bit ISPCTL.visreg field is packed even when the visibility
       * test is disabled; never feed it the no-query sentinel.
       */
      if (!params.vistest)
         params.visreg = 0;
   }

   word_count = powervr_ppp_pack_draw(ppp, &params);
   p->ppp = ppp_alloc.dev_addr;
   p->ppp_words = word_count;
   return true;
}

static uint32_t
powervr_cullmode(struct powervr_context *ctx, uint32_t objtype)
{
   const struct pipe_rasterizer_state *rast =
      ctx->rasterizer ? &ctx->rasterizer->base : NULL;

   if (!rast || objtype != ROGUE_TA_OBJTYPE_TRIANGLE)
      return ROGUE_TA_CULLMODE_NO_CULLING;

   switch (rast->cull_face) {
   case PIPE_FACE_FRONT:
      return rast->front_ccw ? ROGUE_TA_CULLMODE_CULL_CCW
                            : ROGUE_TA_CULLMODE_CULL_CW;
   case PIPE_FACE_BACK:
      return rast->front_ccw ? ROGUE_TA_CULLMODE_CULL_CW
                            : ROGUE_TA_CULLMODE_CULL_CCW;
   case PIPE_FACE_NONE:
   case PIPE_FACE_FRONT_AND_BACK:
   default:
      return ROGUE_TA_CULLMODE_NO_CULLING;
   }
}

static bool
powervr_prim_has_facing(enum mesa_prim prim)
{
   return prim != MESA_PRIM_POINTS && prim != MESA_PRIM_LINES &&
          prim != MESA_PRIM_LINE_LOOP && prim != MESA_PRIM_LINE_STRIP;
}

static uint32_t
powervr_ff_op(struct powervr_context *ctx, enum mesa_prim prim)
{
   if (!powervr_prim_has_facing(prim))
      return PCO_FRONT_FACE_OP_TRUE;

   return ctx->rasterizer && ctx->rasterizer->base.front_ccw
             ? PCO_FRONT_FACE_OP_SWAP
             : PCO_FRONT_FACE_OP_NOP;
}

static uint32_t
powervr_flat_shademodel(struct powervr_context *ctx, enum mesa_prim prim)
{
   if (!ctx->rasterizer || !ctx->rasterizer->base.flatshade_first)
      return PDSC_DOUTI_SHADEMODEL_FLAT_VERTEX2;

   return prim == MESA_PRIM_TRIANGLE_FAN
             ? PDSC_DOUTI_SHADEMODEL_FLAT_VERTEX1
             : PDSC_DOUTI_SHADEMODEL_FLAT_VERTEX0;
}

static uint32_t
powervr_flatshade_vtx(struct powervr_context *ctx, enum mesa_prim prim)
{
   if (!ctx->rasterizer || !ctx->rasterizer->base.flatshade_first)
      return ROGUE_TA_FLATSHADE_VTX_VERTEX_2;

   return prim == MESA_PRIM_TRIANGLE_FAN
             ? ROGUE_TA_FLATSHADE_VTX_VERTEX_1
             : ROGUE_TA_FLATSHADE_VTX_VERTEX_0;
}

static uint32_t
powervr_flatshade_control(struct powervr_context *ctx, enum mesa_prim prim)
{
   if (!ctx->rasterizer || !ctx->rasterizer->base.flatshade_first)
      return ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_2;

   return prim == MESA_PRIM_TRIANGLE_FAN
             ? ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_1
             : ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_0;
}

/* Pixel rectangle a draw can touch: the framebuffer bounds intersected with
 * the enabled GL scissor and, for filled primitives, the viewport.
 */
static void
powervr_draw_scissor_rect(struct powervr_context *ctx,
                          enum mesa_prim prim,
                          struct pipe_scissor_state *rect)
{
   const struct powervr_framebuffer_state *fb = ctx->fb;
   int minx = 0, miny = 0;
   int maxx = fb->base.width, maxy = fb->base.height;

   if (ctx->scissor_enabled) {
      minx = MAX2(minx, (int)ctx->scissor.minx);
      miny = MAX2(miny, (int)ctx->scissor.miny);
      maxx = MIN2(maxx, (int)ctx->scissor.maxx);
      maxy = MIN2(maxy, (int)ctx->scissor.maxy);
   }

   if (powervr_prim_has_facing(prim)) {
      const float *translate = ctx->viewport.translate;
      const float *scale = ctx->viewport.scale;

      minx = MAX2(minx, (int)floorf(translate[0] - fabsf(scale[0])));
      maxx = MIN2(maxx, (int)ceilf(translate[0] + fabsf(scale[0])));
      miny = MAX2(miny, (int)floorf(translate[1] - fabsf(scale[1])));
      maxy = MIN2(maxy, (int)ceilf(translate[1] + fabsf(scale[1])));
   }

   rect->minx = (unsigned)CLAMP(minx, 0, (int)fb->base.width);
   rect->miny = (unsigned)CLAMP(miny, 0, (int)fb->base.height);
   rect->maxx = (unsigned)CLAMP(maxx, 0, (int)fb->base.width);
   rect->maxy = (unsigned)CLAMP(maxy, 0, (int)fb->base.height);
}

static bool
powervr_get_depth_bias(struct powervr_batch *batch, uint32_t objtype,
                       struct powervr_depth_bias *bias)
{
   const struct powervr_context *ctx = batch->ctx;
   const struct pipe_rasterizer_state *rast =
      ctx->rasterizer ? &ctx->rasterizer->base : NULL;
   const enum pipe_format format = batch->fb->zs.format;

   if (!rast || !rast->offset_tri || objtype != ROGUE_TA_OBJTYPE_TRIANGLE ||
       (!rast->offset_units && !rast->offset_scale) || !batch->fb->has_zs ||
       !util_format_has_depth(util_format_description(format)))
      return false;

   const struct pvr_device_info *dev_info = pvr_drm_info(ctx->screen->drm);
   const bool z16 = format == PIPE_FORMAT_Z16_UNORM;
   const bool z24 = format == PIPE_FORMAT_Z24X8_UNORM ||
                    format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
   float units = rast->offset_units;

   if (!rast->offset_units_unscaled && (z16 || z24)) {
      /* Match the Rogue Vulkan table encoding. GE8320 uses integer mode
       * without ERN42307 and consumes a fraction of the full ZLS range.
       */
      if (PVR_HAS_ENHANCEMENT(dev_info, 42307)) {
         units *= z16 ? 0x1p-15f : 0x1p-23f;
      } else if (PVR_HAS_FEATURE(dev_info, dbias_int)) {
         units *= z16 ? 0x1p-16f : 0x1p-24f;
      } else {
         /* Float-mode approximation for UNORM ZLS on other BVNCs. */
         const float scale = z16 ? 512.0f : 2.0f;
         const float nudge = z16 ? 1.0f : 2.0f;
         units *= scale;
         if (units && fabsf(units) < nudge)
            units += copysignf(nudge, units);
      }
   }

   *bias = (struct powervr_depth_bias){
      .constant_factor = units,
      .slope_factor = rast->offset_scale,
      .clamp = rast->offset_clamp,
   };
   return true;
}

struct powervr_draw_class {
   bool reuse, replay, clip_halfz;
   unsigned perf_options;
   unsigned volatile_descriptors;
};

enum draw_result { DRAW_FAILED, DRAW_SKIPPED, DRAW_COMMITTED, DRAW_ROLLOVER };

static bool
powervr_prepare_index(struct powervr_batch *batch,
                      const struct pipe_draw_info *info,
                      struct powervr_draw_params *params)
{
   if (!info->index_size)
      return true;

   const uint64_t size = (uint64_t)params->index.index_count * info->index_size;
   const uint64_t offset = (uint64_t)params->index.first_index * info->index_size;
   if (info->has_user_indices) {
      struct pipe_resource *upload = NULL;
      if (!info->index.user || size > INT32_MAX || offset > SIZE_MAX - size ||
          (uintptr_t)info->index.user > UINTPTR_MAX - (offset + size) ||
          !powervr_upload_user_data(batch->ctx, batch,
                                    (const uint8_t *)info->index.user + offset,
                                    size, info->index_size,
                                    &params->index.index_addr, &upload))
         return false;
      pipe_resource_reference(&upload, NULL);
   } else {
      struct pipe_resource *ib = info->index.resource;
      if (!ib || offset + size > ib->width0 ||
          !powervr_batch_add_resource(batch, ib))
         return false;
      params->index.index_addr =
         PVR_DEV_ADDR_OFFSET(powervr_resource(ib)->dev_addr, offset);
   }
   return true;
}

static bool
powervr_select_products(struct powervr_batch *batch,
                        struct powervr_prepared_draw *p,
                        const struct powervr_draw_class *cls,
                        const struct powervr_draw_params *params,
                        unsigned dirty)
{
   struct powervr_context *ctx = batch->ctx;
   if (dirty == POWERVR_DIRTY_ALL)
      p->valid = 0;
   if (!cls->reuse)
      p->valid &= PVR_DRAW_VARIANT;

   if (!(p->valid & PVR_DRAW_VARIANT) || (dirty & POWERVR_DIRTY_KEY) ||
       p->clip_halfz != cls->clip_halfz ||
       p->variant->key.perf_options != cls->perf_options) {
      struct powervr_variant *variant =
         powervr_variant_get(ctx, ctx->vs, ctx->fs, cls->clip_halfz);
      if (!variant)
         return false;
      bool pinned = powervr_batch_add_variant(batch, variant);
      powervr_variant_unref(ctx, variant);
      if (!pinned)
         return false;
      if (variant != p->variant)
         p->valid &= PVR_DRAW_VB_ADDR;
      p->variant = variant;
      p->valid |= PVR_DRAW_VARIANT;
   }

   if (dirty & POWERVR_DIRTY_VFETCH)
      p->valid &= ~(PVR_DRAW_VB_ADDR | PVR_DRAW_VS_IMAGE);
   if (!(p->valid & PVR_DRAW_VB_ADDR))
      p->resolved = 0;
   if ((dirty & POWERVR_DIRTY_VSHAPE) || p->base_instance != params->base_instance ||
       p->base_vertex != params->base_vertex)
      p->valid &= ~PVR_DRAW_VS_IMAGE;
   if (dirty & POWERVR_DIRTY_VS_DESC)
      p->valid &= ~PVR_DRAW_VS_DESC;
   if ((dirty & (POWERVR_DIRTY_FS_DESC | POWERVR_DIRTY_FS_DYNAMIC)) ||
       p->prim != params->prim)
      p->valid &= ~(PVR_DRAW_FS_PDS | PVR_DRAW_PPP);
   if ((dirty & POWERVR_DIRTY_PPP_MISC) || p->clip_halfz != cls->clip_halfz)
      p->valid &= ~PVR_DRAW_PPP;
   p->prim = params->prim;
   p->clip_halfz = cls->clip_halfz;
   p->base_instance = params->base_instance;
   p->base_vertex = params->base_vertex;
   return true;
}

static enum draw_result
powervr_record_draw(struct powervr_batch *batch,
                    const struct powervr_draw_class *cls,
                    const struct pipe_draw_info *info,
                    struct powervr_draw_params *params)
{
   struct powervr_context *ctx = batch->ctx;
   const unsigned dirty = ctx->draw_dirty;
   struct powervr_prepared_draw p = batch->prepared;
   struct powervr_xfb_draw plan;
   struct pipe_scissor_state rect;
   const unsigned scissor_size = batch->scissor_rows.size;
   const unsigned bias_size = batch->depth_bias_rows.size;
   bool exhausted = false;

   if (!powervr_select_products(batch, &p, cls, params,
                                dirty | cls->volatile_descriptors) ||
       !powervr_xfb_plan_draw(ctx, p.variant, params->xfb_generated, &plan))
      goto fail;

   struct powervr_variant *variant = p.variant;
   const bool capture = plan.mask && plan.writable;
   powervr_draw_scissor_rect(ctx, p.prim, &rect);
   const bool empty = rect.minx >= rect.maxx || rect.miny >= rect.maxy ||
      (ctx->rasterizer &&
       (ctx->rasterizer->base.rasterizer_discard ||
        (powervr_prim_has_facing(p.prim) &&
         ctx->rasterizer->base.cull_face == PIPE_FACE_FRONT_AND_BACK)));
   if (empty) {
      if (!capture && !ctx->vs->nir->info.writes_memory &&
          !variant->vs_data.common.uses.side_effects) {
         powervr_xfb_commit_draw(ctx, &plan);
         return DRAW_SKIPPED;
      }
      /* Preserve VS execution and stream-out. IPF maxima are exclusive;
       * use an empty scissor within a nonempty one-tile region clip.
       */
      rect = (struct pipe_scissor_state){ 0 };
   }

   if (!powervr_prepare_index(batch, info, params))
      goto fail;
   if (!(p.valid & PVR_DRAW_VS_IMAGE) &&
       !powervr_emit_vs_attrib(batch, variant, params, &p))
      goto fail;
   if (!(p.valid & PVR_DRAW_VS_DESC) &&
       !powervr_emit_vs_descriptor(batch, variant, capture, &p.has_vs_desc,
                                   &p.vs_desc[0], &p.vs_desc[1], &p.vs_desc[2]))
      goto fail;

   const uint32_t objtype = powervr_ppp_primitive_objtype(p.prim);
   struct powervr_depth_bias bias;
   const bool biased = !(p.valid & PVR_DRAW_PPP) &&
                       powervr_get_depth_bias(batch, objtype, &bias);
   if (!(p.valid & PVR_DRAW_FS_PDS)) {
      unsigned meta = powervr_fs_meta(ctx, &variant->fs_data,
                                      MAX2(batch->fb->base.samples, 1));
      if (!powervr_emit_fs_pds(batch, variant, meta, powervr_ff_op(ctx, p.prim),
                               powervr_flat_shademodel(ctx, p.prim), biased, &p.fs))
         goto fail;
   }

   /* At most 3 descriptor + 2 draw PPP + 6 vertex + 5 index words,
    * plus 2 PPP words when initializing stream-out. No synchronized
    * maps below this point. Visibility is admitted last.
    */
   if (!powervr_reserve(&batch->vdm, (16 + 2 * capture) * sizeof(uint32_t)))
      goto fail;

   pvr_dev_addr_t xfb_init;
   struct powervr_ppp_stream_out so = { 0 };
   if (capture && !powervr_xfb_prepare_draw(batch, &plan, &xfb_init, &so))
      goto fail;
   so.ta_output = !empty;

   if (!(p.valid & PVR_DRAW_PPP)) {
      uint32_t bias_index = UINT32_MAX;
      if (biased) {
         bias_index = powervr_batch_add_depth_bias(batch, &bias);
         if (bias_index == UINT32_MAX) {
            exhausted = bias_size / sizeof(bias) > UINT16_MAX;
            goto fail;
         }
      }
      unsigned scindex = powervr_batch_add_scissor(batch, &rect);
      if (scindex == UINT32_MAX) {
         exhausted = scissor_size / (2 * sizeof(uint32_t)) > UINT16_MAX;
         goto fail;
      }
      if (!powervr_prepare_ppp(batch, &p, objtype, bias_index, scindex,
                               powervr_cullmode(ctx, objtype),
                               powervr_flatshade_vtx(ctx, p.prim),
                               &rect, &so))
         goto fail;
   }

   /* Infallible commit: hits still emit the full packet protocol. */
   if (p.has_vs_desc)
      powervr_vdm_emit_pds(&batch->vdm, p.vs_desc[0], p.vs_desc[1], p.vs_desc[2]);
   if (capture)
      powervr_vdm_emit_ppp(&batch->vdm, xfb_init, POWERVR_PPP_XFB_INIT_WORDS);
   powervr_vdm_emit_ppp(&batch->vdm, p.ppp, p.ppp_words);

   /* VDM vertex state + index list. */
   {
      struct powervr_vdm_vs vdm_vs = {
         .vtxins = variant->vs_data.common.vtxins,
         .vtxouts = variant->vs_data.vs.vtxouts,
         .pds_temps = p.vs.temps,
         .pds_data_dwords = p.vs.data_dwords,
         .vs_data_addr = p.vs.data_offset,
         .vs_code_addr = p.vs.code_offset,
         .flatshade_control = powervr_flatshade_control(ctx, params->prim),
         .cut_index_enable = params->index.restart,
         .cut_index = params->index.cut_index,
      };

      pvr_rogue_calc_vertex_cam_size(pvr_drm_info(ctx->screen->drm),
                                          vdm_vs.vtxouts,
                                          true,
                                          &vdm_vs.cam_size,
                                          &vdm_vs.max_instances);
      powervr_vdm_emit_vs(&batch->vdm, &vdm_vs);
   }

   powervr_vdm_emit_index(&batch->vdm, &params->index);

   if (!batch->has_blend)
      batch->has_blend = powervr_draw_disables_pixel_merge(variant, batch->fb);

   batch->max_shared_regs = MAX3(batch->max_shared_regs,
                                 variant->vs_data.common.shareds,
                                 variant->fs_data.common.shareds);
   batch->has_draws = true;
   if (!empty) {
      powervr_batch_note_raster(batch, &rect);
      if (batch->fb->has_zs && ctx->screen->attachment_zls) {
         const struct powervr_zs_usage usage =
            powervr_zs_draw_usage(ctx->dsa ? &ctx->dsa->base : NULL);
         batch->zs_usage.read |= usage.read;
         batch->zs_usage.write |= usage.write;
      }
      unsigned present = 0;
      for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
         if (batch->fb->att[i].present)
            present |= BITFIELD_BIT(i);
      }
      batch->has_color_writes |= present != 0;
      powervr_batch_note_color(batch, variant->fs_rt_mask & present, 0);
   }
   powervr_xfb_commit_draw(ctx, &plan);
   p.valid = cls->reuse ? BITFIELD_MASK(6) : PVR_DRAW_VARIANT;
   batch->prepared = p;
   ctx->draw_dirty &= ~dirty;
   return DRAW_COMMITTED;

fail:
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
   if (ctx->recording != batch)
      return DRAW_ROLLOVER;
   batch->prepared.valid = 0;
   batch->scissor_rows.size = scissor_size;
   batch->depth_bias_rows.size = bias_size;
   if (exhausted && powervr_context_flush(ctx, NULL, 0))
      return DRAW_ROLLOVER;
   return DRAW_FAILED;
}

/* Total PBE source registers the present color targets need. A value above
 * the hardware window cannot be emitted in one fragment job.
 */
static unsigned
powervr_fb_color_dwords(const struct powervr_framebuffer_state *fb)
{
   unsigned dwords = 0;

   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present)
         dwords += powervr_pbe_accum_dwords(fb->att[i].format);
   }

   return dwords;
}

static bool
powervr_wide_mrt_replay_needed(const struct powervr_context *ctx)
{
   const struct pvr_device_info *dev_info = pvr_drm_info(ctx->screen->drm);
   const unsigned max_src_regs =
      PVR_HAS_FEATURE(dev_info, eight_output_registers) ? 8 : 4;

   return ctx->fb && powervr_fb_color_dwords(ctx->fb) > max_src_regs;
}

static bool
powervr_replay_bo_is_attachment(struct powervr_context *ctx,
                               struct pvr_drm_bo *bo)
{
   if (!bo)
      return false;

   for (unsigned j = 0; j < ctx->fb->nr_atts; j++) {
      if (ctx->fb->att[j].present && ctx->fb->base.cbufs[j].texture &&
          powervr_resource(ctx->fb->base.cbufs[j].texture)->bo == bo)
         return true;
   }

   return false;
}

/* Replaying a draw once per color target is only valid when no state makes
 * the duplication observable: depth/stencil writes, occlusion queries,
 * transform feedback, shader writes, or any resource that aliases a render
 * target BO. Aliases are checked by BO identity, not pipe-resource identity:
 * distinct offsets or views of one BO still repeat side effects.
 */
static bool
powervr_can_replay_wide_mrt(struct powervr_context *ctx,
                            const struct pipe_draw_info *info)
{
   if (ctx->fb->has_zs && powervr_zs_draw_usage(ctx->dsa ? &ctx->dsa->base : NULL).read)
      return false;

   if (ctx->query.active)
      return false;

   if (powervr_xfb_active(ctx) || powervr_xfb_query_active(ctx))
      return false;

   for (unsigned i = 0; i < ctx->fb->nr_atts; i++) {
      if (!ctx->fb->att[i].present)
         continue;
      for (unsigned j = 0; j < i; j++) {
         if (ctx->fb->att[j].present &&
             powervr_resource(ctx->fb->base.cbufs[i].texture)->bo ==
                powervr_resource(ctx->fb->base.cbufs[j].texture)->bo)
            return false;
      }
   }

   if ((ctx->vs && ctx->vs->nir->info.writes_memory) ||
       (ctx->fs && ctx->fs->nir->info.writes_memory))
      return false;

   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; stage++) {
      for (unsigned i = 0; i < PIPE_MAX_SAMPLERS; i++) {
         const struct pipe_sampler_view *view = ctx->sampler_views[stage][i];

         if (view && view->texture &&
             powervr_replay_bo_is_attachment(
                ctx, powervr_resource(view->texture)->bo))
            return false;
      }

      for (unsigned i = 0; i < ctx->stage[stage].num_images; i++) {
         const struct pipe_image_view *iv = &ctx->stage[stage].images[i];

         if (iv->resource &&
             powervr_replay_bo_is_attachment(
                ctx, powervr_resource(iv->resource)->bo))
            return false;
      }

      for (unsigned i = 0; i < ctx->stage[stage].num_shader_buffers; i++) {
         const struct pipe_shader_buffer *sb =
            &ctx->stage[stage].shader_buffers[i];

         if (sb->buffer &&
             powervr_replay_bo_is_attachment(
                ctx, powervr_resource(sb->buffer)->bo))
            return false;
      }

      for (unsigned i = 0; i < ARRAY_SIZE(ctx->stage[stage].const_bufs); i++) {
         const struct pipe_constant_buffer *cb =
            &ctx->stage[stage].const_bufs[i];

         if (cb->buffer &&
             powervr_replay_bo_is_attachment(
                ctx, powervr_resource(cb->buffer)->bo))
            return false;
      }
   }

   for (unsigned i = 0; i < ctx->num_vbufs; i++) {
      if (ctx->vbufs[i].is_user_buffer)
         continue;
      struct pipe_resource *vb = ctx->vbufs[i].buffer.resource;

      if (vb && powervr_replay_bo_is_attachment(ctx, powervr_resource(vb)->bo))
         return false;
   }

   if (info->index_size && !info->has_user_indices && info->index.resource &&
       powervr_replay_bo_is_attachment(
          ctx, powervr_resource(info->index.resource)->bo))
      return false;

   return true;
}

enum draw_origin { DRAW_DIRECT, DRAW_INDIRECT, DRAW_CONVERTED, DRAW_REPLAY };

static struct powervr_draw_class
powervr_classify(struct powervr_context *ctx, const struct pipe_draw_info *info,
                 enum draw_origin origin)
{
   const bool wide = origin != DRAW_REPLAY && powervr_wide_mrt_replay_needed(ctx);
   struct powervr_draw_class cls = {
      .clip_halfz = ctx->rasterizer && ctx->rasterizer->base.clip_halfz,
      .perf_options = pco_ctx_perf_options(ctx->screen->pco),
      .replay = wide && powervr_can_replay_wide_mrt(ctx, info),
      .reuse = origin == DRAW_DIRECT && !ctx->internal_draw && !wide &&
               ctx->fb->base.samples <= 1 && !info->has_user_indices &&
               !ctx->vs->nir->info.writes_memory && !ctx->fs->nir->info.writes_memory &&
               !powervr_xfb_active(ctx) && !powervr_xfb_query_active(ctx) &&
               !ctx->query.active,
   };
   for (unsigned i = 0; i < ctx->num_vbufs; i++)
      cls.reuse &= !ctx->vbufs[i].is_user_buffer;

   /* Every user CB, including address-mode CB0 and explicit UBOs, is
    * a new snapshot even when the application made no intervening bind.
    */
   for (unsigned i = 0; i < PIPE_MAX_CONSTANT_BUFFERS; i++) {
      if (ctx->stage[MESA_SHADER_VERTEX].const_bufs[i].user_buffer)
         cls.volatile_descriptors |= POWERVR_DIRTY_VS_DESC;
      if (ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[i].user_buffer)
         cls.volatile_descriptors |= POWERVR_DIRTY_FS_DESC;
   }
   return cls;
}

static enum draw_result
powervr_admit(struct powervr_context *ctx, const struct pipe_draw_info *info,
              struct powervr_draw_params *params, enum draw_origin origin,
              struct powervr_draw_class *cls)
{
   enum draw_result result = powervr_record_draw(ctx->recording, cls, info, params);
   if (result != DRAW_ROLLOVER || ctx->sync_failed || !powervr_batch_ensure(ctx))
      return result;
   *cls = powervr_classify(ctx, info, origin);
   return powervr_record_draw(ctx->recording, cls, info, params);
}

static struct pipe_framebuffer_state
powervr_replay_fb(const struct powervr_framebuffer_state *orig)
{
   return (struct pipe_framebuffer_state){
      .width = orig->base.width,
      .height = orig->base.height,
      .samples = orig->base.samples,
      .layers = orig->base.layers,
      .viewmask = orig->base.viewmask,
   };
}

/* The replay rebound framebuffers behind the setters' back. */
static void
powervr_replay_restore(struct powervr_context *ctx,
                        struct powervr_framebuffer_state *orig)
{
   if (ctx->recording && ctx->fb != orig)
      powervr_context_flush(ctx, NULL, 0);

   if (ctx->fb != orig) {
      if (ctx->fb)
         powervr_framebuffer_idle_insert(ctx, ctx->fb);
      ctx->fb = orig;
   } else {
      powervr_framebuffer_state_unref(orig);
   }
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

/* Emit the draw once per present color target. Each pass binds a framebuffer
 * with the same slot index but a single present attachment, so the variant
 * allocates its output at PIXOUT0 and stores to the other slots are dropped
 * by the pvfio lowering. The original framebuffer is restored afterwards.
 */
static void
powervr_replay_wide_mrt(struct powervr_context *ctx,
                        struct powervr_draw_params *params,
                        const struct pipe_draw_info *info)
{
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
   struct powervr_framebuffer_state *orig = ctx->fb;

   /* The idle list may evict the original while the passes run. */
   powervr_framebuffer_state_ref(orig);

   for (unsigned slot = 0; slot < orig->nr_atts; slot++) {
      if (!orig->att[slot].present)
         continue;

      struct pipe_framebuffer_state narrow = powervr_replay_fb(orig);
      narrow.nr_cbufs = slot + 1;
      /* Borrow the surface for the duration of the call: the framebuffer
       * state setter takes its own reference when it copies the state.
       */
      narrow.cbufs[slot] = orig->base.cbufs[slot];

      powervr_framebuffer_state_set(&ctx->base, &narrow);

      if (!ctx->fb || !util_framebuffer_state_equal(&ctx->fb->base, &narrow))
         break;

      if (!powervr_batch_ensure(ctx))
         break;
      struct powervr_draw_class cls = powervr_classify(ctx, info, DRAW_REPLAY);
      enum draw_result result = powervr_admit(ctx, info, params, DRAW_REPLAY, &cls);
      if (result == DRAW_FAILED || result == DRAW_ROLLOVER ||
          !powervr_context_flush(ctx, NULL, 0))
         break;
   }

   powervr_replay_restore(ctx, orig);
}

static void
powervr_draw_direct(struct pipe_context *pctx,
                    const struct pipe_draw_info *info,
                    unsigned drawid_offset,
                    const struct pipe_draw_start_count_bias *draws,
                    unsigned num_draws,
                    enum draw_origin origin)
{
   struct powervr_context *ctx = powervr_context(pctx);
   const uint32_t topology = powervr_vdm_primitive_topology(info->mode);

   if (topology == UINT32_MAX) {
      if (info->mode == MESA_PRIM_QUADS ||
          info->mode == MESA_PRIM_QUAD_STRIP ||
          info->mode == MESA_PRIM_POLYGON) {
         struct pipe_draw_info local = *info;
         const unsigned size = info->index_size;

         if (!size)
            local.primitive_restart = false;
         else if ((size != 1 && size != 2 && size != 4) ||
                  (info->has_user_indices ? !info->index.user
                                          : !info->index.resource))
            return;

         /* Converted draws have no index bounds. User VBs need u_vbuf. */
         for (unsigned i = 0; i < ctx->num_vbufs; i++) {
            if (ctx->vbufs[i].is_user_buffer)
               return;
         }

         if (ctx->rasterizer)
            util_primconvert_save_rasterizer_state(ctx->primconvert,
                                                   &ctx->rasterizer->base);
         else
            util_primconvert_save_flatshade_first(ctx->primconvert, false);

         ctx->converting_prim = true;
         for (unsigned i = 0; i < num_draws && !ctx->sync_failed; i++) {
            uint64_t end = (uint64_t)draws[i].start + draws[i].count;
            /* At most three 32-bit output indices per input vertex. */
            if (draws[i].count > INT32_MAX / 12 || end > UINT32_MAX ||
                (size && (end * size > INT32_MAX ||
                          (!info->has_user_indices &&
                           end * size > info->index.resource->width0))))
               continue;

            util_primconvert_draw_vbo(ctx->primconvert, &local,
                                      drawid_offset + (info->increment_draw_id ? i : 0),
                                      NULL, &draws[i], 1);
         }
         ctx->converting_prim = false;
         return;
      }

      mesa_logw("powervr: unsupported primitive mode %u", info->mode);
      return;
   }

   if (!powervr_batch_ensure(ctx))
      return;

   struct powervr_draw_class cls = powervr_classify(ctx, info, origin);
   for (unsigned d = 0; d < num_draws; d++) {
      const struct pipe_draw_start_count_bias *draw = &draws[d];
      struct powervr_draw_params params = { 0 };
      if (!draw->count || !info->instance_count)
         continue;

      params.prim = info->mode;
      params.base_instance = info->start_instance;
      params.base_vertex = info->index_size ? draw->index_bias : 0;
      {
         uint64_t generated = 0;

         if (powervr_xfb_primitive_count(info->mode, draw->count,
                                         &generated))
            params.xfb_generated = generated * (uint64_t)info->instance_count;
      }
      params.index = (struct powervr_vdm_index){
         .indexed = info->index_size != 0,
         .index_u32 = info->index_size == 4,
         .index_u8 = info->index_size == 1,
         .index_count = draw->count,
         .instance_count = info->instance_count,
         .index_bias = draw->index_bias,
         .first_index = draw->start,
         .start = draw->start,
         .restart = info->index_size != 0 && info->primitive_restart,
         .cut_index = info->restart_index,
         .topology = topology,
      };

      params.last_vertex = !info->index_size
                              ? (int64_t)draw->start + draw->count - 1
                              : info->index_bounds_valid
                                   ? (int64_t)info->max_index + draw->index_bias : -1;
      if (cls.replay) {
         powervr_replay_wide_mrt(ctx, &params, info);
         if (ctx->sync_failed || !powervr_batch_ensure(ctx))
            return;
         cls = powervr_classify(ctx, info, origin);
      } else if (powervr_admit(ctx, info, &params, origin, &cls) == DRAW_ROLLOVER ||
                 ctx->sync_failed) {
         return;
      }
   }
}

/* Decode an indirect draw on the CPU and replay each record through the
 * direct path. The argument buffer is mapped read-only, which orders the
 * read after any producer, and is unmapped before GPU work is emitted.
 * Padded strides and multi-draw share the same walk; a zero count or zero
 * instance count skips that record.
 */
static void
powervr_draw_indirect(struct pipe_context *pctx,
                      const struct pipe_draw_info *info,
                      unsigned drawid_offset,
                      const struct pipe_draw_indirect_info *indirect)
{
   const unsigned cmd_dwords = info->index_size ? 5 : 4;
   const unsigned cmd_bytes = cmd_dwords * sizeof(uint32_t);
   const unsigned stride = indirect->stride ? indirect->stride : cmd_bytes;
   const unsigned draw_count = indirect->draw_count;
   struct pipe_transfer *transfer = NULL;
   uint8_t *map;
   uint64_t size;

   /* Transform-feedback and GPU-side draw counts need the GPU argument path;
    * no ES 3.1 entry point uses them. */
   if (!indirect->buffer || !draw_count || indirect->count_from_stream_output ||
       indirect->indirect_draw_count)
      return;

   if (stride < cmd_bytes)
      return;

   /* Map the whole last command even when a short stride overlaps records. */
   size = (uint64_t)(draw_count - 1) * stride + cmd_bytes;
   if (size > indirect->buffer->width0 ||
       indirect->offset > indirect->buffer->width0 - size)
      return;

   struct powervr_context *ctx = powervr_context(pctx);
   ctx->indirect_draw_readback = true;
   map = pipe_buffer_map_range(pctx,
                               indirect->buffer,
                               indirect->offset,
                               size,
                               PIPE_MAP_READ,
                               &transfer);
   ctx->indirect_draw_readback = false;
   if (!map)
      return;

   for (unsigned i = 0; i < draw_count; i++) {
      uint32_t params[5];
      struct pipe_draw_start_count_bias draw;
      struct pipe_draw_info local = *info;

      memcpy(params, map + (uint64_t)i * stride, cmd_bytes);

      draw = (struct pipe_draw_start_count_bias){
         .count = params[0],
         .start = params[2],
         .index_bias = info->index_size ? (int32_t)params[3] : 0,
      };
      local.instance_count = params[1];
      local.start_instance = info->index_size ? params[4] : params[3];

      if (!draw.count || !local.instance_count)
         continue;

      powervr_draw_direct(pctx, &local, drawid_offset + i, &draw, 1, DRAW_INDIRECT);
   }

   pipe_buffer_unmap(pctx, transfer);
}

static void
powervr_draw_vbo(struct pipe_context *pctx,
                 const struct pipe_draw_info *info,
                 unsigned drawid_offset,
                 const struct pipe_draw_indirect_info *indirect,
                 const struct pipe_draw_start_count_bias *draws,
                 unsigned num_draws)
{
   struct powervr_context *ctx = powervr_context(pctx);

   /* A latched sync failure means the GPU state is no longer trustworthy;
    * refuse new work but keep cleanup and teardown possible.
    */
   if (ctx->sync_failed) {
      mesa_loge("powervr: refusing a draw after a sync failure");
      return;
   }

   if (!ctx->fb || !ctx->fb->rt || !ctx->vs || !ctx->fs)
      return;

   /* Synchronous primconvert callback: already predicated, never recurse. */
   if (ctx->converting_prim) {
      if (!indirect && info->mode == MESA_PRIM_TRIANGLES)
         powervr_draw_direct(pctx, info, drawid_offset, draws, num_draws, DRAW_CONVERTED);
      return;
   }

   /* Evaluate the predicate once per GL draw command: replaying several
    * indirect records is still one command.
    */
   if (!powervr_query_render_condition(ctx))
      return;

   if (indirect) {
      powervr_draw_indirect(pctx, info, drawid_offset, indirect);
      return;
   }

   powervr_draw_direct(pctx, info, drawid_offset, draws, num_draws, DRAW_DIRECT);
}

struct powervr_clear_fs_pds {
   bool has_fs;
   uint32_t shader_base;
   uint32_t texunicode_base;
   uint32_t varying_base;
   uint32_t uniform_base;
   uint32_t sizeinfo1;
   uint32_t sizeinfo2;
};

/* Build the constant-color fragment program of a masked color clear and its
 * PDS state. color_mask holds four mask bits per Gallium color buffer slot
 * and rt_mask selects the slots to clear. */
static bool
powervr_clear_prepare_fs(struct powervr_batch *batch,
                         const union pipe_color_union *color,
                         uint32_t color_mask,
                         uint32_t rt_mask,
                         struct powervr_clear_fs_pds *out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   struct powervr_framebuffer_state *fb = batch->fb;
   struct pvr_clear_rt rts[PVR_MAX_COLOR_ATTACHMENTS];
   struct pvr_rogue_usc_binary clear_usc;
   struct powervr_pool_alloc code_alloc;
   struct powervr_variant clear_variant = { 0 };
   struct powervr_fs_pds fs = { 0 };
   uint32_t fs_meta;
   unsigned rt_count = 0, reg = 0;
   void *map;

   for (unsigned i = 0; i < fb->nr_atts && rt_count < PVR_MAX_COLOR_ATTACHMENTS;
        i++) {
      const struct powervr_attachment *att = &fb->att[i];

      if (!att->present)
         continue;

      const uint32_t dwords =
         MAX2(powervr_pbe_accum_dwords(att->format), 1);

      if (rt_mask & BITFIELD_BIT(i)) {
         rts[rt_count] = (struct pvr_clear_rt){
            .format = powervr_fs_output_format(att->format),
            .reg = reg,
            .dwords = dwords,
            .colormask = (color_mask >> (4 * i)) & 0xf,
         };
         rt_count++;
      }

      reg += dwords;
   }

   if (!rt_count)
      return true;

   if (!pvr_rogue_uscgen_color_clear(screen->pco, color, rts, rt_count,
                                    &clear_usc))
      return false;

   map = powervr_batch_upload(batch,
                              &screen->usc_pool,
                              clear_usc.code_size_B + 32,
                              64,
                              &code_alloc);
   if (!map) {
      ralloc_free(clear_usc.shader);
      return false;
   }
   memcpy(map, clear_usc.code, clear_usc.code_size_B);
   memset((uint8_t *)map + clear_usc.code_size_B, 0, 32);

   clear_variant.fs_data = *pco_shader_data(clear_usc.shader);
   /* Ordinary variants reserve the FS meta register in setup_fs_data. */
   clear_variant.fs_data.fs.meta = (pco_range){
      .start = clear_variant.fs_data.common.shareds++,
      .count = 1,
   };
   clear_variant.fs_usc = code_alloc;
   clear_variant.fs_entry = clear_usc.entry_offset;

   fs_meta = powervr_fs_meta(ctx, &clear_variant.fs_data,
                             MAX2(fb->base.samples, 1));

   if (!powervr_emit_fs_pds(batch,
                            &clear_variant,
                            fs_meta,
                            PCO_FRONT_FACE_OP_TRUE,
                            PDSC_DOUTI_SHADEMODEL_FLAT_VERTEX2,
                            false,
                            &fs)) {
      ralloc_free(clear_usc.shader);
      return false;
   }

   ralloc_free(clear_usc.shader);

   *out = (struct powervr_clear_fs_pds){
      .has_fs = true,
      .shader_base = fs.kick_data,
      .texunicode_base = fs.desc_code,
      .varying_base = fs.coeff_data,
      .uniform_base = fs.desc_data,
      .sizeinfo1 = fs.sizeinfo1,
      .sizeinfo2 = fs.sizeinfo2,
   };

   return true;
}

/* Explicit clipped clear draw. Uses a pretransformed screen-space triangle
 * strip: a passthrough vertex shader for the rectangle and, for color clears,
 * a constant-color fragment program with replace blending and the requested
 * color mask. Depth/stencil clears use ALWAYS tests with the requested write
 * enables.
 */
static bool
powervr_emit_clear_draw(struct powervr_context *ctx,
                        const union pipe_color_union *color,
                        bool has_color,
                        uint32_t color_mask,
                        uint32_t color_rt_mask,
                        bool has_depth,
                        double depth,
                        bool has_stencil,
                        unsigned stencil,
                        uint8_t stencil_mask,
                        const struct pipe_scissor_state *scissor)
{
   struct powervr_batch *batch = ctx->recording;
   struct powervr_screen *screen = ctx->screen;
   struct powervr_framebuffer_state *fb = ctx->fb;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct powervr_pool_alloc valloc, usc_alloc, ppp_alloc;
   struct powervr_pds_raw raw;
   struct powervr_clear_fs_pds fs_pds = { 0 };
   struct powervr_vdm_vs vdm_vs;
   struct powervr_vdm_index index;
   struct powervr_ppp_params params = { 0 };
   pdsc_program *vertex_shader;
   const pco_precomp_data *precomp;
   uint32_t x0 = 0, y0 = 0, x1 = fb->base.width, y1 = fb->base.height;
   uint32_t word_count;

   if (has_color && !fb->nr_present)
      has_color = false;
   if ((has_depth || has_stencil) && !fb->has_zs)
      has_depth = has_stencil = false;

   if (!has_color && !has_depth && !has_stencil)
      return true;

   if (scissor) {
      x0 = MAX2(x0, scissor->minx);
      y0 = MAX2(y0, scissor->miny);
      x1 = MIN2(x1, scissor->maxx);
      y1 = MIN2(y1, scissor->maxy);
   }

   if (x0 >= x1 || y0 >= y1)
      return true;

   {
      const float z = has_depth ? (float)depth : 0.0f;
      const float vertices[4][3] = {
         { (float)x0, (float)y0, z },
         { (float)x0, (float)y1, z },
         { (float)x1, (float)y0, z },
         { (float)x1, (float)y1, z },
      };
      void *map = powervr_batch_upload(batch,
                                      &screen->general_pool,
                                      sizeof(vertices),
                                      4,
                                      &valloc);

      if (!map)
         return false;

      memcpy(map, vertices, sizeof(vertices));
   }

   /* VS passthrough USC program. */
   precomp = (const pco_precomp_data *)pco_usclib_common[VS_PASSTHROUGH_COMMON];
   {
      const uint32_t size = precomp->size_dwords * sizeof(uint32_t);
      void *map = powervr_batch_upload(batch,
                                       &screen->usc_pool,
                                       size + 32,
                                       64,
                                       &usc_alloc);

      if (!map)
         return false;

      memcpy(map, precomp->binary, size);
      memset((uint8_t *)map + size, 0, 32);
   }

   /* Vertex PDS program: four vertices of three floats. */
   vertex_shader = pdsc_precomp_vertex_shader_variant(NULL, 0);
   if (!vertex_shader)
      return false;

   if (!powervr_batch_pds_raw_upload(batch,
                                    NULL,
                                    pdsc_program_data_size(vertex_shader),
                                    NULL,
                                    pdsc_program_code_size(vertex_shader),
                                    &raw)) {
      ralloc_free(vertex_shader);
      return false;
   }

   memcpy((uint8_t *)raw.map + PVR_DW_TO_BYTES(raw.data_dwords),
          pdsc_program_code(vertex_shader),
          pdsc_program_code_size(vertex_shader));

   pdsc_patch_vertex_shader(vertex_shader,
                            3,
                            valloc.dev_addr.addr,
                            3 * sizeof(float),
                            false,
                            0,
                            0,
                            usc_alloc.dev_addr.addr,
                            raw.map);

   vdm_vs = (struct powervr_vdm_vs){
      .vtxins = 3,
      .vtxouts = 4,
      .pds_temps = pdsc_program_temps_used(vertex_shader),
      .pds_data_dwords = raw.data_dwords,
      .vs_data_addr = raw.data_offset,
      .vs_code_addr = raw.code_offset,
      .flatshade_control = ROGUE_VDMCTRL_FLATSHADE_CONTROL_VERTEX_0,
   };
   ralloc_free(vertex_shader);

   pvr_rogue_calc_vertex_cam_size(dev_info,
                                  vdm_vs.vtxouts,
                                  true,
                                  &vdm_vs.cam_size,
                                  &vdm_vs.max_instances);

   if (has_color) {
      if (!powervr_clear_prepare_fs(batch, color, color_mask, color_rt_mask,
                                     &fs_pds))
         return false;
   }

   {
      uint32_t *ppp = powervr_batch_upload(batch,
                                          &screen->general_pool,
                                          24 * sizeof(uint32_t),
                                          4,
                                          &ppp_alloc);

      if (!ppp)
         return false;

      params = (struct powervr_ppp_params){
         .dcmpmode = ROGUE_TA_CMPMODE_ALWAYS,
         .dwritedisable = !has_depth,
         .sref = has_stencil ? (stencil & 0xff) : 0,
         .scmpmode = ROGUE_TA_CMPMODE_ALWAYS,
         .sop1 = ROGUE_TA_ISPB_STENCILOP_KEEP,
         .sop2 = ROGUE_TA_ISPB_STENCILOP_KEEP,
         .sop3 = has_stencil ? ROGUE_TA_ISPB_STENCILOP_REPLACE
                             : ROGUE_TA_ISPB_STENCILOP_KEEP,
         .swmask = has_stencil ? (stencil_mask & 0xff) : 0,
         .scmpmask = 0xff,
         .tagwrite_disable = !has_color,
         .has_fs = fs_pds.has_fs,
         .clear_pds_shader_base = fs_pds.shader_base,
         .clear_pds_texunicode_base = fs_pds.texunicode_base,
         .clear_pds_varying_base = fs_pds.varying_base,
         .clear_pds_uniform_base = fs_pds.uniform_base,
         .clear_pds_sizeinfo1 = fs_pds.sizeinfo1,
         .clear_pds_sizeinfo2 = fs_pds.sizeinfo2,
      };

      word_count = powervr_ppp_pack_clear(ppp, &params);
      powervr_vdm_emit_ppp(&batch->vdm, ppp_alloc.dev_addr, word_count);
   }

   /* The PPP state update must precede the geometry that consumes it. */
   powervr_vdm_emit_vs(&batch->vdm, &vdm_vs);

   index = (struct powervr_vdm_index){
      .indexed = false,
      .index_count = 4,
      .instance_count = 1,
      .topology = ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_STRIP,
   };
   powervr_vdm_emit_index(&batch->vdm, &index);

   const bool first_full_mrt_clear = !powervr_full_target() &&
      !batch->has_draws && !batch->has_clear &&
      fb->nr_present > 1 && !fb->has_zs && fb->base.samples <= 1 &&
      x0 == 0 && y0 == 0 && x1 == fb->base.width && y1 == fb->base.height;
   batch->has_draws = true;
   const struct pipe_scissor_state rect = { x0, y0, x1, y1 };
   powervr_batch_note_raster(batch, &rect);
   /* This ISP state comes from the clear mask, not the bound DSA. Even a
    * masked/scissored write retains both directions in the ZLS plan.
    */
   if (has_depth)
      batch->zs_usage.write |= PIPE_CLEAR_DEPTH;
   if (has_stencil && stencil_mask)
      batch->zs_usage.write |= PIPE_CLEAR_STENCIL;
   if (has_color && color_mask) {
      uint32_t present = 0, overwrite = 0;

      for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
         if (!batch->fb->att[i].present)
            continue;
         present |= BITFIELD_BIT(i);
         if (!(color_rt_mask & BITFIELD_BIT(i)))
            continue;
         if (((color_mask >> (4 * i)) & 0xf) != 0xf)
            batch->has_blend = true;
         else if (first_full_mrt_clear)
            overwrite |= BITFIELD_BIT(i);
      }

      batch->has_color_writes = true;
      powervr_batch_note_color(batch, color_rt_mask & present, overwrite);
   }

   return true;
}

static void
powervr_clear(struct pipe_context *pctx,
              unsigned buffers,
              uint32_t color_clear_mask,
              uint8_t stencil_clear_mask,
              const struct pipe_scissor_state *scissor,
              const union pipe_color_union *color,
              double depth,
              unsigned stencil)
{
   struct powervr_context *ctx = powervr_context(pctx);
   /* PIPE_CLEAR_COLOR0 is a bit mask, not a shift count. */
   const unsigned rt_mask =
      (buffers & PIPE_CLEAR_COLOR) >> util_logbase2(PIPE_CLEAR_COLOR0);
   const bool has_color = rt_mask && ctx->fb && ctx->fb->nr_atts;
   const bool has_zs =
      (buffers & (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)) && ctx->fb &&
      ctx->fb->has_zs;
   const bool clear_depth = has_zs && (buffers & PIPE_CLEAR_DEPTH);
   const bool clear_stencil = has_zs && (buffers & PIPE_CLEAR_STENCIL);
   /* The background shader only writes PIXOUT0. A single attachment
    * occupies it even if its Gallium slot is not zero.
    */
   unsigned clear_slot = PIPE_MAX_COLOR_BUFS;
   if (has_color && ctx->fb->nr_present == 1) {
      for (unsigned i = 0; i < ctx->fb->nr_atts; i++) {
         if (ctx->fb->att[i].present) {
            clear_slot = i;
            break;
         }
      }
   }
   const bool color_full = clear_slot < PIPE_MAX_COLOR_BUFS &&
      (rt_mask & BITFIELD_BIT(clear_slot)) &&
      ((color_clear_mask >> (4 * clear_slot)) & 0xf) == 0xf;
   bool has_scissor = false;
   bool color_draw, ds_draw;

   if (!has_color && !has_zs)
      return;

   if (powervr_wide_mrt_replay_needed(ctx)) {
      struct powervr_framebuffer_state *orig = ctx->fb;
      struct pipe_framebuffer_state narrow = powervr_replay_fb(orig);
      powervr_framebuffer_state_ref(orig);

      for (unsigned slot = 0; slot < orig->nr_atts; slot++) {
         if (!(rt_mask & BITFIELD_BIT(slot)) || !orig->att[slot].present)
            continue;
         narrow.nr_cbufs = 1;
         narrow.cbufs[0] = orig->base.cbufs[slot];
         powervr_framebuffer_state_set(pctx, &narrow);
         if (ctx->sync_failed || !ctx->fb ||
             !util_framebuffer_state_equal(&ctx->fb->base, &narrow))
            break;
         powervr_clear(pctx, PIPE_CLEAR_COLOR0, (color_clear_mask >> (4 * slot)) & 0xf,
                       0, scissor, color, 0.0, 0);
      }
      if (has_zs && !ctx->sync_failed) {
         narrow.nr_cbufs = 0;
         narrow.cbufs[0] = (struct pipe_surface){0};
         narrow.zsbuf = orig->base.zsbuf;
         powervr_framebuffer_state_set(pctx, &narrow);
         if (!ctx->sync_failed && ctx->fb &&
             util_framebuffer_state_equal(&ctx->fb->base, &narrow))
            powervr_clear(pctx, buffers & (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL),
                          0, stencil_clear_mask, scissor, NULL, depth, stencil);
      }
      powervr_replay_restore(ctx, orig);
      return;
   }

   /* Internal clears write PPP/FS state outside the cached draw path. */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);

   /* Only a clear covering the framebuffer can use the background object. */
   if (scissor && ctx->fb &&
       (scissor->minx != 0 || scissor->miny != 0 ||
        scissor->maxx < ctx->fb->base.width ||
        scissor->maxy < ctx->fb->base.height))
      has_scissor = true;

   /* Keep a late sparse-slot clear in the existing pass rather than
    * adding a split just to use the background path.
    */
   const bool late_sparse = clear_slot != 0 && ctx->recording &&
                            ctx->recording->has_draws;
   color_draw = has_color && (!color_full || has_scissor || late_sparse);
   ds_draw = has_zs && (clear_depth || clear_stencil);

   /* A full, unscissored color clear can use the background object. */
   if (has_color && !color_draw) {
      if (ctx->recording && ctx->recording->has_draws)
         powervr_context_flush(ctx, NULL, 0);

      if (!powervr_batch_ensure(ctx))
         return;

      if (!powervr_batch_clear(ctx->recording, color, clear_slot)) {
         powervr_context_flush(ctx, NULL, 0);
         if (!powervr_batch_ensure(ctx))
            return;
         powervr_batch_clear(ctx->recording, color, clear_slot);
      }
   }

   if (color_draw || ds_draw) {
      /* The clear quad encodes the clipped rectangle, and its own PPP
       * disables indexed scissoring. Record it in command order.
       */
      if (!powervr_batch_ensure(ctx))
         return;

      if (color_draw &&
          !powervr_emit_clear_draw(ctx, color, true, color_clear_mask,
                                   rt_mask, false, 0.0, false, 0, 0, scissor)) {
         powervr_context_flush(ctx, NULL, 0);
         return;
      }

      if (ds_draw &&
          !powervr_emit_clear_draw(ctx, NULL, false, 0, 0, clear_depth, depth,
                                   clear_stencil, stencil,
                                   stencil_clear_mask, scissor))
         powervr_context_flush(ctx, NULL, 0);
   }
}

void powervr_draw_init(struct pipe_context *pctx)
{
   pctx->draw_vbo = powervr_draw_vbo;
   pctx->clear = powervr_clear;

   /* GE8320 uses the standard 2x/4x sample pattern: the ISP locations in
    * pvr_hwrt.c (in sixteenths) are exactly the default table. It is
    * expressed in GL window coordinates, so no additional Y flip is needed.
    */
   pctx->get_sample_position = u_default_get_sample_position;
}
