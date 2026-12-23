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

struct powervr_vs_pds_out {
   uint32_t state0;
   uint32_t state1;
   uint32_t state2;
   uint32_t data_dwords;
   uint32_t temps;
   uint32_t data_offset;
   uint32_t code_offset;
};

struct powervr_fs_pds {
   uint32_t kick_data;
   uint32_t kick_code;
   uint32_t coeff_data;
   uint32_t desc_code;
   uint32_t desc_data;
   uint32_t sizeinfo1;
   uint32_t sizeinfo2;
};

struct powervr_draw_params {
   struct powervr_variant *variant;

   struct powervr_vdm_index index;
   enum mesa_prim prim;

   uint32_t base_instance;
   uint32_t base_vertex;

   unsigned max_vertex;

   /* Complete primitives this logical draw assembles, for XFB accounting
    * and queries even when nothing is captured.
    */
   uint64_t xfb_generated;
};

static pvr_dev_addr_t
powervr_vertex_buffer_addr(struct powervr_context *ctx,
                           struct powervr_batch *batch,
                           const struct pipe_vertex_buffer *vbuf,
                           unsigned max_vertex,
                           struct pipe_resource **upload_out);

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

   u_upload_alloc(ctx->base.stream_uploader,
                  0,
                  MAX2(size, 4),
                  alignment,
                  &offset,
                  &buf,
                  &releasebuf,
                  &ptr);
   if (!ptr)
      return false;

   memcpy(ptr, data, size);

   pipe_resource_reference(buf_out, buf);
   *addr_out = PVR_DEV_ADDR_OFFSET(powervr_resource(buf)->dev_addr, offset);

   /* releasebuf is the previous upload buffer: keep it (and the current one)
    * alive until the batch that references the address completes. Use the
    * supplied batch, not ctx->recording: compute builds a separate one.
    */
   if (batch) {
      if (releasebuf)
         powervr_batch_add_resource(batch, releasebuf);
      powervr_batch_add_resource(batch, buf);
   }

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
         powervr_batch_add_bo(batch,
                              powervr_resource(view->base.texture)->bo, false);
         powervr_batch_add_resource(batch, view->base.texture);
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

      powervr_batch_add_bo(batch,
                           res->bo,
                           st->shader_buffer_writable_mask & BITFIELD_BIT(i));
      powervr_batch_add_resource(batch, sb->buffer);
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
   pco_descriptor_set_data *set =
      &powervr_stage_data(variant, stage)->common.desc_sets[3];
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

      if (!iv->resource)
         continue;

      if (!powervr_pack_image_record(map + base + 12 * i, iv, dev_info))
         continue;

      res = powervr_resource(iv->resource);
      powervr_batch_add_bo(batch,
                           res->bo,
                           iv->access & PIPE_IMAGE_ACCESS_WRITE);
      powervr_batch_add_resource(batch, iv->resource);
   }

   return powervr_emit_desc_buffer(args, buffer, set->range.start,
                                   set->range.count, alloc.dev_addr.addr);
}

bool
powervr_vs_pds_key_equal(const struct powervr_vs_pds_key *a,
                         const struct powervr_vs_pds_key *b)
{
   return memcmp(a, b, sizeof(*a)) == 0;
}

struct powervr_vs_pds_recipe *
powervr_vs_pds_cache_find(struct powervr_vs_pds_cache *cache,
                          const struct powervr_vs_pds_key *key)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->recipe); i++) {
      struct powervr_vs_pds_recipe *recipe = &cache->recipe[i];

      if (!recipe->valid)
         continue;

      if (!powervr_vs_pds_key_equal(&recipe->key, key))
         continue;

      recipe->last_use = ++cache->clock;
      return recipe;
   }

   return NULL;
}

void
powervr_vs_pds_cache_fini(struct powervr_vs_pds_cache *cache)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->recipe); i++) {
      struct powervr_vs_pds_recipe *recipe = &cache->recipe[i];

      FREE(recipe->code);
      FREE(recipe->data);
      memset(recipe, 0, sizeof(*recipe));
   }
}

struct powervr_vs_pds_recipe *
powervr_vs_pds_cache_insert(struct powervr_vs_pds_cache *cache,
                            const struct powervr_vs_pds_key *key,
                            uint32_t data_dwords,
                            uint32_t code_dwords,
                            uint32_t temps,
                            const uint32_t *code,
                            const uint32_t *data,
                            const struct powervr_vs_pds_recipe_entry *entries,
                            uint32_t entry_count)
{
   struct powervr_vs_pds_recipe *slot = NULL;

   if (!data_dwords || !code_dwords || !code || !data ||
       data_dwords > POWERVR_VS_PDS_MAX_DATA_DWORDS ||
       code_dwords > POWERVR_VS_PDS_MAX_CODE_DWORDS ||
       entry_count > POWERVR_VS_PDS_MAX_RECIPE_ENTRIES)
      return NULL;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->recipe); i++) {
      if (!cache->recipe[i].valid) {
         slot = &cache->recipe[i];
         break;
      }

      if (!slot || cache->recipe[i].last_use < slot->last_use)
         slot = &cache->recipe[i];
   }

   if (!slot)
      return NULL;

   uint32_t *code_copy = MALLOC(code_dwords * sizeof(uint32_t));
   uint32_t *data_copy = MALLOC(data_dwords * sizeof(uint32_t));

   if (!code_copy || !data_copy) {
      FREE(code_copy);
      FREE(data_copy);
      return NULL;
   }

   /* Evict only now that the replacement is fully allocated: a failed insert
    * must leave the previous entry usable.
    */
   FREE(slot->code);
   FREE(slot->data);
   memset(slot, 0, sizeof(*slot));

   memcpy(code_copy, code, code_dwords * sizeof(uint32_t));
   memcpy(data_copy, data, data_dwords * sizeof(uint32_t));
   memcpy(&slot->entries, entries,
          entry_count * sizeof(slot->entries[0]));

   slot->key = *key;
   slot->last_use = ++cache->clock;
   slot->data_dwords = data_dwords;
   slot->code_dwords = code_dwords;
   slot->temps = temps;
   slot->entry_count = entry_count;
   slot->code = code_copy;
   slot->data = data_copy;
   slot->valid = true;

   return slot;
}

/* 32- and 64-bit checked writers. const_offset is in dwords and comes from a
 * generated (or cached) recipe, so it is validated, not trusted.
 */
static bool
powervr_vs_pds_write_dword(uint32_t *data_map, uint32_t data_dwords,
                           uint32_t const_offset, uint32_t value)
{
   if (const_offset >= data_dwords)
      return false;

   data_map[const_offset] = value;
   return true;
}

static bool
powervr_vs_pds_write_qword(uint32_t *data_map, uint32_t data_dwords,
                           uint32_t const_offset, uint64_t value)
{
   if (const_offset >= data_dwords || data_dwords - const_offset < 2)
      return false;

   memcpy(&data_map[const_offset], &value, sizeof(value));
   return true;
}

bool
powervr_vs_pds_patch(uint32_t *data_map,
                     uint32_t data_dwords,
                     const struct powervr_vs_pds_recipe_entry *entries,
                     uint32_t entry_count,
                     const pvr_dev_addr_t *vb_addrs,
                     unsigned vb_count,
                     uint32_t base_instance,
                     uint32_t base_vertex,
                     uint64_t usc_addr)
{
   if (!data_map || (entry_count && !entries))
      return false;

   for (uint32_t i = 0; i < entry_count; i++) {
      const struct powervr_vs_pds_recipe_entry *entry = &entries[i];

      switch (entry->kind) {
      case POWERVR_VS_PDS_ENTRY_LITERAL32:
         if (!powervr_vs_pds_write_dword(data_map, data_dwords,
                                         entry->const_offset,
                                         entry->u.literal))
            return false;
         break;

      case POWERVR_VS_PDS_ENTRY_DOUTU_ADDRESS: {
         uint64_t addr = 0;

         pvr_set_usc_execution_address64(&addr, usc_addr);
         if (!powervr_vs_pds_write_qword(data_map, data_dwords,
                                         entry->const_offset,
                                         addr | entry->u.doutu_control))
            return false;
         break;
      }

      case POWERVR_VS_PDS_ENTRY_BASE_INSTANCE:
         if (!powervr_vs_pds_write_dword(data_map, data_dwords,
                                         entry->const_offset,
                                         base_instance))
            return false;
         break;

      case POWERVR_VS_PDS_ENTRY_BASE_VERTEX:
         if (!powervr_vs_pds_write_dword(data_map, data_dwords,
                                         entry->const_offset,
                                         base_vertex))
            return false;
         break;

      case POWERVR_VS_PDS_ENTRY_ATTRIB_ADDRESS: {
         const uint32_t binding = entry->u.attrib.binding_index;
         pvr_dev_addr_t addr;

         if (binding >= vb_count || binding >= PIPE_MAX_ATTRIBS)
            return false;

         addr = PVR_DEV_ADDR_OFFSET(vb_addrs[binding],
                                    entry->u.attrib.offset);
         if (!powervr_vs_pds_write_qword(data_map, data_dwords,
                                         entry->const_offset, addr.addr))
            return false;
         break;
      }

      case POWERVR_VS_PDS_ENTRY_ATTRIB_STRIDE:
         if (!powervr_vs_pds_write_dword(data_map, data_dwords,
                                         entry->const_offset,
                                         entry->u.stride))
            return false;
         break;

      default:
         return false;
      }
   }

   return true;
}

/* Upper bound for the generator's packed constant-map buffer. Each DMA can
 * emit its address, a stride and a few literals; fixed entries cover DOUTU,
 * base vertex/instance and the id DOUTWs. The 4096-byte floor is the size the
 * driver has always used, so the bound can only grow, never under-allocate.
 */
#define POWERVR_VS_PDS_FIXED_ENTRIES 16
#define POWERVR_VS_PDS_ENTRIES_PER_DMA 8
#define POWERVR_VS_PDS_MAX_ENTRY_BYTES 16

static uint32_t
powervr_vs_pds_entry_capacity(uint32_t dma_count)
{
   return POWERVR_VS_PDS_FIXED_ENTRIES +
          POWERVR_VS_PDS_ENTRIES_PER_DMA * dma_count;
}

/* Translate the generator's packed entry list into fixed recipe entries.
 * Unknown entry kinds fail the draw instead of being silently dropped.
 */
static bool
powervr_vs_pds_build_entries(const struct pvr_pds_info *info,
                             const struct pvr_pds_vertex_dma *dmas,
                             uint32_t dma_count,
                             struct powervr_vs_pds_recipe_entry *entries,
                             uint32_t capacity,
                             uint32_t *count_out)
{
   const uint8_t *entry_ptr = (const uint8_t *)info->entries;
   uint32_t count = 0;

   for (uint32_t i = 0; i < info->entry_count; i++) {
      const struct pvr_const_map_entry *header =
         (const struct pvr_const_map_entry *)entry_ptr;
      struct powervr_vs_pds_recipe_entry *entry;

      if (count >= capacity)
         return false;

      entry = &entries[count++];
      entry->const_offset = header->const_offset;

      switch (header->type) {
      case PVR_PDS_CONST_MAP_ENTRY_TYPE_LITERAL32: {
         const struct pvr_const_map_entry_literal32 *literal =
            (const struct pvr_const_map_entry_literal32 *)entry_ptr;

         entry->kind = POWERVR_VS_PDS_ENTRY_LITERAL32;
         entry->u.literal = literal->literal_value;
         entry_ptr += sizeof(*literal);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_DOUTU_ADDRESS: {
         const struct pvr_const_map_entry_doutu_address *doutu =
            (const struct pvr_const_map_entry_doutu_address *)entry_ptr;

         entry->kind = POWERVR_VS_PDS_ENTRY_DOUTU_ADDRESS;
         entry->u.doutu_control = doutu->doutu_control;
         entry_ptr += sizeof(*doutu);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_INSTANCE: {
         const struct pvr_const_map_entry_base_instance *base_instance_entry =
            (const struct pvr_const_map_entry_base_instance *)entry_ptr;

         entry->kind = POWERVR_VS_PDS_ENTRY_BASE_INSTANCE;
         entry_ptr += sizeof(*base_instance_entry);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_BASE_VERTEX: {
         const struct pvr_const_map_entry_base_vertex *base_vertex_entry =
            (const struct pvr_const_map_entry_base_vertex *)entry_ptr;

         entry->kind = POWERVR_VS_PDS_ENTRY_BASE_VERTEX;
         entry_ptr += sizeof(*base_vertex_entry);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_ADDRESS: {
         const struct pvr_const_map_entry_vertex_attribute_address *attribute =
            (const struct pvr_const_map_entry_vertex_attribute_address *)
               entry_ptr;

         entry->kind = POWERVR_VS_PDS_ENTRY_ATTRIB_ADDRESS;
         entry->u.attrib.offset = attribute->offset;
         entry->u.attrib.binding_index = attribute->binding_index;
         entry_ptr += sizeof(*attribute);
         break;
      }

      case PVR_PDS_CONST_MAP_ENTRY_TYPE_VERTEX_ATTRIBUTE_STRIDE: {
         const struct pvr_const_map_entry_vertex_attribute_stride *attribute =
            (const struct pvr_const_map_entry_vertex_attribute_stride *)
               entry_ptr;
         uint32_t stride = 0;

         /* binding_index is the vertex buffer binding while elements are
          * indexed by attribute: many attributes can share one binding, so
          * resolve the stride through the DMA actually built for it.
          */
         for (uint32_t d = 0; d < dma_count; d++) {
            if (dmas[d].binding_index == attribute->binding_index) {
               stride = dmas[d].stride;
               break;
            }
         }

         entry->kind = POWERVR_VS_PDS_ENTRY_ATTRIB_STRIDE;
         entry->u.stride = stride;
         entry_ptr += sizeof(*attribute);
         break;
      }

      default:
         return false;
      }
   }

   *count_out = count;
   return true;
}

static bool
powervr_emit_vs_attrib(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       pvr_dev_addr_t vb_addrs[PIPE_MAX_ATTRIBS],
                       uint32_t base_instance,
                       uint32_t base_vertex,
                       struct powervr_vs_pds_out *out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct pvr_pds_vertex_primary_program_input input = { 0 };
   struct pvr_pds_vertex_dma dmas[PIPE_MAX_ATTRIBS];
   struct pvr_pds_info info = { 0 };
   struct powervr_vs_pds_key key = { 0 };
   struct powervr_vs_pds_recipe *recipe;
   struct powervr_vs_pds_recipe_entry *entries;
   struct powervr_pds_raw raw;
   pco_vs_data *vs_data = &variant->vs_data.vs;
   pco_common_data *common = &variant->vs_data.common;
   const uint64_t usc_addr =
      variant->vs_usc.dev_addr.addr + variant->vs_entry;
   uint32_t dma_count = 0;
   uint32_t entry_capacity;
   uint32_t entry_count = 0;
   uint32_t *data_map, *code_map;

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
      input.base_instance = base_instance;
   }

   if (common->sys_vals[SYSTEM_VALUE_BASE_VERTEX].count > 0) {
      input.flags |= PVR_PDS_VERTEX_FLAGS_BASE_VERTEX_REQUIRED;
      input.base_vertex_register =
         common->sys_vals[SYSTEM_VALUE_BASE_VERTEX].start;
   }

   key = (struct powervr_vs_pds_key){
      .vs_serial = variant->key.vs_serial,
      .dev_info = (uint64_t)(uintptr_t)dev_info,
      .usc_task_control = input.usc_task_control.src0,
      .flags = input.flags,
      .temps = common->temps,
      .shareds = common->shareds,
      .vtxins = common->vtxins,
      .vtxouts = variant->vs_data.vs.vtxouts,
      .dma_count = dma_count,
      .vertex_id_register = input.vertex_id_register,
      .instance_id_register = input.instance_id_register,
      .base_instance_register = input.base_instance_register,
      .base_vertex_register = input.base_vertex_register,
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
   }

   entry_capacity = powervr_vs_pds_entry_capacity(dma_count);

   recipe = powervr_vs_pds_cache_find(&ctx->vs_pds_cache, &key);
   if (recipe) {
      if (!powervr_batch_pds_raw_upload(batch,
                                        NULL,
                                        PVR_DW_TO_BYTES(recipe->data_dwords),
                                        NULL,
                                        PVR_DW_TO_BYTES(recipe->code_dwords),
                                        &raw))
         return false;

      /* The upload layout is derived from the cached sizes: recheck it rather
       * than trusting that the pool rounded the same way.
       */
      if (raw.data_dwords != recipe->data_dwords ||
          raw.code_dwords != recipe->code_dwords ||
          raw.code_offset % sizeof(uint32_t) != 0 ||
          raw.code_offset < raw.data_offset ||
          raw.code_offset - raw.data_offset +
                PVR_DW_TO_BYTES(raw.code_dwords) >
             raw.total_bytes)
         return false;

      data_map = raw.map;
      code_map =
         (uint32_t *)((uint8_t *)raw.map + PVR_DW_TO_BYTES(raw.data_dwords));

      /* Fresh upload: the cached bytes are copied again, never reusing the
       * address of an upload that may already have been retired.
       */
      memcpy(data_map, recipe->data, PVR_DW_TO_BYTES(recipe->data_dwords));
      memcpy(code_map, recipe->code, PVR_DW_TO_BYTES(recipe->code_dwords));

      if (!powervr_vs_pds_patch(data_map, raw.data_dwords, recipe->entries,
                                recipe->entry_count, vb_addrs,
                                PIPE_MAX_ATTRIBS, base_instance,
                                base_vertex, usc_addr))
         return false;

      out->data_offset = raw.data_offset;
      out->code_offset = raw.code_offset;
      out->data_dwords = raw.data_dwords;
      out->temps = recipe->temps;
      return true;
   }

   entries =
      ralloc_array(NULL, struct powervr_vs_pds_recipe_entry, entry_capacity);
   if (!entries)
      return false;

   /* Size pass. The generator writes const-map entries even when only
    * counting, so it needs a valid upper-bound buffer up front.
    */
   info.entries_size_in_bytes =
      MAX2(4096, entry_capacity * POWERVR_VS_PDS_MAX_ENTRY_BYTES);
   info.entries = ralloc_size(NULL, info.entries_size_in_bytes);
   if (!info.entries) {
      ralloc_free(entries);
      return false;
   }

   pvr_pds_generate_vertex_primary_program(&input, NULL, &info, false, dev_info);

   /* Release-build checks, not assertions: the generator only asserts its own
    * entry-buffer bound, so reject implausible output before using it.
    */
   if (info.entries_written_size_in_bytes > info.entries_size_in_bytes ||
       info.entry_count > entry_capacity ||
       info.data_size_in_dwords == 0 ||
       info.data_size_in_dwords > POWERVR_VS_PDS_MAX_DATA_DWORDS ||
       info.code_size_in_dwords == 0 ||
       info.code_size_in_dwords > POWERVR_VS_PDS_MAX_CODE_DWORDS) {
      ralloc_free(info.entries);
      ralloc_free(entries);
      return false;
   }

   if (!powervr_batch_pds_raw_upload(batch,
                                     NULL,
                                     PVR_DW_TO_BYTES(info.data_size_in_dwords),
                                     NULL,
                                     PVR_DW_TO_BYTES(info.code_size_in_dwords),
                                     &raw)) {
      ralloc_free(info.entries);
      ralloc_free(entries);
      return false;
   }

   data_map = raw.map;
   code_map = (uint32_t *)((uint8_t *)raw.map + PVR_DW_TO_BYTES(raw.data_dwords));

   /* Emit pass. */
   pvr_pds_generate_vertex_primary_program(&input, code_map, &info, false,
                                           dev_info);

   if (info.entries_written_size_in_bytes > info.entries_size_in_bytes ||
       info.entry_count > entry_capacity ||
       !powervr_vs_pds_build_entries(&info, dmas, dma_count, entries,
                                      entry_capacity, &entry_count) ||
       !powervr_vs_pds_patch(data_map, raw.data_dwords, entries, entry_count,
                             vb_addrs, PIPE_MAX_ATTRIBS, base_instance,
                             base_vertex, usc_addr)) {
      ralloc_free(info.entries);
      ralloc_free(entries);
      return false;
   }

   /* Cache the aligned data section (padding included) and the code. A
    * failed insert only loses the reuse, not the draw.
    */
   powervr_vs_pds_cache_insert(&ctx->vs_pds_cache, &key, raw.data_dwords,
                                raw.code_dwords, info.temps_required,
                                code_map, data_map, entries, entry_count);

   out->data_offset = raw.data_offset;
   out->code_offset = raw.code_offset;
   out->data_dwords = raw.data_dwords;
   out->temps = info.temps_required;

   ralloc_free(info.entries);
   ralloc_free(entries);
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
                           bool *emitted_out,
                           uint32_t *state0_out,
                           uint32_t *state1_out,
                           uint32_t *state2_out)
{
   struct powervr_context *ctx = batch->ctx;
   pco_data *vs_data = &variant->vs_data;
   struct powervr_pds_upload descriptor;
   pdsc_program *p;
   struct pdsc_descriptor_arguments args = { 0 };
   uint32_t shared_regs = 0;
   unsigned buffer = 0;
   const bool has_desc0 = vs_data->common.desc_sets[0].used &&
                          vs_data->common.desc_sets[0].range.count;

   *emitted_out = false;

   if (!has_desc0 && !vs_data->common.desc_sets[2].used &&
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
      if (powervr_xfb_active_for_draw(ctx)) {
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
      /* Coverage is quantized before inversion so that
       * glSampleCoverage(v, false) and glSampleCoverage(1 - v, true)
       * produce complementary masks.
       */
      float coverage = ctx->sample_coverage_invert
                          ? 1.0f - ctx->sample_coverage
                          : ctx->sample_coverage;
      unsigned bits = (unsigned)(coverage * samples + 0.5f);

      bits = MIN2(bits, samples);
      mask &= bits >= 32 ? ~0u : ((1u << bits) - 1);
      mask &= (1u << samples) - 1;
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
                    struct powervr_fs_pds *out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   pco_data *fs_data = &variant->fs_data;
   struct powervr_pds_upload kick, coeff, descriptor;
   unsigned desc_temps;

   /* FS kick: data at 0, code at +32. */
   {
      pdsc_program *p;

      if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_KICK, 0, 32,
                                      &kick, &p))
         return false;

      struct pdsc_doutu_src0 doutu = {
         .exe_off = variant->fs_usc.dev_addr.addr + variant->fs_entry,
         .temps = fs_data->common.temps,
         .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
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
         void *map = powervr_batch_upload(batch,
                                           &screen->general_pool,
                                           sizeof(fs_meta),
                                           4,
                                           &meta_alloc);
         if (!map) {
            return false;
         }

         memcpy(map, &fs_meta, sizeof(fs_meta));

         if (!powervr_emit_desc_buffer(&args, &buffer,
                                        fs_data->fs.meta.start,
                                        fs_data->fs.meta.count,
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
   out->kick_code = kick.code_offset;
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

   params->dbenable = false;
   params->dcmpmode = depth_test ? powervr_cmpmode(dsa->depth_func)
                                 : ROGUE_TA_CMPMODE_ALWAYS;
   params->dwritedisable = !depth_write;
   params->dfbztestenable = depth_test || stencil_front || stencil_back;

   params->face[0] = stencil_front
                        ? powervr_stencil_face(&dsa->stencil[0],
                                               ctx->stencil_ref.ref_value[0])
                        : off;
   params->face[1] = stencil_back
                        ? powervr_stencil_face(&dsa->stencil[1],
                                               ctx->stencil_ref.ref_value[1])
                        : off;

   /* With one-sided stencil the state tracker only guarantees the enabled
    * bit of stencil[1]; GL applies the front state to both faces. Mirror it
    * before cull selection so a culled front face cannot leave the back
    * state looking two-sided.
    */
   if (!stencil_back)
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
powervr_fs_writes_color(struct powervr_variant *variant,
                        struct powervr_framebuffer_state *fb)
{
   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (!fb->att[i].present)
         continue;
      if (!(variant->fs_rt_mask & BITFIELD_BIT(i)))
         continue;
      if (variant->fs_data.fs.blend_opts.rt[i].colormask)
         return true;
   }

   return false;
}

static bool
powervr_emit_ppp(struct powervr_batch *batch,
                 struct powervr_variant *variant,
                 const struct powervr_fs_pds *fs,
                 uint32_t objtype,
                 uint32_t cullmode,
                 uint32_t flatshade_vtx,
                 const struct pipe_scissor_state *rect)
{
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
   const unsigned scindex = powervr_batch_add_scissor(batch, rect);

   /* The PPP record's scissor index is 16 bits wide. */
   if (scindex == UINT32_MAX)
      return false;

   ppp = powervr_batch_upload(batch,
                              &ctx->screen->general_pool,
                              40 * sizeof(uint32_t),
                              4,
                              &ppp_alloc);
   if (!ppp)
      return false;

   if (!ctx->variant_clip_halfz) {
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
      .region_right = DIV_ROUND_UP(rect->maxx, 16) - 1,
      .region_top = rect->miny / 16,
      .region_bottom = DIV_ROUND_UP(rect->maxy, 16) - 1,
      .scindex = scindex,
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
      .fs_passtype =
         variant->fs_data.fs.uses.depth_feedback
            ? ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK
            : variant->fs_data.fs.uses.discard
                 ? ROGUE_TA_PASSTYPE_PUNCH_THROUGH
                 : variant->fs_data.fs.uses.fbfetch
                      ? ROGUE_TA_PASSTYPE_TRANSLUCENT
                      : ROGUE_TA_PASSTYPE_OPAQUE,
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
         !a2c &&
         !variant->fs_data.fs.uses.discard &&
         !variant->fs_data.fs.uses.depth_feedback &&
         !variant->fs_data.fs.uses.fbfetch &&
         !variant->fs_data.common.uses.side_effects;

      params.tagwrite_disable =
         skip_fs && !powervr_fs_writes_color(variant, fb);
   }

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

   {
      const struct powervr_xfb_draw *plan = powervr_xfb_current_plan(ctx);

      if (plan && !powervr_xfb_emit_draw(batch, plan, &params))
         return false;
   }

   word_count = powervr_ppp_pack_draw(ppp, &params);

   powervr_vdm_emit_ppp(&batch->vdm, ppp_alloc.dev_addr, word_count);

   /* Geometry context-resume restores the shared-register file used by every
    * stage, so size it from the largest of the running maximum, VS and FS.
    */
   batch->max_shared_regs = MAX3(batch->max_shared_regs,
                                 variant->vs_data.common.shareds,
                                 variant->fs_data.common.shareds);

   return true;
}

static uint32_t
powervr_cullmode(struct powervr_context *ctx)
{
   const struct pipe_rasterizer_state *rast =
      ctx->rasterizer ? &ctx->rasterizer->base : NULL;

   if (!rast)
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
powervr_emit_draw(struct powervr_batch *batch,
                  struct powervr_variant *variant,
                  struct powervr_draw_params *params)
{
   struct powervr_context *ctx = batch->ctx;
   pvr_dev_addr_t vb_addrs[PIPE_MAX_ATTRIBS] = { 0 };
   struct pipe_resource *vb_uploads[PIPE_MAX_ATTRIBS] = { 0 };
   struct powervr_vs_pds_out vs = { 0 };
   struct powervr_fs_pds fs = { 0 };
   struct pipe_scissor_state rect;
   struct powervr_xfb_draw xfb_plan = { 0 };
   uint32_t vs_desc_state0, vs_desc_state1, vs_desc_state2;
   uint32_t fs_meta;
   bool ok = false;

   /* The capture plan must exist before the VS descriptor decides whether a
    * stream-out PDS program follows it.
    */
   if (!powervr_xfb_plan_draw(ctx, variant, params->xfb_generated,
                              &xfb_plan))
      return false;

   powervr_draw_scissor_rect(ctx, params->prim, &rect);
   if (rect.minx >= rect.maxx || rect.miny >= rect.maxy) {
      /* Nothing is rasterized, but the primitives were still assembled:
       * account generated primitives and zero writes. */
      xfb_plan.writable = 0;
      memset(xfb_plan.bytes, 0, sizeof(xfb_plan.bytes));
      powervr_xfb_commit_draw(ctx, &xfb_plan);
      return true;
   }

   /* Culling both faces rejects every primitive that has a facing; points
    * and lines are not culled.
    */
   if (ctx->rasterizer &&
       ctx->rasterizer->base.cull_face == PIPE_FACE_FRONT_AND_BACK &&
       powervr_prim_has_facing(params->prim)) {
      xfb_plan.writable = 0;
      memset(xfb_plan.bytes, 0, sizeof(xfb_plan.bytes));
      powervr_xfb_commit_draw(ctx, &xfb_plan);
      return true;
   }

   /* One fragment stream carries every draw of the batch, so a single
    * blended draw disables pixel merging for all of them. */
   if (ctx->blend) {
      const struct pipe_blend_state *blend = &ctx->blend->base;

      if (blend->logicop_enable) {
         batch->has_blend = true;
      } else {
         for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
            const struct pipe_rt_blend_state *rt =
               &blend->rt[blend->independent_blend_enable ? i : 0];

            if (rt->blend_enable) {
               batch->has_blend = true;
               break;
            }
         }
      }
   }

   for (unsigned i = 0; i < ctx->num_vbufs; i++) {
      vb_addrs[i] = powervr_vertex_buffer_addr(ctx,
                                                batch,
                                                &ctx->vbufs[i],
                                                params->max_vertex,
                                                &vb_uploads[i]);
      if (!vb_addrs[i].addr && ctx->vbufs[i].buffer.resource)
         goto out;

      /* A rebind can drop the context's reference before the batch runs. */
      if (ctx->vbufs[i].buffer.resource)
         powervr_batch_add_resource(batch, ctx->vbufs[i].buffer.resource);
   }

   if (!powervr_emit_vs_attrib(batch,
                               variant,
                               vb_addrs,
                               params->base_instance,
                               params->base_vertex,
                               &vs))
      goto out;

   fs_meta = powervr_fs_meta(ctx, &variant->fs_data,
                             MAX2(ctx->fb->base.samples, 1));

   if (!powervr_emit_fs_pds(batch, variant, fs_meta,
                            powervr_ff_op(ctx, params->prim),
                            powervr_flat_shademodel(ctx, params->prim),
                            &fs))
      goto out;

   /* VS descriptor PDS state (UBO0). An absent program is a no-op; a failed
    * one must abort the draw before anything is recorded for it.
    */
   {
      bool vs_desc_emitted = false;

      if (!powervr_emit_vs_descriptor(batch, variant, &vs_desc_emitted,
                                      &vs_desc_state0,
                                      &vs_desc_state1,
                                      &vs_desc_state2))
         goto out;

      if (vs_desc_emitted) {
         powervr_vdm_emit_pds(&batch->vdm,
                              vs_desc_state0,
                              vs_desc_state1,
                              vs_desc_state2);
      }
   }

   /* PPP state. */
   if (!powervr_emit_ppp(batch, variant, &fs,
                         powervr_ppp_primitive_objtype(params->prim),
                         powervr_cullmode(ctx),
                         powervr_flatshade_vtx(ctx, params->prim),
                         &rect))
      goto out;

   /* VDM vertex state + index list. */
   {
      struct powervr_vdm_vs vdm_vs = {
         .vtxins = variant->vs_data.common.vtxins,
         .vtxouts = variant->vs_data.vs.vtxouts,
         .pds_temps = vs.temps,
         .pds_data_dwords = vs.data_dwords,
         .vs_data_addr = vs.data_offset,
         .vs_code_addr = vs.code_offset,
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

   for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
      if (!batch->fb->att[i].present)
         continue;
      powervr_batch_add_bo(batch,
                           powervr_resource(batch->fb->base.cbufs[i].texture)->bo,
                           true);
   }

   batch->has_draws = true;
   batch->has_color_writes |= batch->fb->nr_atts != 0;

   /* Only a complete draw commits the stream-out write pointers and the
    * query counters.
    */
   powervr_xfb_commit_draw(ctx, &xfb_plan);

   ok = true;

out:
   for (unsigned i = 0; i < ARRAY_SIZE(vb_uploads); i++)
      pipe_resource_reference(&vb_uploads[i], NULL);

   return ok;
}

static uint32_t
powervr_vertex_stride(struct powervr_context *ctx)
{
   uint32_t stride = 4;

   if (ctx->velems) {
      for (unsigned i = 0; i < ctx->velems->count; i++)
         stride = MAX2(stride, ctx->velems->elements[i].src_stride);
   }

   return stride;
}

static pvr_dev_addr_t
powervr_vertex_buffer_addr(struct powervr_context *ctx,
                           struct powervr_batch *batch,
                           const struct pipe_vertex_buffer *vbuf,
                           unsigned max_vertex,
                           struct pipe_resource **upload_out)
{
   const uint32_t stride = powervr_vertex_stride(ctx);

   *upload_out = NULL;

   if (!vbuf->buffer.resource && !vbuf->is_user_buffer)
      return PVR_DEV_ADDR_INVALID;

   if (vbuf->is_user_buffer) {
      pvr_dev_addr_t addr;
      unsigned size = MAX2(stride, 4) * MAX2(max_vertex, 1) + 16;

      if (!powervr_upload_user_data(ctx,
                                    batch,
                                    (const uint8_t *)vbuf->buffer.user +
                                       vbuf->buffer_offset,
                                    size,
                                    4,
                                    &addr,
                                    upload_out))
         return PVR_DEV_ADDR_INVALID;

      return addr;
   }

   return PVR_DEV_ADDR_OFFSET(powervr_resource(vbuf->buffer.resource)->dev_addr,
                              vbuf->buffer_offset);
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
   if (ctx->fb->has_zs)
      return false;

   if (ctx->query.active)
      return false;

   if (powervr_xfb_active(ctx))
      return false;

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
      struct pipe_resource *vb = ctx->vbufs[i].buffer.resource;

      if (vb && powervr_replay_bo_is_attachment(ctx, powervr_resource(vb)->bo))
         return false;
   }

   if (info->index_size && info->index.resource &&
       powervr_replay_bo_is_attachment(
          ctx, powervr_resource(info->index.resource)->bo))
      return false;

   return true;
}

/* Emit the draw once per present color target. Each pass binds a framebuffer
 * with the same slot index but a single present attachment, so the variant
 * allocates its output at PIXOUT0 and stores to the other slots are dropped
 * by the pvfio lowering. The original framebuffer is restored afterwards.
 */
static void
powervr_replay_wide_mrt(struct powervr_context *ctx,
                        struct powervr_draw_params *params,
                        bool clip_halfz)
{
   struct powervr_framebuffer_state *orig = ctx->fb;

   /* The idle list may evict the original while the passes run. */
   powervr_framebuffer_state_ref(orig);

   for (unsigned slot = 0; slot < orig->nr_atts; slot++) {
      struct pipe_framebuffer_state narrow = { 0 };
      struct powervr_variant *variant;

      if (!orig->att[slot].present)
         continue;

      narrow.width = orig->base.width;
      narrow.height = orig->base.height;
      narrow.samples = orig->base.samples;
      narrow.layers = orig->base.layers;
      narrow.viewmask = orig->base.viewmask;
      narrow.nr_cbufs = slot + 1;
      /* Borrow the surface for the duration of the call: the framebuffer
       * state setter takes its own reference when it copies the state.
       */
      narrow.cbufs[slot] = orig->base.cbufs[slot];

      powervr_framebuffer_state_set(&ctx->base, &narrow);

      if (!ctx->fb || ctx->fb == orig || ctx->fb->nr_present != 1)
         break;

      variant = powervr_variant_get(ctx, ctx->vs, ctx->fs, clip_halfz);
      if (!variant)
         break;

      if (!powervr_batch_ensure(ctx)) {
         powervr_variant_unref(ctx, variant);
         break;
      }

      powervr_batch_add_variant(ctx->recording, variant);

      params->variant = variant;
      if (powervr_emit_draw(ctx->recording, variant, params)) {
         uint32_t present = 0;

         for (unsigned i = 0; i < ctx->fb->nr_atts; i++) {
            if (ctx->fb->att[i].present)
               present |= BITFIELD_BIT(i);
         }

         powervr_batch_note_color(ctx->recording,
                                  variant->fs_rt_mask & present, 0);
      }
      powervr_variant_unref(ctx, variant);
      powervr_context_flush(ctx, NULL, 0);
   }

   /* A pass may have been cut short (variant or upload failure). Complete it
    * so the recording batch always matches ctx->fb.
    */
   if (ctx->recording)
      powervr_context_flush(ctx, NULL, 0);

   if (ctx->fb && ctx->fb != orig) {
      /* Hand the replay framebuffer to the idle list and make the pinned
       * original the context's framebuffer again; our reference becomes the
       * context's.
       */
      powervr_framebuffer_idle_insert(ctx, ctx->fb);
      ctx->fb = orig;
   } else {
      powervr_framebuffer_state_unref(orig);
   }

   /* The replay rebound framebuffers behind the setters' back. */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

static void
powervr_draw_direct(struct pipe_context *pctx,
                    const struct pipe_draw_info *info,
                    unsigned drawid_offset,
                    const struct pipe_draw_start_count_bias *draws,
                    unsigned num_draws,
                    bool allow_fast)
{
   struct powervr_context *ctx = powervr_context(pctx);
   const bool clip_halfz = ctx->rasterizer && ctx->rasterizer->base.clip_halfz;
   const uint32_t topology = powervr_vdm_primitive_topology(info->mode);

   if (topology == UINT32_MAX) {
      mesa_logw("powervr: unsupported primitive mode %u", info->mode);
      return;
   }

   if (!powervr_batch_ensure(ctx))
      return;

   ctx->variant_clip_halfz = clip_halfz;

   for (unsigned d = 0; d < num_draws; d++) {
      const struct pipe_draw_start_count_bias *draw = &draws[d];
      struct powervr_draw_params params = { 0 };
      struct powervr_variant *variant = NULL;
      bool variant_pinned = false;
      bool fast_eligible = false;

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

      if (info->index_size) {
         pvr_dev_addr_t ib_addr;

         if (info->has_user_indices) {
            struct pipe_resource *upload = NULL;
            unsigned size = draw->count * info->index_size;

            if (!powervr_upload_user_data(ctx,
                                          ctx->recording,
                                          (const uint8_t *)info->index.user +
                                             draw->start * info->index_size,
                                          size,
                                          info->index_size,
                                          &ib_addr,
                                          &upload))
               goto next;

            pipe_resource_reference(&upload, NULL);
         } else if (info->index.resource) {
            struct pipe_resource *ib = info->index.resource;

            ib_addr = PVR_DEV_ADDR_OFFSET(powervr_resource(ib)->dev_addr,
                                          draw->start * info->index_size);
            /* The draw call only borrows the index buffer. */
            powervr_batch_add_resource(ctx->recording, ib);
         } else {
            goto next;
         }

         params.index.index_addr = ib_addr;
         params.max_vertex = info->index_bounds_valid
                                ? info->max_index + 1 +
                                     MAX2(draw->index_bias, 0)
                                : (info->index_size == 2 ? 65536 : (1 << 20));
      } else {
         params.max_vertex = draw->start + draw->count;
      }

      /* Fast path conditions: one sample, no pointer or side-effecting
       * state, and nothing in the shadow says a variant input changed.
       * Vertex fetch is not part of the shadow check: rebinding vertex
       * buffers only repatches addresses in the vertex PDS recipe.
       */
      {
         bool user_pointers = info->has_user_indices;
         bool storage_writes =
            (ctx->vs && ctx->vs->nir->info.writes_memory) ||
            (ctx->fs && ctx->fs->nir->info.writes_memory);

         for (unsigned i = 0; i < ctx->num_vbufs; i++)
            user_pointers |= ctx->vbufs[i].is_user_buffer;

         fast_eligible = allow_fast &&
                         ctx->fb->base.samples <= 1 &&
                         !user_pointers &&
                         !storage_writes &&
                         !powervr_xfb_active(ctx) &&
                         !ctx->query.active &&
                         !powervr_wide_mrt_replay_needed(ctx);
      }

      /* Wide MRT: replay one render target at a time when the fragment job
       * cannot source every target from the PIXOUT window.
       */
      if (powervr_wide_mrt_replay_needed(ctx) &&
          powervr_can_replay_wide_mrt(ctx, info)) {
         powervr_replay_wide_mrt(ctx, &params, clip_halfz);
         if (!powervr_batch_ensure(ctx))
            return;
         continue;
      }

      if (fast_eligible &&
          ctx->fast_variant &&
          ctx->fast_batch == ctx->recording &&
          !(ctx->dirty & POWERVR_DIRTY_FAST_DRAW_MASK)) {
         /* The batch already owns a reference to this exact variant and no
          * variant input changed since it was selected.
          */
         variant = ctx->fast_variant;
         variant_pinned = true;
      } else {
         variant = powervr_variant_get(ctx, ctx->vs, ctx->fs, clip_halfz);
         if (!variant)
            continue;

         /* Keep the variant (and its USC code) alive until this batch's GPU
          * work completes, even if the screen cache evicts it meanwhile.
          */
         powervr_batch_add_variant(ctx->recording, variant);
      }

      /* Record which attachments this successful draw actually stored. A
       * target whose tile contents were not defined yet must be loaded from
       * memory before shading; a target already defined is preserved by its
       * own earlier store.
       */
      uint32_t stores = 0;

      if (ctx->fb->nr_present) {
         uint32_t present = 0;

         for (unsigned i = 0; i < ctx->fb->nr_atts; i++) {
            if (ctx->fb->att[i].present)
               present |= BITFIELD_BIT(i);
         }

         stores = variant->fs_rt_mask & present;
      }

      params.variant = variant;
      if (powervr_emit_draw(ctx->recording, variant, &params)) {
         /* Only a complete draw proves the shadow was consumed. */
         powervr_dirty_commit(ctx);
         powervr_batch_note_color(ctx->recording, stores, 0);

         if (fast_eligible) {
            ctx->fast_batch = ctx->recording;
            ctx->fast_variant = variant;
         } else {
            ctx->fast_batch = NULL;
            ctx->fast_variant = NULL;
         }
      } else {
         powervr_dirty_rollback(ctx);
      }

next:
      if (!variant_pinned)
         powervr_variant_unref(ctx, variant);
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

   map = pipe_buffer_map_range(pctx,
                               indirect->buffer,
                               indirect->offset,
                               size,
                               PIPE_MAP_READ,
                               &transfer);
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

      /* Indirect records are replayed through the ordinary path but never
       * pin the fast variant.
       */
      powervr_draw_direct(pctx, &local, drawid_offset + i, &draw, 1, false);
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

   /* Evaluate the predicate once per GL draw command: replaying several
    * indirect records is still one command.
    */
   if (!powervr_query_render_condition(ctx))
      return;

   if (indirect) {
      powervr_draw_indirect(pctx, info, drawid_offset, indirect);
      return;
   }

   powervr_draw_direct(pctx, info, drawid_offset, draws, num_draws, true);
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

   if (!pvr_rogue_uscgen_color_clear(screen->pco, color->f, rts, rt_count,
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

   if (scissor && scissor->maxx > scissor->minx && scissor->maxy > scissor->miny) {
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
         .dfbztestenable = has_depth || has_stencil,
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

   batch->has_draws = true;
   if (has_color && color_mask) {
      uint32_t present = 0;

      for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
         if (batch->fb->att[i].present)
            present |= BITFIELD_BIT(i);
      }

      batch->has_color_writes = true;
      /* Clears implemented as geometry are partial unless proven full. */
      powervr_batch_note_color(batch, color_rt_mask & present, 0);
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
   const bool has_color =
      (buffers & PIPE_CLEAR_COLOR) && ctx->fb && ctx->fb->nr_atts;
   const bool has_zs =
      (buffers & (PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL)) && ctx->fb &&
      ctx->fb->has_zs;
   const bool clear_depth = has_zs && (buffers & PIPE_CLEAR_DEPTH);
   const bool clear_stencil = has_zs && (buffers & PIPE_CLEAR_STENCIL);
   /* The background-object fast path only programs RT0. */
   const bool single_rt = ctx->fb && ctx->fb->nr_present == 1 &&
                          ctx->fb->att[0].present;
   const bool color_full =
      has_color && single_rt && (color_clear_mask & 0xf) == 0xf;
   bool has_scissor = false;
   bool color_draw, ds_draw;

   if (!has_color && !has_zs)
      return;

   /* Internal clears write PPP/FS state outside the cached draw path. */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);

   /* A scissored clear is clipped by the ISP scissor of its own batch. */
   if (scissor && ctx->fb &&
       (scissor->minx != 0 || scissor->miny != 0 ||
        scissor->maxx < ctx->fb->base.width ||
        scissor->maxy < ctx->fb->base.height))
      has_scissor = true;

   color_draw = has_color && (!color_full || has_scissor);
   ds_draw = has_zs && (clear_depth || clear_stencil);

   /* Fast path: a full, unscissored color clear uses the background object. */
   if (has_color && !color_draw) {
      if (ctx->recording && ctx->recording->has_draws)
         powervr_context_flush(ctx, NULL, 0);

      if (!powervr_batch_ensure(ctx))
         return;

      if (!powervr_batch_clear(ctx->recording, color, ctx->fb->att[0].format)) {
         powervr_context_flush(ctx, NULL, 0);
         if (!powervr_batch_ensure(ctx))
            return;
         powervr_batch_clear(ctx->recording, color, ctx->fb->att[0].format);
      }
   }

   if (color_draw || ds_draw) {
      /* Clear records carry no scissor index: a preceding draw would leave
       * its per-draw scissor selected for the clear.
       */
      if (ctx->recording && ctx->recording->has_draws)
         powervr_context_flush(ctx, NULL, 0);

      if (!powervr_batch_ensure(ctx))
         return;

      if (color_draw &&
          !powervr_emit_clear_draw(ctx, color, true, color_clear_mask,
                                   (buffers >> PIPE_CLEAR_COLOR0) & 0xff,
                                   false, 0.0, false, 0, 0, scissor))
         powervr_context_flush(ctx, NULL, 0);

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
