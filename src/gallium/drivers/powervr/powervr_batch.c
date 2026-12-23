/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_batch.h"

#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include <xf86drm.h>

#include "util/bitpack_helpers.h"
#include "util/bitscan.h"
#include "util/format/format_utils.h"
#include "drm-uapi/dma-buf.h"
#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/libsync.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_inlines.h"
#include "util/u_math.h"

#include "common/pvr_device_info.h"
#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "common/pvr_rogue_format.h"
#include "common/pvr_rogue_render.h"
#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/pbestate.h"
#include "csbgen/rogue/ipf.h"
#include "csbgen/rogue/ppp.h"
#include "csbgen/rogue/texstate.h"
#include "csbgen/rogue/vdm.h"
#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_coeff.h"
#include "pdsc/programs/pdsc_descriptor.h"
#include "pdsc/programs/pdsc_kick_usc.h"
#include "pdsc/programs/pdsc_pixel_event.h"
#include "pdsc/programs/pdsc_texture_uniform.h"
#include "pdsc/programs/pdsc_vertex.h"
#include "pco/pco.h"
#include "pco/pvr_rogue_usc.h"
#include "pco_uscgen_programs.h"
#include "winsys/pvr_drm.h"

#include "powervr_context.h"
#include "powervr_fb.h"
#include "powervr_format.h"
#include "powervr_fence.h"
#include "powervr_pack.h"
#include "powervr_ppp.h"
#include "powervr_query.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_vdm.h"

struct powervr_usc_info {
   struct powervr_pool_alloc code;
   uint32_t temps;
   uint32_t shareds;
   uint32_t entry_offset;
   bool dual_phase;
};

static bool powervr_usc_cache_get(struct powervr_batch *batch,
                                  enum powervr_usc_cache_space space,
                                  uint64_t key,
                                  struct powervr_usc_info *info);
static bool powervr_usc_cache_use(struct powervr_batch *batch,
                                  enum powervr_usc_cache_space space,
                                  uint64_t key,
                                  const struct pvr_rogue_usc_binary *usc,
                                  struct powervr_usc_info *info);
static bool powervr_usc_cache_fallback(struct powervr_batch *batch,
                                       const struct pvr_rogue_usc_binary *usc,
                                       struct powervr_usc_info *info);

void powervr_get_hw_clear_color(enum pipe_format format,
                               const union pipe_color_union *color,
                               uint32_t packed_out[4])
{
   const enum pvr_pbe_accum_format accum =
      powervr_format_pbe_accum_format(format);
   union {
      uint32_t u32[4];
      int32_t i32[4];
      uint16_t u16[8];
      int16_t i16[8];
      uint8_t u8[16];
      int8_t i8[16];
   } packed = { 0 };

   switch (accum) {
   case PVR_PBE_ACCUM_FORMAT_U8:
      for (unsigned i = 0; i < 4; i++)
         packed.u8[i] = _mesa_float_to_unorm(color->f[i], 8);
      break;
   case PVR_PBE_ACCUM_FORMAT_S8:
      for (unsigned i = 0; i < 4; i++)
         packed.i8[i] = _mesa_float_to_snorm(color->f[i], 8);
      break;
   case PVR_PBE_ACCUM_FORMAT_UINT8:
      for (unsigned i = 0; i < 4; i++)
         packed.u8[i] = MIN2(color->ui[i], UINT8_MAX);
      break;
   case PVR_PBE_ACCUM_FORMAT_SINT8:
      for (unsigned i = 0; i < 4; i++)
         packed.i8[i] = CLAMP(color->i[i], INT8_MIN, INT8_MAX);
      break;

   case PVR_PBE_ACCUM_FORMAT_U16:
      for (unsigned i = 0; i < 4; i++)
         packed.u16[i] = _mesa_float_to_unorm(color->f[i], 16);
      break;
   case PVR_PBE_ACCUM_FORMAT_S16:
      for (unsigned i = 0; i < 4; i++)
         packed.i16[i] = _mesa_float_to_snorm(color->f[i], 16);
      break;
   case PVR_PBE_ACCUM_FORMAT_F16:
      for (unsigned i = 0; i < 4; i++)
         packed.u16[i] = _mesa_float_to_half(color->f[i]);
      break;
   case PVR_PBE_ACCUM_FORMAT_UINT16:
      for (unsigned i = 0; i < 4; i++)
         packed.u16[i] = MIN2(color->ui[i], UINT16_MAX);
      break;
   case PVR_PBE_ACCUM_FORMAT_SINT16:
      for (unsigned i = 0; i < 4; i++)
         packed.i16[i] = CLAMP(color->i[i], INT16_MIN, INT16_MAX);
      break;

   case PVR_PBE_ACCUM_FORMAT_U1010102:
      /* The PBE stores a raw U32 here, not four separate components. */
      util_format_pack_rgba(format, &packed.u32[0], color->ui, 1);
      break;

   case PVR_PBE_ACCUM_FORMAT_F32:
      for (unsigned i = 0; i < 4; i++)
         packed.u32[i] = fui(color->f[i]);
      break;
   case PVR_PBE_ACCUM_FORMAT_UINT32:
      for (unsigned i = 0; i < 4; i++)
         packed.u32[i] = color->ui[i];
      break;
   case PVR_PBE_ACCUM_FORMAT_SINT32:
      for (unsigned i = 0; i < 4; i++)
         packed.i32[i] = color->i[i];
      break;

   default:
      /* No PBE representation: keep a defined zero value. */
      break;
   }

   memcpy(packed_out, packed.u32, 4 * sizeof(packed.u32[0]));
}

/* The reference lists are shared with the transient CDM batch, which is not a
 * full render batch but still runs the common descriptor emitters.
 */
void
powervr_batch_refs_init(struct powervr_batch *batch)
{
   batch->resource_set = (struct powervr_batch_ref_set){ 0 };
   batch->bo_set = (struct powervr_batch_ref_set){ 0 };
   batch->bo_set_incomplete = false;
   batch->arena = (struct powervr_batch_arena){ 0 };

   util_dynarray_init(&batch->resources, NULL);
   util_dynarray_init(&batch->bos, NULL);
}

void
powervr_batch_refs_fini(struct powervr_batch *batch)
{
   powervr_batch_arena_release(batch);

   util_dynarray_foreach (&batch->resources, struct pipe_resource *, res)
      pipe_resource_reference(res, NULL);
   util_dynarray_fini(&batch->resources);

   util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref)
      pvr_drm_bo_unref(ref->bo);
   util_dynarray_fini(&batch->bos);

   _mesa_hash_table_destroy(batch->resource_set.table, NULL);
   _mesa_hash_table_destroy(batch->bo_set.table, NULL);
   batch->resource_set = (struct powervr_batch_ref_set){ 0 };
   batch->bo_set = (struct powervr_batch_ref_set){ 0 };
}

/* Register a key in a dedup set. Returns true when the caller must append a
 * new ordered entry; index_out is its position in that array. A false return
 * is a hit whose entry is at index_out.
 */
static bool
powervr_batch_ref_set_add(struct powervr_batch_ref_set *set,
                          void *key,
                          uintptr_t *index_out)
{
   uintptr_t index;

   if (key == set->last) {
      *index_out = set->last_index;
      return false;
   }

   for (unsigned i = 0; i < set->num_inline; i++) {
      if (set->inline_refs[i].key == key) {
         set->last = key;
         set->last_index = set->inline_refs[i].index;
         *index_out = set->last_index;
         return false;
      }
   }

   if (set->table) {
      struct hash_entry *entry = _mesa_hash_table_search(set->table, key);

      if (entry) {
         set->last = key;
         set->last_index = (uintptr_t)entry->data - 1;
         *index_out = set->last_index;
         return false;
      }
   }

   index = set->next_index++;

   *index_out = index;

   if (set->num_inline < ARRAY_SIZE(set->inline_refs)) {
      set->inline_refs[set->num_inline++] = (struct powervr_batch_ref_entry){
         .key = key,
         .index = index,
      };
      set->last = key;
      set->last_index = index;
      return true;
   }

   /* Past the inline array, grow into a hash table. Allocation failure is not
    * a lost hazard: the caller appends the entry, so a later duplicate is
    * merely an extra reference.
    */
   if (!set->table) {
      set->table = _mesa_hash_table_create(NULL,
                                           _mesa_hash_pointer,
                                           _mesa_key_pointer_equal);
   }

   if (set->table &&
       _mesa_hash_table_insert(set->table, key, (void *)(index + 1))) {
      set->last = key;
      set->last_index = index;
   }

   return true;
}

bool powervr_batch_add_resource_access(struct powervr_batch *batch,
                                       struct pipe_resource *res, bool write)
{
   struct pipe_resource *ref = NULL;
   uintptr_t index;

   /* Reserve both pins before publishing a resource dedup hit. */
   if (!res || !powervr_reserve(&batch->resources, sizeof(ref)) ||
       !powervr_batch_add_bo(batch, powervr_resource(res)->bo, write))
      return false;

   if (!powervr_batch_ref_set_add(&batch->resource_set, res, &index))
      return true;

   pipe_resource_reference(&ref, res);
   util_dynarray_append(&batch->resources, ref);

   return true;
}

bool powervr_batch_add_variant(struct powervr_batch *batch,
                               struct powervr_variant *variant)
{
   util_dynarray_foreach (&batch->variants, struct powervr_variant *, pin) {
      if (*pin == variant)
         return true;
   }
   if (!powervr_reserve(&batch->variants, sizeof(variant)))
      return false;
   powervr_variant_ref(variant);
   util_dynarray_append(&batch->variants, variant);
   return true;
}

bool powervr_batch_add_bo(struct powervr_batch *batch,
                          struct pvr_drm_bo *bo,
                          bool write)
{
   uintptr_t index;

   if (!bo || !powervr_reserve(&batch->bos, sizeof(struct powervr_batch_bo_ref)))
      return false;

   if (unlikely(batch->bo_set_incomplete)) {
      util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
         if (ref->bo == bo) {
            ref->write |= write;
            return true;
         }
      }
   } else if (!powervr_batch_ref_set_add(&batch->bo_set, bo, &index)) {
      /* A hit still upgrades the access: a read followed by a write is a
       * write hazard.
       */
      util_dynarray_element(&batch->bos,
                            struct powervr_batch_bo_ref,
                            index)->write |= write;
      return true;
   } else if (batch->bo_set.last != bo) {
      /* Hash allocation failed. Preserve unique BO access records even
       * then: subsequent lookups must find this unindexed entry.
       */
      batch->bo_set_incomplete = true;
   }

   pvr_drm_bo_ref(bo);
   util_dynarray_append(&batch->bos,
                        ((struct powervr_batch_bo_ref){ .bo = bo,
                                                        .write = write }));
   return true;
}

static bool
powervr_pool_to_arena(struct powervr_screen *screen,
                      struct powervr_pool *pool,
                      enum powervr_arena_heap *heap)
{
   if (pool == &screen->general_pool)
      *heap = POWERVR_ARENA_GENERAL;
   else if (pool == &screen->pds_pool)
      *heap = POWERVR_ARENA_PDS;
   else if (pool == &screen->usc_pool)
      *heap = POWERVR_ARENA_USC;
   else
      return false;

   return true;
}

void *
powervr_batch_upload(struct powervr_batch *batch,
                     struct powervr_pool *pool,
                     uint64_t size,
                     uint64_t alignment,
                     struct powervr_pool_alloc *alloc_out)
{
   enum powervr_arena_heap heap;
   struct powervr_pool_alloc alloc;

   if (!powervr_pool_to_arena(batch->ctx->screen, pool, &heap))
      return NULL;

   if (!powervr_batch_arena_alloc(batch, heap, size, alignment, &alloc))
      return NULL;

   *alloc_out = alloc;

   return alloc.map;
}

bool powervr_pack_cb_address_record(uint32_t record[4],
                                    pvr_dev_addr_t resource_base,
                                    uint64_t resource_size,
                                    uint64_t offset,
                                    uint32_t range)
{
   uint64_t va;

   if (!record || !range)
      return false;

   /* Subtraction form: the active range must be inside the logical buffer. */
   if (offset > resource_size || range > resource_size - offset)
      return false;

   if (resource_base.addr > UINT64_MAX - offset)
      return false;

   va = resource_base.addr + offset;

   /* The record holds a native GPU VA: dword aligned and inside the 40-bit
    * device virtual address space.
    */
   if ((va & (sizeof(uint32_t) - 1)) || va >> 40)
      return false;

   record[0] = (uint32_t)va;
   record[1] = (uint32_t)(va >> 32);
   record[2] = range;
   record[3] = 0;

   return true;
}

bool powervr_batch_pds_sections(struct powervr_batch *batch,
                                const void *data, uint32_t data_bytes,
                                const void *code, uint32_t code_bytes,
                                uint32_t code_hint, struct powervr_pds_upload *out)
{
   struct powervr_pool *pool = &batch->ctx->screen->pds_pool;
   struct powervr_pds_layout layout;
   struct powervr_pool_alloc alloc;
   if (!powervr_pds_upload_layout(data_bytes, code_bytes, code_hint, &layout) ||
       !powervr_batch_upload(batch, pool, layout.total_bytes, 64, &alloc))
      return false;

   const pvr_dev_addr_t heap_base = pvr_drm_heap_base_addr(
      pvr_drm_heap(batch->ctx->screen->drm, DRM_PVR_HEAP_PDS_CODE_DATA));
   powervr_pds_upload_finish(&alloc, heap_base, &layout, data, data_bytes,
                             code, code_bytes, out);
   return true;
}

bool powervr_batch_pds_upload(struct powervr_batch *batch, pdsc_program *program,
                              uint32_t code_hint, const void *data, uint32_t data_bytes,
                              struct powervr_pds_upload *out)
{
   return powervr_batch_pds_sections(batch, data, data_bytes,
      program ? pdsc_program_code(program) : NULL,
      program ? pdsc_program_code_size(program) : 0, code_hint, out);
}

static pdsc_program *
powervr_pds_template_build(enum powervr_pds_template_kind kind, unsigned shape)
{
   switch (kind) {
   case POWERVR_PDS_TEMPLATE_KICK:
      return pdsc_precomp_kick_usc_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_PIXEL_EVENT_EOR:
      return pdsc_precomp_pixel_event_eor_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_TEXTURE_UNIFORM:
      return pdsc_precomp_texture_uniform_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_DESCRIPTOR:
      return pdsc_precomp_descriptor_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_DISPATCH:
      return pdsc_precomp_compute_shader_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_TASK_FENCE:
      return pdsc_precomp_fence_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_CLEAR_VS:
      return pdsc_precomp_vertex_shader_variant(NULL, 0);
   case POWERVR_PDS_TEMPLATE_COEFF:
      return pdsc_coeff_loading(NULL, 0, shape);
   case POWERVR_PDS_TEMPLATE_KINDS:
      break;
   }

   UNREACHABLE("invalid PDS template kind");
}

pdsc_program *
powervr_pds_template_get(struct powervr_screen *screen,
                         enum powervr_pds_template_kind kind,
                         unsigned shape)
{
   pdsc_program *program, *candidate;

   if (kind >= POWERVR_PDS_TEMPLATE_KINDS ||
       shape >= (kind == POWERVR_PDS_TEMPLATE_COEFF ? POWERVR_PDS_TEMPLATE_SHAPES : 1))
      return NULL;
   pdsc_program **slot = &screen->pds_templates[kind + shape];

   simple_mtx_lock(&screen->program_lock);
   program = *slot;
   simple_mtx_unlock(&screen->program_lock);

   if (program)
      return program;

   /* Compile outside the lock; another context may publish meanwhile. */
   candidate = powervr_pds_template_build(kind, shape);
   if (!candidate)
      return NULL;

   simple_mtx_lock(&screen->program_lock);
   if (!*slot)
      *slot = candidate;
   else
      ralloc_free(candidate);
   program = *slot;
   simple_mtx_unlock(&screen->program_lock);

   return program;
}

bool
powervr_batch_pds_template(struct powervr_batch *batch,
                           enum powervr_pds_template_kind kind,
                           unsigned shape,
                           uint32_t code_offset,
                           struct powervr_pds_upload *upload_out,
                           pdsc_program **program_out)
{
   pdsc_program *p = powervr_pds_template_get(batch->ctx->screen, kind, shape);

   if (!p ||
       !powervr_batch_pds_upload(batch, p, code_offset,
                                 pdsc_program_data(p),
                                 pdsc_program_data_size(p),
                                 upload_out))
      return false;

   *program_out = p;
   return true;
}

struct powervr_batch *powervr_batch_create(struct powervr_context *ctx)
{
   struct powervr_batch *batch;

   if (!ctx->fb || !ctx->fb->rt)
      return NULL;

   batch = CALLOC_STRUCT(powervr_batch);
   if (!batch)
      return NULL;

   batch->ctx = ctx;
   batch->vis_slot = UINT32_MAX;
   batch->fb = ctx->fb;
   powervr_framebuffer_state_ref(batch->fb);
   /* The retained framebuffer owns the dataset for the batch lifetime. */
   batch->rt = ctx->fb->rt;
   batch->rt_data_index = batch->rt->rt_data_index;

   util_dynarray_init(&batch->vdm, NULL);
   powervr_batch_refs_init(batch);
   util_dynarray_init(&batch->variants, NULL);
   util_dynarray_init(&batch->scissor_rows, NULL);
   util_dynarray_init(&batch->depth_bias_rows, NULL);

   /* The retained FB owns the resources. Register hazards up front, even
    * for a clear-only batch and before a CPU map can race recording.
    */
   const struct pipe_framebuffer_state *fb = &batch->fb->base;
   for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
      if (batch->fb->att[i].present &&
          (!fb->cbufs[i].texture ||
           !powervr_batch_add_bo(batch, powervr_resource(fb->cbufs[i].texture)->bo,
                                 true)))
         goto fail;
   }
   if (batch->fb->has_zs && fb->zsbuf.texture &&
       !powervr_batch_add_bo(batch, powervr_resource(fb->zsbuf.texture)->bo, true))
      goto fail;

   return batch;

fail:
   powervr_batch_destroy(batch);
   return NULL;
}

void powervr_batch_destroy(struct powervr_batch *batch)
{
   if (!batch)
      return;

   if (batch->vis_slot != UINT32_MAX)
      powervr_query_batch_aborted(batch->ctx, batch);

   if (batch->access_tracked) {
      struct powervr_screen *screen = batch->ctx->screen;
      simple_mtx_lock(&screen->writer_lock);
      assert(!batch->unpublished);
      list_del(&batch->access_link);
      simple_mtx_unlock(&screen->writer_lock);
   }
   powervr_batch_refs_fini(batch);

   /* The upload references are gone, so the USC programs may be evicted. */
   if (batch->usc_cache_slots) {
      struct powervr_usc_cache *cache = &batch->ctx->screen->usc_cache;

      simple_mtx_lock(&cache->lock);
      u_foreach_bit (slot, batch->usc_cache_slots) {
         assert(cache->entries[slot].pins);
         cache->entries[slot].pins--;
      }
      batch->usc_cache_slots = 0;
      simple_mtx_unlock(&cache->lock);
   }

   util_dynarray_foreach (&batch->variants, struct powervr_variant *, variant)
      powervr_variant_unref(batch->ctx, *variant);
   util_dynarray_fini(&batch->variants);

   util_dynarray_fini(&batch->vdm);
   util_dynarray_fini(&batch->scissor_rows);
   util_dynarray_fini(&batch->depth_bias_rows);

   powervr_framebuffer_state_unref(batch->fb);

   if (batch->fence) {
      batch->ctx->base.screen->fence_reference(batch->ctx->base.screen,
                                              &batch->fence,
                                              NULL);
   }

   FREE(batch);
}

bool powervr_batch_ensure(struct powervr_context *ctx)
{
   /* Don't start a batch that might be stranded across a void framebuffer
    * rebind while a previously failed pending wait is still gating submit.
    */
   if (powervr_context_reset_status(ctx) != PIPE_NO_RESET ||
       !powervr_context_retry_pending_waits(ctx))
      return false;
   if (ctx->recording)
      return true;

   ctx->recording = powervr_batch_create(ctx);
   if (!ctx->recording)
      return false;

   /* A new batch starts with no recorded state of its own: nothing from the
    * previous one may satisfy the fast-path shadow.
    */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);

   return true;
}

uint32_t powervr_batch_add_scissor(struct powervr_batch *batch,
                                   const struct pipe_scissor_state *box)
{
   uint32_t words[2];
   uint32_t index;

   if (!batch->scissor_rows.size) {
      /* Row 0 is the batch default, used by records without an explicit
       * scissor index (the clear record).
       */
      powervr_vdm_pack_scissor(words, batch->fb->base.width,
                              batch->fb->base.height);
      if (!powervr_reserve(&batch->scissor_rows, sizeof(words)))
         return UINT32_MAX;
      util_dynarray_append_array(&batch->scissor_rows, uint32_t, words, 2);
   }

   /* util_dynarray sizes are bytes; a scissor row is two dwords. */
   index = batch->scissor_rows.size / (2 * sizeof(uint32_t));

   powervr_vdm_pack_scissor_box(words, box);

   /* Consecutive records often repeat one scissor. Reuse the last row, but
    * never drop row 0: it is the default for records without an index.
    */
   if (index) {
      const uint32_t *last =
         util_dynarray_element(&batch->scissor_rows, uint32_t, (index - 1) * 2);

      if (last[0] == words[0] && last[1] == words[1])
         return index - 1;
   }

   /* The PPP record references the row with a 16-bit index. */
   if (index > UINT16_MAX)
      return UINT32_MAX;

   if (!powervr_reserve(&batch->scissor_rows, sizeof(words)))
      return UINT32_MAX;
   util_dynarray_append_array(&batch->scissor_rows, uint32_t, words, 2);

   return index;
}

uint32_t powervr_batch_add_depth_bias(struct powervr_batch *batch,
                                      const struct powervr_depth_bias *bias)
{
   STATIC_ASSERT(sizeof(struct powervr_depth_bias) == 3 * sizeof(uint32_t));
   const unsigned index = util_dynarray_num_elements(&batch->depth_bias_rows,
                                                    struct powervr_depth_bias);

   if (index) {
      const struct powervr_depth_bias *last =
         util_dynarray_element(&batch->depth_bias_rows,
                              struct powervr_depth_bias, index - 1);
      if (!memcmp(last, bias, sizeof(*bias)))
         return index - 1;
   }

   /* The PPP record references the row with a 16-bit index. */
   if (index > UINT16_MAX)
      return UINT32_MAX;

   struct powervr_depth_bias *row =
      util_dynarray_grow(&batch->depth_bias_rows, struct powervr_depth_bias, 1);
   if (!row)
      return UINT32_MAX;

   *row = *bias;
   return index;
}

static uint32_t
powervr_zls_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_Z16_UNORM:
      return ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT;
   case PIPE_FORMAT_Z24X8_UNORM:
   case PIPE_FORMAT_Z24_UNORM_S8_UINT:
      return ROGUE_CR_ZLS_FORMAT_TYPE_24BITINT;
   case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
      return ROGUE_CR_ZLS_FORMAT_TYPE_F64Z;
   case PIPE_FORMAT_Z32_FLOAT:
   case PIPE_FORMAT_S8_UINT:
   default:
      return ROGUE_CR_ZLS_FORMAT_TYPE_F32Z;
   }
}

void
powervr_batch_note_raster(struct powervr_batch *batch,
                          const struct pipe_scissor_state *rect)
{
   struct pipe_scissor_state *bounds = &batch->raster_bounds;
   if (!bounds->maxx) {
      *bounds = *rect;
      return;
   }
   bounds->minx = MIN2(bounds->minx, rect->minx);
   bounds->miny = MIN2(bounds->miny, rect->miny);
   bounds->maxx = MAX2(bounds->maxx, rect->maxx);
   bounds->maxy = MAX2(bounds->maxy, rect->maxy);
}

void
powervr_batch_note_color(struct powervr_batch *batch,
                         uint32_t stores,
                         uint32_t overwrite)
{
   const uint32_t newly_stored = stores & ~batch->rt_defined_mask;

   batch->rt_load_mask |= newly_stored & ~overwrite;
   batch->rt_defined_mask |= stores;
   batch->rt_store_mask |= stores;
}

bool powervr_batch_clear(struct powervr_batch *batch,
                         const union pipe_color_union *color,
                         unsigned slot)
{
   if (batch->has_draws)
      return false;

   assert(batch->fb->nr_present == 1 && batch->fb->att[slot].present);
   const enum pipe_format format = batch->fb->att[slot].format;
   powervr_batch_cancel_discard(batch);
   batch->has_clear = true;
   batch->has_color_writes = true;
   batch->clear_dwords = powervr_clear_color_dwords(format);
   /* The sole attachment uses PIXOUT0 regardless of its Gallium slot. */
   powervr_batch_note_color(batch, BITFIELD_BIT(slot), BITFIELD_BIT(slot));
   powervr_get_hw_clear_color(format, color, batch->clear_color);

   return true;
}

/* USC output buffer packing for the PBE source. Mirrors the shared Vulkan
 * helper, based on the pipe format description.
 */
static bool
powervr_format_has_32bit_component(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   for (unsigned i = 0; i < 4; i++) {
      if (desc->channel[i].size >= 32)
         return true;
   }

   return false;
}

static uint32_t
powervr_pbe_source_format(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);
   const unsigned chan_0_width = desc->channel[0].size;

   if (powervr_format_has_32bit_component(format) ||
       util_format_is_pure_integer(format))
      return ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL;
   if (util_format_is_float(format))
      return ROGUE_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL;
   if (util_format_is_srgb(format))
      return ROGUE_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL;
   if (chan_0_width > 16)
      return ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL;
   if (chan_0_width > 8)
      return ROGUE_PBESTATE_SOURCE_FORMAT_F16_PER_CHANNEL;

   return ROGUE_PBESTATE_SOURCE_FORMAT_8_PER_CHANNEL;
}

static void
powervr_get_pbe_surf_params(const struct powervr_attachment *att,
                            const struct pipe_scissor_state *bounds,
                            struct pvr_rogue_pbe_surf_params *surf,
                            struct pvr_rogue_pbe_render_params *render,
                            unsigned mrt_index)
{
   const enum pipe_format format = powervr_fs_output_format(att->format);
   const struct util_format_description *desc =
      util_format_description(att->format);
   const bool is_srgb = util_format_is_srgb(att->format);

   *surf = (struct pvr_rogue_pbe_surf_params){
      .addr = att->addr.addr,
      .stride = att->pitch / util_format_get_blocksize(att->format),
      .width = att->phys_width,
      .height = att->phys_height,
      .depth = MAX2(att->phys_depth, 1),
      .swizzle = {
         desc->swizzle[0],
         desc->swizzle[1],
         desc->swizzle[2],
         att->is_x8 ? PIPE_SWIZZLE_1 : desc->swizzle[3],
      },
      .pbe_packmode = powervr_format_pbe_packmode(format),
      .source_format = powervr_pbe_source_format(format),
      .mem_layout = att->phys_depth
                       ? PVR_ROGUE_MEMLAYOUT_3DTWIDDLED
                       : att->twiddled ? PVR_ROGUE_MEMLAYOUT_TWIDDLED
                                       : PVR_ROGUE_MEMLAYOUT_LINEAR,
      .down_scale = 0,
      .nr_components = util_format_get_nr_components(att->format),
      .is_normalized = !util_format_is_pure_integer(att->format),
      .gamma = is_srgb ? PVR_ROGUE_PBE_GAMMA_ENABLED
                       : PVR_ROGUE_PBE_GAMMA_NONE,
   };

   *render = (struct pvr_rogue_pbe_render_params){
      .min_x_clip = bounds->minx,
      .max_x_clip = bounds->maxx - 1,
      .min_y_clip = bounds->miny,
      .max_y_clip = bounds->maxy - 1,
      .source_start = PVR_ROGUE_PBE_STARTPOS_BIT0,
      .slice = att->phys_depth ? att->first_layer : 0,
      .mrt_index = mrt_index,
      .z_only_render = false,
   };
}

/* Dwords of accumulated color the background clear program stores for a
 * format: the accumulator is four bytes per dword at most, and the program
 * always writes at least one dword.
 */
uint32_t powervr_clear_color_dwords(enum pipe_format format)
{
   return MAX2(DIV_ROUND_UP(powervr_pbe_accum_format_size(format),
                           sizeof(uint32_t)),
               1);
}

/* Set up the background tag for either a full clear or a load of the first
 * present render target. Both share the kick/texture-uniform/BGRND tail; the
 * USC program, constants record and shared-register minimum differ, and the
 * two keys stay distinct (bit 63 marks a clear program).
 */
/* Dense register plan for a sparse background load mask. Present attachments
 * consume accumulator dwords in order even when they are not loaded, so a
 * target's output register range is its prefix sum among present targets.
 */
unsigned
powervr_bg_load_plan(const struct powervr_attachment *atts,
                     unsigned nr_atts,
                     uint32_t load_mask,
                     struct pvr_rogue_bg_load_rt *rts,
                     unsigned max_rts)
{
   uint32_t reg = 0;
   unsigned count = 0;

   for (unsigned i = 0; i < nr_atts; i++) {
      const struct powervr_attachment *att = &atts[i];

      if (!att->present)
         continue;

      if ((load_mask & BITFIELD_BIT(i)) && count < max_rts) {
         rts[count] = (struct pvr_rogue_bg_load_rt){
            .format = powervr_fs_output_format(att->format),
            .reg = reg,
            .dwords = MAX2(powervr_pbe_accum_dwords(att->format), 1),
            .is_3d = att->phys_depth != 0,
         };
         count++;
      }

      reg += powervr_pbe_accum_dwords(att->format);
   }

   return count;
}

static bool
powervr_batch_setup_background(struct powervr_batch *batch,
                               uint32_t load_mask,
                               uint64_t bgnd_words[3])
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_framebuffer_state *fb = batch->fb;
   const bool load = load_mask != 0;
   struct pvr_rogue_bg_load_rt rts[PVR_MAX_COLOR_ATTACHMENTS];
   struct powervr_usc_info bg;
   struct powervr_pds_upload kick, tex;
   enum pipe_format format = PIPE_FORMAT_NONE;
   uint64_t constants_addr;
   uint32_t min_shareds, dwords = 0;
   unsigned load_count = 0;
   bool msaa = false;
   bool cacheable = false;
   uint64_t key = 0;
   pdsc_program *p;

   if (load) {
      const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
      const struct pipe_sampler_state templ = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
         .max_lod = 0.0f,
      };
      struct powervr_sampler_state sampler = { 0 };
      struct powervr_pool_alloc const_alloc;
      unsigned count = 0;
      uint32_t *constants;
      void *map;

      powervr_pack_sampler(&sampler, &templ);

      /* Dense list of the sparse load mask, in attachment order. */
      {
         uint32_t mask = load_mask;

         for (unsigned i = 0; i < fb->nr_atts; i++) {
            if (!fb->base.cbufs[i].texture)
               mask &= ~BITFIELD_BIT(i);
         }

         count = powervr_bg_load_plan(fb->att, fb->nr_atts, mask, rts,
                                      ARRAY_SIZE(rts));
      }

      if (!count || count > PVR_MAX_COLOR_ATTACHMENTS)
         return false;

      load_count = count;

      map = powervr_batch_upload(batch,
                                 &screen->general_pool,
                                 28 * count * sizeof(uint32_t),
                                 16,
                                 &const_alloc);
      if (!map)
         return false;

      constants = map;

      unsigned slot = 0;

      for (unsigned i = 0; i < fb->nr_atts; i++) {
         const struct powervr_attachment *att = &fb->att[i];
         struct powervr_sampler_view view = { 0 };
         struct pipe_resource *texture;

         if (!att->present)
            continue;

         if (!(load_mask & BITFIELD_BIT(i)) ||
             !fb->base.cbufs[i].texture) {
            continue;
         }

         if (slot >= count)
            break;

         texture = fb->base.cbufs[i].texture;

         {
            const struct pipe_sampler_view view_templ = {
               .format = att->format,
               .target = texture->target,
               .swizzle_r = PIPE_SWIZZLE_X,
               .swizzle_g = PIPE_SWIZZLE_Y,
               .swizzle_b = PIPE_SWIZZLE_Z,
               .swizzle_a = PIPE_SWIZZLE_W,
               .u.tex = {
                  .first_level = att->level,
                  .last_level = att->level,
                  .first_layer = att->first_layer,
                  .last_layer = att->first_layer,
               },
            };

            if (!powervr_pack_image_view(&view, texture, &view_templ, dev_info))
               return false;
         }

         /* Sample cube attachments as ordinary 2D faces, even face zero. */
         if (texture->target == PIPE_TEXTURE_CUBE ||
             texture->target == PIPE_TEXTURE_CUBE_ARRAY)
            memcpy(view.words, view.face_words, sizeof(view.words));

         /* Keep the mip-chain base for a 3D sample; select Z in the USC. */
         if (att->phys_depth) {
            view.meta[PCO_IMAGE_META_Z_SLICE] = fui((float)att->first_layer);
         } else if (att->first_layer && texture->target != PIPE_TEXTURE_2D_ARRAY) {
            const uint64_t layer_offset =
               (uint64_t)att->first_layer * att->layer_size;
            uint32_t w1[2];

            memcpy(w1, &view.words[1], sizeof(w1));
            if (att->twiddled) {
               struct ROGUE_TEXSTATE_IMAGE_WORD1 word1;

               ROGUE_TEXSTATE_IMAGE_WORD1_unpack(w1, &word1);
               word1.texaddr = PVR_DEV_ADDR_OFFSET(word1.texaddr, layer_offset);
               ROGUE_TEXSTATE_IMAGE_WORD1_pack(w1, &word1);
            } else {
               struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;

               ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(w1, &word1);
               word1.texaddr = PVR_DEV_ADDR_OFFSET(word1.texaddr, layer_offset);
               ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(w1, &word1);
            }
            memcpy(&view.words[1], w1, sizeof(w1));
         }

         powervr_fill_image_record(&constants[28 * slot], &view);
         powervr_fill_sampler_record(&constants[28 * slot + 12], &sampler);
         slot++;
      }

      constants_addr = const_alloc.dev_addr.addr;
      min_shareds = 28 * count;
      msaa = MAX2(fb->base.samples, 1) > 1;

      /* Only the single reg-0 load keeps the existing cache key; anything
       * else is generated privately to avoid a truncated key. */
      if (count == 1 && rts[0].reg == 0) {
         cacheable = true;
         format = powervr_fs_output_format(rts[0].format);
         dwords = rts[0].dwords;
         /* Bit 63 is clear for load programs. Bits 31 and 30 mark the
          * multisample and 3D variants; Z is not part of the key.
          */
         key = ((uint64_t)format << 32) |
               (msaa ? BITFIELD_BIT(31) : 0) |
               (rts[0].is_3d ? BITFIELD_BIT(30) : 0) | dwords;
      }
   } else {
      struct powervr_pool_alloc color_alloc;
      uint32_t *color;
      void *map;

      map = powervr_batch_upload(batch,
                                 &screen->general_pool,
                                 sizeof(batch->clear_color),
                                 64,
                                 &color_alloc);
      if (!map)
         return false;

      color = map;
      memcpy(color, batch->clear_color, sizeof(batch->clear_color));
      constants_addr = color_alloc.dev_addr.addr;
      /* Also supplies a valid initial tag when an explicit first MRT
       * clear defines every stored target. This placeholder is overwritten.
       */
      dwords = MAX2(batch->clear_dwords, 1);
      min_shareds = dwords;
      /* Bit 63 separates clear programs from load programs. */
      key = BITFIELD64_BIT(63) | dwords;
      cacheable = true;
   }

   if (cacheable &&
       powervr_usc_cache_get(batch, POWERVR_USC_CACHE_BG, key, &bg)) {
      /* cached */
   } else {
      struct pvr_rogue_usc_binary usc;
      bool ok = load
                   ? pvr_rogue_uscgen_background_load_multi(screen->pco, rts,
                                                           load_count, msaa,
                                                           &usc)
                   : pvr_rogue_uscgen_background_clear(screen->pco, dwords,
                                                      &usc);
      if (!ok)
         return false;

      ok = cacheable
              ? powervr_usc_cache_use(batch, POWERVR_USC_CACHE_BG, key, &usc,
                                      &bg)
              : powervr_usc_cache_fallback(batch, &usc, &bg);
      ralloc_free(usc.shader);
      if (!ok)
         return false;
   }

   if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_KICK, 0, 32,
                                   &kick, &p))
      return false;

   struct pdsc_doutu_src0 doutu = {
      .exe_off = bg.code.dev_addr.addr + (load ? bg.entry_offset : 0),
      .temps = bg.temps,
      .sample_rate = msaa ? PDSC_DOUTU_SAMPLE_RATE_FULL
                          : PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      .dual_phase = bg.dual_phase,
   };
   pdsc_patch_kick_usc(p, &doutu, kick.map);

   if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_TEXTURE_UNIFORM,
                                   0, 0, &tex, &p))
      return false;

   struct pdsc_texture_uniform_arguments args = {
      .buffer_addr = constants_addr,
      .buffer_start = 0,
      .buffer_count = min_shareds,
   };
   pdsc_patch_texture_uniform(p, &args, tex.map);

   uint32_t *words = (uint32_t *)bgnd_words;
   struct powervr_packet_cursor dst = { words, words + 6 };
   POWERVR_EMIT (&dst, CR_PDS_BGRND0_BASE, value) {
      value.shader_addr = PVR_DEV_ADDR(kick.data_offset);
      value.texunicode_addr = PVR_DEV_ADDR(tex.code_offset);
   }

   POWERVR_EMIT (&dst, CR_PDS_BGRND1_BASE, value) {
      value.texturedata_addr = PVR_DEV_ADDR(tex.data_offset);
   }

   /* The clear program reads one dword from common register 0, but PCO does
    * not account for the preamble load in common.shareds.
    */
   const uint32_t shareds = MAX2(bg.shareds, min_shareds);

   POWERVR_EMIT (&dst, CR_PDS_BGRND3_SIZEINFO, value) {
      value.usc_sharedsize =
         DIV_ROUND_UP(shareds,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);
      value.pds_texturestatesize = DIV_ROUND_UP(
         tex.data_size,
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE);
      value.pds_tempsize = DIV_ROUND_UP(
         MAX2(bg.temps, 1),
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }

   return true;
}


/* ---------------------------------------------------------------------- */
/* Shared USC program cache                                               */
/* ---------------------------------------------------------------------- */

void
powervr_usc_cache_init(struct powervr_screen *screen)
{
   struct powervr_usc_cache *cache = &screen->usc_cache;

   simple_mtx_init(&cache->lock, mtx_plain);
   cache->enabled[POWERVR_USC_CACHE_BG] =
      debug_get_bool_option("POWERVR_BG_CACHE", true);
   cache->enabled[POWERVR_USC_CACHE_EOT] =
      debug_get_bool_option("POWERVR_EOT_CACHE", true);
   cache->clock = 0;
   memset(cache->entries, 0, sizeof(cache->entries));
}

void
powervr_usc_cache_fini(struct powervr_screen *screen)
{
   struct powervr_usc_cache *cache = &screen->usc_cache;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      struct powervr_usc_cache_entry *entry = &cache->entries[i];

      if (!entry->valid)
         continue;

      assert(!entry->pins);
      powervr_pool_alloc_unref(&entry->code);
      entry->valid = false;
   }

   simple_mtx_destroy(&cache->lock);
}

unsigned
powervr_usc_cache_find(const struct powervr_usc_cache *cache,
                       enum powervr_usc_cache_space space,
                       uint64_t key)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      const struct powervr_usc_cache_entry *entry = &cache->entries[i];

      if (entry->valid && entry->space == space && entry->key == key)
         return i;
   }

   return POWERVR_USC_CACHE_SLOTS;
}

/* An empty slot first, otherwise the least recently used unpinned entry. A
 * pinned entry may still be executed by a queued batch, so it can neither be
 * evicted nor reused.
 */
unsigned
powervr_usc_cache_victim(const struct powervr_usc_cache *cache)
{
   unsigned victim = POWERVR_USC_CACHE_SLOTS;
   uint64_t oldest = UINT64_MAX;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      const struct powervr_usc_cache_entry *entry = &cache->entries[i];

      if (entry->pins)
         continue;

      if (!entry->valid)
         return i;

      if (entry->last_used < oldest) {
         oldest = entry->last_used;
         victim = i;
      }
   }

   return victim;
}

/* One pin per batch and slot: the batch's PDS may reference the program until
 * the batch completes, and a second draw in the same batch does not add a
 * second reason to keep it. The pin alone keeps the entry, and the screen
 * owns the cache, so the code cannot go away under a queued batch.
 */
static void
powervr_usc_cache_pin(struct powervr_batch *batch,
                      struct powervr_usc_cache_entry *entry,
                      unsigned slot,
                      struct powervr_usc_info *info)
{
   if (!(batch->usc_cache_slots & BITFIELD_BIT(slot))) {
      batch->usc_cache_slots |= BITFIELD_BIT(slot);
      entry->pins++;
   }

   *info = (struct powervr_usc_info){
      .code = entry->code,
      .temps = entry->temps,
      .shareds = entry->shareds,
      .entry_offset = entry->entry_offset,
      .dual_phase = entry->dual_phase,
   };
}

static bool
powervr_usc_cache_get(struct powervr_batch *batch,
                      enum powervr_usc_cache_space space,
                      uint64_t key,
                      struct powervr_usc_info *info)
{
   struct powervr_usc_cache *cache = &batch->ctx->screen->usc_cache;
   bool hit = false;

   if (!cache->enabled[space])
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_usc_cache_find(cache, space, key);
   if (slot < POWERVR_USC_CACHE_SLOTS) {
      struct powervr_usc_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_usc_cache_pin(batch, entry, slot, info);
      hit = true;
   }

   simple_mtx_unlock(&cache->lock);

   return hit;
}

/* Insert a freshly generated program. Returns false when the cache is
 * disabled or every slot is pinned; the caller then uses a private upload.
 * The program was compiled before this call, outside the lock, and the lookup
 * is repeated in case another context published the same key meanwhile.
 */
static bool
powervr_usc_cache_add(struct powervr_batch *batch,
                      enum powervr_usc_cache_space space,
                      uint64_t key,
                      const struct pvr_rogue_usc_binary *usc,
                      struct powervr_usc_info *info)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_usc_cache *cache = &screen->usc_cache;
   struct powervr_pool_alloc evicted = { 0 };
   bool stored = false;

   if (!cache->enabled[space])
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_usc_cache_find(cache, space, key);
   if (slot < POWERVR_USC_CACHE_SLOTS) {
      struct powervr_usc_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_usc_cache_pin(batch, entry, slot, info);
      stored = true;
      goto unlock;
   }

   slot = powervr_usc_cache_victim(cache);
   if (slot == POWERVR_USC_CACHE_SLOTS)
      goto unlock;

   struct powervr_usc_cache_entry *entry = &cache->entries[slot];

   if (entry->valid) {
      /* Drop the old program only after unlocking; the pool lock is taken
       * inside powervr_pool_alloc_unref().
       */
      evicted = entry->code;
      entry->valid = false;
   }

   if (powervr_pool_upload_usc(&screen->usc_pool,
                              usc->code,
                              usc->code_size_B,
                              &entry->code)) {
      entry->key = key;
      entry->space = space;
      entry->temps = usc->temps;
      entry->shareds = usc->shareds;
      entry->entry_offset = usc->entry_offset;
      entry->dual_phase = usc->dual_phase;
      entry->valid = true;
      entry->last_used = ++cache->clock;
      powervr_usc_cache_pin(batch, entry, slot, info);
      stored = true;
   }

unlock:
   simple_mtx_unlock(&cache->lock);

   if (evicted.block)
      powervr_pool_alloc_unref(&evicted);

   return stored;
}

/* Private upload for a program that cannot be canonicalized (multi-emit EOT)
 * or when every cache slot is pinned.
 */
static bool
powervr_usc_cache_fallback(struct powervr_batch *batch,
                           const struct pvr_rogue_usc_binary *usc,
                           struct powervr_usc_info *info)
{
   struct powervr_pool_alloc alloc;
   void *map = powervr_batch_upload(batch,
                                   &batch->ctx->screen->usc_pool,
                                   usc->code_size_B + 32,
                                   64,
                                   &alloc);
   if (!map)
      return false;

   memcpy(map, usc->code, usc->code_size_B);
   memset((uint8_t *)map + usc->code_size_B, 0, 32);

   *info = (struct powervr_usc_info){
      .code = alloc,
      .temps = usc->temps,
      .shareds = usc->shareds,
      .entry_offset = usc->entry_offset,
      .dual_phase = usc->dual_phase,
   };

   return true;
}

/* Cache hit, publish, or private fallback under pool pressure. */
static bool
powervr_usc_cache_use(struct powervr_batch *batch,
                      enum powervr_usc_cache_space space,
                      uint64_t key,
                      const struct pvr_rogue_usc_binary *usc,
                      struct powervr_usc_info *info)
{
   return powervr_usc_cache_add(batch, space, key, usc, info) ||
          powervr_usc_cache_fallback(batch, usc, info);
}

static bool
powervr_batch_setup_eot(struct powervr_batch *batch,
                        const uint32_t *state_words,
                        unsigned emit_count,
                        uint32_t *eot_pds_data_offset_out)
{
   struct powervr_screen *screen = batch->ctx->screen;
   /* The single-emit EOT key is the exact ordered pair of PBE state words;
    * the emit count is part of the identity. A multi-emit program would need
    * all 2*emit_count words in the key, so it is generated privately instead.
    */
   const bool cacheable = emit_count == 1;
   const uint64_t key =
      cacheable ? state_words[0] | ((uint64_t)state_words[1] << 32) : 0;
   struct powervr_usc_info eot_code;
   struct powervr_pds_upload upl;
   pdsc_program *p;

   if (!cacheable ||
       !powervr_usc_cache_get(batch, POWERVR_USC_CACHE_EOT, key, &eot_code)) {
      struct pvr_rogue_usc_binary eot;
      bool ok;

      if (!pvr_rogue_uscgen_eot_multi(screen->pco, state_words, emit_count,
                                      &eot))
         return false;

      ok = cacheable
              ? powervr_usc_cache_use(batch, POWERVR_USC_CACHE_EOT, key,
                                      &eot, &eot_code)
              : powervr_usc_cache_fallback(batch, &eot, &eot_code);
      ralloc_free(eot.shader);

      if (!ok)
         return false;
   }

   if (!powervr_batch_pds_template(batch, POWERVR_PDS_TEMPLATE_PIXEL_EVENT_EOR, 0,
                                   0, &upl, &p))
      return false;

   pdsc_patch_pixel_event(p,
                          eot_code.temps,
                          eot_code.code.dev_addr.addr,
                          0,
                          NULL,
                          upl.map);

   *eot_pds_data_offset_out = upl.data_offset;

   return true;
}

/* Temporary A/B switch for the tablet: restore full-target processing. */
bool
powervr_full_target(void)
{
   return debug_get_bool_option("POWERVR_FULL_TARGET", false);
}

static bool
powervr_batch_can_skip_empty_tiles(const struct powervr_batch *batch)
{
   const struct powervr_framebuffer_state *fb = batch->fb;
   if (powervr_full_target() ||
       batch->has_clear || batch->non_pbe_write || fb->has_zs ||
       fb->base.samples > 1 || fb->nr_present != 1 ||
       !batch->rt_load_mask || !batch->raster_bounds.maxx)
      return false;

   const unsigned slot = ffs(batch->rt_load_mask) - 1;
   const enum pipe_format format = powervr_fs_output_format(fb->att[slot].format);
   return fb->base.cbufs[slot].texture->target == PIPE_TEXTURE_2D &&
          (format == PIPE_FORMAT_R8G8B8A8_UNORM ||
           format == PIPE_FORMAT_B8G8R8A8_UNORM);
}

static bool
powervr_batch_overlap_safe(const struct powervr_batch *batch)
{
   const struct powervr_context *ctx = batch->ctx;
   if (!ctx->screen->geom_frag_overlap || !ctx->timeline ||
       !batch->has_draws || batch->non_pbe_write ||
       powervr_query_batch_has_visibility(batch) ||
       ctx->query.render_cond_query || powervr_xfb_query_active(batch->ctx))
      return false;

   util_dynarray_foreach (&batch->variants, struct powervr_variant *, variant) {
      const pco_data *vs = &(*variant)->vs_data, *fs = &(*variant)->fs_data;
      if (vs->common.scratch || fs->common.scratch ||
          vs->common.spilled_temps || fs->common.spilled_temps)
         return false;
   }
   return true;
}

static bool
powervr_discard_private(struct pipe_resource *pres)
{
   return !(pres->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT |
                         PIPE_BIND_DISPLAY_TARGET)) &&
          !pvr_drm_bo_is_shared(powervr_resource(pres)->bo);
}

void
powervr_invalidate_resource(struct pipe_context *pctx,
                            struct pipe_resource *pres)
{
   struct powervr_batch *batch = powervr_context(pctx)->recording;

   /* No buffer/range renaming and no resource-wide validity bit: this only
    * annotates an unsubmitted pass on the exact single-subresource texture.
    * Keep all MSAA backing (potential resolve sources).
    */
   if (!batch || pres->target != PIPE_TEXTURE_2D || pres->last_level ||
       pres->array_size != 1 || pres->depth0 != 1 || pres->nr_samples > 1 ||
       !powervr_discard_private(pres))
      return;

   const struct powervr_framebuffer_state *fb = batch->fb;
   if (fb->base.samples > 1)
      return;

   for (unsigned i = 0; i < fb->nr_atts; ++i) {
      if (fb->base.cbufs[i].texture == pres)
         batch->rt_discard_mask |= BITFIELD_BIT(i);
   }
   if (fb->has_zs && fb->base.zsbuf.texture == pres)
      batch->discard_zs = true;
}

/* Called under the same lock used to mark a BO for FD export. Retain the
 * unchanged stream as a fallback if export won the race with submit.
 */
static bool
powervr_batch_discard_still_private(const struct powervr_batch *batch)
{
   u_foreach_bit (i, batch->rt_discard_mask) {
      if (!powervr_discard_private(batch->fb->base.cbufs[i].texture))
         return false;
   }

   return !batch->discard_zs ||
          powervr_discard_private(batch->fb->base.zsbuf.texture);
}

/* Poll fallback for kernels without fence ioctls, or if we cannot allocate
 * a sync file. POLLIN waits for writers; POLLOUT includes readers as well.
 * Return 1 to retry the whole snapshot if we had to drop writer_lock.
 */
static int
powervr_poll_wait(struct powervr_screen *screen, int fd, short events,
                  int64_t *deadline)
{
   struct pollfd pfd = { .fd = fd, .events = events };
   int ret = poll(&pfd, 1, 0);
   if (ret > 0)
      return !(pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) &&
             (pfd.revents & events) ? 0 : -EIO;
   if (ret < 0 && errno != EINTR && errno != EAGAIN)
      return -errno;

   if (!*deadline)
      *deadline = os_time_get_nano() + POWERVR_SHARED_FALLBACK_NS;

   simple_mtx_unlock(&screen->writer_lock);
   do {
      const int64_t remaining = *deadline - os_time_get_nano();
      ret = remaining > 0 ? poll(&pfd, 1, DIV_ROUND_UP(remaining, 1000000)) : 0;
   } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
   simple_mtx_lock(&screen->writer_lock);

   if (!ret)
      return -ETIMEDOUT;
   return ret > 0 && !(pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) &&
          (pfd.revents & events) ? 1 : -EIO;
}

static int
powervr_shared_waits(struct powervr_screen *screen,
                      const struct powervr_batch *batch,
                      int drm_fd, uint32_t *handle)
{
   bool poll_only = false;
   int64_t deadline = 0;

   for (;;) {
      int merged = -1, ret = 0;

      if (p_atomic_read(&screen->submit_unproven))
         return -EIO;
      if (deadline && os_time_get_nano() >= deadline)
         return -ETIMEDOUT;

      util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
         if (!pvr_drm_bo_is_shared(ref->bo))
            continue;

         /* Only on publication failure, cover accepted work that the
          * reservation might still be missing. Wait without the lock.
          */
         struct pipe_fence_handle *pending = screen->num_unpublished ?
            powervr_unpublished_fence(screen, ref->bo, ref->write) : NULL;
         if (unlikely(pending)) {
            struct pipe_screen *pscreen = &screen->base;
            struct pipe_fence_handle *wait = NULL;
            pscreen->fence_reference(pscreen, &wait, pending);
            if (!deadline)
               deadline = os_time_get_nano() + POWERVR_SHARED_FALLBACK_NS;
            if (merged >= 0) {
               close(merged);
               merged = -1;
            }
            simple_mtx_unlock(&screen->writer_lock);
            const int64_t remaining = deadline - os_time_get_nano();
            bool ok = remaining > 0 && powervr_fence_wait(wait, remaining,
                                                          POWERVR_WAIT_PUBLISH);
            pscreen->fence_reference(pscreen, &wait, NULL);
            simple_mtx_lock(&screen->writer_lock);
            ret = ok ? 1 : -EIO;
            goto finish;
         }

         int bo_fd;
         ret = pvr_drm_bo_export(ref->bo, &bo_fd);
         if (ret) {
            /* Free the accumulated sync-file FD and retry using only one
             * transient fd at a time. If PRIME itself still fails, reject.
             */
            if (merged >= 0 && (ret == -EMFILE || ret == -ENFILE)) {
               poll_only = true;
               ret = 1;
            }
            goto finish;
         }

         if (poll_only) {
            ret = powervr_poll_wait(screen, bo_fd, ref->write ? POLLOUT : POLLIN,
                                    &deadline);
         } else {
            struct dma_buf_export_sync_file export = {
               .flags = ref->write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ,
               .fd = -1,
            };
            if (drmIoctl(bo_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &export)) {
               ret = -errno;
               /* These are valid flags on a PRIME fd. Even if this kernel
                * rejects the ioctl with EINVAL, proceed only after polling
                * the reservation, never by assuming it was empty.
                */
               if (ret == -ENOTTY || ret == -EOPNOTSUPP || ret == -EINVAL ||
                   ret == -ENOMEM || ret == -EMFILE || ret == -ENFILE) {
                  poll_only = true;
                  ret = 1;
               }
            } else if (merged < 0) {
               merged = export.fd;
            } else {
               if (sync_accumulate("powervr", &merged, export.fd)) {
                  poll_only = true;
                  ret = 1;
               }
               close(export.fd);
            }
         }
         close(bo_fd);
         if (ret)
            break;
      }

      if (!ret && merged >= 0) {
         if (drmSyncobjCreate(drm_fd, 0, handle) ||
             drmSyncobjImportSyncFile(drm_fd, *handle, merged)) {
            if (*handle)
               drmSyncobjDestroy(drm_fd, *handle);
            *handle = 0;
            poll_only = true;
            ret = 1;
         }
      }
finish:
      if (merged >= 0)
         close(merged);
      if (ret <= 0)
         return ret;
   }
}

enum powervr_submit_result
powervr_submit_batch(struct powervr_context *ctx,
                     struct powervr_batch *batch,
                     const struct powervr_submit_payload *payload)
{
   struct powervr_screen *screen = ctx->screen;
   const bool render = payload->engine == POWERVR_SUBMIT_RENDER;
   struct pvr_drm_ctx *drm_ctx = render ? ctx->job.ctx : ctx->compute.ctx;
   struct pvr_drm_point implicit = { 0 };
   struct pvr_drm_point waits[2 + POWERVR_MAX_PENDING_WAITS];
   bool uncertain = false;
   int fd = pvr_drm_fd(screen->drm);

   simple_mtx_lock(&screen->writer_lock);
   int ret = powervr_shared_waits(screen, batch, fd, &implicit.handle);
   if (ret) {
      /* Gallium flush can be void. Do not lose recording work and let a
       * later flush/export claim that it completed successfully.
       */
      powervr_context_mark_sync_failed(ctx);
   } else {
      struct pvr_drm_syncs syncs = render ? payload->render->geom_syncs :
                                          *payload->cdm_syncs;
      if (implicit.handle) {
         assert(syncs.wait_count < ARRAY_SIZE(waits));
         if (syncs.wait_count)
            memcpy(waits, syncs.waits, syncs.wait_count * sizeof(waits[0]));
         waits[syncs.wait_count++] = implicit;
         syncs.waits = waits;
      }
      if (render) {
         struct pvr_drm_render_submit submit = *payload->render;
         /* Readiness fallback may have dropped the lock and let an export
          * win. Check immediately before submit, not before acquisition.
          */
         if (submit.frag.bytes != submit.pr.bytes &&
             !powervr_batch_discard_still_private(batch))
            submit.frag = submit.pr;
         submit.geom_syncs = syncs;
         ret = pvr_drm_render_submit_checked(drm_ctx, &submit, &uncertain);
      } else {
         ret = pvr_drm_submit_checked(drm_ctx, payload->cdm, &syncs, &uncertain);
      }
   }
   /* Any jobs that made it into the kernel own their fence references.
    * There is no userspace handle lookup after the ioctl returns.
    */
   if (implicit.handle)
      drmSyncobjDestroy(fd, implicit.handle);
   if (ret) {
      if (uncertain)
         powervr_context_quarantine(ctx, batch);
      simple_mtx_unlock(&screen->writer_lock);
      mesa_loge("powervr: %s submit failed (%d), unproven=%d",
                render ? "render" : "compute", ret, uncertain);
      return uncertain ? POWERVR_SUBMIT_UNCERTAIN : POWERVR_SUBMIT_REJECTED;
   }

   list_addtail(&batch->access_link, &screen->accesses);
   batch->access_tracked = true;
   batch->unpublished = !powervr_publish_accesses(screen, batch, NULL);
   screen->num_unpublished += batch->unpublished;
   simple_mtx_unlock(&screen->writer_lock);

   if (unlikely(batch->unpublished)) {
      bool ok = powervr_fence_wait(batch->fence, POWERVR_SHARED_FALLBACK_NS,
                                    POWERVR_WAIT_PUBLISH);
      simple_mtx_lock(&screen->writer_lock);
      if (ok) {
         batch->unpublished = false;
         screen->num_unpublished--;
      } else {
         mesa_loge("powervr: unpublished access completion unproven");
         powervr_context_quarantine(ctx, batch);
      }
      simple_mtx_unlock(&screen->writer_lock);
      if (!ok)
         return POWERVR_SUBMIT_UNCERTAIN;
   }

   return POWERVR_SUBMIT_ACCEPTED;
}

static bool
powervr_batch_pbe(struct powervr_batch *batch,
                  const struct pvr_device_info *dev_info,
                  const struct pipe_scissor_state *bounds, uint32_t stores,
                  struct powervr_frag_params *frag, unsigned *pixel_width)
{
   uint32_t states[PVR_MAX_COLOR_ATTACHMENTS * ROGUE_NUM_PBESTATE_STATE_WORDS];
   const unsigned max_src_regs =
      PVR_HAS_FEATURE(dev_info, eight_output_registers) ? 8 : 4;
   unsigned emit = 0, output_reg = 0;

   memset(frag->pbe_reg_words, 0, sizeof(frag->pbe_reg_words));
   for (unsigned i = 0; i < batch->fb->nr_atts; i++) {
      const struct powervr_attachment *att = &batch->fb->att[i];
      if (!att->present)
         continue;

      if ((stores & BITFIELD_BIT(i)) && emit < PVR_MAX_COLOR_ATTACHMENTS) {
         struct pvr_rogue_pbe_surf_params surf;
         struct pvr_rogue_pbe_render_params render;

         if (output_reg >= max_src_regs) {
            mesa_loge("powervr: color target %u starts at register %u, past "
                      "the %u-register PBE source window", i, output_reg,
                      max_src_regs);
            return false;
         }

         powervr_get_pbe_surf_params(att, bounds, &surf, &render, emit);
         render.source_start = PVR_ROGUE_PBE_STARTPOS_BIT0 + output_reg;
         render.z_only_render = !batch->has_color_writes;
         pvr_rogue_setup_pbe_state(dev_info, &surf, &render,
                                  &states[emit * ROGUE_NUM_PBESTATE_STATE_WORDS],
                                  frag->pbe_reg_words[emit]);
         emit++;
      }

      /* Dropping a PBE emit must not move any USC output register. */
      output_reg += powervr_pbe_accum_dwords(att->format);
   }

   if (!emit) {
      /* A render with no color stores still requires an end-of-tile event. */
      pvr_rogue_setup_pbe_empty_state(states);
      emit = 1;
   }

   *pixel_width = MAX2(output_reg, 2);
   return powervr_batch_setup_eot(batch, states, emit, &frag->eot_pds_data_offset);
}

bool
powervr_batch_submit(struct powervr_batch *batch)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct powervr_framebuffer_state *fb = batch->fb;
   struct pvr_drm_render_submit submit = { 0 };
   struct powervr_frag_params frag = {
      .pixel_event_data_dwords = screen->pixel_event_data_dwords,
   };
   unsigned pbe_pixel_width = 2;
   _Alignas(uint32_t) uint8_t final_stream[POWERVR_FRAG_STREAM_SIZE];
   struct powervr_pool_alloc vdm_alloc, terminate_alloc, scissor_alloc;
   uint32_t geom_stream[48];
   uint32_t geom_stream_len;
   uint32_t *scissor;
   uint8_t *frag_stream;
   uint32_t frag_stream_len;
   struct pvr_drm_point waits[1 + POWERVR_MAX_PENDING_WAITS];

   assert(fb && batch->rt && (batch->has_draws || batch->has_clear));

   struct pipe_scissor_state bounds = {
      .maxx = MAX2(fb->base.width, 1), .maxy = MAX2(fb->base.height, 1),
   };
   const struct pipe_scissor_state *raster = &batch->raster_bounds;
   const bool area_bounded = powervr_batch_can_skip_empty_tiles(batch);
   /* Pre-TERMINATE partial renders need a hardware preservation test before
    * clipping becomes the default.
    */
   const bool clipped = area_bounded &&
      debug_get_bool_option("POWERVR_REPAINT_CLIP", false) &&
      (raster->minx || raster->miny ||
       raster->maxx < bounds.maxx || raster->maxy < bounds.maxy);
   if (clipped)
      bounds = *raster;

   if (!powervr_batch_pbe(batch, dev_info, &bounds, batch->rt_store_mask,
                          &frag, &pbe_pixel_width))
      return false;

   if (fb->has_zs) {
      const struct powervr_attachment *zs = &fb->zs;
      const struct util_format_description *zs_desc =
         util_format_description(zs->format);
      const bool has_depth = util_format_has_depth(zs_desc);
      const bool has_stencil = util_format_has_stencil(zs_desc);

      uint32_t zls_tiles_x, zls_tiles_y;

      /* The ZLS backing extent depends on the sample count: multisample
       * modes expand the ISP tile X/Y by (1,2)/(2,2).
       */
      rogue_get_isp_num_tiles_xy(dev_info,
                                 MAX2(fb->base.samples, 1),
                                 align(zs->width, 32),
                                 align(zs->height, 32),
                                 &zls_tiles_x,
                                 &zls_tiles_y);

      frag.zls = (struct powervr_zls){
         .present = true,
         .has_depth = has_depth,
         .has_stencil = has_stencil,
         .x_extent = zls_tiles_x - 1,
         .y_extent = zls_tiles_y - 1,
         .zload_format = powervr_zls_format(zs->format),
         .zstore_format = powervr_zls_format(zs->format),
         .load_twiddled = zs->twiddled,
         .store_twiddled = zs->twiddled,
         .zload_addr = zs->addr,
         .sload_addr = zs->addr,
         /* Byte layer sizes, zero for an absent aspect. Packed depth/stencil
          * shares one layer size.
          */
         .zls_stride = has_depth ? (uint32_t)zs->layer_size : 0,
         .sls_stride = has_stencil ? (uint32_t)zs->layer_size : 0,
      };
      powervr_zls_plan(&frag.zls, batch->has_draws);
   }

   {
      /* util_dynarray sizes are bytes; a scissor row is two dwords. */
      const unsigned rows =
         batch->scissor_rows.size / (2 * sizeof(uint32_t));
      const unsigned upload_rows = MAX2(rows, 1);

      scissor = powervr_batch_upload(batch,
                                     &screen->general_pool,
                                     upload_rows * 2 * sizeof(uint32_t),
                                     64,
                                     &scissor_alloc);
      if (!scissor)
         return false;

      if (rows) {
         memcpy(scissor, batch->scissor_rows.data,
                rows * 2 * sizeof(uint32_t));
      } else {
         powervr_vdm_pack_scissor(scissor, fb->base.width, fb->base.height);
      }
      frag.scissor_addr = scissor_alloc.dev_addr;
   }

   if (batch->depth_bias_rows.size) {
      struct powervr_pool_alloc alloc;
      void *map = powervr_batch_upload(batch, &screen->general_pool,
                                      batch->depth_bias_rows.size,
                                      pvr_get_slc_cache_line_size(dev_info),
                                      &alloc);
      if (!map)
         return false;

      memcpy(map, batch->depth_bias_rows.data, batch->depth_bias_rows.size);
      frag.depth_bias_addr = alloc.dev_addr;
      frag.depth_bias_is_int =
         (PVR_HAS_ENHANCEMENT(dev_info, 42307) ||
          PVR_HAS_FEATURE(dev_info, dbias_int)) &&
         (frag.zls.zstore_format == ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT ||
          frag.zls.zstore_format == ROGUE_CR_ZLS_FORMAT_TYPE_24BITINT);
   }
   frag.border_table_addr = ctx->job.border.addr;
   frag.oclqry_addr = powervr_query_batch_has_visibility(batch)
                         ? powervr_query_vis_addr(ctx)
                         : PVR_DEV_ADDR_INVALID;
   frag.samples = MAX2(fb->base.samples, 1);

   const uint32_t initial_load = batch->has_clear ? 0 : batch->rt_load_mask;
   /* A color defined by an initial background clear can also contain
    * fragments by the time it is spilled. A resume must load that color,
    * not replay the clear. Pure background clears cannot exhaust the PB.
    */
   const bool pr_restore = batch->has_draws &&
      (batch->rt_store_mask & ~initial_load);
   if (batch->has_clear || initial_load || pr_restore) {
      if (!powervr_batch_setup_background(batch, initial_load, frag.bgnd_words))
         return false;

      frag.enable_bg_tag = true;
      /* In a load-only 2D color pass, an empty tile already contains the
       * right data in memory. This also applies when the conservative
       * viewport/scissor union is full-size: coverage can still be sparse.
       * Keep the background program for touched tiles (including in PR).
       */
      frag.process_empty_tiles =
         !(area_bounded &&
           debug_get_bool_option("POWERVR_SKIP_EMPTY_TILES", false));
   }
   if (pr_restore) {
      if (!powervr_batch_setup_background(batch, batch->rt_store_mask,
                                          frag.pr_bgnd_words))
         return false;
   } else {
      memcpy(frag.pr_bgnd_words, frag.bgnd_words, sizeof(frag.pr_bgnd_words));
   }
   frag.z_only_render = !batch->has_color_writes;

   pvr_rogue_calc_tiles_in_flight(dev_info,
                                   pvr_drm_runtime(screen->drm),
                                   frag.samples == 4
                                      ? ROGUE_CR_ISP_AA_MODE_TYPE_AA_4X
                                      : frag.samples == 2
                                           ? ROGUE_CR_ISP_AA_MODE_TYPE_AA_2X
                                           : ROGUE_CR_ISP_AA_MODE_TYPE_AA_NONE,
                                   pbe_pixel_width,
                                   false,
                                   0,
                                   &frag.isp_ctl_bits,
                                   &frag.pixel_ctl);

   /* Terminate PPP record. */
   {
      uint32_t *words = powervr_batch_upload(batch,
                                             &screen->general_pool,
                                             POWERVR_PPP_TERMINATE_WORDS * sizeof(uint32_t),
                                             4,
                                             &terminate_alloc);
      uint32_t count;

      if (!words)
         return false;

      /* GE8320 uses 16x16 tiles. PPP bounds are inclusive tile indices;
       * PBE above uses inclusive pixels, including on a pre-terminate PR.
       */
      count = powervr_ppp_pack_terminate_pixels(words, bounds.minx,
                                               bounds.miny, bounds.maxx,
                                               bounds.maxy);
      assert(count == POWERVR_PPP_TERMINATE_WORDS);

      powervr_vdm_emit_ppp(&batch->vdm, terminate_alloc.dev_addr, count);
      powervr_vdm_emit_terminate(&batch->vdm);
   }

   /* Upload the VDM control stream. The final STREAM_TERMINATE must not sit
    * in the last ROGUE_VDMCTRL_GUARD_SIZE_DEFAULT bytes of mapped storage:
    * reserve and zero a guard tail after the recorded words.
    */
   {
      const uint64_t vdm_bytes =
         batch->vdm.size + ROGUE_VDMCTRL_GUARD_SIZE_DEFAULT;
      uint32_t *map;

      map = powervr_batch_upload(batch,
                                  &screen->general_pool,
                                  vdm_bytes,
                                  4,
                                  &vdm_alloc);
      if (!map)
         return false;

      memcpy(map, batch->vdm.data, batch->vdm.size);
      memset((uint8_t *)map + batch->vdm.size, 0,
             ROGUE_VDMCTRL_GUARD_SIZE_DEFAULT);
   }

   pvr_rogue_geom_state_stream_init(dev_info,
                                    &(struct pvr_rogue_geom_state_params){
                                       .ctrl_stream_addr = vdm_alloc.dev_addr,
                                       .border_colour_table_addr =
                                          ctx->job.border.addr,
                                       .rgn_headers_stride = batch->rt->rgn_stride,
                                       .geometry_terminate = true,
                                       .force_new_state =
                                          PVR_HAS_QUIRK(dev_info, 52942),
                                       .max_shared_registers = batch->max_shared_regs,
                                       .view_index = 0,
                                    },
                                    (uint8_t *)geom_stream,
                                    sizeof(geom_stream),
                                    &geom_stream_len);

   /* Geometry extension header. */
   pvr_rogue_geom_state_stream_ext_init(dev_info,
                                        (uint8_t *)geom_stream,
                                        sizeof(geom_stream),
                                        &geom_stream_len);

   /* Fragment stream. */
   {
      uint8_t *frag_map;

      struct powervr_pool_alloc frag_alloc;

      frag_map = powervr_batch_upload(batch,
                                       &screen->general_pool,
                                       POWERVR_FRAG_STREAM_SIZE,
                                       64,
                                       &frag_alloc);
      if (!frag_map)
         return false;

      frag_stream_len = powervr_vdm_pack_frag_stream(frag_map, &frag, dev_info);
      frag_stream = frag_map;
   }

   const uint32_t discard_color = batch->rt_store_mask & batch->rt_discard_mask;
   const bool discard_zs = batch->discard_zs &&
      (frag.zls.zstore || frag.zls.sstore);
   bool final_discard = (discard_color || discard_zs) &&
      !batch->non_pbe_write && !batch->was_predicated &&
      !powervr_query_batch_has_visibility(batch) &&
      !ctx->query.render_cond_query && !powervr_xfb_query_active(ctx);
   if (final_discard && discard_color) {
      /* Optional EOT allocation must not fail the whole render. The full
       * stream is already packed and can be reused for both jobs.
       */
      final_discard = powervr_batch_pbe(batch, dev_info, &bounds,
                                       batch->rt_store_mask & ~discard_color,
                                       &frag, &pbe_pixel_width);
   }
   if (final_discard) {
      /* PR keeps the full store and both original BG programs. */
      if (discard_zs)
         frag.zls.zstore = frag.zls.sstore = false;

      const unsigned len = powervr_vdm_pack_frag_stream(final_stream, &frag, dev_info);
      assert(len == frag_stream_len);
      (void)len;
   }

   batch->fence = powervr_fence_create(ctx, false);
   if (!batch->fence)
      return false;

   submit.hwrt = batch->rt->hwrt;
   submit.data_index = batch->rt_data_index;
   submit.geom = (struct pvr_drm_stream){
      .bytes = geom_stream,
      .size_B = geom_stream_len,
      .flags = DRM_PVR_SUBMIT_JOB_GEOM_CMD_FIRST |
               DRM_PVR_SUBMIT_JOB_GEOM_CMD_LAST,
   };
   /* Pixel merging is only safe when every PBE emit targets one output and
    * fragments are opaque: the multi-emit EOT program of MRT3/4 writes
    * several targets from one pixel, blending reads the destination, and
    * multisample pixels carry per-sample coverage that a merge would
    * collapse. Keep merging for the plain single-RT opaque case; it is worth
    * a large part of the fill-rate score.
    */
   uint32_t frag_flags = 0;

   if (batch->has_blend ||
       batch->fb->nr_present > 1 ||
       MAX2(batch->fb->base.samples, 1) > 1)
      frag_flags |= DRM_PVR_SUBMIT_JOB_FRAG_CMD_DISABLE_PIXELMERGE;

   if (powervr_query_batch_has_visibility(batch))
      frag_flags |= DRM_PVR_SUBMIT_JOB_FRAG_CMD_GET_VIS_RESULTS;

   submit.pr = (struct pvr_drm_stream){
      .bytes = frag_stream,
      .size_B = frag_stream_len,
      .flags = frag_flags,
   };
   submit.frag = submit.pr;
   if (final_discard)
      submit.frag.bytes = final_stream;

   const struct powervr_fence *completion = (const struct powervr_fence *)batch->fence;
   submit.geom_syncs.waits = waits;
   batch->geom_overlap_safe = powervr_batch_overlap_safe(batch);
   submit.geom_syncs.wait_count = powervr_context_submit_waits(ctx, batch, waits);
   submit.frag_syncs.signals = &completion->point;
   submit.frag_syncs.signal_count = 1;

   const struct powervr_submit_payload payload = {
      .engine = POWERVR_SUBMIT_RENDER,
      .render = &submit,
   };

   if (powervr_submit_batch(ctx, batch, &payload) !=
       POWERVR_SUBMIT_ACCEPTED)
      return false;

   batch->rt->rt_data_index = (batch->rt_data_index + 1) % 2;

   /* The query segment owns the visibility slot until its result is read
    * (or discarded after completion), independently of batch retirement.
    */
   powervr_query_batch_submitted(ctx, batch);
   batch->vis_slot = UINT32_MAX;
   batch->vis_query = NULL;

   ctx->barrier_needs_wait |= batch->non_pbe_write;
   powervr_context_accept(ctx, batch);

   return true;
}
