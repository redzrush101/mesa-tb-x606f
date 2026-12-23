/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_batch.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <xf86drm.h>

#include "util/bitpack_helpers.h"
#include "util/bitscan.h"
#include "util/format/format_utils.h"
#include "util/half_float.h"
#include "util/hash_table.h"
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
#include "powervr_ppp.h"
#include "powervr_query.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_vdm.h"

#define POWERVR_PACK(dst, cmd, name)                                  \
   for (struct ROGUE_##cmd name = { ROGUE_##cmd##_header },           \
                           *_loop_terminate = &name;                  \
        __builtin_expect(_loop_terminate != NULL, 1);                 \
        ({                                                           \
           ROGUE_##cmd##_pack((dst), &name);                         \
           _loop_terminate = NULL;                                   \
        }))

struct powervr_bg_info {
   struct powervr_pool_alloc code;
   uint32_t temps;
   uint32_t shareds;
   uint32_t entry_offset;
   bool dual_phase;
};

static bool powervr_bg_cache_get(struct powervr_batch *batch,
                                 uint64_t key,
                                 struct powervr_bg_info *info);
static bool powervr_bg_cache_use(struct powervr_batch *batch,
                                 uint64_t key,
                                 const struct pvr_rogue_usc_binary *usc,
                                 struct powervr_bg_info *info);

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
         packed.u8[i] = color->ui[i];
      break;
   case PVR_PBE_ACCUM_FORMAT_SINT8:
      for (unsigned i = 0; i < 4; i++)
         packed.i8[i] = color->i[i];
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
         packed.u16[i] = color->ui[i];
      break;
   case PVR_PBE_ACCUM_FORMAT_SINT16:
      for (unsigned i = 0; i < 4; i++)
         packed.i16[i] = color->i[i];
      break;

   case PVR_PBE_ACCUM_FORMAT_U1010102: {
      uint32_t v[4];

      if (util_format_is_pure_integer(format)) {
         memcpy(v, color->ui, sizeof(v));
      } else {
         v[0] = _mesa_float_to_unorm(color->f[0], 10);
         v[1] = _mesa_float_to_unorm(color->f[1], 10);
         v[2] = _mesa_float_to_unorm(color->f[2], 10);
         v[3] = _mesa_float_to_unorm(color->f[3], 2);
      }

      uint32_t p = util_bitpack_uint(v[3] & BITSET_MASK(2), 30, 31);

      p |= util_bitpack_uint(v[0] & BITSET_MASK(10), 20, 29);
      p |= util_bitpack_uint(v[1] & BITSET_MASK(10), 10, 19);
      p |= util_bitpack_uint(v[2] & BITSET_MASK(10), 0, 9);
      packed.u32[0] = p;
      break;
   }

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

bool powervr_batch_add_upload(struct powervr_batch *batch,
                              const struct powervr_pool_alloc *alloc)
{
   util_dynarray_append(&batch->uploads, *alloc);
   return true;
}

/* The reference lists are shared with the transient CDM batch, which is not a
 * full render batch but still runs the common descriptor emitters.
 */
void
powervr_batch_refs_init(struct powervr_batch *batch)
{
   batch->resource_set = (struct powervr_batch_ref_set){ 0 };
   batch->bo_set = (struct powervr_batch_ref_set){ 0 };

   util_dynarray_init(&batch->uploads, NULL);
   util_dynarray_init(&batch->resources, NULL);
   util_dynarray_init(&batch->bos, NULL);
}

void
powervr_batch_refs_fini(struct powervr_batch *batch)
{
   util_dynarray_foreach (&batch->uploads, struct powervr_pool_alloc, alloc)
      powervr_pool_alloc_unref(alloc);
   util_dynarray_fini(&batch->uploads);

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

bool powervr_batch_add_resource(struct powervr_batch *batch,
                                struct pipe_resource *res)
{
   struct pipe_resource *ref = NULL;
   uintptr_t index;

   if (!res)
      return false;

   if (!powervr_batch_ref_set_add(&batch->resource_set, res, &index))
      return true;

   pipe_resource_reference(&ref, res);
   util_dynarray_append(&batch->resources, ref);

   /* A synchronized CPU map waits on the BOs of in-flight batches. A GPU
    * use registered only as a resource would leave the CPU free to rewrite
    * the storage while the GPU still reads it, so record the canonical BO
    * access as well.
    */
   return powervr_batch_add_bo(batch, powervr_resource(res)->bo, false);
}

bool powervr_batch_add_variant(struct powervr_batch *batch,
                               struct powervr_variant *variant)
{
   powervr_variant_ref(variant);
   util_dynarray_append(&batch->variants, variant);
   return true;
}

bool powervr_batch_add_bo(struct powervr_batch *batch,
                          struct pvr_drm_bo *bo,
                          bool write)
{
   uintptr_t index;

   if (!bo)
      return false;

   if (!powervr_batch_ref_set_add(&batch->bo_set, bo, &index)) {
      /* A hit still upgrades the access: a read followed by a write is a
       * write hazard.
       */
      util_dynarray_element(&batch->bos,
                            struct powervr_batch_bo_ref,
                            index)->write |= write;
      return true;
   }

   pvr_drm_bo_ref(bo);
   util_dynarray_append(&batch->bos,
                        ((struct powervr_batch_bo_ref){ .bo = bo,
                                                        .write = write }));
   return true;
}

void *
powervr_batch_upload(struct powervr_batch *batch,
                     struct powervr_pool *pool,
                     uint64_t size,
                     uint64_t alignment,
                     struct powervr_pool_alloc *alloc_out)
{
   struct powervr_pool_alloc alloc;

   if (!powervr_pool_alloc(pool, size, alignment, &alloc))
      return NULL;

   powervr_batch_add_upload(batch, &alloc);
   *alloc_out = alloc;

   return alloc.map;
}

bool powervr_batch_pds_upload(struct powervr_batch *batch,
                              pdsc_program *program,
                              uint32_t code_offset,
                              const void *data,
                              uint32_t data_size,
                              struct powervr_pds_upload *upload_out)
{
   if (!powervr_pool_upload_pds(&batch->ctx->screen->pds_pool,
                                program,
                                code_offset,
                                data,
                                data_size,
                                upload_out))
      return false;

   powervr_batch_add_upload(batch, &upload_out->alloc);

   return true;
}

bool powervr_pds_raw_layout(uint32_t data_size, uint32_t code_size,
                            struct powervr_pds_raw_layout *layout)
{
   const uint32_t alignment = 16;
   const uint32_t code_start = ALIGN_POT(data_size, alignment);
   const uint32_t code_aligned = ALIGN_POT(code_size, alignment);
   const uint32_t total = code_start + code_aligned;

   if (!total)
      return false;

   *layout = (struct powervr_pds_raw_layout){
      .code_start = code_start,
      .total_bytes = total,
      .data_dwords = code_start / sizeof(uint32_t),
      .code_dwords = code_size / sizeof(uint32_t),
   };

   return true;
}

bool powervr_batch_pds_raw_upload(struct powervr_batch *batch,
                                  const uint32_t *data,
                                  uint32_t data_size,
                                  const uint32_t *code,
                                  uint32_t code_size,
                                  struct powervr_pds_raw *raw_out)
{
   struct powervr_pds_raw_layout layout;
   pvr_dev_addr_t heap_base;
   struct powervr_pool_alloc alloc;
   uint8_t *map;

   if (!powervr_pds_raw_layout(data_size, code_size, &layout))
      return false;

   map = powervr_batch_upload(batch,
                              &batch->ctx->screen->pds_pool,
                              layout.total_bytes,
                              64,
                              &alloc);
   if (!map)
      return false;

   /* The size pass passes NULL for both sources: it only reserves space and
    * reports the offsets, and the caller writes the code in a later pass.
    */
   if (data && data_size)
      memcpy(map, data, data_size);
   if (code && code_size)
      memcpy(map + layout.code_start, code, code_size);

   heap_base = pvr_drm_heap_base_addr(
      pvr_drm_heap(batch->ctx->screen->drm, DRM_PVR_HEAP_PDS_CODE_DATA));

   *raw_out = (struct powervr_pds_raw){
      .alloc = alloc,
      .map = map,
      .data_offset = alloc.dev_addr.addr - heap_base.addr,
      .data_dwords = layout.data_dwords,
      .code_offset = code_size ? (alloc.dev_addr.addr + layout.code_start) -
                                    heap_base.addr
                              : 0,
      .code_dwords = layout.code_dwords,
   };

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
   batch->rt = ctx->fb->rt;
   powervr_dataset_ref(batch->rt);
   batch->rt_data_index = batch->rt->rt_data_index;

   util_dynarray_init(&batch->vdm, NULL);
   powervr_batch_refs_init(batch);
   util_dynarray_init(&batch->variants, NULL);
   util_dynarray_init(&batch->scissor_rows, NULL);

   return batch;
}

void powervr_batch_destroy(struct powervr_batch *batch)
{
   if (!batch)
      return;

   if (batch->vis_slot != UINT32_MAX)
      powervr_query_batch_aborted(batch->ctx, batch);

   powervr_batch_refs_fini(batch);

   /* The upload references are gone, so the EOT programs may be evicted. */
   if (batch->eot_cache_slots) {
      struct powervr_eot_cache *cache = &batch->ctx->screen->eot_cache;

      simple_mtx_lock(&cache->lock);
      u_foreach_bit (slot, batch->eot_cache_slots) {
         assert(cache->entries[slot].pins);
         cache->entries[slot].pins--;
      }
      batch->eot_cache_slots = 0;
      simple_mtx_unlock(&cache->lock);
   }

   if (batch->bg_cache_slots) {
      struct powervr_bg_cache *cache = &batch->ctx->screen->bg_cache;

      simple_mtx_lock(&cache->lock);
      u_foreach_bit (slot, batch->bg_cache_slots) {
         assert(cache->entries[slot].pins);
         cache->entries[slot].pins--;
      }
      batch->bg_cache_slots = 0;
      simple_mtx_unlock(&cache->lock);
   }

   util_dynarray_foreach (&batch->variants, struct powervr_variant *, variant)
      powervr_variant_unref(batch->ctx, *variant);
   util_dynarray_fini(&batch->variants);

   util_dynarray_fini(&batch->vdm);
   util_dynarray_fini(&batch->scissor_rows);

   powervr_dataset_unref(batch->rt);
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
   if (ctx->recording)
      return true;

   ctx->recording = powervr_batch_create(ctx);

   return ctx->recording != NULL;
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
      util_dynarray_append(&batch->scissor_rows, words[0]);
      util_dynarray_append(&batch->scissor_rows, words[1]);
   }

   /* util_dynarray sizes are bytes; a scissor row is two dwords. */
   index = batch->scissor_rows.size / (2 * sizeof(uint32_t));
   /* The PPP record references the row with a 16-bit index. */
   if (index > UINT16_MAX)
      return UINT32_MAX;

   powervr_vdm_pack_scissor_box(words, box);
   util_dynarray_append(&batch->scissor_rows, words[0]);
   util_dynarray_append(&batch->scissor_rows, words[1]);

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

bool powervr_batch_clear(struct powervr_batch *batch,
                         const union pipe_color_union *color,
                         enum pipe_format format)
{
   if (batch->has_draws)
      return false;

   batch->has_clear = true;
   batch->has_color_writes = true;
   batch->color_initialized = true;
   batch->rt_store_mask |= 1u;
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
                            const struct pipe_framebuffer_state *base,
                            struct pvr_rogue_pbe_surf_params *surf,
                            struct pvr_rogue_pbe_render_params *render,
                            enum pipe_format fs_output_format,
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
      .depth = 1,
      .swizzle = {
         desc->swizzle[0],
         desc->swizzle[1],
         desc->swizzle[2],
         att->is_x8 ? PIPE_SWIZZLE_1 : desc->swizzle[3],
      },
      .pbe_packmode = powervr_format_pbe_packmode(format),
      .source_format = powervr_pbe_source_format(format),
      .mem_layout = att->twiddled ? PVR_ROGUE_MEMLAYOUT_TWIDDLED
                                 : PVR_ROGUE_MEMLAYOUT_LINEAR,
      .down_scale = 0,
      .nr_components = util_format_get_nr_components(att->format),
      .is_normalized = !util_format_is_pure_integer(att->format),
      .gamma = is_srgb ? PVR_ROGUE_PBE_GAMMA_ENABLED
                       : PVR_ROGUE_PBE_GAMMA_NONE,
   };

   *render = (struct pvr_rogue_pbe_render_params){
      .min_x_clip = 0,
      .max_x_clip = MAX2(base->width, 1) - 1,
      .min_y_clip = 0,
      .max_y_clip = MAX2(base->height, 1) - 1,
      .source_start = PVR_ROGUE_PBE_STARTPOS_BIT0,
      .slice = 0,
      .mrt_index = mrt_index,
      .z_only_render = false,
   };

   (void)fs_output_format;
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

static bool
powervr_batch_setup_clear(struct powervr_batch *batch,
                          uint64_t bgnd_words[3],
                          struct powervr_pds_upload *kick_out,
                          struct powervr_pds_upload *tex_out,
                          uint32_t *shareds_out,
                          uint32_t *temps_out)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_pool_alloc color_alloc;
   struct powervr_pds_upload kick, tex;
   struct powervr_bg_info bg;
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

   const unsigned clear_dwords =
      powervr_clear_color_dwords(batch->fb->att[0].present
                                    ? batch->fb->att[0].format
                                    : PIPE_FORMAT_R8G8B8A8_UNORM);
   /* Bit 63 separates clear programs from load programs. */
   const uint64_t bg_key = BITFIELD64_BIT(63) | clear_dwords;

   if (!powervr_bg_cache_get(batch, bg_key, &bg)) {
      struct pvr_rogue_usc_binary clear_usc;
      bool ok;

      if (!pvr_rogue_uscgen_background_clear(screen->pco, clear_dwords,
                                             &clear_usc))
         return false;

      ok = powervr_bg_cache_use(batch, bg_key, &clear_usc, &bg);
      ralloc_free(clear_usc.shader);
      if (!ok)
         return false;
   }

   /* Patch the kick program to run the clear USC. */
   {
      pdsc_program *p = pdsc_precomp_kick_usc_variant(NULL, 0);

      if (!powervr_batch_pds_upload(batch, p, 32,
                                    pdsc_program_data(p),
                                    pdsc_program_data_size(p),
                                    &kick)) {
         ralloc_free(p);
         return false;
      }

      struct pdsc_doutu_src0 doutu = {
         .exe_off = bg.code.dev_addr.addr,
         .temps = bg.temps,
         .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
         .dual_phase = bg.dual_phase,
      };
      pdsc_patch_kick_usc(p, &doutu, kick.map);
      ralloc_free(p);
   }

   /* Patch the texture uniform program to load the packed color. */
   {
      pdsc_program *p = pdsc_precomp_texture_uniform_variant(NULL, 0);

      if (!powervr_batch_pds_upload(batch, p, 0,
                                    pdsc_program_data(p),
                                    pdsc_program_data_size(p),
                                    &tex)) {
         ralloc_free(p);
         return false;
      }

      struct pdsc_texture_uniform_arguments args = {
         .buffer_addr = color_alloc.dev_addr.addr,
         .buffer_start = 0,
         /* The clear program loads one dword (the packed colour) from
          * common register 0.
          */
         .buffer_count = clear_dwords,
      };
      pdsc_patch_texture_uniform(p, &args, tex.map);
      ralloc_free(p);
   }

   POWERVR_PACK (&bgnd_words[0], CR_PDS_BGRND0_BASE, value) {
      value.shader_addr = PVR_DEV_ADDR(kick.data_offset);
      value.texunicode_addr = PVR_DEV_ADDR(tex.code_offset);
   }

   POWERVR_PACK (&bgnd_words[1], CR_PDS_BGRND1_BASE, value) {
      value.texturedata_addr = PVR_DEV_ADDR(tex.data_offset);
   }

   /* The clear program reads one dword from common register 0, but PCO does
    * not account for the preamble load in common.shareds.
    */
   const uint32_t clear_shareds = MAX2(bg.shareds, clear_dwords);

   POWERVR_PACK (&bgnd_words[2], CR_PDS_BGRND3_SIZEINFO, value) {
      value.usc_sharedsize =
         DIV_ROUND_UP(clear_shareds,
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);
      value.pds_texturestatesize = DIV_ROUND_UP(
         tex.data_size,
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE);
      value.pds_tempsize = DIV_ROUND_UP(
         MAX2(bg.temps, 1),
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }

   *kick_out = kick;
   *tex_out = tex;
   *shareds_out = clear_shareds;
   *temps_out = bg.temps;

   return true;
}

static bool
powervr_batch_setup_load(struct powervr_batch *batch,
                         uint64_t bgnd_words[3],
                         struct powervr_pds_upload *kick_out,
                         struct powervr_pds_upload *tex_out,
                         uint32_t *shareds_out,
                         uint32_t *temps_out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   struct powervr_framebuffer_state *fb = batch->fb;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct powervr_sampler_view view = { 0 };
   struct powervr_sampler_state sampler = { 0 };
   struct powervr_pool_alloc const_alloc;
   struct powervr_bg_info bg;
   struct powervr_pds_upload kick, tex;
   const struct powervr_attachment *att = NULL;
   struct pipe_resource *texture = NULL;
   uint32_t *constants;
   void *map;

   /* The load program writes the first pixel-output register set, which the
    * PBE maps to the first present attachment: RT0 may be a hole.
    */
   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present && fb->base.cbufs[i].texture) {
         att = &fb->att[i];
         texture = fb->base.cbufs[i].texture;
         break;
      }
   }

   if (!att)
      return false;

   {
      const struct pipe_sampler_view templ = {
         .format = att->format,
         .target = texture->target,
         .swizzle_r = PIPE_SWIZZLE_X,
         .swizzle_g = PIPE_SWIZZLE_Y,
         .swizzle_b = PIPE_SWIZZLE_Z,
         .swizzle_a = PIPE_SWIZZLE_W,
         .u.tex = {
            .first_level = att->level,
            .last_level = att->level,
         },
      };

      if (!powervr_pack_image_view(&view, texture, &templ, dev_info))
         return false;


      /* Select the attached layer by adjusting the base address. */
      if (att->first_layer) {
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
   }

   {
      const struct pipe_sampler_state templ = {
         .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
         .min_img_filter = PIPE_TEX_FILTER_NEAREST,
         .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
         .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
         .max_lod = 0.0f,
      };

      powervr_pack_sampler(&sampler, &templ);
   }

   /* Image record (12 DW) followed by the sampler record (16 DW). */
   map = powervr_batch_upload(batch,
                              &screen->general_pool,
                              28 * sizeof(uint32_t),
                              16,
                              &const_alloc);
   if (!map)
      return false;

   constants = map;
   memcpy(&constants[0], &view.words[0], sizeof(uint64_t));
   memcpy(&constants[2], &view.words[1], sizeof(uint64_t));
   memcpy(&constants[4], view.meta, sizeof(view.meta));
   memcpy(&constants[8], &view.face_words[0], sizeof(uint64_t));
   memcpy(&constants[10], &view.face_words[1], sizeof(uint64_t));
   memcpy(&constants[12], &sampler.words[0], sizeof(uint64_t));
   memcpy(&constants[14], &sampler.words[1], sizeof(uint64_t));
   memcpy(&constants[16], sampler.meta, sizeof(sampler.meta));
   memcpy(&constants[20], &sampler.gather_words[0], sizeof(uint64_t));
   memcpy(&constants[22], &sampler.gather_words[1], sizeof(uint64_t));
   memcpy(&constants[24], &sampler.min_words[0], sizeof(uint64_t));
   memcpy(&constants[26], &sampler.min_words[1], sizeof(uint64_t));

   /* Bit 63 is clear for load programs; the format and output dwords make
    * the program identity.
    */
   const unsigned load_dwords =
      MAX2(powervr_pbe_accum_dwords(att->format), 1);
   const enum pipe_format load_format = powervr_fs_output_format(att->format);
   const bool msaa = MAX2(fb->base.samples, 1) > 1;
   /* Bit 63 separates clear from load, bit 31 marks the multisample
    * variant; the format and output width fill the rest.
    */
   const uint64_t bg_key = ((uint64_t)load_format << 32) |
                           (msaa ? BITFIELD_BIT(31) : 0) | load_dwords;

   if (!powervr_bg_cache_get(batch, bg_key, &bg)) {
      struct pvr_rogue_usc_binary load_usc;
      bool ok;

      if (!pvr_rogue_uscgen_background_load(screen->pco, load_format,
                                            load_dwords, msaa, &load_usc))
         return false;

      ok = powervr_bg_cache_use(batch, bg_key, &load_usc, &bg);
      ralloc_free(load_usc.shader);
      if (!ok)
         return false;
   }

   /* Kick program: run the load USC. */
   {
      pdsc_program *p = pdsc_precomp_kick_usc_variant(NULL, 0);

      if (!powervr_batch_pds_upload(batch, p, 32,
                                    pdsc_program_data(p),
                                    pdsc_program_data_size(p),
                                    &kick)) {
         ralloc_free(p);
         return false;
      }

      struct pdsc_doutu_src0 doutu = {
         .exe_off = bg.code.dev_addr.addr + bg.entry_offset,
         .temps = bg.temps,
         .sample_rate = msaa ? PDSC_DOUTU_SAMPLE_RATE_FULL
                             : PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
         .dual_phase = bg.dual_phase,
      };
      pdsc_patch_kick_usc(p, &doutu, kick.map);
      ralloc_free(p);
   }

   /* Texture uniform program: copy the image and sampler records into the
    * USC common registers.
    */
   {
      pdsc_program *p = pdsc_precomp_texture_uniform_variant(NULL, 0);

      if (!powervr_batch_pds_upload(batch, p, 0,
                                    pdsc_program_data(p),
                                    pdsc_program_data_size(p),
                                    &tex)) {
         ralloc_free(p);
         return false;
      }

      struct pdsc_texture_uniform_arguments args = {
         .buffer_addr = const_alloc.dev_addr.addr,
         .buffer_start = 0,
         .buffer_count = 28,
      };
      pdsc_patch_texture_uniform(p, &args, tex.map);
      ralloc_free(p);
   }

   POWERVR_PACK (&bgnd_words[0], CR_PDS_BGRND0_BASE, value) {
      value.shader_addr = PVR_DEV_ADDR(kick.data_offset);
      value.texunicode_addr = PVR_DEV_ADDR(tex.code_offset);
   }

   POWERVR_PACK (&bgnd_words[1], CR_PDS_BGRND1_BASE, value) {
      value.texturedata_addr = PVR_DEV_ADDR(tex.data_offset);
   }

   POWERVR_PACK (&bgnd_words[2], CR_PDS_BGRND3_SIZEINFO, value) {
      value.usc_sharedsize =
         DIV_ROUND_UP(MAX2(bg.shareds, 28),
                      ROGUE_CR_PDS_BGRND3_SIZEINFO_USC_SHAREDSIZE_UNIT_SIZE);
      value.pds_texturestatesize = DIV_ROUND_UP(
         tex.data_size,
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEXTURESTATESIZE_UNIT_SIZE);
      value.pds_tempsize = DIV_ROUND_UP(
         MAX2(bg.temps, 1),
         ROGUE_CR_PDS_BGRND3_SIZEINFO_PDS_TEMPSIZE_UNIT_SIZE);
   }

   *kick_out = kick;
   *tex_out = tex;
   *shareds_out = MAX2(bg.shareds, 28);
   *temps_out = bg.temps;

   return true;
}

void
powervr_eot_cache_init(struct powervr_screen *screen)
{
   struct powervr_eot_cache *cache = &screen->eot_cache;

   simple_mtx_init(&cache->lock, mtx_plain);
   cache->enabled = debug_get_bool_option("POWERVR_EOT_CACHE", true);
   cache->clock = 0;
   memset(cache->entries, 0, sizeof(cache->entries));
}

void
powervr_eot_cache_fini(struct powervr_screen *screen)
{
   struct powervr_eot_cache *cache = &screen->eot_cache;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      struct powervr_eot_cache_entry *entry = &cache->entries[i];

      if (!entry->valid)
         continue;

      powervr_pool_alloc_unref(&entry->code);
      entry->valid = false;
   }

   simple_mtx_destroy(&cache->lock);
}

static unsigned
powervr_eot_cache_find(const struct powervr_eot_cache *cache, uint64_t key)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      if (cache->entries[i].valid && cache->entries[i].key == key)
         return i;
   }

   return POWERVR_EOT_CACHE_SLOTS;
}

/* An empty slot first, otherwise the least recently used unpinned entry. A
 * pinned entry may still be executed by a queued batch, so it can neither be
 * evicted nor reused.
 */
static unsigned
powervr_eot_cache_victim(const struct powervr_eot_cache *cache)
{
   unsigned victim = POWERVR_EOT_CACHE_SLOTS;
   uint64_t oldest = UINT64_MAX;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      const struct powervr_eot_cache_entry *entry = &cache->entries[i];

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
 * second reason to keep it. The returned allocation carries a reference owned
 * by batch->uploads.
 */
static void
powervr_eot_cache_pin(struct powervr_batch *batch,
                      struct powervr_eot_cache_entry *entry,
                      unsigned slot,
                      struct powervr_pool_alloc *code_out,
                      uint32_t *temps_out)
{
   if (!(batch->eot_cache_slots & BITFIELD_BIT(slot))) {
      batch->eot_cache_slots |= BITFIELD_BIT(slot);
      entry->pins++;
   }

   powervr_pool_alloc_ref(&entry->code);
   util_dynarray_append(&batch->uploads, entry->code);

   *code_out = entry->code;
   *temps_out = entry->temps;
}

static bool
powervr_eot_cache_get(struct powervr_batch *batch,
                      uint64_t key,
                      struct powervr_pool_alloc *code_out,
                      uint32_t *temps_out)
{
   struct powervr_eot_cache *cache = &batch->ctx->screen->eot_cache;
   bool hit = false;

   if (!cache->enabled)
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_eot_cache_find(cache, key);
   if (slot < POWERVR_EOT_CACHE_SLOTS) {
      struct powervr_eot_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_eot_cache_pin(batch, entry, slot, code_out, temps_out);
      hit = true;
   }

   simple_mtx_unlock(&cache->lock);

   return hit;
}

/* Insert a freshly generated program. Returns false when the cache is
 * disabled or every slot is pinned; the caller then uses a private upload.
 */
static bool
powervr_eot_cache_add(struct powervr_batch *batch,
                      uint64_t key,
                      const struct pvr_rogue_usc_binary *eot,
                      struct powervr_pool_alloc *code_out,
                      uint32_t *temps_out)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_eot_cache *cache = &screen->eot_cache;
   struct powervr_pool_alloc evicted = { 0 };
   bool stored = false;

   if (!cache->enabled)
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_eot_cache_find(cache, key);
   if (slot < POWERVR_EOT_CACHE_SLOTS) {
      /* Another context inserted the same program while we compiled. */
      struct powervr_eot_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_eot_cache_pin(batch, entry, slot, code_out, temps_out);
      stored = true;
      goto unlock;
   }

   slot = powervr_eot_cache_victim(cache);
   if (slot == POWERVR_EOT_CACHE_SLOTS)
      goto unlock;

   struct powervr_eot_cache_entry *entry = &cache->entries[slot];

   if (entry->valid) {
      /* Drop the old program only after unlocking; the pool lock is taken
       * inside powervr_pool_alloc_unref().
       */
      evicted = entry->code;
      entry->valid = false;
   }

   if (powervr_pool_upload_usc(&screen->usc_pool,
                              eot->code,
                              eot->code_size_B,
                              &entry->code)) {
      entry->key = key;
      entry->temps = eot->temps;
      entry->valid = true;
      entry->last_used = ++cache->clock;
      powervr_eot_cache_pin(batch, entry, slot, code_out, temps_out);
      stored = true;
   }

unlock:
   simple_mtx_unlock(&cache->lock);

   if (evicted.block)
      powervr_pool_alloc_unref(&evicted);

   return stored;
}

/* ---------------------------------------------------------------------- */
/* Background clear/load USC cache                                        */
/* ---------------------------------------------------------------------- */

void
powervr_bg_cache_init(struct powervr_screen *screen)
{
   struct powervr_bg_cache *cache = &screen->bg_cache;

   simple_mtx_init(&cache->lock, mtx_plain);
   cache->enabled = debug_get_bool_option("POWERVR_BG_CACHE", true);
   cache->clock = 0;
   memset(cache->entries, 0, sizeof(cache->entries));
}

void
powervr_bg_cache_fini(struct powervr_screen *screen)
{
   struct powervr_bg_cache *cache = &screen->bg_cache;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      struct powervr_bg_cache_entry *entry = &cache->entries[i];

      if (!entry->valid)
         continue;

      powervr_pool_alloc_unref(&entry->code);
      entry->valid = false;
   }

   simple_mtx_destroy(&cache->lock);
}

static unsigned
powervr_bg_cache_find(const struct powervr_bg_cache *cache, uint64_t key)
{
   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      if (cache->entries[i].valid && cache->entries[i].key == key)
         return i;
   }

   return POWERVR_BG_CACHE_SLOTS;
}

static unsigned
powervr_bg_cache_victim(const struct powervr_bg_cache *cache)
{
   unsigned victim = POWERVR_BG_CACHE_SLOTS;
   uint64_t oldest = UINT64_MAX;

   for (unsigned i = 0; i < ARRAY_SIZE(cache->entries); i++) {
      const struct powervr_bg_cache_entry *entry = &cache->entries[i];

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

/* One pin per batch and slot: the batch's PDS may execute the program until
 * the batch completes. The appended upload reference keeps the code alive.
 */
static void
powervr_bg_cache_pin(struct powervr_batch *batch,
                     struct powervr_bg_cache_entry *entry,
                     unsigned slot,
                     struct powervr_bg_info *info)
{
   if (!(batch->bg_cache_slots & BITFIELD_BIT(slot))) {
      batch->bg_cache_slots |= BITFIELD_BIT(slot);
      entry->pins++;
   }

   powervr_pool_alloc_ref(&entry->code);
   util_dynarray_append(&batch->uploads, entry->code);

   info->code = entry->code;
   info->temps = entry->temps;
   info->shareds = entry->shareds;
   info->entry_offset = entry->entry_offset;
   info->dual_phase = entry->dual_phase;
}

static bool
powervr_bg_cache_get(struct powervr_batch *batch,
                     uint64_t key,
                     struct powervr_bg_info *info)
{
   struct powervr_bg_cache *cache = &batch->ctx->screen->bg_cache;
   bool hit = false;

   if (!cache->enabled)
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_bg_cache_find(cache, key);
   if (slot < POWERVR_BG_CACHE_SLOTS) {
      struct powervr_bg_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_bg_cache_pin(batch, entry, slot, info);
      hit = true;
   }

   simple_mtx_unlock(&cache->lock);

   return hit;
}

static bool
powervr_bg_cache_add(struct powervr_batch *batch,
                     uint64_t key,
                     const struct pvr_rogue_usc_binary *usc,
                     struct powervr_bg_info *info)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_bg_cache *cache = &screen->bg_cache;
   struct powervr_pool_alloc evicted = { 0 };
   bool stored = false;

   if (!cache->enabled)
      return false;

   simple_mtx_lock(&cache->lock);

   unsigned slot = powervr_bg_cache_find(cache, key);
   if (slot < POWERVR_BG_CACHE_SLOTS) {
      struct powervr_bg_cache_entry *entry = &cache->entries[slot];

      entry->last_used = ++cache->clock;
      powervr_bg_cache_pin(batch, entry, slot, info);
      stored = true;
      goto unlock;
   }

   slot = powervr_bg_cache_victim(cache);
   if (slot == POWERVR_BG_CACHE_SLOTS)
      goto unlock;

   struct powervr_bg_cache_entry *entry = &cache->entries[slot];

   if (entry->valid) {
      evicted = entry->code;
      entry->valid = false;
   }

   if (powervr_pool_upload_usc(&screen->usc_pool,
                               usc->code,
                               usc->code_size_B,
                               &entry->code)) {
      entry->key = key;
      entry->temps = usc->temps;
      entry->shareds = usc->shareds;
      entry->entry_offset = usc->entry_offset;
      entry->dual_phase = usc->dual_phase;
      entry->valid = true;
      entry->last_used = ++cache->clock;
      powervr_bg_cache_pin(batch, entry, slot, info);
      stored = true;
   }

unlock:
   simple_mtx_unlock(&cache->lock);

   if (evicted.block)
      powervr_pool_alloc_unref(&evicted);

   return stored;
}

/* Cache hit, publish, or private fallback under pool pressure. */
static bool
powervr_bg_cache_use(struct powervr_batch *batch,
                     uint64_t key,
                     const struct pvr_rogue_usc_binary *usc,
                     struct powervr_bg_info *info)
{
   if (powervr_bg_cache_add(batch, key, usc, info))
      return true;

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

   *info = (struct powervr_bg_info){
      .code = alloc,
      .temps = usc->temps,
      .shareds = usc->shareds,
      .entry_offset = usc->entry_offset,
      .dual_phase = usc->dual_phase,
   };

   return true;
}

static bool
powervr_batch_setup_eot(struct powervr_batch *batch,
                        const uint32_t *state_words,
                        unsigned emit_count,
                        uint32_t *eot_pds_data_offset_out)
{
   struct powervr_screen *screen = batch->ctx->screen;
   /* The single-emit EOT cache key is the exact pair of PBE state words. A
    * multi-emit program would need all 2*emit_count words in the key, so it
    * is generated privately instead.
    */
   const bool cacheable = emit_count == 1;
   const uint64_t key =
      cacheable ? state_words[0] | ((uint64_t)state_words[1] << 32) : 0;
   struct powervr_pool_alloc eot_code;
   struct pvr_rogue_usc_binary eot;
   struct powervr_pds_upload upl;
   pdsc_program *p;
   uint32_t temps;
   void *map;

   if (!cacheable ||
       !powervr_eot_cache_get(batch, key, &eot_code, &temps)) {
      if (!pvr_rogue_uscgen_eot_multi(screen->pco, state_words, emit_count,
                                      &eot))
         return false;

      temps = eot.temps;

      if (!cacheable ||
          !powervr_eot_cache_add(batch, key, &eot, &eot_code, &temps)) {
         map = powervr_batch_upload(batch,
                                    &screen->usc_pool,
                                    eot.code_size_B + 32,
                                    64,
                                    &eot_code);
         if (!map) {
            ralloc_free(eot.shader);
            return false;
         }

         memcpy(map, eot.code, eot.code_size_B);
         memset((uint8_t *)map + eot.code_size_B, 0, 32);
      }

      ralloc_free(eot.shader);
   }

   p = pdsc_precomp_pixel_event_eor_variant(NULL, 0);
   if (!powervr_batch_pds_upload(batch,
                                p,
                                0,
                                pdsc_program_data(p),
                                pdsc_program_data_size(p),
                                &upl)) {
      ralloc_free(p);
      return false;
   }

   pdsc_patch_pixel_event(p,
                          temps,
                          eot_code.dev_addr.addr,
                          0,
                          NULL,
                          upl.map);
   ralloc_free(p);

   *eot_pds_data_offset_out = upl.data_offset;

   return true;
}

bool
powervr_batch_submit(struct powervr_batch *batch,
                     struct pipe_fence_handle **fence_out)
{
   struct powervr_context *ctx = batch->ctx;
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct powervr_framebuffer_state *fb = batch->fb;
   struct pvr_drm_render_submit submit = { 0 };
   struct powervr_frag_params frag = { 0 };
   struct powervr_pds_upload kick = { 0 }, tex = { 0 };
   uint64_t bgnd_words[3] = { 0 };
   uint32_t shareds = 0, temps = 0;
   uint32_t pbe_state_words[PVR_MAX_COLOR_ATTACHMENTS *
                            ROGUE_NUM_PBESTATE_STATE_WORDS] = { 0 };
   uint64_t pbe_reg_words[PVR_MAX_COLOR_ATTACHMENTS *
                          ROGUE_NUM_PBESTATE_REG_WORDS] = { 0 };
   unsigned nr_pbe = 0;
   unsigned pbe_pixel_width = 2;
   struct powervr_pool_alloc vdm_alloc, terminate_alloc, scissor_alloc;
   uint32_t geom_stream[48];
   uint32_t geom_stream_len;
   uint32_t tx, ty;
   uint32_t *scissor;
   uint8_t *frag_stream;
   uint32_t frag_stream_len;
   struct pvr_drm_point signal = { 0 }, wait = { 0 };
   struct pvr_drm_point waits[1 + POWERVR_MAX_PENDING_WAITS];
   unsigned wait_count = 0;
   uint32_t syncobj = 0;
   uint32_t ppp_terminate_words[3];
   const bool chained = screen->async_chain_enabled;
   int ret;

   assert(fb && batch->rt);

   if (!batch->has_draws && !batch->has_clear) {
      if (fence_out)
         *fence_out = NULL;
      return true;
   }

   /* The attachments are written (and possibly loaded) by this batch even
    * when it only clears: record their BOs so a synchronized CPU map waits
    * for completion instead of racing the GPU.
    */
   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present && fb->base.cbufs[i].texture)
         powervr_batch_add_bo(batch,
                              powervr_resource(fb->base.cbufs[i].texture)->bo,
                              true);
   }
   if (fb->has_zs && fb->base.zsbuf.texture)
      powervr_batch_add_bo(batch,
                           powervr_resource(fb->base.zsbuf.texture)->bo,
                           true);

   tx = DIV_ROUND_UP(fb->base.width, 16);
   ty = DIV_ROUND_UP(fb->base.height, 16);

   {
      unsigned output_reg = 0;
      unsigned emit = 0;
      const uint32_t live = batch->rt_store_mask | batch->rt_load_mask;

      for (unsigned i = 0; i < fb->nr_atts; i++) {
         const struct powervr_attachment *att = &fb->att[i];
         struct pvr_rogue_pbe_surf_params surf = { 0 };
         struct pvr_rogue_pbe_render_params render = { 0 };

         if (!att->present)
            continue;

         /* Only render targets that were written (or loaded) hold defined
          * tile data. An attached but untouched target must keep its stored
          * contents, so it gets no PBE emit.
          */
         if (!(live & BITFIELD_BIT(i)) ||
             emit >= PVR_MAX_COLOR_ATTACHMENTS) {
            output_reg += powervr_pbe_accum_dwords(att->format);
            continue;
         }

         powervr_get_pbe_surf_params(att, &fb->base, &surf, &render,
                                     PIPE_FORMAT_NONE, emit);
         /* Each PBE emit sources its pixels from one of the USC output
          * registers. A wide MRT can run past that window, and silently
          * aliasing two targets onto the last register would write the
          * wrong attachment: report it instead of clamping.
          */
         const unsigned max_src_regs =
            PVR_HAS_FEATURE(dev_info, eight_output_registers) ? 8 : 4;

         if (output_reg >= max_src_regs) {
            mesa_loge("powervr: color target %u starts at register %u, past "
                      "the %u-register PBE source window",
                      i, output_reg, max_src_regs);
            return false;
         }

         render.source_start = PVR_ROGUE_PBE_STARTPOS_BIT0 + output_reg;
         /* A depth/stencil-only clear draw must not enable an unprogrammed
          * color background: only geometry that writes color sets this.
          */
         render.z_only_render = !batch->has_color_writes;

         pvr_rogue_setup_pbe_state(dev_info,
                                  &surf,
                                  &render,
                                  &pbe_state_words[emit *
                                                   ROGUE_NUM_PBESTATE_STATE_WORDS],
                                  &pbe_reg_words[emit *
                                                 ROGUE_NUM_PBESTATE_REG_WORDS]);
         emit++;
         output_reg += powervr_pbe_accum_dwords(att->format);
      }
      nr_pbe = emit;

      if (!nr_pbe) {
         /* Depth/stencil-only target: one empty no-output emit. */
         struct pvr_rogue_pbe_surf_params surf = { 0 };
         struct pvr_rogue_pbe_render_params render = {
            .z_only_render = true,
         };

         pvr_rogue_setup_pbe_state(dev_info,
                                  &surf,
                                  &render,
                                  pbe_state_words,
                                  pbe_reg_words);
         nr_pbe = 1;
      }

      pbe_pixel_width = MAX2(output_reg, 2);
   }

   if (fb->has_zs) {
      const struct powervr_attachment *zs = &fb->zs;
      const struct util_format_description *zs_desc =
         util_format_description(zs->format);
      const bool has_depth = util_format_has_depth(zs_desc);
      const bool has_stencil = util_format_has_stencil(zs_desc);

      /* A batch that neither draws nor clears depth/stencil leaves both
       * aspects untouched in memory: don't load or store them, which also
       * keeps a color-only background object from rewriting depth. Clear
       * draws count as draws, so has_draws covers them too.
       */
      const bool zs_touched = batch->has_draws;
      uint32_t zls_tiles_x, zls_tiles_y;

      /* The ZLS backing extent depends on the sample count: mulitsample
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
         .zload = has_depth && zs_touched,
         .zstore = has_depth && zs_touched,
         .sload = has_stencil && zs_touched,
         .sstore = has_stencil && zs_touched,
         .zload_addr = zs->addr,
         .sload_addr = zs->addr,
         /* Byte layer sizes, zero for an absent aspect. Packed depth/stencil
          * shares one layer size.
          */
         .zls_stride = has_depth ? (uint32_t)zs->layer_size : 0,
         .sls_stride = has_stencil ? (uint32_t)zs->layer_size : 0,
      };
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
   frag.border_table_addr = PVR_DEV_ADDR(ctx->job.border_addr);
   frag.oclqry_addr = powervr_query_batch_has_visibility(batch)
                         ? powervr_query_vis_addr(ctx)
                         : PVR_DEV_ADDR_INVALID;
   frag.samples = MAX2(fb->base.samples, 1);

   memcpy(frag.pbe_reg_words[0], pbe_reg_words,
          nr_pbe * ROGUE_NUM_PBESTATE_REG_WORDS * sizeof(uint64_t));

   if (batch->has_clear) {
      if (!powervr_batch_setup_clear(batch, bgnd_words, &kick, &tex,
                                     &shareds, &temps))
         return false;

      frag.enable_bg_tag = true;
      frag.process_empty_tiles = true;
   } else if (batch->needs_color_load) {
      if (!powervr_batch_setup_load(batch, bgnd_words, &kick, &tex,
                                    &shareds, &temps))
         return false;

      frag.enable_bg_tag = true;
      frag.process_empty_tiles = true;
   }

   frag.bgnd_words[0] = bgnd_words[0];
   frag.bgnd_words[1] = bgnd_words[1];
   frag.bgnd_words[2] = bgnd_words[2];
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

   if (!powervr_batch_setup_eot(batch, pbe_state_words, nr_pbe,
                                &frag.eot_pds_data_offset))
      return false;

   /* Terminate PPP record. */
   {
      uint32_t *words = powervr_batch_upload(batch,
                                             &screen->general_pool,
                                             12,
                                             4,
                                             &terminate_alloc);
      uint32_t count;

      if (!words)
         return false;

      count = powervr_ppp_pack_terminate(words, tx, ty);
      assert(count == ARRAY_SIZE(ppp_terminate_words));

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
                                          PVR_DEV_ADDR(ctx->job.border_addr),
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
      assert(frag_stream_len == POWERVR_FRAG_STREAM_SIZE);
      frag_stream = frag_map;
   }

   if (chained) {
      /* One timeline point per submit. The GPU waits for the previous point
       * of this context, so back-to-back frames stay ordered without any CPU
       * wait, and no sync object is created or destroyed per batch.
       */
      simple_mtx_lock(&screen->timeline_lock);
      signal = (struct pvr_drm_point){
         .handle = screen->timeline_handle,
         .timeline = true,
         .value = ++screen->timeline_next,
      };
      simple_mtx_unlock(&screen->timeline_lock);

      wait = (struct pvr_drm_point){
         .handle = screen->timeline_handle,
         .timeline = true,
         .value = ctx->timeline_tail,
      };
   } else {
      ret = drmSyncobjCreate(pvr_drm_fd(screen->drm), 0, &syncobj);
      if (ret)
         return false;

      signal = (struct pvr_drm_point){
         .handle = syncobj,
         .timeline = false,
      };
   }

   /* Own the completion record before the job can be accepted. Allocating it
    * afterwards would leave accepted work whose only completion record is a
    * raw sync object, with no safe way to publish it.
    */
   struct pipe_fence_handle *completion =
      powervr_fence_create(screen, signal);

   if (!completion) {
      if (!chained)
         drmSyncobjDestroy(pvr_drm_fd(screen->drm), syncobj);
      return false;
   }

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
   submit.frag = (struct pvr_drm_stream){
      .bytes = frag_stream,
      .size_B = frag_stream_len,
      .flags = frag_flags,
   };

   {
      if (chained && wait.value) {
         /* The previous point is signalled by its final fragment job; waiting
          * before this geometry starts serializes whole submissions.
          */
         waits[wait_count++] = wait;
      }

      /* Cross-context points queued by fence_server_sync: the geometry job
       * waits for them before touching the buffers they protect.
       */
      for (unsigned i = 0; i < ctx->num_pending_waits; i++) {
         const struct powervr_fence *f =
            (const struct powervr_fence *)ctx->pending_waits[i];

         if (f->point.handle)
            waits[wait_count++] = f->point;
      }

      submit.geom_syncs.waits = waits;
      submit.geom_syncs.wait_count = wait_count;

      submit.frag_syncs.signals = &signal;
      submit.frag_syncs.signal_count = 1;

      ret = pvr_drm_render_submit(ctx->job.ctx, &submit);
   }

   if (ret) {
      mesa_loge("powervr: render submit failed (%d)", ret);
      /* The fence owns the binary signal object: dropping it destroys it.
       * A queued cross-context wait was not consumed by a rejected job, so
       * keep its references for the next submission (or a checked drain).
       */
      screen->base.fence_reference(&screen->base, &completion, NULL);
      return false;
   }

   /* Accepted: the kernel holds the queued waits now. */
   for (unsigned i = 0; i < ctx->num_pending_waits; i++) {
      screen->base.fence_reference(&screen->base,
                                   &ctx->pending_waits[i], NULL);
   }
   ctx->num_pending_waits = 0;

   /* The submit was accepted with a final fragment job: rotate the dataset
    * slot now, not at completion.
    */
   batch->rt->rt_data_index = (batch->rt_data_index + 1) % 2;

   if (chained)
      ctx->timeline_tail = signal.value;

   batch->fence = completion;
   completion = NULL;

   powervr_query_batch_submitted(ctx, batch);
   batch->vis_slot = UINT32_MAX;
   batch->vis_query = NULL;

   if (fence_out) {
      screen->base.fence_reference(&screen->base, fence_out, batch->fence);
   }

   list_addtail(&batch->link, &ctx->submitted);

   return true;
}
