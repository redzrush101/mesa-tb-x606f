/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_BATCH_H
#define POWERVR_BATCH_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

#include "util/list.h"
#include "util/u_dynarray.h"

#include "pvr_types.h"
#include "winsys/pvr_drm.h"

#include "pco/pvr_rogue_usc.h"

#include "powervr_pool.h"
#include "powervr_screen.h"
#include "powervr_zls.h"

struct powervr_context;
struct powervr_attachment;
struct powervr_dataset;
struct powervr_query;
struct powervr_framebuffer_state;
struct powervr_variant;
struct hash_table;

struct powervr_batch_bo_ref {
   struct pvr_drm_bo *bo;
   bool write;
};

#define POWERVR_BATCH_INLINE_REFS 8

/* Fast dedup for the ordered reference lists: last hit, a small inline array,
 * then a lazily allocated pointer hash table. A miss caused by allocation
 * failure only means an extra reference is appended, never a dropped hazard.
 */
struct powervr_batch_ref_entry {
   void *key;
   uintptr_t index;
};

struct powervr_batch_ref_set {
   void *last;
   uintptr_t last_index;

   unsigned num_inline;
   struct powervr_batch_ref_entry inline_refs[POWERVR_BATCH_INLINE_REFS];

   struct hash_table *table;
   uintptr_t next_index;
};

/* ISP depth-bias table ABI: three consecutive float32 values. */
struct powervr_depth_bias {
   float constant_factor;
   float slope_factor;
   float clamp;
};

struct powervr_vs_pds_out {
   uint32_t data_dwords, temps;
   unsigned data_offset, code_offset; /* PDS heap-relative byte offsets */
};

struct powervr_fs_pds {
   uint32_t kick_data, coeff_data, desc_code, desc_data;
   uint32_t sizeinfo1, sizeinfo2;
};

enum powervr_product {
   PVR_DRAW_VARIANT = BITFIELD_BIT(0),
   PVR_DRAW_VB_ADDR = BITFIELD_BIT(1),
   PVR_DRAW_VS_IMAGE = BITFIELD_BIT(2),
   PVR_DRAW_VS_DESC = BITFIELD_BIT(3),
   PVR_DRAW_FS_PDS = BITFIELD_BIT(4),
   PVR_DRAW_PPP = BITFIELD_BIT(5),
};

/* A borrow from variants and immutable uploads owned by this batch only. */
struct powervr_prepared_draw {
   unsigned valid;
   struct powervr_variant *variant;
   enum mesa_prim prim;
   bool clip_halfz;
   uint32_t resolved;
   pvr_dev_addr_t bases[PIPE_MAX_ATTRIBS];
   struct powervr_vs_pds_out vs;
   uint32_t base_instance, base_vertex;
   bool has_vs_desc;
   uint32_t vs_desc[3];
   struct powervr_fs_pds fs;
   pvr_dev_addr_t ppp;
   unsigned ppp_words;
};

static inline bool
powervr_reserve(struct util_dynarray *array, unsigned bytes)
{
   return bytes <= UINT_MAX - array->size &&
          util_dynarray_ensure_cap(array, array->size + bytes);
}

struct powervr_batch {
   struct powervr_prepared_draw prepared;
   struct powervr_context *ctx;

   struct powervr_framebuffer_state *fb;
   struct powervr_dataset *rt;
   uint32_t rt_data_index;

   /* VDM control stream words. */
   struct util_dynarray vdm;
   /* Bump-allocated transient upload spans, leased for this batch. */
   struct powervr_batch_arena arena;
   /* Resources kept alive until completion. */
   struct util_dynarray resources;
   /* Shader variants referenced by the recorded geometry, held until the
    * batch completes so the screen cache cannot evict them mid-flight.
    */
   struct util_dynarray variants;
   /* Backing BOs for hazard tracking. */
   struct util_dynarray bos;

   /* Dedup state for resources/bos, indexed like their ordered arrays. */
   struct powervr_batch_ref_set resource_set;
   struct powervr_batch_ref_set bo_set;

   struct pipe_fence_handle *fence;
   struct list_head link;

   bool has_clear;
   bool has_draws;
   bool non_pbe_write;
   bool geom_overlap_safe;
   struct pipe_scissor_state raster_bounds; /* Half-open; initially empty. */
   /* Geometry that writes color, as opposed to a depth/stencil-only clear
    * draw. Controls the PBE z-only render bit independently of draws.
    */
   bool has_color_writes;
   /* Blending, logic ops and masked color writes read the destination,
    * so pixels from different primitives must not be merged before the
    * PBE write.
    */
   bool has_blend;
   /* Color tile contents that are known to be defined (a full clear or a
    * draw that stored them) and that must be loaded from memory before
    * shading. Indexed by Gallium color buffer slot.
    */
   uint32_t rt_defined_mask;
   /* Which render targets received writes / need their stored contents
    * loaded, indexed by Gallium color buffer slot. */
   uint32_t rt_store_mask;
   uint32_t rt_load_mask;
   /* End-of-pass hints only. These must never change spill/restore state. */
   uint32_t rt_discard_mask;
   bool discard_zs;
   bool was_predicated;
   uint32_t clear_dwords;
   uint32_t clear_color[4];

   /* ISP scissor table rows (two dwords each), indexed by the scindex of
    * the PPP record that references them.
    */
   struct util_dynarray scissor_rows;
   struct util_dynarray depth_bias_rows;

   uint32_t max_shared_regs;

   /* USC cache slots referenced by this batch, pinned until the batch
    * completes. One bit per slot of the shared cache.
    */
   uint32_t usc_cache_slots;

   /* Visibility counter slot used by this batch, UINT32_MAX when no
    * occlusion query is active. The slot is owned by vis_query until the
    * batch fence is attached to its segment.
    */
   uint32_t vis_slot;
   struct powervr_query *vis_query;
};

static inline void
powervr_batch_cancel_discard(struct powervr_batch *batch)
{
   batch->rt_discard_mask = 0;
   batch->discard_zs = false;
}

void powervr_invalidate_resource(struct pipe_context *pctx,
                                 struct pipe_resource *pres);
struct powervr_batch *powervr_batch_create(struct powervr_context *ctx);
void powervr_batch_destroy(struct powervr_batch *batch);

enum powervr_submit_engine {
   POWERVR_SUBMIT_RENDER,
   POWERVR_SUBMIT_CDM,
};

/* Exactly one engine payload: a complete render submit record, or the CDM's
 * single stream and syncs.
 */
struct powervr_submit_payload {
   enum powervr_submit_engine engine;
   const struct pvr_drm_render_submit *render;
   const struct pvr_drm_stream *cdm;
   const struct pvr_drm_syncs *cdm_syncs;
};

enum powervr_submit_result {
   POWERVR_SUBMIT_ACCEPTED,
   /* Definite reject: nothing was submitted and the batch is unchanged. */
   POWERVR_SUBMIT_REJECTED,
   /* ioctl outcome unknown: the batch was quarantined and must be retained. */
   POWERVR_SUBMIT_UNCERTAIN,
};

/* Issue one already-built submission under the writer lock and settle its
 * ownership: acceptance inserts the writer, a definite reject destroys only
 * the unpublished writer, an uncertain ioctl quarantines the batch.
 */
enum powervr_submit_result
powervr_submit_batch(struct powervr_context *ctx,
                     struct powervr_batch *batch,
                     struct powervr_writer_record *writer,
                     const struct powervr_submit_payload *payload);

/* Init/release the upload arenas, resource and BO reference lists. Shared with
 * the transient CDM batch so descriptor emitters use the same ownership rules.
 */
void powervr_batch_refs_init(struct powervr_batch *batch);
void powervr_batch_refs_fini(struct powervr_batch *batch);
bool powervr_batch_add_resource_access(struct powervr_batch *batch,
                                       struct pipe_resource *res, bool write);

static inline bool
powervr_batch_add_resource(struct powervr_batch *batch, struct pipe_resource *res)
{
   return powervr_batch_add_resource_access(batch, res, false);
}
void powervr_batch_note_raster(struct powervr_batch *batch,
                               const struct pipe_scissor_state *rect);
/* Temporary tablet A/B switch, removes both clipping and MRT load elision. */
bool powervr_full_target(void);
bool powervr_batch_add_variant(struct powervr_batch *batch,
                               struct powervr_variant *variant);
bool powervr_batch_add_bo(struct powervr_batch *batch,
                          struct pvr_drm_bo *bo,
                          bool write);

/* Record a color operation that stored `stores` attachments. `overwrite` is a
 * subset whose previous contents provably do not matter (full-surface
 * overwrite): those bits request no load. A load requested by an earlier
 * operation is never retracted.
 */
void powervr_batch_note_color(struct powervr_batch *batch,
                              uint32_t stores,
                              uint32_t overwrite);

/* Record a full color clear of the only present color attachment. Returns
 * false if the batch already has geometry and the caller must flush first.
 */
bool powervr_batch_clear(struct powervr_batch *batch,
                         const union pipe_color_union *color,
                         unsigned slot);

/* Seal a nonempty render batch and submit it. Acceptance moves it to the
 * submitted list; uncertain acceptance quarantines it. Otherwise a false
 * return leaves it for the caller to destroy.
 */
bool powervr_batch_submit(struct powervr_batch *batch);

/* Helpers shared with the draw path. */
bool powervr_batch_ensure(struct powervr_context *ctx);

/* Pack a GL clear color into the internal accumulation representation. The
 * PBE performs the final memory permutation.
 */
void powervr_get_hw_clear_color(enum pipe_format format,
                               const union pipe_color_union *color,
                               uint32_t packed_out[4]);

void *powervr_batch_upload(struct powervr_batch *batch,
                          struct powervr_pool *pool,
                          uint64_t size,
                          uint64_t alignment,
                          struct powervr_pool_alloc *alloc_out);

/* Append an ISP scissor box and return its table row index. */
uint32_t powervr_batch_add_scissor(struct powervr_batch *batch,
                                   const struct pipe_scissor_state *box);
uint32_t powervr_batch_add_depth_bias(struct powervr_batch *batch,
                                      const struct powervr_depth_bias *bias);
bool powervr_batch_pds_upload(struct powervr_batch *batch,
                              pdsc_program *program,
                              uint32_t code_offset,
                              const void *data,
                              uint32_t data_size,
                              struct powervr_pds_upload *upload_out);

struct powervr_pds_raw {
   struct powervr_pool_alloc alloc;
   void *map;

   uint32_t data_offset;
   /* Hardware-visible section sizes are dwords. */
   uint32_t data_dwords;
   uint32_t code_offset;
   uint32_t code_dwords;
   /* Total bytes of the underlying pool allocation. */
   uint32_t total_bytes;
};

/* Section layout of a raw PDS upload. The inputs are byte sizes; the
 * hardware fields are derived in dwords.
 */
struct powervr_pds_raw_layout {
   /* Byte offset where the code section starts and total allocation size. */
   uint32_t code_start;
   uint32_t total_bytes;
   /* Dword counts carried in the VDM/PPP records. */
   uint32_t data_dwords;
   uint32_t code_dwords;
};

bool powervr_pds_raw_layout(uint32_t data_size, uint32_t code_size,
                            struct powervr_pds_raw_layout *layout);

/* Shared section placement for pooled long-lived and leased transient PDS
 * uploads: 16-byte sections, optional code placement hint.
 */
bool powervr_pds_upload_layout(uint32_t data_bytes, uint32_t code_bytes,
                               uint32_t code_hint,
                               struct powervr_pds_raw_layout *layout);

/* Pack one 4-dword address-mode constant-buffer record:
 * {va_lo, va_hi, range_B, dynamic_offset_B}. The range is checked against the
 * logical resource size and the VA against the native 40-bit window; a zero
 * range is unbound and rejected here (callers leave an all-zero record).
 */
bool powervr_pack_cb_address_record(uint32_t record[4],
                                    pvr_dev_addr_t resource_base,
                                    uint64_t resource_size,
                                    uint64_t offset,
                                    uint32_t range);

/* Dwords of accumulated color stored by the background clear program. */
uint32_t powervr_clear_color_dwords(enum pipe_format format);

/* Dense register plan for a sparse background load: fills rts[] in attachment
 * order and returns the number of entries. */
unsigned powervr_bg_load_plan(const struct powervr_attachment *atts,
                              unsigned nr_atts,
                              uint32_t load_mask,
                              struct pvr_rogue_bg_load_rt *rts,
                              unsigned max_rts);

bool powervr_batch_pds_raw_upload(struct powervr_batch *batch,
                                  const uint32_t *data,
                                  uint32_t data_size,
                                  const uint32_t *code,
                                  uint32_t code_size,
                                  struct powervr_pds_raw *raw_out);

void powervr_usc_cache_init(struct powervr_screen *screen);
void powervr_usc_cache_fini(struct powervr_screen *screen);

/* Immutable PDS templates shared by the whole screen; see powervr_screen.h
 * for the cache shape. A shape is built outside the lock and rechecked
 * before publishing.
 */
pdsc_program *
powervr_pds_template_get(struct powervr_screen *screen,
                         enum powervr_pds_template_kind kind,
                         unsigned shape);

/* Upload a copy of a template's linked data/code into the batch's PDS pool.
 * The returned program is the immutable template to patch the copy with.
 */
bool powervr_batch_pds_template(struct powervr_batch *batch,
                                enum powervr_pds_template_kind kind,
                                unsigned shape,
                                uint32_t code_offset,
                                struct powervr_pds_upload *upload_out,
                                pdsc_program **program_out);

/* Cache policy, exported for the host tests: find an exact (space, key) entry
 * and choose an eviction victim. Both return POWERVR_USC_CACHE_SLOTS when the
 * lookup misses or every slot is pinned.
 */
unsigned powervr_usc_cache_find(const struct powervr_usc_cache *cache,
                                enum powervr_usc_cache_space space,
                                uint64_t key);
unsigned powervr_usc_cache_victim(const struct powervr_usc_cache *cache);

#endif /* POWERVR_BATCH_H */
