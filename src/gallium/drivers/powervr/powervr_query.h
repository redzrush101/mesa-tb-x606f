/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_QUERY_H
#define POWERVR_QUERY_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"
#include "util/list.h"
#include "util/u_dynarray.h"

#include "winsys/pvr_drm.h"

struct pipe_context;
struct powervr_batch;
struct powervr_context;

/* Gallium keeps pipe_query opaque; the driver owns the real object. */
struct pipe_query {
   int dummy;
};

/* One GPU segment of an occlusion query: a visibility counter slot written
 * by one submitted batch. The fence records when the slot is final.
 */
struct powervr_query_segment {
   uint32_t slot;
   struct pipe_fence_handle *fence;
};

struct powervr_query_generation {
   struct util_dynarray segments;

   /* Accumulated value of the removed prefix segments. Once every segment is
    * folded the result is cached, so a repeated get_query_result returns the
    * same value without rereading (possibly reused) slots.
    */
   uint64_t result;
   bool ready;
};

struct powervr_query {
   struct pipe_query base;

   struct powervr_context *ctx;
   unsigned type;

   bool active;
   union pipe_query_result xfb_result;

   /* One generation per begin/end pair. A new begin before the previous
    * result was fetched keeps the old generation alive until its fences
    * complete; only the last generation answers get_query_result.
    */
   struct util_dynarray generations;
   unsigned current;

   struct list_head link;
};

struct powervr_query_state {
   /* Visibility counter bank on the DRM VIS_TEST heap. Slots are 4-byte
    * counters indexed by the 14-bit TA_STATE_ISPCTL.visreg field.
    */
   struct pvr_drm_bo *vis_bo;
   struct pvr_drm_vma *vis_vma;
   uint32_t *vis_map;
   pvr_dev_addr_t vis_addr;
   uint32_t vis_slots;
   uint32_t *vis_used;

   struct powervr_query *active;
   bool paused;

   /* Every live query object, for releasing visibility slots of completed
    * generations when the bank is exhausted.
    */
   struct list_head queries;

   /* Queries whose last completion could not be proved on destroy. Their
    * slots stay owned until a later sweep proves them complete.
    */
   struct list_head orphaned_queries;

   /* GL conditional render state. */
   struct pipe_query *render_cond_query;
   bool render_cond_condition;
   unsigned render_cond_mode;
};

void powervr_query_init(struct pipe_context *pctx);
void powervr_query_fini(struct pipe_context *pctx);

/* Reserve the visibility slot of this batch (once per batch). Returns true
 * with *slot_out = UINT32_MAX when no query is active, and false when a slot
 * is required but unavailable: the draw must then be rejected rather than
 * silently disabling visibility.
 */
bool powervr_query_prepare_batch(struct powervr_context *ctx,
                                struct powervr_batch *batch,
                                uint32_t *slot_out);

/* Attach the batch fence to the visibility segment it used, if any. */
void powervr_query_batch_submitted(struct powervr_context *ctx,
                                  struct powervr_batch *batch);
void powervr_query_batch_aborted(struct powervr_context *ctx,
                                struct powervr_batch *batch);

/* Device address of the visibility bank for CR_ISP_OCLQRY_BASE. */
pvr_dev_addr_t powervr_query_vis_addr(struct powervr_context *ctx);

/* Whether the batch needs DRM_PVR_SUBMIT_JOB_FRAG_CMD_GET_VIS_RESULTS. */
bool powervr_query_batch_has_visibility(const struct powervr_batch *batch);

/* Pause/resume the active query around unqueried work. */
void powervr_query_set_active(struct powervr_context *ctx, bool enable);

/* Conditional render check for the draw path. True means the draw runs. */
bool powervr_query_render_condition(struct powervr_context *ctx);

#endif /* POWERVR_QUERY_H */
