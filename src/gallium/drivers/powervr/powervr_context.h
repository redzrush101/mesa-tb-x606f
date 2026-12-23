/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_CONTEXT_H
#define POWERVR_CONTEXT_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"

#include "util/list.h"
#include "util/macros.h"

#include "powervr_compute.h"
#include "powervr_fb.h"
#include "powervr_job.h"
#include "powervr_query.h"
#include "powervr_vs_pds.h"
#include "powervr_xfb.h"

/* Cross-context sync points a submission can wait on. Overflow falls back
 * to a CPU wait, so this is a latency bound, not a correctness limit.
 */
#define POWERVR_MAX_PENDING_WAITS 8

/* Groups of context state whose last recorded use is tracked so repeated
 * draws can reuse the batch-pinned variant without redoing the full variant
 * lookup. A bit is set when the corresponding state changed since the last
 * complete draw and cleared only after a successful draw consumed it.
 *
 * This is bookkeeping for a cache decision, not a second copy of the state:
 * the draw path still reads the real context fields for every packet.
 */
enum powervr_dirty_group {
   POWERVR_DIRTY_VS_KEY = BITFIELD_BIT(0),
   POWERVR_DIRTY_FS_KEY = BITFIELD_BIT(1),
   POWERVR_DIRTY_CS_KEY = BITFIELD_BIT(2),
   POWERVR_DIRTY_VERTEX_FETCH = BITFIELD_BIT(3),
   POWERVR_DIRTY_DESC_VS = BITFIELD_BIT(4),
   POWERVR_DIRTY_DESC_FS = BITFIELD_BIT(5),
   POWERVR_DIRTY_FS_KICK = BITFIELD_BIT(6),
   POWERVR_DIRTY_FS_COEFF = BITFIELD_BIT(7),
   POWERVR_DIRTY_FS_META = BITFIELD_BIT(8),
   POWERVR_DIRTY_PPP_ISP = BITFIELD_BIT(9),
   POWERVR_DIRTY_PPP_DSA = BITFIELD_BIT(10),
   POWERVR_DIRTY_VIEWPORT_SCISSOR = BITFIELD_BIT(11),
   POWERVR_DIRTY_VDM_VS = BITFIELD_BIT(12),
   POWERVR_DIRTY_STAGE_DESC0 = BITFIELD_BIT(13),
   POWERVR_DIRTY_STAGE_DESC1 = BITFIELD_BIT(14),
   POWERVR_DIRTY_STAGE_DESC2 = BITFIELD_BIT(15),
   POWERVR_DIRTY_STAGE_DESC3 = BITFIELD_BIT(16),
   POWERVR_DIRTY_STENCIL_REF = BITFIELD_BIT(17),
   POWERVR_DIRTY_SAMPLE_STATE = BITFIELD_BIT(18),
   POWERVR_DIRTY_BLEND_COLOR = BITFIELD_BIT(19),
   POWERVR_DIRTY_QUERY = BITFIELD_BIT(20),
   POWERVR_DIRTY_XFB = BITFIELD_BIT(21),
   POWERVR_DIRTY_FB = BITFIELD_BIT(22),
   /* General invalidation: blits, clears, replay and other internal draws
    * that clobber context fields outside the normal setters.
    */
   POWERVR_DIRTY_CACHE = BITFIELD_BIT(23),

   POWERVR_DIRTY_ALL = (POWERVR_DIRTY_CACHE << 1) - 1,
};

/* Inputs of the variant key: a change here requires a new lookup. */
#define POWERVR_DIRTY_VARIANT_MASK                                       \
   (POWERVR_DIRTY_VS_KEY | POWERVR_DIRTY_FS_KEY | POWERVR_DIRTY_CS_KEY | \
    POWERVR_DIRTY_FB)

/* Everything derived from the bound shaders. A shader change fans out to
 * these groups instead of only marking its own key bit.
 */
#define POWERVR_DIRTY_SHADER_FANOUT                                          \
   (POWERVR_DIRTY_VS_KEY | POWERVR_DIRTY_FS_KEY | POWERVR_DIRTY_CS_KEY |      \
    POWERVR_DIRTY_DESC_VS | POWERVR_DIRTY_DESC_FS | POWERVR_DIRTY_FS_KICK |   \
    POWERVR_DIRTY_FS_COEFF | POWERVR_DIRTY_FS_META | POWERVR_DIRTY_PPP_ISP |  \
    POWERVR_DIRTY_VDM_VS)

/* Conditions for bypassing the variant hash lookup with the batch-pinned
 * variant. Vertex fetch is deliberately absent: rebinding vertex buffers
 * only changes addresses that the vertex PDS recipe repatches, so the
 * variant stays valid.
 */
#define POWERVR_DIRTY_FAST_DRAW_MASK                                       \
   (POWERVR_DIRTY_VARIANT_MASK | POWERVR_DIRTY_DESC_VS |                   \
    POWERVR_DIRTY_DESC_FS | POWERVR_DIRTY_FS_KICK |                        \
    POWERVR_DIRTY_FS_COEFF | POWERVR_DIRTY_FS_META |                       \
    POWERVR_DIRTY_PPP_ISP | POWERVR_DIRTY_PPP_DSA |                        \
    POWERVR_DIRTY_VDM_VS | POWERVR_DIRTY_VIEWPORT_SCISSOR)

struct powervr_batch;
struct powervr_blend_state;
struct powervr_blit;
struct powervr_dsa_state;
struct powervr_rasterizer_state;
struct powervr_screen;
struct powervr_shader_state;
struct powervr_vertex_elements_state;
struct powervr_variant;

struct powervr_stage_state {
   struct pipe_constant_buffer const_bufs[PIPE_MAX_CONSTANT_BUFFERS];

   struct pipe_shader_buffer shader_buffers[PIPE_MAX_SHADER_BUFFERS];
   unsigned shader_buffer_writable_mask;
   unsigned num_shader_buffers;

   struct pipe_image_view images[PIPE_MAX_SHADER_IMAGES];
   unsigned num_images;
};

struct powervr_context {
   struct pipe_context base;

   struct powervr_screen *screen;
   struct primconvert_context *primconvert;
   bool converting_prim;

   struct powervr_job_ctx job;

   struct powervr_framebuffer_state *fb;
   struct powervr_batch *recording;
   struct list_head submitted;

   /* Retired framebuffer states for exact rebinds. */
   struct powervr_idle_fb idle_fb[POWERVR_FB_IDLE_ENTRIES];
   uint64_t idle_fb_bytes;
   uint64_t idle_fb_clock;

   /* Internal GPU blit/mipmap state and shaders. */
   struct powervr_blit *blit;

   /* Completion fence of the most recent submission. */
   struct pipe_fence_handle *last_submit;

   /* Fences queued by fence_server_sync. The next submission waits on
    * their points on the GPU; the references keep the sync objects alive
    * until it does.
    */
   struct pipe_fence_handle *pending_waits[POWERVR_MAX_PENDING_WAITS];
   unsigned num_pending_waits;

   /* Last point this context signalled on the screen submission timeline. */
   uint64_t timeline_tail;

   struct powervr_shader_state *vs;
   struct powervr_shader_state *fs;
   struct powervr_shader_state *cs;
   struct powervr_stage_state stage[MESA_SHADER_STAGES];

   /* Compute Data Master context, separate from the render job context. */
   struct powervr_compute_ctx compute;

   struct powervr_blend_state *blend;
   struct powervr_dsa_state *dsa;
   struct powervr_rasterizer_state *rasterizer;
   struct powervr_vertex_elements_state *velems;

   struct pipe_vertex_buffer vbufs[PIPE_MAX_ATTRIBS];
   unsigned num_vbufs;

   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor;
   bool scissor_enabled;

   struct pipe_blend_color blend_color;
   struct pipe_stencil_ref stencil_ref;
   uint32_t sample_mask;
   unsigned min_samples;
   float sample_coverage;
   bool sample_coverage_invert;

   void *sampler_states[MESA_SHADER_STAGES][PIPE_MAX_SAMPLERS];
   struct pipe_sampler_view *
      sampler_views[MESA_SHADER_STAGES][PIPE_MAX_SAMPLERS];

   /* 1x1 fallback texture for unbound units and the matching sampler. */
   struct pipe_sampler_view *dummy_view;
   void *dummy_sampler_state;

   /* Visibility/occlusion query and conditional render state. */
   struct powervr_query_state query;

   /* Transform feedback targets and stream-out counters. */
   struct powervr_xfb_state *xfb;

   /* Whether the draw variant compiled without half-z normalization. */
   bool variant_clip_halfz;

   /* State changed since the last complete draw, see powervr_dirty_group. */
   uint32_t dirty;

   /* A synchronization or publication step failed irrecoverably. Latched
    * until context destruction so later work is not reported as successful.
    */
   bool sync_failed;

   /* Batch-pinned variant of the last successful eligible draw, borrowed:
    * the recording batch owns the reference. Cleared whenever the state it
    * was selected from changes or the batch goes away.
    */
   struct powervr_batch *fast_batch;
   struct powervr_variant *fast_variant;

   /* Generated vertex-primary PDS recipes reused across draws. */
   struct powervr_vs_pds_cache vs_pds_cache;
};

static inline struct powervr_context *
powervr_context(struct pipe_context *pctx)
{
   return (struct powervr_context *)pctx;
}

/* Record that state in the given groups changed. Any change invalidates the
 * batch-pinned variant: it was selected from the previous state.
 */
static inline void
powervr_dirty_mark(struct powervr_context *ctx, uint32_t bits)
{
   ctx->dirty |= bits;
   ctx->fast_batch = NULL;
   ctx->fast_variant = NULL;
}

/* A shader change fans out to every group derived from it. */
static inline void
powervr_dirty_shader_changed(struct powervr_context *ctx)
{
   powervr_dirty_mark(ctx, POWERVR_DIRTY_SHADER_FANOUT);
}

/* Commit the shadow after a successful complete draw: every group has been
 * consumed by the recorded geometry.
 */
static inline void
powervr_dirty_commit(struct powervr_context *ctx)
{
   ctx->dirty = 0;
}

/* A failed or partial emission cannot prove which groups were consumed. */
static inline void
powervr_dirty_rollback(struct powervr_context *ctx)
{
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

struct pipe_context *
powervr_context_create(struct pipe_screen *pscreen, void *priv, unsigned flags);

/* Flush the recording batch. If fence is non-NULL it receives a reference to
 * the completion fence (or NULL for an empty batch).
 */
bool powervr_context_flush(struct powervr_context *ctx,
                           struct pipe_fence_handle **fence,
                           unsigned flags);

/* Wait for every submitted batch touching the given BO. Returns false if the
 * completion wait failed; in that case the batches stay pinned.
 */
bool powervr_context_wait_on_bo(struct powervr_context *ctx,
                                struct pvr_drm_bo *bo);

/* Order CPU access to bo against pending GPU work: flush a conflicting
 * recording batch, drain queued cross-context waits when blocking, and check
 * the last conflicting submitted batch (or retained compute access). With
 * dontblock, never blocks: a pending conflict returns false.
 */
bool powervr_context_sync_bo(struct powervr_context *ctx,
                             struct pvr_drm_bo *bo,
                             bool cpu_write,
                             bool dontblock);

/* Latch an unrecoverable sync/publication failure on this context. */
void powervr_context_mark_sync_failed(struct powervr_context *ctx);

/* PIPE_NO_RESET, or PIPE_UNKNOWN_CONTEXT_RESET once a sync step failed. */
enum pipe_reset_status
powervr_context_reset_status(struct powervr_context *ctx);

/* Wait for all submitted work. Returns false if the completion wait failed;
 * in that case the batches stay pinned.
 */
bool powervr_context_wait_idle(struct powervr_context *ctx);

/* Number of accepted submissions still owned by this context. */
unsigned powervr_context_submitted_count(const struct powervr_context *ctx);

/* Checked wait/retire of the oldest accepted submission only. Returns false
 * if the wait failed; the batch then stays pinned. */
bool powervr_context_wait_oldest(struct powervr_context *ctx);

/* Destroy submitted batches whose completion fence is already signalled.
 * Called before a render target reuse lookup so a completed batch stops
 * pinning its framebuffer state and dataset.
 */
void powervr_context_reap_completed(struct powervr_context *ctx);

#endif /* POWERVR_CONTEXT_H */
