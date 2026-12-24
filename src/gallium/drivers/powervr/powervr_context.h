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
#include "powervr_fence.h"
#include "powervr_job.h"
#include "powervr_query.h"
#include "powervr_vs_pds.h"
#include "powervr_xfb.h"

/* Cross-context sync points a submission can wait on. Overflow falls back
 * to a CPU wait, so this is a latency bound, not a correctness limit.
 */
#define POWERVR_MAX_PENDING_WAITS 8

/* Producers since the last admitted draw. Products belong to the batch. */
enum powervr_dirty_group {
   POWERVR_DIRTY_KEY = BITFIELD_BIT(0),
   POWERVR_DIRTY_VFETCH = BITFIELD_BIT(1),
   POWERVR_DIRTY_VSHAPE = BITFIELD_BIT(2),
   POWERVR_DIRTY_VS_DESC = BITFIELD_BIT(3),
   POWERVR_DIRTY_FS_DESC = BITFIELD_BIT(4),
   POWERVR_DIRTY_FS_DYNAMIC = BITFIELD_BIT(5),
   POWERVR_DIRTY_PPP_MISC = BITFIELD_BIT(6),
   POWERVR_DIRTY_ALL = BITFIELD_MASK(7),
};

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
   uint32_t user_cb_mask;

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

   struct list_head idle_datasets;
   unsigned num_idle_datasets;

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
   bool retry_pending_wait;

   struct powervr_timeline *timeline;

   /* A submit ioctl failed after entering the kernel. Do not query or
    * publish its point, which may not exist, or free any of its owners.
    */
   struct powervr_batch *unproven;
   bool barrier_needs_wait;
   bool indirect_draw_readback;

   /* Idle CPU mappings only; each entry owns one winsys map reference and
    * one PRIME fd, but never an active DMA-BUF sync epoch.
    */
   struct powervr_idle_map {
      struct pvr_drm_bo *bo;
      void *map;
      int fd;
   } idle_maps[4];
   unsigned idle_map_next;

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

   bool internal_draw;
   uint32_t draw_dirty;

   /* A synchronization or publication step failed irrecoverably. Latched
    * until context destruction so later work is not reported as successful.
    */
   bool sync_failed;

   /* Generated vertex-primary PDS recipes reused across draws. */
   struct powervr_vs_pds_cache vs_pds_cache;
};

static inline struct powervr_context *
powervr_context(struct pipe_context *pctx)
{
   return (struct powervr_context *)pctx;
}

static inline void
powervr_dirty_mark(struct powervr_context *ctx, uint32_t bits)
{
   ctx->draw_dirty |= bits;
}

static inline void
powervr_dirty_descriptor(struct powervr_context *ctx, mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_VERTEX)
      powervr_dirty_mark(ctx, POWERVR_DIRTY_VS_DESC);
   else if (stage == MESA_SHADER_FRAGMENT)
      powervr_dirty_mark(ctx, POWERVR_DIRTY_FS_DESC);
}

struct pipe_context *
powervr_context_create(struct pipe_screen *pscreen, void *priv, unsigned flags);

/* Flush the recording batch. If fence is non-NULL it receives a reference to
 * the completion fence (or NULL for an empty batch).
 */
bool powervr_context_flush(struct powervr_context *ctx,
                           struct pipe_fence_handle **fence,
                           unsigned flags);

bool powervr_context_drain_pending_waits(struct powervr_context *ctx);

/* No-op unless an earlier CPU drain failed before any recording began. */
static inline bool
powervr_context_retry_pending_waits(struct powervr_context *ctx)
{
   return likely(!ctx->retry_pending_wait) ||
          powervr_context_drain_pending_waits(ctx);
}

/* Internal flush for CDM: cut recording, preserving normal queued GPU waits. */
bool powervr_context_flush_recording(struct powervr_context *ctx);
unsigned powervr_context_submit_waits(const struct powervr_context *ctx,
                                      const struct powervr_batch *render,
                                      struct pvr_drm_point *waits);
void powervr_context_accept(struct powervr_context *ctx,
                            struct powervr_batch *batch);
void powervr_context_quarantine(struct powervr_context *ctx,
                                struct powervr_batch *batch);

bool powervr_context_wait_through(struct powervr_context *ctx,
                                  struct powervr_batch *last,
                                  bool dontblock,
                                  enum powervr_wait_reason reason);

/* Order CPU access to bo against pending GPU work: flush a conflicting
 * recording batch, drain queued cross-context waits when blocking, and check
 * the last conflicting submitted batch (or retained compute access). With
 * dontblock, never blocks: a pending conflict returns false.
 */
bool powervr_context_sync_bo(struct powervr_context *ctx,
                             struct pvr_drm_bo *bo,
                             bool cpu_write,
                             bool dontblock,
                             enum powervr_wait_reason reason);

/* Latch an unrecoverable sync/publication failure on this context. */
void powervr_context_mark_sync_failed(struct powervr_context *ctx);

/* PIPE_NO_RESET, or PIPE_UNKNOWN_CONTEXT_RESET once a sync step failed. */
enum pipe_reset_status
powervr_context_reset_status(struct powervr_context *ctx);

/* Wait for all submitted work. Returns false if the completion wait failed;
 * in that case the batches stay pinned.
 */
bool powervr_context_wait_idle(struct powervr_context *ctx,
                               enum powervr_wait_reason reason);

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
