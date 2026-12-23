/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_context.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "indices/u_primconvert.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_upload_mgr.h"

#include "powervr_batch.h"
#include "powervr_blit.h"
#include "powervr_draw.h"
#include "powervr_fence.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_state.h"
#include "powervr_transfer.h"

static void
powervr_context_destroy(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   /* Do not wait on a point that may never have been installed. If we
    * cannot prove quiescence we retain every owner, including the screen.
    */
   if (!powervr_context_wait_idle(ctx, POWERVR_WAIT_IDLE)) {
      mesa_loge("powervr: teardown could not prove the GPU is idle; "
                "retaining in-flight ownership");
      p_atomic_set(&ctx->screen->retain_on_teardown, 1);
      return;
   }

   powervr_batch_destroy(ctx->recording);

   /* Waits queued for work that was never submitted are plain references:
    * drop them without blocking on their points.
    */
   for (unsigned i = 0; i < ctx->num_pending_waits; i++)
      pctx->screen->fence_reference(pctx->screen, &ctx->pending_waits[i],
                                   NULL);
   ctx->num_pending_waits = 0;

   powervr_blit_destroy(pctx);

   powervr_query_fini(pctx);
   powervr_xfb_fini(pctx);

   powervr_framebuffer_idle_fini(ctx);
   powervr_framebuffer_state_unref(ctx->fb);

   powervr_vs_pds_cache_fini(&ctx->vs_pds_cache);

   if (ctx->last_submit) {
      pctx->screen->fence_reference(pctx->screen, &ctx->last_submit, NULL);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->stage); i++) {
      for (unsigned j = 0; j < ARRAY_SIZE(ctx->stage[i].const_bufs); j++) {
         pipe_resource_reference(&ctx->stage[i].const_bufs[j].buffer, NULL);
      }

      for (unsigned j = 0; j < ARRAY_SIZE(ctx->stage[i].shader_buffers); j++)
         pipe_resource_reference(&ctx->stage[i].shader_buffers[j].buffer,
                                 NULL);

      for (unsigned j = 0; j < ARRAY_SIZE(ctx->stage[i].images); j++)
         pipe_resource_reference(&ctx->stage[i].images[j].resource, NULL);
   }

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->vbufs); i++)
      pipe_vertex_buffer_unreference(&ctx->vbufs[i]);

   for (unsigned s = 0; s < ARRAY_SIZE(ctx->sampler_views); s++) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->sampler_views[s]); i++)
         pipe_sampler_view_reference(&ctx->sampler_views[s][i], NULL);
   }

   if (ctx->dummy_view)
      pctx->sampler_view_release(pctx, ctx->dummy_view);
   if (ctx->dummy_sampler_state)
      pctx->delete_sampler_state(pctx, ctx->dummy_sampler_state);

   powervr_timeline_unref(ctx->timeline);
   powervr_job_ctx_fini(&ctx->job);
   powervr_compute_ctx_fini(&ctx->compute);

   util_primconvert_destroy(ctx->primconvert);

   if (pctx->stream_uploader)
      u_upload_destroy(pctx->stream_uploader);

   if (pctx->const_uploader)
      u_upload_destroy(pctx->const_uploader);

   FREE(ctx);
}

static bool
powervr_context_drain_pending_waits(struct powervr_context *ctx)
{
   struct pipe_screen *pscreen = ctx->base.screen;

   while (ctx->num_pending_waits) {
      if (!powervr_fence_wait(ctx->pending_waits[0], OS_TIMEOUT_INFINITE,
                              POWERVR_WAIT_PENDING_FENCE)) {
         /* Keep the reference: releasing it would let the sync object die
          * while its point is still incomplete.
          */
         mesa_loge("powervr: cross-context wait failed; keeping the "
                   "dependency and gating submit");
         /* A map can drain waits while a non-conflicting batch is still
          * recording. Keep that case fail-closed: a later void FBO
          * rebind might otherwise preserve that batch across attachments.
          */
         if (ctx->recording)
            powervr_context_mark_sync_failed(ctx);
         else
            ctx->retry_pending_wait = true;
         return false;
      }

      pscreen->fence_reference(pscreen, &ctx->pending_waits[0], NULL);
      memmove(&ctx->pending_waits[0], &ctx->pending_waits[1],
              (ctx->num_pending_waits - 1) * sizeof(ctx->pending_waits[0]));
      ctx->num_pending_waits--;
   }

   ctx->retry_pending_wait = false;
   return true;
}

bool
powervr_context_retry_pending_waits(struct powervr_context *ctx)
{
   return !ctx->retry_pending_wait || powervr_context_drain_pending_waits(ctx);
}

bool
powervr_context_flush_recording(struct powervr_context *ctx)
{
   if (powervr_context_reset_status(ctx) != PIPE_NO_RESET ||
       !powervr_context_retry_pending_waits(ctx))
      return false;

   struct powervr_batch *batch = ctx->recording;
   ctx->recording = NULL;
   if (!batch)
      return true;

   if (!batch->has_draws && !batch->has_clear) {
      powervr_batch_destroy(batch);
      return true;
   }

   if (!powervr_batch_submit(batch)) {
      if (ctx->unproven != batch)
         powervr_batch_destroy(batch);
      return false;
   }

   powervr_context_reap_completed(ctx);
   return !ctx->sync_failed;
}

bool powervr_context_flush(struct powervr_context *ctx,
                           struct pipe_fence_handle **fence,
                           unsigned flags)
{
   /* The checked wait-all fallback covers every queued dependency even
    * without a fence out. The old tail still covers the context's own work.
    */
   bool ok = powervr_context_flush_recording(ctx) &&
             powervr_context_drain_pending_waits(ctx);

   if (fence) {
      struct pipe_screen *pscreen = ctx->base.screen;

      /* An empty fresh context still promises an exportable completion. */
      if (ok && !ctx->last_submit) {
         ctx->last_submit = powervr_fence_create(ctx, true);
         ok = ctx->last_submit != NULL;
      }
      pscreen->fence_reference(pscreen, fence, ok ? ctx->last_submit : NULL);
   }

   return ok;
}

static void
powervr_context_flush_cb(struct pipe_context *pctx,
                         struct pipe_fence_handle **fence,
                         unsigned flags)
{
   powervr_context_flush(powervr_context(pctx), fence, flags);
}

/* Order this context's next submission after work from another context.
 * The point is queued on the GPU timeline instead of blocking the CPU, so
 * a dEQP-style producer/consumer pair does not serialize threads.
 */
static void
powervr_fence_server_sync(struct pipe_context *pctx,
                          struct pipe_fence_handle *fence,
                          UNUSED uint64_t value)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_fence *f = (struct powervr_fence *)fence;

   /* No point means already signalled. */
   if (!f || !f->point.handle)
      return;

   /* A server wait orders subsequent commands, not earlier recording. */
   if (!powervr_context_flush_recording(ctx)) {
      powervr_context_mark_sync_failed(ctx);
      return;
   }

   ctx->barrier_needs_wait = true;

   /* A foreign handle belongs to another namespace. At capacity, wait
    * only on the incoming dependency: previously queued waits stay queued.
    */
   if (f->file != ctx->screen->sync_file ||
       ctx->num_pending_waits == ARRAY_SIZE(ctx->pending_waits)) {
      if (!powervr_fence_wait(fence, OS_TIMEOUT_INFINITE,
                              POWERVR_WAIT_SERVER_FENCE))
         powervr_context_mark_sync_failed(ctx);
      return;
   }

   pctx->screen->fence_reference(pctx->screen,
                                &ctx->pending_waits[ctx->num_pending_waits],
                                fence);
   ctx->num_pending_waits++;
}

static bool
powervr_batch_accesses_bo(const struct powervr_batch *batch,
                          const struct pvr_drm_bo *bo,
                          bool write);

static bool
powervr_overlap_bos_ok(const struct powervr_batch *a, const struct powervr_batch *b)
{
   util_dynarray_foreach (&a->bos, struct powervr_batch_bo_ref, ref) {
      if (pvr_drm_bo_is_shared(ref->bo) ||
          (ref->write && powervr_batch_accesses_bo(b, ref->bo, true)))
         return false;
   }
   return true;
}

/* The PR and final jobs retain their existing FIFO order on the fragment
 * queue. Only exempt GEOM from the newest final, never any older final.
 */
static const struct powervr_fence *
powervr_geom_tail(const struct powervr_context *ctx,
                   const struct powervr_batch *render)
{
   const struct powervr_fence *tail = (const struct powervr_fence *)ctx->last_submit;
   if (!render || !render->geom_overlap_safe || ctx->num_pending_waits ||
       ctx->barrier_needs_wait || list_is_empty(&ctx->submitted))
      return tail;

   const struct powervr_batch *prev =
      list_last_entry(&ctx->submitted, struct powervr_batch, link);
   if (prev->fence != ctx->last_submit || !prev->geom_overlap_safe ||
       prev->rt == render->rt || !powervr_overlap_bos_ok(render, prev) ||
       !powervr_overlap_bos_ok(prev, render))
      return tail;

   if (prev->link.prev == &ctx->submitted)
      return NULL; /* The prefix is already retired. */

   const struct powervr_batch *older =
      list_entry(prev->link.prev, struct powervr_batch, link);
   return (const struct powervr_fence *)older->fence;
}

unsigned
powervr_context_submit_waits(const struct powervr_context *ctx,
                             const struct powervr_batch *render,
                             struct pvr_drm_point *waits)
{
   unsigned count = 0;
   const struct powervr_fence *tail = powervr_geom_tail(ctx, render);

   if (ctx->timeline && tail && tail->point.handle)
      waits[count++] = tail->point;

   for (unsigned i = 0; i < ctx->num_pending_waits; i++) {
      const struct powervr_fence *f =
         (const struct powervr_fence *)ctx->pending_waits[i];
      unsigned j;

      /* Only points on the same ordered timeline can be collapsed to max.
       * This snapshot contains only local handles.
       */
      for (j = 0; j < count; j++) {
         if (waits[j].handle == f->point.handle &&
             waits[j].timeline == f->point.timeline) {
            waits[j].value = MAX2(waits[j].value, f->point.value);
            break;
         }
      }
      if (j == count)
         waits[count++] = f->point;
   }

   return count;
}

void
powervr_context_accept(struct powervr_context *ctx, struct powervr_batch *batch)
{
   struct pipe_screen *pscreen = ctx->base.screen;
   pscreen->fence_reference(pscreen, &ctx->last_submit, batch->fence);
   list_addtail(&batch->link, &ctx->submitted);

   for (unsigned i = 0; i < ctx->num_pending_waits; i++)
      pscreen->fence_reference(pscreen, &ctx->pending_waits[i], NULL);
   ctx->num_pending_waits = 0;

   util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
      if (ref->write && pvr_drm_bo_is_shared(ref->bo) &&
          !powervr_publish_bo_writers(ctx->screen, ref->bo)) {
         mesa_loge("powervr: writer publication failed after accepted work");
         powervr_context_mark_sync_failed(ctx);
      }
   }
}

void
powervr_context_quarantine(struct powervr_context *ctx, struct powervr_batch *batch)
{
   /* Under writer_lock: no exporter can miss potentially accepted writers. */
   ctx->unproven = batch;
   p_atomic_set(&ctx->screen->submit_unproven, 1);
   p_atomic_set(&ctx->screen->retain_on_teardown, 1);
   powervr_context_mark_sync_failed(ctx);
}

bool
powervr_context_wait_through(struct powervr_context *ctx,
                             struct powervr_batch *last,
                             bool dontblock,
                             enum powervr_wait_reason reason)
{
   if (ctx->unproven)
      return false;

   const uint64_t timeout = dontblock ? 0 : OS_TIMEOUT_INFINITE;
   if (!last)
      return true;

   /* A later point transitively waits on all earlier accepts, including
    * CDM. No such inference is made on the binary reference path.
    */
   const bool ordered = ctx->timeline != NULL;
   if (ordered) {
      enum powervr_wait_result result =
         powervr_fence_wait_status(last->fence, timeout, reason);
      if (result != POWERVR_WAIT_COMPLETE) {
         if (result == POWERVR_WAIT_ERROR || !dontblock)
            powervr_context_mark_sync_failed(ctx);
         return false;
      }
   }

   list_for_each_entry_safe (struct powervr_batch, batch, &ctx->submitted, link) {
      const bool reached_last = batch == last;
      if (!ordered) {
         enum powervr_wait_result result =
            powervr_fence_wait_status(batch->fence, timeout, reason);
         if (result != POWERVR_WAIT_COMPLETE) {
            if (result == POWERVR_WAIT_ERROR || !dontblock)
               powervr_context_mark_sync_failed(ctx);
            return false;
         }
      }
      list_del(&batch->link);
      powervr_batch_destroy(batch);
      if (reached_last)
         break;
   }

   powervr_writer_records_prune(ctx->screen);
   return true;
}

void powervr_context_mark_sync_failed(struct powervr_context *ctx)
{
   ctx->sync_failed = true;
}

enum pipe_reset_status
powervr_context_reset_status(struct powervr_context *ctx)
{
   return ctx->sync_failed || p_atomic_read(&ctx->screen->submit_unproven)
      ? PIPE_UNKNOWN_CONTEXT_RESET : PIPE_NO_RESET;
}

static enum pipe_reset_status
powervr_context_get_device_reset_status(struct pipe_context *pctx)
{
   return powervr_context_reset_status(powervr_context(pctx));
}

/* Does the batch touch bo with a conflicting access? A CPU writer conflicts
 * with any GPU access; a CPU reader only with a GPU write.
 */
static bool
powervr_batch_accesses_bo(const struct powervr_batch *batch,
                          const struct pvr_drm_bo *bo,
                          bool cpu_write)
{
   util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
      if (ref->bo == bo && (cpu_write || ref->write))
         return true;
   }

   return false;
}

bool powervr_context_sync_bo(struct powervr_context *ctx,
                             struct pvr_drm_bo *bo,
                             bool cpu_write,
                             bool dontblock,
                             enum powervr_wait_reason reason)
{
   if (!bo || powervr_context_reset_status(ctx) != PIPE_NO_RESET)
      return false;

   /* Flush a conflicting recording batch first: its queued work is not on
    * the submitted list yet. Its BO list already pins every framebuffer
    * attachment writable from creation.
    */
   if (ctx->recording &&
       powervr_batch_accesses_bo(ctx->recording, bo, cpu_write)) {
      if (dontblock)
         return false;

      if (!powervr_context_flush(ctx, NULL, 0))
         return false;
   }

   /* Queued cross-context waits are explicit dependencies: drain them before
    * touching the BO, but never block for a DONTBLOCK map.
    */
   if (ctx->num_pending_waits) {
      if (dontblock)
         return false;

      if (!powervr_context_drain_pending_waits(ctx))
         return false;
   }

   struct powervr_batch *last = NULL;

   list_for_each_entry (struct powervr_batch, batch, &ctx->submitted, link) {
      if (powervr_batch_accesses_bo(batch, bo, cpu_write))
         last = batch;
   }

   return powervr_context_wait_through(ctx, last, dontblock, reason);
}

/* Destroy submitted batches whose completion fence is already signalled. A
 * completed batch still pins its framebuffer state and HWRT dataset, so an
 * exact rebind would miss the idle list until it is reaped.
 */
void powervr_context_reap_completed(struct powervr_context *ctx)
{
   unsigned budget = 8;
   bool retired = false;
   list_for_each_entry_safe (struct powervr_batch, batch, &ctx->submitted, link) {
      if (!budget--)
         break;
      enum powervr_wait_result result =
         powervr_fence_wait_status(batch->fence, 0, POWERVR_WAIT_REAP);
      /* This is an opportunistic reap. An observation error is not
       * evidence of a reset and does not permit releasing any owners.
       * A future reap or checked wait can still establish completion.
       */
      if (result == POWERVR_WAIT_ERROR)
         break;
      if (result == POWERVR_WAIT_PENDING) {
         if (ctx->timeline)
            break;
         continue;
      }

      list_del(&batch->link);
      powervr_batch_destroy(batch);
      retired = true;
   }

   if (retired)
      powervr_writer_records_prune(ctx->screen);
}

bool powervr_context_wait_idle(struct powervr_context *ctx,
                               enum powervr_wait_reason reason)
{
   struct powervr_batch *last = list_is_empty(&ctx->submitted) ? NULL :
      list_last_entry(&ctx->submitted, struct powervr_batch, link);
   return powervr_context_wait_through(ctx, last, false, reason);
}

unsigned powervr_context_submitted_count(const struct powervr_context *ctx)
{
   unsigned count = 0;

   list_for_each_entry (struct powervr_batch, batch, &ctx->submitted, link)
      count++;

   return count;
}

bool powervr_context_wait_oldest(struct powervr_context *ctx)
{
   struct powervr_batch *batch;

   if (list_is_empty(&ctx->submitted))
      return true;

   batch = list_first_entry(&ctx->submitted, struct powervr_batch, link);

   return powervr_context_wait_through(ctx, batch, false, POWERVR_WAIT_PRESSURE);
}

static void
powervr_context_init_dummy_texture(struct powervr_context *ctx)
{
   struct pipe_resource templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 1,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_sampler_view view_templ = {
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .swizzle_r = PIPE_SWIZZLE_0,
      .swizzle_g = PIPE_SWIZZLE_0,
      .swizzle_b = PIPE_SWIZZLE_0,
      .swizzle_a = PIPE_SWIZZLE_1,
      .u.tex = { .first_level = 0, .last_level = 0 },
   };
   struct pipe_sampler_state sampler_templ = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_NEAREST,
      .mag_img_filter = PIPE_TEX_FILTER_NEAREST,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .max_lod = 1000.0f,
   };
   struct pipe_resource *tex = ctx->base.screen->resource_create(ctx->base.screen,
                                                                &templ);

   if (!tex)
      return;

   ctx->dummy_view = ctx->base.create_sampler_view(&ctx->base, tex,
                                                   &view_templ);
   pipe_resource_reference(&tex, NULL);

   ctx->dummy_sampler_state =
      ctx->base.create_sampler_state(&ctx->base, &sampler_templ);
}

struct pipe_context *
powervr_context_create(struct pipe_screen *pscreen, void *priv, unsigned flags)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct powervr_context *ctx;

   ctx = CALLOC_STRUCT(powervr_context);
   if (!ctx)
      return NULL;

   ctx->base.screen = pscreen;
   ctx->base.priv = priv;
   ctx->base.destroy = powervr_context_destroy;
   ctx->base.flush = powervr_context_flush_cb;
   ctx->base.fence_server_sync = powervr_fence_server_sync;
   ctx->base.get_device_reset_status = powervr_context_get_device_reset_status;

   ctx->screen = screen;
   list_inithead(&ctx->submitted);

   ctx->sample_mask = ~0u;
   ctx->sample_coverage = 1.0f;
   ctx->viewport = (struct pipe_viewport_state){
      .scale = { 1.0f, 1.0f, 1.0f },
      .translate = { 0.0f, 0.0f, 0.0f },
   };

   if (!powervr_job_ctx_init(screen, &ctx->job))
      goto err_free;

   if (!powervr_compute_ctx_init(screen, &ctx->compute))
      goto err_job;

   ctx->base.stream_uploader = u_upload_create_default(&ctx->base);
   if (!ctx->base.stream_uploader)
      goto err_compute;

   ctx->base.const_uploader =
      u_upload_clone(&ctx->base, ctx->base.stream_uploader);
   if (!ctx->base.const_uploader)
      goto err_destroy_stream_uploader;

   ctx->primconvert = util_primconvert_create(
      &ctx->base, BITFIELD_MASK(MESA_PRIM_TRIANGLE_FAN + 1));
   if (!ctx->primconvert) {
      u_upload_destroy(ctx->base.const_uploader);
      goto err_destroy_stream_uploader;
   }

   ctx->base.set_framebuffer_state = powervr_framebuffer_state_set;

   powervr_query_init(&ctx->base);
   powervr_xfb_init(&ctx->base);
   powervr_state_init(&ctx->base);
   powervr_sampler_init(&ctx->base);
   powervr_shader_context_init(&ctx->base);
   powervr_draw_init(&ctx->base);
   powervr_compute_init(&ctx->base);
   powervr_transfer_init(&ctx->base);
   powervr_blit_init(&ctx->base);

   powervr_context_init_dummy_texture(ctx);
   ctx->timeline = powervr_timeline_create(screen);

   return &ctx->base;

err_destroy_stream_uploader:
   u_upload_destroy(ctx->base.stream_uploader);

err_compute:
   powervr_compute_ctx_fini(&ctx->compute);

err_job:
   powervr_job_ctx_fini(&ctx->job);

err_free:
   FREE(ctx);
   return NULL;
}
