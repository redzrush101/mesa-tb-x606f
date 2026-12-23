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
   bool retain = false;

   /* If completion cannot be proven, freeing storage the GPU may still read
    * is worse than retaining it at teardown.
    */
   if (!powervr_context_wait_idle(ctx)) {
      mesa_loge("powervr: teardown could not prove the GPU is idle; "
                "retaining in-flight ownership");
      retain = true;
   }

   /* A compute submission whose completion wait failed is only released
    * once a later wait can prove the GPU is done with it.
    */
   powervr_compute_ctx_drain(ctx);
   if (ctx->compute.pending) {
      mesa_loge("powervr: teardown could not prove retained compute "
                "completion; retaining in-flight ownership");
      retain = true;
   }

   if (retain) {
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
      pipe_resource_reference(&ctx->vbufs[i].buffer.resource, NULL);

   for (unsigned s = 0; s < ARRAY_SIZE(ctx->sampler_views); s++) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->sampler_views[s]); i++)
         pipe_sampler_view_reference(&ctx->sampler_views[s][i], NULL);
   }

   if (ctx->dummy_view)
      pctx->sampler_view_release(pctx, ctx->dummy_view);
   if (ctx->dummy_sampler_state)
      pctx->delete_sampler_state(pctx, ctx->dummy_sampler_state);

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
      if (!powervr_fence_wait(ctx->screen, ctx->pending_waits[0],
                             OS_TIMEOUT_INFINITE)) {
         /* Keep the reference: releasing it would let the sync object die
          * while its point is still incomplete.
          */
         mesa_loge("powervr: cross-context wait failed; keeping the "
                   "dependency");
         return false;
      }

      pscreen->fence_reference(pscreen, &ctx->pending_waits[0], NULL);
      memmove(&ctx->pending_waits[0], &ctx->pending_waits[1],
              (ctx->num_pending_waits - 1) * sizeof(ctx->pending_waits[0]));
      ctx->num_pending_waits--;
   }

   return true;
}

bool powervr_context_flush(struct powervr_context *ctx,
                           struct pipe_fence_handle **fence,
                           unsigned flags)
{
   struct powervr_batch *batch = ctx->recording;
   struct pipe_fence_handle *done = NULL;
   bool ok = true, submitted = false;

   ctx->recording = NULL;

   if (batch) {
      ok = powervr_batch_submit(batch, &done);
      /* A batch with no hardware work is never queued: submit succeeds with
       * no fence. It must still be destroyed here or its uploads, render
       * target and framebuffer references leak.
       */
      if (!ok || !done)
         powervr_batch_destroy(batch);
   }

   if (done) {
      struct pipe_screen *pscreen = ctx->base.screen;

      submitted = true;
      pscreen->fence_reference(pscreen, &ctx->last_submit, done);
      pscreen->fence_reference(pscreen, &done, NULL);

      /* Retire completed batches, keeping the newest one so its fence stays
       * available for external publication.
       */
      list_for_each_entry_safe (struct powervr_batch, batch, &ctx->submitted,
                                link) {
         if (batch == list_last_entry(&ctx->submitted,
                                      struct powervr_batch,
                                      link))
            break;

         if (!powervr_fence_wait(ctx->screen, batch->fence, 0))
            break;

         list_del(&batch->link);
         powervr_batch_destroy(batch);
      }
   }

   /* A queued cross-context wait that no submission consumed still has to
    * be ordered before anything else observes the result.
    */
   if (ctx->num_pending_waits)
      ok = powervr_context_drain_pending_waits(ctx) && ok;

   /* A latched sync/publication failure keeps the genuine accepted fence
    * internal, but no later flush may report success or hand it out.
    */
   if (ctx->sync_failed)
      ok = false;

   if (fence) {
      struct pipe_screen *pscreen = ctx->base.screen;

      /* An empty flush on a fresh context has nothing to signal, but callers
       * (EGL sync creation, for one) treat a NULL fence as an error and
       * abort. Hand out an already-signaled fence instead.
       */
      if (!ctx->last_submit && ok) {
         struct pipe_fence_handle *signaled =
            powervr_fence_create(ctx->screen, (struct pvr_drm_point){ 0 });

         if (signaled) {
            pscreen->fence_reference(pscreen, &ctx->last_submit, signaled);
            pscreen->fence_reference(pscreen, &signaled, NULL);
         }
      }

      /* A failed submission has no completion to report: never hand out an
       * older batch's fence as if it covered the rejected work.
       */
      pscreen->fence_reference(pscreen, fence,
                              (!ctx->sync_failed && (submitted || ok))
                                 ? ctx->last_submit
                                 : NULL);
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

   /* A fence from another screen cannot be queued on this submission
    * timeline; order it on the CPU instead.
    */
   if (f->screen != ctx->screen) {
      powervr_fence_wait(f->screen, fence, OS_TIMEOUT_INFINITE);
      return;
   }

   if (ctx->num_pending_waits == ARRAY_SIZE(ctx->pending_waits)) {
      powervr_fence_wait(ctx->screen, fence, OS_TIMEOUT_INFINITE);
      return;
   }

   pctx->screen->fence_reference(pctx->screen,
                                &ctx->pending_waits[ctx->num_pending_waits],
                                fence);
   ctx->num_pending_waits++;
}

/* Wait for and destroy submitted batches up to and including last (NULL
 * means every batch). A failed wait keeps the remaining batches pinned.
 */
static bool
powervr_context_retire(struct powervr_context *ctx,
                       struct powervr_batch *last)
{
   list_for_each_entry_safe (struct powervr_batch, batch, &ctx->submitted,
                             link) {
      const bool reached_last = batch == last;

      /* A timeout does not make the hardware idle: keep this batch and every
       * later pin until completion is proven or the context is torn down.
       */
      if (!powervr_fence_wait(ctx->screen, batch->fence,
                             OS_TIMEOUT_INFINITE)) {
         mesa_loge("powervr: completion wait failed; keeping batches");
         return false;
      }

      list_del(&batch->link);
      powervr_batch_destroy(batch);

      powervr_writer_records_prune(ctx->screen);

      if (reached_last)
         break;
   }

   return true;
}

bool powervr_context_wait_on_bo(struct powervr_context *ctx,
                                struct pvr_drm_bo *bo)
{
   struct powervr_batch *last = NULL;

   /* A BO can be referenced by several in-flight batches. Waiting on the
    * first match would leave later users running while the CPU touches the
    * same memory, so locate the last matching submission.
    */
   list_for_each_entry (struct powervr_batch, batch, &ctx->submitted, link) {
      util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
         if (ref->bo == bo) {
            last = batch;
            break;
         }
      }
   }

   if (!last)
      return true;

   return powervr_context_retire(ctx, last);
}

void powervr_context_mark_sync_failed(struct powervr_context *ctx)
{
   ctx->sync_failed = true;
}

enum pipe_reset_status
powervr_context_reset_status(struct powervr_context *ctx)
{
   return ctx->sync_failed ? PIPE_UNKNOWN_CONTEXT_RESET : PIPE_NO_RESET;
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

/* A bound framebuffer's attachments are written by the recording batch even
 * before its submit adds them to the BO list.
 */
static bool
powervr_context_fb_accesses_bo(const struct powervr_context *ctx,
                               const struct pvr_drm_bo *bo)
{
   const struct powervr_framebuffer_state *fb = ctx->fb;

   if (!fb)
      return false;

   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present && fb->base.cbufs[i].texture &&
          powervr_resource(fb->base.cbufs[i].texture)->bo == bo)
         return true;
   }

   return fb->has_zs && fb->base.zsbuf.texture &&
          powervr_resource(fb->base.zsbuf.texture)->bo == bo;
}

bool powervr_context_sync_bo(struct powervr_context *ctx,
                             struct pvr_drm_bo *bo,
                             bool cpu_write,
                             bool dontblock)
{
   if (!bo)
      return false;

   /* Flush a conflicting recording batch first: its queued work is not on
    * the submitted list yet.
    */
   if (ctx->recording &&
       (powervr_batch_accesses_bo(ctx->recording, bo, cpu_write) ||
        powervr_context_fb_accesses_bo(ctx, bo))) {
      if (dontblock)
         return false;

      if (!powervr_context_flush(ctx, NULL, 0))
         return false;
   }

   /* Retained compute submissions whose completion was never proven. */
   if (powervr_compute_ctx_accesses_bo(ctx, bo, cpu_write)) {
      if (dontblock)
         return false;

      powervr_compute_ctx_drain(ctx);

      if (powervr_compute_ctx_accesses_bo(ctx, bo, cpu_write))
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

   if (!last)
      return true;

   if (dontblock) {
      if (!powervr_fence_wait(ctx->screen, last->fence, 0))
         return false;
   }

   return powervr_context_retire(ctx, last);
}

/* Destroy submitted batches whose completion fence is already signalled. A
 * completed batch still pins its framebuffer state and HWRT dataset, so an
 * exact rebind would miss the idle list until it is reaped.
 */
void powervr_context_reap_completed(struct powervr_context *ctx)
{
   list_for_each_entry_safe (struct powervr_batch, batch, &ctx->submitted,
                             link) {
      if (!powervr_fence_wait(ctx->screen, batch->fence, 0))
         continue;

      list_del(&batch->link);
      powervr_batch_destroy(batch);
   }

   powervr_writer_records_prune(ctx->screen);
}

bool powervr_context_wait_idle(struct powervr_context *ctx)
{
   return powervr_context_retire(ctx, NULL);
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

   if (!powervr_fence_wait(ctx->screen, batch->fence, OS_TIMEOUT_INFINITE)) {
      mesa_loge("powervr: oldest submission completion wait failed; "
                "keeping it pinned");
      powervr_context_mark_sync_failed(ctx);
      return false;
   }

   list_del(&batch->link);
   powervr_batch_destroy(batch);

   powervr_writer_records_prune(ctx->screen);

   return true;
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
