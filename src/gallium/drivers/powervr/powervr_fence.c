/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_fence.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <xf86drm.h>

#include "pipe/p_screen.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "winsys/pvr_drm.h"

#include "powervr_context.h"
#include "powervr_screen.h"

struct powervr_wait_stats {
   uint64_t count, ns, pending, errors;
};

/* A CLOEXEC dup, not a new open: the handle namespace must stay the same.
 * Fences and timelines can outlive their producer context.
 */
struct powervr_sync_file {
   struct pipe_reference reference;
   int fd;
   struct powervr_wait_stats (*stats)[2][2]; /* reason, timeline, poll */
};

struct powervr_timeline {
   struct pipe_reference reference;
   struct powervr_sync_file *file;
   uint32_t handle;
   uint64_t next;
};

static void
powervr_sync_file_unref(struct powervr_sync_file *file)
{
   static const char *names[] = {
      [POWERVR_WAIT_CLIENT] = "client",
      [POWERVR_WAIT_MAP_READ] = "map-read",
      [POWERVR_WAIT_MAP_WRITE] = "map-write",
      [POWERVR_WAIT_UPLOAD] = "upload",
      [POWERVR_WAIT_CPU_RESOLVE] = "cpu-resolve",
      [POWERVR_WAIT_DMA_START] = "dma-buf-start",
      [POWERVR_WAIT_DMA_END] = "dma-buf-end",
      [POWERVR_WAIT_QUERY] = "query",
      [POWERVR_WAIT_QUERY_PRESSURE] = "query-pressure",
      [POWERVR_WAIT_INDIRECT_DRAW] = "draw-indirect",
      [POWERVR_WAIT_PUBLISH] = "publish-fallback",
      [POWERVR_WAIT_WRITER_REAP] = "writer-reap",
      [POWERVR_WAIT_PENDING_FENCE] = "pending-fence",
      [POWERVR_WAIT_SERVER_FENCE] = "server-fence",
      [POWERVR_WAIT_BARRIER] = "barrier",
      [POWERVR_WAIT_CDM_PREDECESSOR] = "cdm-predecessor",
      [POWERVR_WAIT_CDM_COMPLETE] = "cdm-complete",
      [POWERVR_WAIT_PRESSURE] = "resident-pressure",
      [POWERVR_WAIT_REAP] = "reap",
      [POWERVR_WAIT_IDLE] = "idle",
   };
   STATIC_ASSERT(ARRAY_SIZE(names) == POWERVR_WAIT_REASONS);

   if (!file || !pipe_reference(&file->reference, NULL))
      return;

   if (file->stats) {
      for (unsigned r = 0; r < ARRAY_SIZE(names); r++) {
         for (unsigned t = 0; t < 2; t++) {
            for (unsigned p = 0; p < 2; p++) {
               const struct powervr_wait_stats *s = &file->stats[r][t][p];
               if (s->count)
                  mesa_logi("powervr: wait %s %s %s count=%" PRIu64
                            " ns=%" PRIu64 " pending=%" PRIu64 " errors=%" PRIu64,
                            names[r], (r == POWERVR_WAIT_DMA_START ||
                                       r == POWERVR_WAIT_DMA_END) ? "dma-buf" :
                                      t ? "timeline" : "binary",
                            p ? "poll" : "nonzero", s->count, s->ns,
                            s->pending, s->errors);
            }
         }
      }
   }

   FREE(file->stats);
   close(file->fd);
   FREE(file);
}

bool
powervr_sync_init(struct powervr_screen *screen)
{
   struct powervr_sync_file *file = CALLOC_STRUCT(powervr_sync_file);
   if (!file)
      return false;

   file->fd = fcntl(pvr_drm_fd(screen->drm), F_DUPFD_CLOEXEC, 0);
   if (file->fd < 0) {
      FREE(file);
      return false;
   }

   pipe_reference_init(&file->reference, 1);
   if (debug_get_bool_option("POWERVR_WAIT_STATS", false))
      file->stats = calloc(POWERVR_WAIT_REASONS, sizeof(*file->stats));
   screen->wait_stats = file->stats != NULL;
   screen->sync_file = file;

   uint64_t supported = 0;
   screen->async_chain_enabled =
      debug_get_bool_option("POWERVR_ASYNC_CHAIN", true) &&
      !drmGetCap(file->fd, DRM_CAP_SYNCOBJ_TIMELINE, &supported) && supported;
   screen->geom_frag_overlap =
      debug_get_bool_option("POWERVR_GEOM_FRAG_OVERLAP", false);
   return true;
}

void
powervr_sync_fini(struct powervr_screen *screen)
{
   powervr_sync_file_unref(screen->sync_file);
}

struct powervr_timeline *
powervr_timeline_create(struct powervr_screen *screen)
{
   if (!screen->async_chain_enabled)
      return NULL;

   struct powervr_timeline *timeline = CALLOC_STRUCT(powervr_timeline);
   if (!timeline)
      return NULL;

   timeline->file = screen->sync_file;
   if (drmSyncobjCreate(timeline->file->fd, 0, &timeline->handle)) {
      FREE(timeline);
      return NULL;
   }

   pipe_reference_init(&timeline->reference, 1);
   pipe_reference(NULL, &timeline->file->reference);
   return timeline;
}

void
powervr_timeline_unref(struct powervr_timeline *timeline)
{
   if (timeline && pipe_reference(&timeline->reference, NULL)) {
      drmSyncobjDestroy(timeline->file->fd, timeline->handle);
      powervr_sync_file_unref(timeline->file);
      FREE(timeline);
   }
}

static void
powervr_fence_destroy(struct powervr_fence *fence)
{
   if (fence->timeline)
      powervr_timeline_unref(fence->timeline);
   else if (fence->point.handle)
      drmSyncobjDestroy(fence->file->fd, fence->point.handle);

   powervr_sync_file_unref(fence->file);
   FREE(fence);
}

struct pipe_fence_handle *
powervr_fence_create(struct powervr_context *ctx, bool signaled)
{
   struct powervr_fence *fence = CALLOC_STRUCT(powervr_fence);
   if (!fence)
      return NULL;

   fence->file = ctx->screen->sync_file;
   if (!signaled) {
      if (ctx->timeline) {
         if (ctx->timeline->next == UINT64_MAX)
            goto fail;

         fence->timeline = ctx->timeline;
         pipe_reference(NULL, &fence->timeline->reference);
         fence->point = (struct pvr_drm_point){
            .handle = fence->timeline->handle,
            .timeline = true,
            .value = ++fence->timeline->next,
         };
      } else if (drmSyncobjCreate(fence->file->fd, 0, &fence->point.handle)) {
         goto fail;
      }
   }

   pipe_reference_init(&fence->reference, 1);
   pipe_reference(NULL, &fence->file->reference);
   return (struct pipe_fence_handle *)fence;

fail:
   FREE(fence);
   return NULL;
}

static void
powervr_fence_reference(struct pipe_screen *pscreen,
                        struct pipe_fence_handle **ptr,
                        struct pipe_fence_handle *fence)
{
   struct powervr_fence *old = (struct powervr_fence *)*ptr;
   struct powervr_fence *new = (struct powervr_fence *)fence;

   if (pipe_reference(old ? &old->reference : NULL,
                      new ? &new->reference : NULL))
      powervr_fence_destroy(old);

   *ptr = fence;
}

void
powervr_wait_record(struct powervr_sync_file *file,
                    enum powervr_wait_reason reason, bool timeline,
                    bool poll, uint64_t ns, int ret)
{
   struct powervr_wait_stats *s = &file->stats[reason][timeline][poll];
   p_atomic_inc(&s->count);
   p_atomic_add(&s->ns, ns);
   if (ret == -ETIME || ret == -ETIMEDOUT)
      p_atomic_inc(&s->pending);
   else if (ret)
      p_atomic_inc(&s->errors);
}

static int
powervr_syncobj_wait_once(const struct powervr_fence *f, int64_t deadline)
{
   /* libdrm's wait wrappers implicitly loop on EAGAIN/EINTR. Keep the
    * retry policy here so even a failed nonblocking poll stays bounded.
    */
   if (f->point.timeline) {
      struct drm_syncobj_timeline_wait args = {
         .handles = (uintptr_t)&f->point.handle,
         .points = (uintptr_t)&f->point.value,
         .timeout_nsec = deadline,
         .count_handles = 1,
      };
      return ioctl(f->file->fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, (void *)&args) ? -errno : 0;
   }

   struct drm_syncobj_wait args = {
      .handles = (uintptr_t)&f->point.handle,
      .timeout_nsec = deadline,
      .count_handles = 1,
   };
   return ioctl(f->file->fd, DRM_IOCTL_SYNCOBJ_WAIT, (void *)&args) ? -errno : 0;
}

enum powervr_wait_result
powervr_fence_wait_status(struct pipe_fence_handle *fence, uint64_t timeout_ns,
                          enum powervr_wait_reason reason)
{
   const struct powervr_fence *f = (const struct powervr_fence *)fence;
   if (!f || !f->point.handle)
      return POWERVR_WAIT_COMPLETE;

   const bool profile = unlikely(f->file->stats != NULL);
   const int64_t now = (profile || (timeout_ns && timeout_ns != OS_TIMEOUT_INFINITE))
                          ? os_time_get_nano() : 0;
   const int64_t deadline = powervr_fence_deadline(now, timeout_ns);
   int ret = powervr_syncobj_wait_once(f, deadline);
   if (unlikely(ret == -ENOMEM || ret == -EAGAIN || ret == -EINTR)) {
      /* Retrying a query cannot change which work owns the point. Keep
       * the original absolute deadline, including the zero-time poll.
       */
      mesa_logw("powervr: syncobj wait reason %u retry (%d)", reason, ret);
      ret = powervr_syncobj_wait_once(f, deadline);
   }

   /* The syncobj wait UAPI does not report dma_fence error status. A
    * successful wait proves completion for lifetime, not reset-free data.
    */
   const enum powervr_wait_result result = !ret ? POWERVR_WAIT_COMPLETE :
      (ret == -ETIME || ret == -ETIMEDOUT) ? POWERVR_WAIT_PENDING :
                                            POWERVR_WAIT_ERROR;
   if (profile)
      powervr_wait_record(f->file, reason, f->point.timeline, !timeout_ns,
                           os_time_get_nano() - now, ret);
   if (result == POWERVR_WAIT_ERROR ||
       (result == POWERVR_WAIT_PENDING && timeout_ns == OS_TIMEOUT_INFINITE))
      mesa_logw("powervr: syncobj wait reason %u failed (%d)", reason, ret);

   return result;
}

int64_t
powervr_fence_deadline(int64_t now_ns, uint64_t timeout_ns)
{
   if (timeout_ns == OS_TIMEOUT_INFINITE)
      return INT64_MAX;

   /* A zero timeout is a nonblocking poll, not "now plus zero" ambiguity:
    * both encode the same value, but keep it exact. */
   if (timeout_ns == 0)
      return 0;

   if (now_ns < 0)
      now_ns = 0;

   if (timeout_ns > (uint64_t)(INT64_MAX - now_ns))
      return INT64_MAX;

   return now_ns + (int64_t)timeout_ns;
}

static bool
powervr_fence_finish(struct pipe_screen *pscreen,
                     UNUSED struct pipe_context *pctx,
                     struct pipe_fence_handle *fence,
                     uint64_t timeout)
{
   return powervr_fence_wait(fence, timeout, POWERVR_WAIT_CLIENT);
}

static int
powervr_fence_get_fd(struct pipe_screen *pscreen,
                     struct pipe_fence_handle *fence)
{
   struct powervr_fence *f = (struct powervr_fence *)fence;
   int fd = -1;

   if (!f)
      return -1;

   if (f->point.timeline || !f->point.handle) {
      uint32_t temp;
      const uint32_t flags = f->point.handle ? 0 : DRM_SYNCOBJ_CREATE_SIGNALED;

      if (drmSyncobjCreate(f->file->fd, flags, &temp))
         return -1;

      /* Export the exact point, not the latest fence in the syncobj. */
      if ((!f->point.timeline ||
           !drmSyncobjTransfer(f->file->fd, temp, 0,
                               f->point.handle, f->point.value, 0)) &&
          drmSyncobjExportSyncFile(f->file->fd, temp, &fd))
         fd = -1;

      drmSyncobjDestroy(f->file->fd, temp);
      return fd;
   }

   if (drmSyncobjExportSyncFile(f->file->fd, f->point.handle, &fd))
      return -1;

   return fd;
}

void
powervr_fence_screen_init(struct pipe_screen *pscreen)
{
   pscreen->fence_reference = powervr_fence_reference;
   pscreen->fence_finish = powervr_fence_finish;
   pscreen->fence_get_fd = powervr_fence_get_fd;
}
