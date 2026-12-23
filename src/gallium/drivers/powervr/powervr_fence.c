/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_fence.h"

#include <errno.h>
#include <stdint.h>

#include <xf86drm.h>

#include "pipe/p_screen.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "winsys/pvr_drm.h"

#include "powervr_screen.h"

static void
powervr_fence_destroy(struct powervr_fence *fence)
{
   /* Timeline points belong to the screen and are never destroyed with the
    * fence; only a legacy per-submit binary sync object is owned here.
    */
   if (fence->point.handle && !fence->point.timeline) {
      drmSyncobjDestroy(pvr_drm_fd(fence->screen->drm), fence->point.handle);
   }

   FREE(fence);
}

struct pipe_fence_handle *
powervr_fence_create(struct powervr_screen *screen, struct pvr_drm_point point)
{
   struct powervr_fence *fence;

   fence = CALLOC_STRUCT(powervr_fence);
   if (!fence)
      return NULL;

   pipe_reference_init(&fence->reference, 1);
   fence->screen = screen;
   fence->point = point;

   return (struct pipe_fence_handle *)fence;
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

bool powervr_fence_wait(struct powervr_screen *screen,
                        struct pipe_fence_handle *fence,
                        uint64_t timeout_ns)
{
   struct powervr_fence *f = (struct powervr_fence *)fence;
   int64_t deadline;
   int fd, ret;

   if (!f || !f->point.handle)
      return true;

   /* The syncobj wait UAPI takes an absolute CLOCK_MONOTONIC deadline
    * (drm_timeout_abs_to_jiffies): a finite Gallium duration has to be
    * converted, not passed through. Zero stays a poll.
    */
   deadline = powervr_fence_deadline(os_time_get_nano(), timeout_ns);
   fd = pvr_drm_fd(screen->drm);

   if (f->point.timeline) {
      uint32_t handle = f->point.handle;
      uint64_t value = f->point.value;

      do {
         ret = drmSyncobjTimelineWait(fd, &handle, &value, 1, deadline, 0,
                                     NULL);
      } while (ret == -EINTR);
   } else {
      uint32_t handle = f->point.handle;

      do {
         ret = drmSyncobjWait(fd, &handle, 1, deadline, 0, NULL);
      } while (ret == -EINTR);
   }

   return ret == 0;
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
   return powervr_fence_wait(powervr_screen(pscreen), fence, timeout);
}

static int
powervr_fence_get_fd(struct pipe_screen *pscreen,
                     struct pipe_fence_handle *fence)
{
   struct powervr_fence *f = (struct powervr_fence *)fence;
   struct powervr_screen *screen = powervr_screen(pscreen);
   int fd = -1;

   if (!f || !f->point.handle)
      return -1;

   if (f->point.timeline) {
      uint32_t temp = 0;
      uint64_t value = f->point.value;

      /* Transfer the exact timeline point to a temporary binary point. */
      if (drmSyncobjCreate(pvr_drm_fd(screen->drm), 0, &temp))
         return -1;

      if (drmSyncobjTransfer(pvr_drm_fd(screen->drm), temp, 0,
                             f->point.handle, value, 0)) {
         drmSyncobjDestroy(pvr_drm_fd(screen->drm), temp);
         return -1;
      }

      if (drmSyncobjExportSyncFile(pvr_drm_fd(screen->drm), temp, &fd))
         fd = -1;

      drmSyncobjDestroy(pvr_drm_fd(screen->drm), temp);
      return fd;
   }

   if (drmSyncobjExportSyncFile(pvr_drm_fd(screen->drm), f->point.handle, &fd))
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
