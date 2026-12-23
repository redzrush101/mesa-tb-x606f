/* SPDX-License-Identifier: MIT */

/* Exercise the real render winsys marshalling without a DRM device. */
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>

#include "winsys/pvr_drm_private.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); abort(); } } while (0)

static unsigned calls, accepted, rejects;
static int reject_errno;
static uint64_t expected_point;

extern __typeof__(ioctl) __wrap_ioctl;

int
__wrap_ioctl(int fd, unsigned long request, ...)
{
   CHECK(fd == 42 && request == DRM_IOCTL_PVR_SUBMIT_JOBS);
   va_list ap;
   va_start(ap, request);
   const struct drm_pvr_ioctl_submit_jobs_args *args =
      va_arg(ap, struct drm_pvr_ioctl_submit_jobs_args *);
   va_end(ap);

   const struct drm_pvr_job *jobs = (const void *)(uintptr_t)args->jobs.array;
   CHECK(args->jobs.count == 3 && jobs[0].type == DRM_PVR_JOB_TYPE_GEOMETRY);
   CHECK(jobs[1].type == DRM_PVR_JOB_TYPE_FRAGMENT &&
         jobs[2].type == DRM_PVR_JOB_TYPE_FRAGMENT);
   CHECK(jobs[2].sync_ops.count == 1);
   const struct drm_pvr_sync_op *signal = (const void *)(uintptr_t)jobs[2].sync_ops.array;
   CHECK(signal->flags & DRM_PVR_SYNC_OP_FLAG_SIGNAL);
   CHECK(signal->value == expected_point);

   calls++;
   if (rejects) {
      rejects--;
      errno = reject_errno;
      return -1;
   }
   accepted++;
   return 0;
}

int
main(void)
{
   struct pvr_drm drm = { .render_fd = 42 };
   struct pvr_drm_ctx ctx = { .drm = &drm, .geom_to_pr_syncobj = 9 };
   struct pvr_drm_hwrt hwrt = { .handle = 1 };
   const uint32_t stream_word = 0;
   const struct pvr_drm_stream stream = {
      .bytes = &stream_word, .size_B = sizeof(stream_word),
   };
   struct pvr_drm_point point = { .handle = 7, .timeline = true, .value = 1 };
   const struct pvr_drm_render_submit submit = {
      .geom = stream, .pr = stream, .frag = stream, .hwrt = &hwrt,
      .frag_syncs = { .signals = &point, .signal_count = 1 },
   };
   bool uncertain;

   /* A transient rejection retries the same frame and publishes once. */
   reject_errno = ENOMEM;
   rejects = 1;
   expected_point = point.value;
   CHECK(!pvr_drm_render_submit_checked(&ctx, &submit, &uncertain));
   CHECK(!uncertain && calls == 2 && accepted == 1);

   /* The following frame still has its own point. */
   expected_point = ++point.value;
   CHECK(!pvr_drm_render_submit_checked(&ctx, &submit, &uncertain));
   CHECK(!uncertain && calls == 3 && accepted == 2);

   /* Persistent allocation failure stays a proven rejection; no retry loop. */
   rejects = 2;
   expected_point = ++point.value;
   CHECK(pvr_drm_render_submit_checked(&ctx, &submit, &uncertain) == -ENOMEM);
   CHECK(!uncertain && calls == 5 && accepted == 2);

   /* Don't retry a failure that callers must quarantine. */
   reject_errno = EIO;
   rejects = 1;
   CHECK(pvr_drm_render_submit_checked(&ctx, &submit, &uncertain) == -EIO);
   CHECK(uncertain && calls == 6 && accepted == 2);
   return 0;
}
