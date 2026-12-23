/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_private.h"
#include "util/log.h"
#include "util/macros.h"

#define PVR_DRM_MAX_SUBMIT_JOBS 8
#define PVR_DRM_MAX_SYNC_OPS   16

static struct drm_pvr_sync_op
pvr_drm_sync_op(const struct pvr_drm_point *const point, bool signal)
{
   return (struct drm_pvr_sync_op) {
      .handle = point->handle,
      .flags = (signal ? DRM_PVR_SYNC_OP_FLAG_SIGNAL
                       : DRM_PVR_SYNC_OP_FLAG_WAIT) |
               (point->timeline
                   ? DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_TIMELINE_SYNCOBJ
                   : DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ),
      .value = point->timeline ? point->value : 0,
   };
}

static unsigned
pvr_drm_add_sync_ops(struct drm_pvr_sync_op *const ops,
                     const struct pvr_drm_point *const points,
                     unsigned count,
                     bool signal)
{
   for (unsigned i = 0; i < count; i++)
      ops[i] = pvr_drm_sync_op(&points[i], signal);

   return count;
}

static int
pvr_drm_submit_jobs(int fd, struct drm_pvr_ioctl_submit_jobs_args *args,
                    bool *uncertain)
{
   if (!uncertain)
      return pvr_drm_ioctl(fd, DRM_IOCTL_PVR_SUBMIT_JOBS, args);

   /* The Linux PVR SUBMIT_JOBS request is DRM_IOW. Job preparation and
    * interruptible reservation locking precede all pushes; after the
    * first push there is no allocation or interruptible step returning
    * an error to this ioctl. These rejections are safe to retry once.
    * Keep the conservative ownership rule for all other errors.
    */
   for (unsigned attempt = 0; ; attempt++) {
      if (ioctl(fd, DRM_IOCTL_PVR_SUBMIT_JOBS, args) == 0)
         return 0;

      const int error = errno;
      if (error != ENOMEM && error != EINTR && error != EAGAIN) {
         *uncertain = true;
         return -error;
      }
      if (attempt)
         return -error;

      mesa_logw("powervr: submit rejected (%d); retrying once", -error);
   }
}

static int
pvr_drm_render_submit_impl(struct pvr_drm_ctx *const ctx,
                           const struct pvr_drm_render_submit *const submit,
                           bool *uncertain)
{
   struct drm_pvr_sync_op geom_sync_ops[PVR_DRM_MAX_SYNC_OPS];
   struct drm_pvr_sync_op pr_sync_ops[PVR_DRM_MAX_SYNC_OPS];
   struct drm_pvr_sync_op frag_sync_ops[PVR_DRM_MAX_SYNC_OPS];
   unsigned num_geom_syncs = 0, num_pr_syncs = 0, num_frag_syncs = 0;
   const bool has_fragment_job = submit->frag.size_B != 0;
   uint32_t geom_to_pr_syncobj;

   /* Preflight every sync array before writing: the geometry job can carry
    * the previous timeline point plus the full pending-wait window and the
    * implicit geometry->PR signal, which the old two-entry array overran.
    */
   const unsigned geom_required =
      submit->geom_syncs.wait_count + submit->geom_syncs.signal_count +
      (submit->geom_to_pr.handle ? 0 : 1);
   const unsigned pr_required =
      1 /* implicit geometry wait */ + submit->pr_syncs.wait_count +
      submit->pr_syncs.signal_count;
   const unsigned frag_required =
      submit->frag_syncs.wait_count + submit->frag_syncs.signal_count;

   if (geom_required > ARRAY_SIZE(geom_sync_ops) ||
       pr_required > ARRAY_SIZE(pr_sync_ops) ||
       (has_fragment_job && frag_required > ARRAY_SIZE(frag_sync_ops)))
      return -EINVAL;

   struct drm_pvr_job jobs_args[3] = {
      [0] = {
         .type = DRM_PVR_JOB_TYPE_GEOMETRY,
         .cmd_stream = (__u64)submit->geom.bytes,
         .cmd_stream_len = submit->geom.size_B,
         .context_handle = ctx->handle,
         .flags = submit->geom.flags,
         .sync_ops = DRM_PVR_OBJ_ARRAY(0, geom_sync_ops),
         .hwrt = {
            .set_handle = submit->hwrt->handle,
            .data_index = submit->data_index,
         },
      },
      [1] = {
         .type = DRM_PVR_JOB_TYPE_FRAGMENT,
         .cmd_stream = (__u64)submit->pr.bytes,
         .cmd_stream_len = submit->pr.size_B,
         .context_handle = ctx->handle,
         .flags = DRM_PVR_SUBMIT_JOB_FRAG_CMD_PARTIAL_RENDER |
                  submit->pr.flags,
         .sync_ops = DRM_PVR_OBJ_ARRAY(0, pr_sync_ops),
         .hwrt = {
            .set_handle = submit->hwrt->handle,
            .data_index = submit->data_index,
         },
      }
   };

   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = DRM_PVR_OBJ_ARRAY(2, jobs_args),
   };

   /* Geom syncs */

   num_geom_syncs += pvr_drm_add_sync_ops(&geom_sync_ops[num_geom_syncs],
                                          submit->geom_syncs.waits,
                                          submit->geom_syncs.wait_count,
                                          false);
   num_geom_syncs += pvr_drm_add_sync_ops(&geom_sync_ops[num_geom_syncs],
                                          submit->geom_syncs.signals,
                                          submit->geom_syncs.signal_count,
                                          true);

   /* PR syncs */

   if (submit->geom_to_pr.handle) {
      geom_to_pr_syncobj = submit->geom_to_pr.handle;
   } else {
      geom_to_pr_syncobj = ctx->geom_to_pr_syncobj;

      geom_sync_ops[num_geom_syncs++] = (struct drm_pvr_sync_op) {
         .handle = geom_to_pr_syncobj,
         .flags = DRM_PVR_SYNC_OP_FLAG_SIGNAL |
                  DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
         .value = 0,
      };
   }

   assert(num_geom_syncs <= ARRAY_SIZE(geom_sync_ops));

   pr_sync_ops[num_pr_syncs++] = (struct drm_pvr_sync_op) {
      .handle = geom_to_pr_syncobj,
      .flags = DRM_PVR_SYNC_OP_FLAG_WAIT |
               DRM_PVR_SYNC_OP_FLAG_HANDLE_TYPE_SYNCOBJ,
      .value = 0,
   };

   num_pr_syncs += pvr_drm_add_sync_ops(&pr_sync_ops[num_pr_syncs],
                                       submit->pr_syncs.waits,
                                       submit->pr_syncs.wait_count,
                                       false);
   num_pr_syncs += pvr_drm_add_sync_ops(&pr_sync_ops[num_pr_syncs],
                                       submit->pr_syncs.signals,
                                       submit->pr_syncs.signal_count,
                                       true);
   assert(num_pr_syncs <= ARRAY_SIZE(pr_sync_ops));

   /* Frag job */

   if (has_fragment_job) {
      jobs_args[args.jobs.count++] = (struct drm_pvr_job) {
         .type = DRM_PVR_JOB_TYPE_FRAGMENT,
         .cmd_stream = (__u64)submit->frag.bytes,
         .cmd_stream_len = submit->frag.size_B,
         .context_handle = ctx->handle,
         .flags = submit->frag.flags,
         .sync_ops = DRM_PVR_OBJ_ARRAY(0, frag_sync_ops),
         .hwrt = {
            .set_handle = submit->hwrt->handle,
            .data_index = submit->data_index,
         },
      };

      /* There's no need to setup a geom -> frag dependency here, as we always
       * setup a geom -> pr dependency (a PR just being a frag job) and the KMD
       * respects submission order for jobs of the same type.
       *
       * Note that, in the case where PRs aren't needed, because we didn't run
       * out of PB space during the geometry phase, the PR job will still be
       * scheduled after the geometry job, but no PRs will be performed, as
       * they aren't needed.
       */

      num_frag_syncs += pvr_drm_add_sync_ops(&frag_sync_ops[num_frag_syncs],
                                            submit->frag_syncs.waits,
                                            submit->frag_syncs.wait_count,
                                            false);
      num_frag_syncs += pvr_drm_add_sync_ops(&frag_sync_ops[num_frag_syncs],
                                            submit->frag_syncs.signals,
                                            submit->frag_syncs.signal_count,
                                            true);
      assert(num_frag_syncs <= ARRAY_SIZE(frag_sync_ops));
   }

   jobs_args[0].sync_ops.count = num_geom_syncs;
   jobs_args[1].sync_ops.count = num_pr_syncs;

   if (has_fragment_job)
      jobs_args[2].sync_ops.count = num_frag_syncs;

   return pvr_drm_submit_jobs(ctx->drm->render_fd, &args, uncertain);
}

int pvr_drm_render_submit(struct pvr_drm_ctx *ctx,
                          const struct pvr_drm_render_submit *submit)
{
   return pvr_drm_render_submit_impl(ctx, submit, NULL);
}

int pvr_drm_render_submit_checked(struct pvr_drm_ctx *ctx,
                                  const struct pvr_drm_render_submit *submit,
                                  bool *uncertain)
{
   *uncertain = false;
   return pvr_drm_render_submit_impl(ctx, submit, uncertain);
}

static int
pvr_drm_submit_impl(struct pvr_drm_ctx *const ctx,
                    const struct pvr_drm_stream *const streams,
                    const struct pvr_drm_syncs *const syncs,
                    unsigned count, bool *uncertain)
{
   struct drm_pvr_sync_op sync_ops[PVR_DRM_MAX_SYNC_OPS];
   struct drm_pvr_job jobs[PVR_DRM_MAX_SUBMIT_JOBS];
   unsigned num_sync_ops = 0, wait_count, signal_count;
   enum drm_pvr_job_type job_type;

   if (count == 0 || count > PVR_DRM_MAX_SUBMIT_JOBS)
      return -EINVAL;

   if ((syncs ? syncs->wait_count : 0) +
          (syncs ? syncs->signal_count : 0) >
       ARRAY_SIZE(sync_ops))
      return -EINVAL;

   switch (ctx->type) {
   case DRM_PVR_CTX_TYPE_COMPUTE:
      job_type = DRM_PVR_JOB_TYPE_COMPUTE;
      break;
   case DRM_PVR_CTX_TYPE_TRANSFER_FRAG:
      job_type = DRM_PVR_JOB_TYPE_TRANSFER_FRAG;
      break;
   default:
      return -EINVAL;
   }

   wait_count =
      pvr_drm_add_sync_ops(&sync_ops[num_sync_ops],
                           syncs ? syncs->waits : NULL,
                           syncs ? syncs->wait_count : 0,
                           false);
   num_sync_ops += wait_count;

   signal_count =
      pvr_drm_add_sync_ops(&sync_ops[num_sync_ops],
                           syncs ? syncs->signals : NULL,
                           syncs ? syncs->signal_count : 0,
                           true);
   num_sync_ops += signal_count;

   assert(num_sync_ops <= ARRAY_SIZE(sync_ops));

   for (unsigned i = 0; i < count; i++) {
      jobs[i] = (struct drm_pvr_job) {
         .type = job_type,
         .context_handle = ctx->handle,
         .cmd_stream = (__u64)streams[i].bytes,
         .cmd_stream_len = streams[i].size_B,
         .flags = streams[i].flags,
         .sync_ops = DRM_PVR_OBJ_ARRAY(0, sync_ops),
      };
   }

   if (count == 1) {
      jobs[0].sync_ops.count = num_sync_ops;
   } else {
      jobs[0].sync_ops.count = wait_count;
      jobs[count - 1].sync_ops.count = signal_count;
      jobs[count - 1].sync_ops.array =
         (__u64)(uintptr_t)&sync_ops[wait_count];
   }

   struct drm_pvr_ioctl_submit_jobs_args args = {
      .jobs = DRM_PVR_OBJ_ARRAY(count, jobs),
   };

   return pvr_drm_submit_jobs(ctx->drm->render_fd, &args, uncertain);
}

int pvr_drm_submit(struct pvr_drm_ctx *ctx,
                   const struct pvr_drm_stream *streams,
                   const struct pvr_drm_syncs *syncs,
                   unsigned count)
{
   return pvr_drm_submit_impl(ctx, streams, syncs, count, NULL);
}

int pvr_drm_submit_checked(struct pvr_drm_ctx *ctx,
                           const struct pvr_drm_stream *stream,
                           const struct pvr_drm_syncs *syncs,
                           bool *uncertain)
{
   *uncertain = false;
   return pvr_drm_submit_impl(ctx, stream, syncs, 1, uncertain);
}
