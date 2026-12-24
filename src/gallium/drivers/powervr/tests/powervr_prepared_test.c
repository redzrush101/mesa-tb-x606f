/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

/* Exercise draw_vbo, the real PDS generators, packers and batch pins without
 * a DRM device. Give every upload a distinct address and count L1 probes.
 */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdarg.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/dma-buf.h"
#include "frontend/winsys_handle.h"
#include "renderonly/renderonly.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "common/pvr_device_info.h"
#include "hwdef/rogue_hw_utils.h"
#include "nir_xfb_info.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_compute.h"
#include "pdsc/programs/pdsc_descriptor.h"
#include "pdsc/programs/pdsc_fence.h"
#include "pdsc/programs/pdsc_vertex.h"
#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_draw.h"
#include "powervr_fence.h"
#include "powervr_ppp.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_shader.h"
#include "powervr_state.h"
#include "powervr_vdm.h"
#include "powervr_xfb.h"
#include "util/libsync.h"
#include "util/u_math.h"
#include "util/u_inlines.h"
#include "winsys/pvr_drm_private.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)
#include "csbgen/rogue/ppp.h"
#include "csbgen/rogue/vdm.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); abort(); } } while (0)
#define WRAP(name) extern __typeof__(name) __wrap_##name

static struct pvr_device_info dev;
static struct powervr_variant shader;
static unsigned probes, uploads, cursor, fail_at, bo_refs;
static uint64_t arena_base;
static alignas(64) uint8_t arena[131072];
static int mock_fd, wait_ret, wait_once_ret;
static unsigned handles, live_handles, waits;
static uint64_t waited_point, waited_deadline;

static bool check_shared, expect_wait;
static unsigned exports, imports, merges, prime_exports, submits, fence_exports;
static uint32_t export_flags[8], import_flags[8];
static int prime_error, export_error, import_error, merge_error;
static uint32_t imported_handle;
static bool poll_timeout;
static int waited_poll_ms;
static struct powervr_screen *poll_share_screen;
static struct pvr_drm_bo *poll_share_bo;

WRAP(poll);
extern __typeof__(poll) __real_poll;
int __wrap_poll(struct pollfd *fds, nfds_t n, int timeout)
{
   if (!poll_timeout && !poll_share_bo)
      return __real_poll(fds, n, timeout);

   CHECK(n == 1 && fcntl(fds[0].fd, F_GETFD) != -1);
   if (!timeout)
      return 0;

   waited_poll_ms = timeout;
   if (poll_timeout)
      return 0;

   /* Model another context winning first export during the unlocked wait. */
   CHECK(powervr_share_bo(poll_share_screen, poll_share_bo));
   poll_share_bo = NULL;
   fds[0].revents = fds[0].events;
   return 1;
}

WRAP(pvr_drm_bo_export);
int __wrap_pvr_drm_bo_export(struct pvr_drm_bo *bo, int *out)
{
   CHECK(check_shared);
   ++prime_exports;
   if (prime_error)
      return -prime_error;
   *out = fcntl(mock_fd, F_DUPFD_CLOEXEC, 0);
   CHECK(*out >= 0);
   return 0;
}

WRAP(drmIoctl);
extern __typeof__(drmIoctl) __real_drmIoctl;
int __wrap_drmIoctl(int fd, unsigned long request, void *arg)
{
   if (request == DMA_BUF_IOCTL_EXPORT_SYNC_FILE) {
      struct dma_buf_export_sync_file *export = arg;
      CHECK(check_shared && fcntl(fd, F_GETFD) != -1);
      CHECK(exports < ARRAY_SIZE(export_flags));
      export_flags[exports++] = export->flags;
      if (export_error) {
         errno = export_error;
         return -1;
      }
      export->fd = fcntl(mock_fd, F_DUPFD_CLOEXEC, 0);
      CHECK(export->fd >= 0);
      return 0;
   }
   if (request == DMA_BUF_IOCTL_IMPORT_SYNC_FILE) {
      const struct dma_buf_import_sync_file *import = arg;
      CHECK(check_shared && submits && fcntl(fd, F_GETFD) != -1);
      CHECK(imports < ARRAY_SIZE(import_flags) && fcntl(import->fd, F_GETFD) != -1);
      import_flags[imports++] = import->flags;
      if (import_error) {
         errno = import_error;
         return -1;
      }
      return 0;
   }
   return __real_drmIoctl(fd, request, arg);
}

WRAP(drmSyncobjImportSyncFile);
int __wrap_drmSyncobjImportSyncFile(int fd, uint32_t handle, int sync_file_fd)
{
   CHECK(check_shared && fd == mock_fd && fcntl(sync_file_fd, F_GETFD) != -1);
   imported_handle = handle;
   return 0;
}

static void
check_submit_syncs(const struct pvr_drm_syncs *syncs)
{
   if (!check_shared)
      return;
   ++submits;
   CHECK(syncs->wait_count == 1 + (unsigned)expect_wait);
   CHECK(syncs->waits[0].handle == 42 && syncs->waits[0].timeline);
   if (expect_wait)
      CHECK(imported_handle && syncs->waits[1].handle == imported_handle &&
            !syncs->waits[1].timeline);
}

WRAP(pvr_drm_fd);
int __wrap_pvr_drm_fd(const struct pvr_drm *drm) { return mock_fd; }
WRAP(drmGetCap);
int __wrap_drmGetCap(int fd, uint64_t cap, uint64_t *value)
{
   CHECK(cap == DRM_CAP_SYNCOBJ_TIMELINE && fd != mock_fd);
   CHECK(fcntl(fd, F_GETFD) & FD_CLOEXEC);
   *value = 1;
   return 0;
}
WRAP(drmSyncobjCreate);
int __wrap_drmSyncobjCreate(int fd, uint32_t flags, uint32_t *handle)
{
   *handle = ++handles;
   ++live_handles;
   return 0;
}
WRAP(drmSyncobjDestroy);
int __wrap_drmSyncobjDestroy(int fd, uint32_t handle)
{
   CHECK(live_handles);
   --live_handles;
   return 0;
}
WRAP(ioctl);
extern __typeof__(ioctl) __real_ioctl;
int __wrap_ioctl(int fd, unsigned long request, ...)
{
   va_list ap;
   va_start(ap, request);
   void *arg = va_arg(ap, void *);
   va_end(ap);

   if (request == SYNC_IOC_MERGE) {
      struct sync_merge_data *merge = arg;
      CHECK(check_shared && fcntl(fd, F_GETFD) != -1 && fcntl(merge->fd2, F_GETFD) != -1);
      ++merges;
      if (merge_error) {
         errno = merge_error;
         return -1;
      }
      merge->fence = fcntl(mock_fd, F_DUPFD_CLOEXEC, 0);
      CHECK(merge->fence >= 0);
      return 0;
   }

   if (request != DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT &&
       request != DRM_IOCTL_SYNCOBJ_WAIT)
      return __real_ioctl(fd, request, arg);

   CHECK(fcntl(fd, F_GETFD) != -1);
   if (request == DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT) {
      const struct drm_syncobj_timeline_wait *args = arg;
      CHECK(args->count_handles == 1 && !args->flags && args->handles);
      waited_deadline = args->timeout_nsec;
      waited_point = *(const uint64_t *)(uintptr_t)args->points;
   } else {
      const struct drm_syncobj_wait *args = arg;
      CHECK(args->count_handles == 1 && !args->flags && args->handles);
      waited_deadline = args->timeout_nsec;
      waited_point = 0;
   }
   ++waits;
   errno = -(wait_once_ret ? wait_once_ret : wait_ret);
   wait_once_ret = 0;
   return errno ? -1 : 0;
}

WRAP(pvr_drm_info);
const struct pvr_device_info *__wrap_pvr_drm_info(const struct pvr_drm *drm)
{
   return &dev;
}

WRAP(pvr_drm_heap);
struct pvr_drm_heap *__wrap_pvr_drm_heap(struct pvr_drm *drm, enum drm_pvr_heap_id id)
{
   return NULL;
}

WRAP(pvr_drm_heap_base_addr);
pvr_dev_addr_t __wrap_pvr_drm_heap_base_addr(const struct pvr_drm_heap *heap)
{
   return PVR_DEV_ADDR(0);
}

WRAP(pvr_drm_heap_size);
uint64_t __wrap_pvr_drm_heap_size(const struct pvr_drm_heap *heap)
{
   return 1 << 20;
}

WRAP(pvr_drm_bo_ref);
void __wrap_pvr_drm_bo_ref(struct pvr_drm_bo *bo) { bo_refs++; }
WRAP(pvr_drm_bo_unref);
void __wrap_pvr_drm_bo_unref(struct pvr_drm_bo *bo) { bo_refs--; }

WRAP(powervr_batch_arena_alloc);
bool __wrap_powervr_batch_arena_alloc(struct powervr_batch *batch,
                                     enum powervr_arena_heap heap,
                                     uint64_t bytes, uint64_t alignment,
                                     struct powervr_pool_alloc *out)
{
   if (++uploads == fail_at)
      return false;
   cursor = align64(cursor, alignment);
   CHECK(cursor + bytes <= sizeof(arena));
   *out = (struct powervr_pool_alloc){
      .dev_addr = PVR_DEV_ADDR(arena_base + cursor), .map = arena + cursor, .size = bytes,
   };
   cursor += bytes;
   return true;
}

WRAP(powervr_variant_get);
struct powervr_variant *
__wrap_powervr_variant_get(struct powervr_context *ctx,
                           struct powervr_shader_state *vs,
                           struct powervr_shader_state *fs, bool halfz)
{
   probes++;
   powervr_variant_ref(&shader);
   return &shader;
}

/* Submission ownership: a definite reject leaves the batch to its caller, an
 * unclear ioctl quarantines it, and an accepted one is never destroyed here.
 */
static bool mock_submit_ok;
static int mock_submit_ret;
static bool mock_submit_uncertain;
static bool mock_distinct_final;
static unsigned batch_destroys;
static uint8_t (*captured_color)[POWERVR_FRAG_STREAM_SIZE];

WRAP(powervr_batch_submit);
bool __wrap_powervr_batch_submit(struct powervr_batch *batch)
{
   return mock_submit_ok;
}
void __wrap_powervr_batch_destroy(struct powervr_batch *batch);
extern void __real_powervr_batch_destroy(struct powervr_batch *batch);
void __wrap_powervr_batch_destroy(struct powervr_batch *batch)
{
   batch_destroys++;
   __real_powervr_batch_destroy(batch);
}
WRAP(pvr_drm_render_submit_checked);
int __wrap_pvr_drm_render_submit_checked(struct pvr_drm_ctx *ctx,
                                     const struct pvr_drm_render_submit *submit,
                                     bool *uncertain)
{
   mock_distinct_final = submit->frag.bytes != submit->pr.bytes;
   if (captured_color) {
      CHECK(submit->frag.size_B == POWERVR_FRAG_STREAM_SIZE);
      CHECK(submit->pr.size_B == submit->frag.size_B);
      memcpy(captured_color[0], submit->pr.bytes, submit->pr.size_B);
      memcpy(captured_color[1], submit->frag.bytes, submit->frag.size_B);
      captured_color = NULL;
   }
   check_submit_syncs(&submit->geom_syncs);
   *uncertain = mock_submit_uncertain;
   return mock_submit_ret;
}
WRAP(pvr_drm_submit_checked);
int __wrap_pvr_drm_submit_checked(struct pvr_drm_ctx *ctx,
                              const struct pvr_drm_stream *stream,
                              const struct pvr_drm_syncs *syncs,
                              bool *uncertain)
{
   check_submit_syncs(syncs);
   *uncertain = mock_submit_uncertain;
   return mock_submit_ret;
}

static int
mock_fence_fd(struct pipe_screen *pscreen, struct pipe_fence_handle *fence)
{
   CHECK(fence);
   ++fence_exports;
   int fd = fcntl(mock_fd, F_DUPFD_CLOEXEC, 0);
   CHECK(fd >= 0);
   return fd;
}

static void
test_shared_sync(struct powervr_screen *screen)
{
   struct powervr_context ctx = { .base.screen = &screen->base, .screen = screen };
   const struct pvr_drm_point tail = { .handle = 42, .timeline = true, .value = 7 };
   const struct pvr_drm_syncs syncs = { .waits = &tail, .wait_count = 1 };
   const struct pvr_drm_render_submit render = { .geom_syncs = syncs };
   const struct pvr_drm_stream stream = { 0 };
   const struct powervr_submit_payload payloads[] = {
      { .engine = POWERVR_SUBMIT_RENDER, .render = &render },
      { .engine = POWERVR_SUBMIT_CDM, .cdm = &stream, .cdm_syncs = &syncs },
   };
   int (*saved_get_fd)(struct pipe_screen *, struct pipe_fence_handle *) =
      screen->base.fence_get_fd;
   screen->base.fence_get_fd = mock_fence_fd;
   check_shared = true;
   mock_submit_ret = 0;
   mock_submit_uncertain = false;

   for (unsigned i = 0; i < 7; i++) {
      struct pvr_drm_bo src = { .shared = i != 0 }, dst = { .shared = i != 0 };
      struct powervr_batch *batch = CALLOC_STRUCT(powervr_batch);
      CHECK(batch);
      batch->ctx = &ctx;
      batch->vis_slot = UINT32_MAX;
      powervr_batch_refs_init(batch);
      batch->fence = powervr_fence_create(&ctx, false);
      CHECK(batch->fence);
      CHECK(powervr_batch_add_bo(batch, &src, false));
      CHECK(powervr_batch_add_bo(batch, &dst, false));
      CHECK(powervr_batch_add_bo(batch, &dst, true)); /* alias upgrade */
      exports = imports = merges = prime_exports = submits = fence_exports = 0;
      imported_handle = 0;
      expect_wait = i == 1 || i == 6;
      export_error = i == 2 ? ENOTTY : i == 3 ? EMFILE : 0;
      import_error = i == 2 ? ENOTTY : 0;
      prime_error = i == 4 ? EMFILE : 0;
      merge_error = i == 5 ? EMFILE : 0;
      unsigned prev_waits = waits, prev_handles = live_handles;
      CHECK(powervr_submit_batch(&ctx, batch, &payloads[i % 2]) ==
            (prime_error ? POWERVR_SUBMIT_REJECTED : POWERVR_SUBMIT_ACCEPTED));
      CHECK(live_handles == prev_handles && !screen->num_unpublished);
      if (i == 0) {
         CHECK(!prime_exports && !exports && !imports && !fence_exports);
         wait_ret = -ETIME;
         CHECK(powervr_share_bo(screen, &src));
         wait_ret = 0;
         CHECK(src.shared && imports == 1 && import_flags[0] == DMA_BUF_SYNC_READ);
         CHECK(powervr_share_bo(screen, &src) && imports == 1);
      } else if (i == 4) {
         CHECK(!submits && prime_exports == 1 && !exports && !imports);
      } else {
         CHECK(submits == 1 && fence_exports == 1);
         CHECK(exports == (i == 2 || i == 3 ? 1 : 2));
         CHECK(export_flags[0] == DMA_BUF_SYNC_READ);
         CHECK(imports == (i == 2 ? 1 : 2) && import_flags[0] == DMA_BUF_SYNC_READ);
         if (exports == 2)
            CHECK(export_flags[1] == DMA_BUF_SYNC_WRITE && merges == 1);
         if (imports == 2)
            CHECK(import_flags[1] == DMA_BUF_SYNC_WRITE);
         CHECK(waits == prev_waits + (i == 2));
      }
      powervr_batch_destroy(batch);
      CHECK(list_is_empty(&screen->accesses));
   }
   check_shared = false;
   screen->base.fence_get_fd = saved_get_fd;
}

static void
test_invalidate(struct powervr_screen *screen)
{
   struct pvr_drm_bo bo = { 0 };
   struct powervr_resource res = { .bo = &bo, .base = {
      .target = PIPE_TEXTURE_2D, .depth0 = 1, .array_size = 1,
   } };
   struct powervr_framebuffer_state fb = { .nr_atts = 2, .has_zs = true };
   struct powervr_context ctx = { .screen = screen };
   struct powervr_batch batch = { .ctx = &ctx, .fb = &fb, .vis_slot = UINT32_MAX,
                                  .rt_store_mask = 3, .rt_load_mask = 3 };
   ctx.recording = &batch;
   fb.base.cbufs[1].texture = &res.base;

   res.base.last_level = 1;
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(!batch.rt_discard_mask);
   res.base.last_level = 0;
   res.base.nr_samples = 4;
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(!batch.rt_discard_mask);
   res.base.nr_samples = 0;
   res.base.bind = PIPE_BIND_SCANOUT;
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(!batch.rt_discard_mask);
   res.base.bind = PIPE_BIND_RENDER_TARGET;
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(batch.rt_discard_mask == 2 && !batch.discard_zs);
   CHECK(batch.rt_store_mask == 3 && batch.rt_load_mask == 3);

   /* The preserving PR stream is also the final stream if another context
    * exports the resource after it was invalidated.
    */
   uint8_t pr, final;
   const struct pvr_drm_render_submit render = {
      .pr.bytes = &pr, .frag.bytes = &final,
   };
   const struct powervr_submit_payload payload = {
      .engine = POWERVR_SUBMIT_RENDER, .render = &render,
   };
   mock_submit_ret = -EIO;
   CHECK(powervr_submit_batch(&ctx, &batch, &payload) == POWERVR_SUBMIT_REJECTED);
   CHECK(mock_distinct_final);
   CHECK(powervr_share_bo(screen, &bo));
   CHECK(powervr_submit_batch(&ctx, &batch, &payload) == POWERVR_SUBMIT_REJECTED);
   CHECK(!mock_distinct_final);
   powervr_batch_cancel_discard(&batch);
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(!batch.rt_discard_mask && !batch.discard_zs);

   p_atomic_set(&bo.shared, 0);
   fb.base.cbufs[1].texture = NULL;
   fb.base.zsbuf.texture = &res.base;
   res.base.format = PIPE_FORMAT_Z24_UNORM_S8_UINT;
   powervr_invalidate_resource(&ctx.base, &res.base);
   CHECK(!batch.rt_discard_mask && batch.discard_zs);
   powervr_batch_cancel_discard(&batch);
   CHECK(!batch.rt_discard_mask && !batch.discard_zs);
}

static void
test_sync_regression(struct powervr_screen *screen, const char *which)
{
   struct powervr_context ctx = { .base.screen = &screen->base, .screen = screen };
   struct powervr_context map = { .base.screen = &screen->base, .screen = screen };
   list_inithead(&ctx.submitted);
   list_inithead(&map.submitted);
   struct pvr_drm_bo bo = { .shared = 1 }, late_dst = { 0 };
   struct powervr_batch *batch = CALLOC_STRUCT(powervr_batch);
   CHECK(batch);
   batch->ctx = &ctx;
   batch->vis_slot = UINT32_MAX;
   powervr_batch_refs_init(batch);
   CHECK(powervr_batch_add_bo(batch, &bo, true));
   batch->fence = powervr_fence_create(&ctx, false);
   CHECK(batch->fence);
   const struct pvr_drm_point tail = { .handle = 42, .timeline = true, .value = 7 };
   const struct pvr_drm_syncs syncs = { .waits = &tail, .wait_count = 1 };
   uint8_t pr, final;
   struct pvr_drm_render_submit render = { .geom_syncs = syncs };
   const struct powervr_submit_payload payload = {
      .engine = POWERVR_SUBMIT_RENDER, .render = &render,
   };
   int (*saved_get_fd)(struct pipe_screen *, struct pipe_fence_handle *) =
      screen->base.fence_get_fd;
   screen->base.fence_get_fd = mock_fence_fd;
   check_shared = true;
   exports = imports = prime_exports = submits = fence_exports = 0;
   export_error = import_error = prime_error = merge_error = 0;
   imported_handle = 0;
   expect_wait = false;
   mock_submit_ret = 0;
   mock_submit_uncertain = false;

   if (!strcmp(which, "einval") || !strcmp(which, "enomem")) {
      export_error = !strcmp(which, "einval") ? EINVAL : ENOMEM;
      CHECK(powervr_submit_batch(&ctx, batch, &payload) == POWERVR_SUBMIT_ACCEPTED);
      CHECK(submits == 1 && exports == 1 && imports == 1 && !imported_handle);
   } else if (!strcmp(which, "stuck-inbound")) {
      export_error = ENOTTY;
      poll_timeout = true;
      CHECK(powervr_submit_batch(&ctx, batch, &payload) == POWERVR_SUBMIT_REJECTED);
      CHECK(waited_poll_ms > 0);
      CHECK(!submits && !imports && !ctx.unproven && ctx.sync_failed);
      CHECK(!powervr_context_flush(&ctx, NULL, 0));
      poll_timeout = false;
   } else if (!strcmp(which, "stuck-publish")) {
      expect_wait = true;
      import_error = EINVAL;
      wait_ret = -ETIME;
      CHECK(powervr_submit_batch(&ctx, batch, &payload) == POWERVR_SUBMIT_UNCERTAIN);
      CHECK(waited_deadline > 0 && waited_deadline < INT64_MAX);
      CHECK(submits == 1 && ctx.unproven == batch && batch->unpublished);
      CHECK(!powervr_share_bo(screen, &bo));
      p_atomic_set(&screen->submit_unproven, 0);
      p_atomic_set(&screen->retain_on_teardown, 0);
      screen->num_unpublished = 0;
      batch->unpublished = false;
      wait_ret = 0;
   } else if (!strcmp(which, "cpu-map")) {
      /* This is the state between IMPORT_SYNC_FILE failure and the original
       * submitter proving completion off-lock. DMA_BUF_SYNC cannot see it.
       */
      batch->access_tracked = batch->unpublished = true;
      list_addtail(&batch->access_link, &screen->accesses);
      screen->num_unpublished = 1;
      wait_ret = -ETIME;
      CHECK(!powervr_context_sync_bo(&map, &bo, false, true, POWERVR_WAIT_MAP_READ));
      CHECK(waited_deadline == 0);
      wait_ret = 0;
      CHECK(powervr_context_sync_bo(&map, &bo, false, true, POWERVR_WAIT_MAP_READ));
      screen->num_unpublished = 0;
      batch->unpublished = false;
   } else if (!strcmp(which, "kms-open")) {
      struct renderonly ro = { 0 };
      struct renderonly_scanout scanout = { .handle = 123, .stride = 256 };
      struct powervr_resource res = { .bo = &bo, .scanout = &scanout };
      struct winsys_handle handle = { .type = WINSYS_HANDLE_TYPE_KMS };
      screen->ro = &ro;
      powervr_resource_screen_init(&screen->base);
      ctx.recording = batch;
      batch->has_draws = true;
      mock_submit_ok = false;
      /* Do not hand out a handle if flushing this recording fails. */
      CHECK(!screen->base.resource_get_handle(&screen->base, &ctx.base, &res.base,
                                               &handle, 0));
      CHECK(!ctx.recording && !handle.handle);
      screen->ro = NULL;
      batch = NULL;
   } else if (!strcmp(which, "discard-late-share")) {
      struct powervr_resource res = { .bo = &late_dst };
      struct powervr_framebuffer_state fb = { .nr_atts = 1 };
      fb.base.cbufs[0].texture = &res.base;
      batch->fb = &fb;
      batch->rt_discard_mask = 1;
      CHECK(powervr_batch_add_bo(batch, &late_dst, true));
      render.pr.bytes = &pr;
      render.frag.bytes = &final;
      export_error = ENOTTY;
      poll_share_screen = screen;
      poll_share_bo = &late_dst;
      mock_submit_ret = -EIO; /* No lifetime needed for this stream check. */
      CHECK(powervr_submit_batch(&ctx, batch, &payload) == POWERVR_SUBMIT_REJECTED);
      CHECK(!poll_share_bo && late_dst.shared && submits == 1 && !mock_distinct_final);
      batch->fb = NULL;
   } else if (!strcmp(which, "submit-reject")) {
      expect_wait = true;
      mock_submit_ret = -ENOMEM;
      unsigned prev_handles = live_handles;
      CHECK(powervr_submit_batch(&ctx, batch, &payload) == POWERVR_SUBMIT_REJECTED);
      CHECK(imported_handle && submits == 1 && live_handles == prev_handles);
      CHECK(!imports && !fence_exports && !ctx.unproven && !batch->access_tracked);
   } else {
      CHECK(false);
   }

   powervr_batch_destroy(batch);
   CHECK(list_is_empty(&screen->accesses));
   check_shared = false;
   screen->base.fence_get_fd = saved_get_fd;
}

static void
test_submit_ownership(struct powervr_screen *screen)
{
   struct powervr_context ctx = { .screen = screen };
   list_inithead(&ctx.submitted);
   const struct pvr_drm_render_submit render = { 0 };
   const struct pvr_drm_stream stream = { 0 };
   const struct pvr_drm_syncs syncs = { 0 };
   const struct powervr_submit_payload payloads[] = {
      { .engine = POWERVR_SUBMIT_RENDER, .render = &render },
      { .engine = POWERVR_SUBMIT_CDM, .cdm = &stream, .cdm_syncs = &syncs },
   };
   struct powervr_batch batch = { .ctx = &ctx, .vis_slot = UINT32_MAX };

   for (unsigned i = 0; i < ARRAY_SIZE(payloads); i++) {
      /* The shared screen gate rejects without an ioctl. */
      p_atomic_set(&screen->submit_unproven, 1);
      CHECK(powervr_submit_batch(&ctx, &batch, &payloads[i]) ==
            POWERVR_SUBMIT_REJECTED);
      CHECK(!ctx.unproven);
      p_atomic_set(&screen->submit_unproven, 0);

      /* A definite ioctl reject does not quarantine either. */
      mock_submit_ret = -EIO;
      mock_submit_uncertain = false;
      CHECK(powervr_submit_batch(&ctx, &batch, &payloads[i]) ==
            POWERVR_SUBMIT_REJECTED);
      CHECK(!ctx.unproven);

      /* An unclear outcome keeps the batch for quarantine. */
      mock_submit_uncertain = true;
      CHECK(powervr_submit_batch(&ctx, &batch, &payloads[i]) ==
            POWERVR_SUBMIT_UNCERTAIN);
      CHECK(ctx.unproven == &batch);
      ctx.unproven = NULL;
      ctx.sync_failed = false;
      p_atomic_set(&screen->submit_unproven, 0);
      p_atomic_set(&screen->retain_on_teardown, 0);
   }

   /* A failed render preparation leaves the detached batch to the flush
    * caller, which destroys it exactly once.
    */
   struct powervr_batch *recording = CALLOC_STRUCT(powervr_batch);
   CHECK(recording);
   recording->ctx = &ctx;
   recording->vis_slot = UINT32_MAX;
   recording->has_draws = true;
   powervr_batch_refs_init(recording);
   ctx.recording = recording;
   mock_submit_ok = false;
   unsigned destroys = batch_destroys;
   CHECK(!powervr_context_flush_recording(&ctx));
   CHECK(batch_destroys == destroys + 1);

   /* A quarantined batch is retained, not destroyed by the caller. */
   recording = CALLOC_STRUCT(powervr_batch);
   CHECK(recording);
   recording->ctx = &ctx;
   recording->vis_slot = UINT32_MAX;
   recording->has_draws = true;
   powervr_batch_refs_init(recording);
   ctx.recording = recording;
   ctx.unproven = recording;
   CHECK(!powervr_context_flush_recording(&ctx));
   CHECK(batch_destroys == destroys + 1);
   ctx.unproven = NULL;
   __real_powervr_batch_destroy(recording);

   /* Retry after the definite reject: an accepted submission is not
    * destroyed by the flush, so the rejected batch was released exactly
    * once and the retried one is still owned.
    */
   recording = CALLOC_STRUCT(powervr_batch);
   CHECK(recording);
   recording->ctx = &ctx;
   recording->vis_slot = UINT32_MAX;
   recording->has_draws = true;
   powervr_batch_refs_init(recording);
   ctx.recording = recording;
   mock_submit_ok = true;
   CHECK(powervr_context_flush_recording(&ctx));
   CHECK(batch_destroys == destroys + 1);
   __real_powervr_batch_destroy(recording);
}

static const uint32_t *
ppp_record(const uint32_t *words, unsigned *word_count)
{
   struct ROGUE_VDMCTRL_PPP_STATE0 state0;
   struct ROGUE_VDMCTRL_PPP_STATE1 state1;
   ROGUE_VDMCTRL_PPP_STATE0_unpack(words, &state0);
   ROGUE_VDMCTRL_PPP_STATE1_unpack(words + 1, &state1);
   const uint64_t addr = state0.addrmsb.addr | state1.addrlsb.addr;
   CHECK(state0.block_type == ROGUE_VDMCTRL_BLOCK_TYPE_PPP_STATE_UPDATE);
   CHECK(addr + state0.word_count * sizeof(uint32_t) <= sizeof(arena));
   *word_count = state0.word_count;
   return (const uint32_t *)(arena + addr);
}

static const uint32_t *
stream_out_program(const uint32_t *words, bool init, bool rasterize,
                   const uint64_t **data)
{
   struct ROGUE_TA_STATE_STREAM_OUT0 so0;
   struct ROGUE_TA_STATE_STREAM_OUT1 so1;
   struct ROGUE_TA_STATE_STREAM_OUT2 so2;
   ROGUE_TA_STATE_STREAM_OUT0_unpack(words, &so0);
   ROGUE_TA_STATE_STREAM_OUT1_unpack(words + 1, &so1);
   ROGUE_TA_STATE_STREAM_OUT2_unpack(words + 2, &so2);
   CHECK(so1.sync == init && so0.stream0_mem_output == !init);
   CHECK(so0.stream0_ta_output == rasterize);
   const unsigned bytes =
      so1.pds_data_size * ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE;
   CHECK(bytes && so2.pds_data_addr.addr + bytes < sizeof(arena));
   *data = (const uint64_t *)(arena + so2.pds_data_addr.addr);
   return (const uint32_t *)(arena + so2.pds_data_addr.addr + bytes);
}

static void
test_xfb_packets(struct powervr_context *ctx, struct powervr_batch *batch,
                 struct powervr_resource *res)
{
   const struct pipe_draw_info info = { .mode = MESA_PRIM_LINES, .instance_count = 1 };
   const struct pipe_draw_start_count_bias draw = { .count = 4 };
   const struct pipe_vertex_buffer vb = { .buffer.resource = &res->base };
   const unsigned offset = 4;
   const uint64_t base = res->dev_addr.addr + 256 + offset;
   nir_xfb_info *xfb_info = rzalloc_size(NULL, nir_xfb_info_size(1));
   CHECK(xfb_info);
   xfb_info->output_count = 1;
   xfb_info->buffers[0].stride = 4;
   xfb_info->outputs[0] = (nir_xfb_output_info){
      .location = VARYING_SLOT_VAR0,
      .component_mask = 1,
   };
   shader.vs_data.vs.xfb_info = xfb_info;
   shader.vs_data.vs.varyings[VARYING_SLOT_VAR0] = (pco_range){ .start = 4, .count = 1 };
   shader.vs_data.vs.vtxouts = 5;

   powervr_xfb_init(&ctx->base);
   powervr_fence_screen_init(&ctx->screen->base);
   ctx->base.screen = &ctx->screen->base;
   res->base.width0 = 512;
   struct pipe_stream_output_target *target =
      ctx->base.create_stream_output_target(&ctx->base, &res->base, 256, 64);
   CHECK(target);
   ctx->recording = NULL;
   CHECK(!powervr_xfb_active(ctx) && powervr_xfb_query_begin(ctx));
   ctx->recording = batch;
   ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
   ctx->recording = NULL;
   union pipe_query_result generated;
   CHECK(powervr_xfb_query_end(ctx, PIPE_QUERY_PRIMITIVES_GENERATED, &generated));
   CHECK(generated.u64 == 2);
   ctx->base.set_stream_output_targets(&ctx->base, 1, &target, &offset, info.mode);
   powervr_query_init(&ctx->base);
   struct pipe_query *a = ctx->base.create_query(&ctx->base, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
   struct pipe_query *b = ctx->base.create_query(&ctx->base, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
   CHECK(a && b && ctx->base.begin_query(&ctx->base, a));
   ctx->recording = batch;
   ctx->base.set_vertex_buffers(&ctx->base, 1, &vb);
   CHECK(powervr_xfb_active(ctx));

   struct powervr_rasterizer_state discard = { .base.rasterizer_discard = true };
   CHECK(!batch->fb->nr_atts);
   pdsc_program *decode = pdsc_program_create(NULL, 0, "xfb_test");
   for (unsigned i = 0; i < 2; i++) {
      ctx->base.bind_rasterizer_state(&ctx->base, i ? &discard : NULL);
      const unsigned start = batch->vdm.size;
      ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
      CHECK(batch->vdm.size > start);
      const uint32_t *vdm = (const uint32_t *)((uint8_t *)batch->vdm.data + start);
      struct ROGUE_VDMCTRL_PDS_STATE1 descriptor;
      ROGUE_VDMCTRL_PDS_STATE1_unpack(vdm + 1, &descriptor);
      CHECK(descriptor.sd_next_type == ROGUE_VDMCTRL_SD_TYPE_PDS);

      unsigned count;
      const uint32_t *init = ppp_record(vdm + 3, &count);
      CHECK(count == POWERVR_PPP_XFB_INIT_WORDS);
      const uint64_t *data;
      const uint32_t *code = stream_out_program(init + 1, true, false, &data);
      CHECK(pdsc_op_decode(code[0]) == PDSC_OP_LD64);
      CHECK(pdsc_op_decode(code[1]) == PDSC_OP_WDF);
      CHECK(pdsc_op_decode(code[2]) == PDSC_OP_STMC);
      CHECK(pdsc_op_decode(code[3]) == PDSC_OP_HALT);
      struct pdsc_ld64_src0 ld;
      pdsc_ld64_src0_unpack(decode, &ld, data[0]);
      CHECK(ld.count8 == 3 && ld.srcadd + 24 <= sizeof(arena));
      const uint64_t *ptemps = (const uint64_t *)(arena + ld.srcadd);
      struct pdsc_stm_src0 src0;
      struct pdsc_stm_src3 src3;
      pdsc_stm_src0_unpack(decode, &src0, ptemps[0]);
      pdsc_stm_src3_unpack(decode, &src3, ptemps[2]);
      CHECK(src0.address == base + 16 * i);
      CHECK(src3.limit == base + 16 * (i + 1));
      CHECK(src3.primtype == PDSC_PRIMTYPE_LINE && src3.vosize == 1);

      const uint32_t *ppp = ppp_record(vdm + 5, &count);
      CHECK(count > 3);
      code = stream_out_program(ppp + count - 3, false, true, &data);
      CHECK(pdsc_op_decode(code[0]) == PDSC_OP_LIMM);
      CHECK(pdsc_op_decode(code[3]) == PDSC_OP_STM);
      CHECK(pdsc_op_decode(code[5]) == PDSC_OP_HALT);
      struct pdsc_stm_src2 src2;
      pdsc_stm_src2_unpack(decode, &src2, (uint32_t)data[0]);
      CHECK(src2.vioff == 4 && src2.dmasize == 1 && src2.vooff == 0);
   }

   ctx->recording = NULL;
   CHECK(ctx->base.end_query(&ctx->base, a));
   CHECK(ctx->base.begin_query(&ctx->base, b));
   CHECK(ctx->base.end_query(&ctx->base, b));
   union pipe_query_result result;
   CHECK(ctx->base.get_query_result(&ctx->base, b, true, &result) && result.u64 == 0);
   CHECK(ctx->base.get_query_result(&ctx->base, a, true, &result) && result.u64 == 4);
   ctx->base.destroy_query(&ctx->base, b);
   ctx->base.destroy_query(&ctx->base, a);
   powervr_query_fini(&ctx->base);
   ctx->recording = batch;

   ralloc_free(decode);
   ctx->base.bind_rasterizer_state(&ctx->base, NULL);
   powervr_xfb_fini(&ctx->base);
   pipe_so_target_reference(&target, NULL);
   ctx->base.set_vertex_buffers(&ctx->base, 0, NULL);
   ctx->base.screen->fence_reference(ctx->base.screen, &ctx->last_submit, NULL);
   shader.vs_data.vs.xfb_info = NULL;
   ralloc_free(xfb_info);
}

static void
test_stencil_facing(struct powervr_context *ctx, struct powervr_batch *batch)
{
   struct powervr_rasterizer_state rast = { .base.cull_face = PIPE_FACE_FRONT };
   struct powervr_dsa_state dsa = {
      .base.stencil = {
         { .enabled = true, .func = PIPE_FUNC_ALWAYS, .valuemask = 0xff },
         { .enabled = true, .func = PIPE_FUNC_NEVER, .valuemask = 0xff },
      },
   };
   const struct pipe_stencil_ref ref = { .ref_value = { 12, 34 } };
   const struct pipe_draw_start_count_bias draw = { .count = 6 };
   const enum mesa_prim modes[] = {
      MESA_PRIM_TRIANGLES, MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_TRIANGLES,
   };

   ctx->base.bind_rasterizer_state(&ctx->base, &rast);
   ctx->base.bind_depth_stencil_alpha_state(&ctx->base, &dsa);
   ctx->base.set_stencil_ref(&ctx->base, ref);
   for (unsigned i = 0; i < ARRAY_SIZE(modes); i++) {
      const struct pipe_draw_info info = { .mode = modes[i], .instance_count = 1 };
      const unsigned start = batch->vdm.size;
      ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
      CHECK(batch->vdm.size > start);
      const uint32_t *ppp = (const uint32_t *)(arena + batch->prepared.ppp.addr);
      struct ROGUE_TA_STATE_ISPA fa;
      struct ROGUE_TA_STATE_ISPB fb;
      ROGUE_TA_STATE_ISPA_unpack(ppp + 2, &fa);
      ROGUE_TA_STATE_ISPB_unpack(ppp + 3, &fb);
      const bool front = modes[i] != MESA_PRIM_TRIANGLES;
      CHECK(fa.sref == (front ? 12 : 34));
      CHECK(fb.scmpmode == (front ? ROGUE_TA_CMPMODE_ALWAYS : ROGUE_TA_CMPMODE_NEVER));
   }
   ctx->base.bind_depth_stencil_alpha_state(&ctx->base, NULL);
   ctx->base.bind_rasterizer_state(&ctx->base, NULL);
}

static void
test_point_line_scissor(struct powervr_context *ctx, struct powervr_batch *batch)
{
   const struct pipe_viewport_state saved = ctx->viewport;
   const struct pipe_viewport_state viewport = {
      .scale = { 13, -11, 0.5 }, .translate = { 29, 34, 0.5 },
   };
   const struct pipe_scissor_state api = { 8, 24, 39, 63 };
   const struct pipe_scissor_state vp = { 16, 23, 42, 45 };
   const struct pipe_scissor_state both = { 16, 24, 39, 45 };
   const struct pipe_draw_start_count_bias draw = { .count = 6 };
   const enum mesa_prim modes[] = { MESA_PRIM_LINES, MESA_PRIM_POINTS };
   struct powervr_rasterizer_state states[] = {
      { .base.scissor = true },
      { .base.point_line_tri_clip = true },
      { .base.point_line_tri_clip = true, .base.scissor = true },
   };
   const struct pipe_scissor_state *const expected[] = { &api, &vp, &both };

   ctx->base.set_viewport_states(&ctx->base, 0, 1, &viewport);
   ctx->base.set_scissor_states(&ctx->base, 0, 1, &api);
   for (unsigned i = 0; i < ARRAY_SIZE(states); i++) {
      ctx->base.bind_rasterizer_state(&ctx->base, &states[i]);
      uint32_t words[2];
      powervr_vdm_pack_scissor_box(words, expected[i]);
      for (unsigned j = 0; j < ARRAY_SIZE(modes); j++) {
         const struct pipe_draw_info info = { .mode = modes[j], .instance_count = 1 };
         const unsigned start = batch->vdm.size;
         ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
         CHECK(batch->vdm.size > start);
         const unsigned n = util_dynarray_num_elements(&batch->scissor_rows, uint32_t);
         CHECK(n >= 2);
         CHECK(!memcmp(util_dynarray_element(&batch->scissor_rows, uint32_t, n - 2),
                       words, sizeof(words)));
      }
   }
   ctx->base.bind_rasterizer_state(&ctx->base, NULL);
   ctx->base.set_viewport_states(&ctx->base, 0, 1, &saved);
}

static void
test_late_clear(struct powervr_context *ctx, struct powervr_batch *batch)
{
   struct powervr_rasterizer_state rast = { .base.scissor = true };
   const struct pipe_draw_info info = { .mode = MESA_PRIM_TRIANGLES, .instance_count = 1 };
   const struct pipe_draw_start_count_bias draw = { .count = 3 };
   const struct pipe_scissor_state a = { .minx = 0, .miny = 0, .maxx = 12, .maxy = 12 };
   const struct pipe_scissor_state b = { .minx = 16, .miny = 32, .maxx = 24, .maxy = 48 };
   const struct pipe_scissor_state c = { .minx = 36, .miny = 12, .maxx = 60, .maxy = 32 };
   struct ROGUE_TA_STATE_ISPCTL ispctl;

   ctx->fb->has_zs = true;
   ctx->base.bind_rasterizer_state(&ctx->base, &rast);
   ctx->base.set_scissor_states(&ctx->base, 0, 1, &a);
   ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
   const unsigned before_repeat = batch->vdm.size;
   const unsigned before_uploads = uploads;
   const uint64_t before_ppp = batch->prepared.ppp.addr;
   const unsigned rows = batch->scissor_rows.size;
   ctx->base.set_scissor_states(&ctx->base, 0, 1, &a);
   ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
   const unsigned start = batch->vdm.size;
   CHECK(start > before_repeat && batch->scissor_rows.size == rows &&
         uploads == before_uploads && batch->prepared.ppp.addr == before_ppp);
   const unsigned vertex_offset = align(cursor, 4);

   ctx->base.clear(&ctx->base, PIPE_CLEAR_DEPTH | PIPE_CLEAR_STENCIL,
                   0, 0x7f, &b, NULL, 0.5, 0x3c);
   CHECK(ctx->recording == batch && batch->vdm.size > start);
   CHECK(batch->scissor_rows.size == rows && ctx->draw_dirty == POWERVR_DIRTY_ALL);
   const float vertices[4][3] = {
      {16, 32, 0.5}, {16, 48, 0.5}, {24, 32, 0.5}, {24, 48, 0.5},
   };
   CHECK(!memcmp(arena + vertex_offset, vertices, sizeof(vertices)));
   const uint32_t *vdm = (const uint32_t *)((uint8_t *)batch->vdm.data + start);
   unsigned count;
   const uint32_t *clear = ppp_record(vdm, &count);
   CHECK(count > 2);
   ROGUE_TA_STATE_ISPCTL_unpack(clear + 1, &ispctl);
   CHECK(!ispctl.scenable && !ispctl.vistest && ispctl.tagwritedisable);

   ctx->base.set_scissor_states(&ctx->base, 0, 1, &c);
   ctx->base.draw_vbo(&ctx->base, &info, 0, NULL, &draw, 1);
   CHECK(ctx->recording == batch && batch->scissor_rows.size == rows + 8);
   const uint32_t *ppp = (const uint32_t *)(arena + batch->prepared.ppp.addr);
   ROGUE_TA_STATE_ISPCTL_unpack(ppp + 1, &ispctl);
   CHECK(ispctl.scenable);
   ctx->base.bind_rasterizer_state(&ctx->base, NULL);
   ctx->fb->has_zs = false;
}

static void
test_sparse_full_clear(struct powervr_screen *screen)
{
   struct powervr_framebuffer_state fb = {
      .base = { .width = 64, .height = 64 },
      .nr_atts = 2,
      .att[1] = { .format = PIPE_FORMAT_R32G32_FLOAT },
   };
   powervr_fb_add_color_slot(&fb, 1);
   struct powervr_batch batch = { .fb = &fb };
   struct powervr_context ctx = { .screen = screen, .fb = &fb, .recording = &batch };
   batch.ctx = &ctx;
   powervr_draw_init(&ctx.base);

   const union pipe_color_union color = { .f = { 0.25, 0.5 } };
   ctx.base.clear(&ctx.base, PIPE_CLEAR_COLOR1, 0xf0, 0, NULL, &color, 0, 0);
   CHECK(batch.has_clear && !batch.has_draws && !batch.vdm.size);
   CHECK(batch.clear_dwords == 2 && batch.clear_color[0] == fui(0.25f) &&
         batch.clear_color[1] == fui(0.5f));
   CHECK(batch.rt_defined_mask == BITFIELD_BIT(1) &&
         batch.rt_store_mask == BITFIELD_BIT(1) && !batch.rt_load_mask);
}

static void
test_color_resume(struct powervr_screen *screen)
{
   struct pvr_drm drm = { .runtime = {
      .total_reserved_partition_size = 1024 * 1024, .num_phantoms = 1,
   } };
   struct powervr_context ctx = { .screen = screen, .base.screen = &screen->base };
   struct powervr_dataset rt = { 0 };
   struct powervr_framebuffer_state fb = {
      .rt = &rt, .base = { .width = 64, .height = 64 }, .nr_atts = 4,
   };
   struct powervr_resource res[2] = { { .base = {
      .target = PIPE_TEXTURE_2D, .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64, .height0 = 64, .depth0 = 1, .array_size = 1,
   }, .dev_addr = PVR_DEV_ADDR(0x8000) } };
   CHECK(powervr_layout_init(&res[0].layout, res[0].base.format, 64, 64, 1, 1,
                             0, true, 16, 1));
   res[1] = res[0];
   res[1].dev_addr = PVR_DEV_ADDR(0xc000);
   screen->drm = &drm;
   screen->pco = pco_ctx_create(&dev, &drm.runtime, NULL);
   CHECK(screen->pco);
   pdsc_program *event = pdsc_precomp_pixel_event_variant(NULL, 0);
   CHECK(event);
   screen->pixel_event_data_dwords = pdsc_program_data_size(event) / sizeof(uint32_t);
   ralloc_free(event);
   mock_submit_ret = -EIO; /* Capture before any accepted-submit bookkeeping. */
   mock_submit_uncertain = false;
   list_inithead(&ctx.submitted);

   /* Sparse singleton clear, clear + draws, mixed-load MRT, then the same
    * MRT with the first output dropped from the final store only.
    */
   for (unsigned c = 0; c < 4; c++) {
      const unsigned slot = c >= 2 ? 3 : 1;
      if (c == 0 || c == 2) {
         const unsigned r = c == 2;
         fb.base.cbufs[slot].texture = &res[r].base;
         fb.att[slot] = (struct powervr_attachment){
            .format = res[r].base.format, .addr = res[r].dev_addr,
            .pitch = 256, .width = 64, .height = 64,
            .phys_width = 64, .phys_height = 64, .twiddled = true,
         };
         powervr_fb_add_color_slot(&fb, slot);
      }
      struct powervr_batch batch = { .ctx = &ctx, .fb = &fb, .rt = &rt,
                                     .vis_slot = UINT32_MAX };
      powervr_batch_refs_init(&batch);
      const union pipe_color_union color = { .f = { 0.25, 0.5, 0.75, 1 } };
      if (c >= 2) {
         powervr_batch_note_color(&batch, BITFIELD_BIT(1) | BITFIELD_BIT(3),
                                  BITFIELD_BIT(3));
         batch.has_color_writes = true;
      } else {
         CHECK(powervr_batch_clear(&batch, &color, slot));
      }
      batch.has_draws = c != 0;
      if (c == 3)
         batch.rt_discard_mask = BITFIELD_BIT(1);
      uint8_t frag[2][POWERVR_FRAG_STREAM_SIZE];
      captured_color = frag;
      cursor = 64;
      memset(arena + cursor, 0, sizeof(arena) - cursor);
      extern bool __real_powervr_batch_submit(struct powervr_batch *);
      CHECK(!__real_powervr_batch_submit(&batch) && !captured_color);
      CHECK(mock_distinct_final == (c == 3));
      /* Independent KMD layout: PBE at 56, normal/PR tags at 256/280. */
      CHECK((memcmp(frag[0] + 256, frag[0] + 280, 24) != 0) == batch.has_draws);
      CHECK(!memcmp(frag[0] + 256, frag[1] + 256, 48));
      const uint8_t empty_emit[24] = { 0 };
      CHECK((memcmp(frag[0] + 80, empty_emit, 24) != 0) == (c >= 2));
      CHECK((memcmp(frag[1] + 80, empty_emit, 24) != 0) == (c == 2));
      if (c == 3)
         CHECK(!memcmp(frag[0] + 80, frag[1] + 56, 24));
      else
         CHECK(!memcmp(frag[0], frag[1], sizeof(frag[0])));
      screen->base.fence_reference(&screen->base, &batch.fence, NULL);
      powervr_batch_refs_fini(&batch);
      util_dynarray_fini(&batch.vdm);
   }
   ralloc_free(screen->pco);
   screen->pco = NULL;
   screen->drm = NULL;
}

/* Exercise the exact DMA order, addresses and contents of all four banks,
 * including holes, dummy bindings, an inline CB0 tail and an aliased BO.
 */
static void
test_stage_banks(struct powervr_screen *screen)
{
   static struct pvr_drm_bo bo;
   struct powervr_resource buf = {
      .base = { .reference.count = 1, .target = PIPE_BUFFER, .width0 = 256 },
      .bo = &bo, .dev_addr = PVR_DEV_ADDR(0x1000001000),
   };
   struct powervr_resource tex = {
      .base = { .reference.count = 1, .target = PIPE_TEXTURE_2D,
                .format = PIPE_FORMAT_R32_UINT, .width0 = 16, .height0 = 16,
                .depth0 = 1, .array_size = 1 },
      .bo = &bo, .dev_addr = PVR_DEV_ADDR(0x1000002000),
   };
   CHECK(powervr_layout_init(&tex.layout, PIPE_FORMAT_R32_UINT, 16, 16, 1, 1,
                             0, true, 16, 1));
   struct powervr_sampler_view view = { .base.texture = &tex.base, .words = { 7, 42 } };
   struct powervr_sampler_state sampler = { .words = { 33, 99 } };
   struct powervr_context ctx = {
      .screen = screen, .dummy_view = &view.base, .dummy_sampler_state = &sampler,
   };
   pco_binding_data ubo[] = { { .range.count = 4 },
                              { .range.count = POWERVR_EXPLICIT_UBO_COUNT * 4 } };
   pco_binding_data ssbo = { .range.start = 68 };
   pco_binding_data texture[2 * POWERVR_MAX_TEXTURE_UNITS] = {
      [1] = { .used = true, .range = { .start = 92, .count = 12 } },
      [POWERVR_MAX_TEXTURE_UNITS + 2] = {
         .used = true, .range = { .start = 104, .count = 16 },
      },
   };
   pco_binding_data image = { .range.start = 128 };
   const pco_data data = { .common = {
      .desc_sets = {
         { .used = true, .range = { .start = 8, .count = 4 + POWERVR_EXPLICIT_UBO_COUNT * 4 }, .bindings = ubo },
         { .used = true, .range = { .start = 64, .count = 12 }, .bindings = &ssbo },
         { .used = true, .range = { .start = 80, .count = 40 }, .bindings = texture },
         { .used = true, .range = { .start = 128, .count = 24 }, .bindings = &image },
      },
      .uses.point_sampler = true, .point_sampler = { .start = 120, .count = 4 },
      .native_image_mask = BITFIELD_BIT(1),
   } };
   const uint32_t cb0[] = { 1, 2, 3, 4 };
   const uint32_t bank_ssbo[12] = { [8] = 0x1040, 0x10, 48, 0 };
   uint32_t bank_texture[40] = { 0 }, point[4], bank_image[24] = { 0 };
   powervr_fill_image_record(bank_texture + 12, &view);
   powervr_fill_sampler_record(bank_texture + 24, &sampler);
   powervr_pack_point_sampler(point);
   const mesa_shader_stage stages[] = { MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT,
                                       MESA_SHADER_COMPUTE };
   for (unsigned s = 0; s < ARRAY_SIZE(stages); s++) {
      const mesa_shader_stage stage = stages[s];
      const bool inline_cb0 = stage == MESA_SHADER_FRAGMENT;
      struct powervr_stage_state *st = &ctx.stage[stage];
      st->const_bufs[0] = (struct pipe_constant_buffer){
         .buffer = inline_cb0 ? NULL : &buf.base,
         .user_buffer = inline_cb0 ? cb0 : NULL,
         .buffer_size = inline_cb0 ? 8 : 32, .buffer_offset = inline_cb0 ? 4 : 16,
      };
      st->const_bufs[3] = (struct pipe_constant_buffer){
         .buffer = &buf.base, .buffer_size = 64, .buffer_offset = 32,
      };
      st->shader_buffers[1] = (struct pipe_shader_buffer){
         .buffer = &buf.base, .buffer_size = 48, .buffer_offset = 64,
      };
      st->shader_buffer_writable_mask = BITFIELD_BIT(1);
      st->images[0] = st->images[1] = (struct pipe_image_view){
         .resource = &tex.base, .format = tex.base.format, .access = PIPE_IMAGE_ACCESS_WRITE,
      };
      CHECK(powervr_pack_image_record(bank_image + 12, &st->images[1], &dev));
      uint32_t bank_ubo[4 + POWERVR_EXPLICIT_UBO_COUNT * 4] = { [12] = 0x1020, 0x10, 64, 0 };
      if (inline_cb0) {
         bank_ubo[0] = 2;
         bank_ubo[1] = 3;
      } else {
         bank_ubo[0] = 0x1010;
         bank_ubo[1] = 0x10;
         bank_ubo[2] = 32;
      }
      const uint32_t *words[] = { bank_ubo, bank_ssbo, bank_texture, point, bank_image };
      const unsigned order[2][5] = { { 0, 2, 3, 1, 4 }, { 0, 1, 2, 3, 4 } };
      const unsigned start[] = { 8, 64, 80, 120, 128 };
      const unsigned count[] = { ARRAY_SIZE(bank_ubo), 12, 40, 4, 24 };
      struct pdsc_descriptor_arguments args = { 0 };
      unsigned n = 0, expected_addr = 4096;
      cursor = expected_addr;
      memset(arena + cursor, 0xa5, 1024);
      struct powervr_batch batch = { .ctx = &ctx };
      powervr_batch_refs_init(&batch);
      CHECK(powervr_emit_stage_banks(&batch, &data, stage, inline_cb0, &args, &n));
      CHECK(n == 5 && bo_refs == 1 && batch.non_pbe_write);
      for (unsigned i = 0; i < n; i++) {
         const unsigned bank = order[stage == MESA_SHADER_COMPUTE][i];
         expected_addr = align(expected_addr, 16);
         CHECK(args.buffer[i].start == start[bank] && args.buffer[i].count == count[bank]);
         CHECK(args.buffer[i].addr == expected_addr);
         CHECK(!memcmp(arena + expected_addr, words[bank], count[bank] * 4));
         expected_addr += count[bank] * 4;
      }
      CHECK(cursor == expected_addr);
      powervr_batch_refs_fini(&batch);
      CHECK(!bo_refs && buf.base.reference.count == 1 && tex.base.reference.count == 1);
   }
}

static void
patch_test_pds(enum powervr_pds_template_kind kind, pdsc_program *program,
               uint32_t *dst, unsigned instance)
{
   switch (kind) {
   case POWERVR_PDS_TEMPLATE_DESCRIPTOR: {
      struct pdsc_descriptor_arguments args = {
         .buffer[0] = { .start = 8, .count = 4, .addr = 0x1000 + instance * 64 },
      };
      pdsc_patch_descriptor(program, &args, dst);
      break;
   }
   case POWERVR_PDS_TEMPLATE_DISPATCH: {
      struct pdsc_compute_arguments args = {
         .global_base_group = { 1, 2, instance },
         .num_wgs_addr = 0x1000, .num_wgs_count = 3,
         .shader_addr = 0x2000, .shader_temps = 4,
      };
      pdsc_patch_compute_shader(program, &args, dst);
      break;
   }
   case POWERVR_PDS_TEMPLATE_TASK_FENCE:
      pdsc_patch_fence(program, dst);
      break;
   case POWERVR_PDS_TEMPLATE_CLEAR_VS:
      pdsc_patch_vertex_shader(program, 3, 0x1000 + instance * 64, 12,
                                false, 0, 0, 0x2000, dst);
      break;
   default:
      abort();
   }
}

static void
check_pds_patch_lookup(void)
{
   pdsc_program *program = pdsc_program_create(NULL, 0, "patch-lookup");
   const pdsc_patch patches[] = {
      {42, UINT64_C(0xaabbccddee989898)}, {5, 65},
      {127, UINT64_C(0xfacefeedba987654)}, {10, 123},
      {0, 3}, {80, 321}, {6, 456}, {101, 789},
      {42, UINT64_C(0xc0ffee12decafbad)},
   };
   uint32_t expected[PDSC_MAX_CONSTS], actual[PDSC_MAX_CONSTS];
   memset(expected, 0xa5, sizeof(expected));
   memcpy(actual, expected, sizeof(actual));
   pdsc_alloc_const32(program, "unpatched", PDSC_TYPE_IMM, PDSC_CONST_PATCH_ID_NONE);
   for (unsigned i = 0; i < ARRAY_SIZE(patches) - 1; i++) {
      if (i % 2 == 0)
         pdsc_alloc_const64(program, "wide", PDSC_TYPE_IMM, patches[i].patch_id);
      else
         pdsc_alloc_const32(program, "narrow", PDSC_TYPE_IMM, patches[i].patch_id);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(patches); i++)
      pdsc_patch_program(program, 1, &patches[i], expected);
   pdsc_patch_program(program, ARRAY_SIZE(patches), patches, actual);
   CHECK(!memcmp(expected, actual, sizeof(actual)));
   ralloc_free(program);
}

static void
test_pds_template_images(struct powervr_screen *screen)
{
   struct powervr_context ctx = { .screen = screen };
   struct powervr_batch batch = { .ctx = &ctx };
   struct {
      enum powervr_pds_template_kind kind;
      pdsc_program *reference;
   } cases[] = {
      { POWERVR_PDS_TEMPLATE_DESCRIPTOR, pdsc_precomp_descriptor_variant(NULL, 0) },
      { POWERVR_PDS_TEMPLATE_DISPATCH, pdsc_precomp_compute_shader_variant(NULL, 0) },
      { POWERVR_PDS_TEMPLATE_TASK_FENCE, pdsc_precomp_fence_variant(NULL, 0) },
      { POWERVR_PDS_TEMPLATE_CLEAR_VS, pdsc_precomp_vertex_shader_variant(NULL, 0) },
   };
   cursor = 4096;
   memset(arena + cursor, 0xa5, sizeof(arena) - cursor);
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      pdsc_program *ref = cases[i].reference;
      const enum powervr_pds_template_kind kind = cases[i].kind;
      const bool raw = kind == POWERVR_PDS_TEMPLATE_CLEAR_VS;
      pdsc_program *cached = powervr_pds_template_get(screen, kind, 0);
      CHECK(ref && cached && powervr_pds_template_get(screen, kind, 0) == cached);
      CHECK(!powervr_pds_template_get(screen, kind, 1));
      const unsigned data = pdsc_program_data_size(ref), code = pdsc_program_code_size(ref);
      const unsigned code_start = align(data, 16), size = code_start + align(code, 16);
      uint32_t *expected[2];
      struct powervr_pds_upload slots[2];
      for (unsigned s = 0; s < 2; s++) {
         expected[s] = CALLOC(1, size);
         CHECK(expected[s]);
         if (raw)
            memset(expected[s], 0xa5, data);
         else
            memcpy(expected[s], pdsc_program_data(ref), data);
         memcpy((uint8_t *)expected[s] + code_start, pdsc_program_code(ref), code);
         patch_test_pds(kind, ref, expected[s], s);

         pdsc_program *used = cached;
         if (raw) {
            CHECK(powervr_batch_pds_sections(&batch, NULL, data,
                     pdsc_program_code(cached), code, 0, &slots[s]));
         } else {
            CHECK(powervr_batch_pds_template(&batch, kind, 0, 0, &slots[s], &used));
            CHECK(used == cached);
         }
         CHECK(slots[s].code_offset - slots[s].data_offset == code_start);
         CHECK(slots[s].data_size * 4 == code_start && slots[s].code_size * 4 == code);
         patch_test_pds(kind, used, slots[s].map, s);
      }
      for (unsigned s = 0; s < 2; s++) {
         CHECK(!memcmp(slots[s].map, expected[s], size));
         FREE(expected[s]);
      }
      CHECK(!memcmp(pdsc_program_data(cached), pdsc_program_data(ref), data));
      ralloc_free(ref);
   }

   const uint8_t data[20] = { [19] = 0x4c }, code[12] = { [11] = 0x8e };
   struct powervr_pds_upload hinted;
   CHECK(powervr_batch_pds_sections(&batch, data, sizeof(data), code, sizeof(code),
                                    64, &hinted));
   uint8_t expected[80] = { [19] = 0x4c, [75] = 0x8e };
   CHECK(hinted.data_size == 8 && hinted.code_offset - hinted.data_offset == 64);
   CHECK(!memcmp(hinted.map, expected, sizeof(expected)));
}

static struct powervr_batch *
accept_mock_batch(struct powervr_context *ctx)
{
   struct powervr_batch *batch = CALLOC_STRUCT(powervr_batch);
   CHECK(batch);
   batch->ctx = ctx;
   batch->vis_slot = UINT32_MAX;
   powervr_batch_refs_init(batch);
   batch->fence = powervr_fence_create(ctx, false);
   CHECK(batch->fence);
   powervr_context_accept(ctx, batch);
   return batch;
}

static void
test_completion(struct powervr_screen *screen)
{
   struct powervr_context a = { .screen = screen }, b = { .screen = screen };
   a.base.screen = b.base.screen = &screen->base;
   screen->async_chain_enabled = true;
   list_inithead(&a.submitted);
   list_inithead(&b.submitted);
   a.timeline = powervr_timeline_create(screen);
   b.timeline = powervr_timeline_create(screen);
   CHECK(a.timeline && b.timeline);
   struct powervr_batch *first = accept_mock_batch(&a);
   struct powervr_batch *other = accept_mock_batch(&b);
   CHECK(((struct powervr_fence *)first->fence)->point.handle !=
         ((struct powervr_fence *)other->fence)->point.handle);
   CHECK(((struct powervr_fence *)other->fence)->point.value == 1);

   struct powervr_batch *last = accept_mock_batch(&a);
   wait_ret = -ETIME;
   CHECK(!powervr_context_wait_through(&a, last, true, POWERVR_WAIT_MAP_READ));
   CHECK(waits == 1 && waited_point == 2 && waited_deadline == 0);
   CHECK(powervr_context_submitted_count(&a) == 2);
   wait_ret = 0;
   CHECK(powervr_context_wait_through(&a, last, true, POWERVR_WAIT_MAP_READ));
   CHECK(waits == 2 && waited_deadline == 0 && list_is_empty(&a.submitted));
   CHECK(powervr_context_submitted_count(&b) == 1);
   CHECK(powervr_context_wait_idle(&b, POWERVR_WAIT_IDLE));
   CHECK(waits == 3 && waited_point == 1 && waited_deadline == INT64_MAX);

   powervr_timeline_unref(a.timeline);
   powervr_timeline_unref(b.timeline);
   a.timeline = NULL;
   CHECK(powervr_fence_wait(a.last_submit, 0, POWERVR_WAIT_CLIENT));
   CHECK(waits == 4 && waited_point == 2);
   screen->base.fence_reference(&screen->base, &b.last_submit, NULL);

   accept_mock_batch(&a);
   accept_mock_batch(&a);
   CHECK(powervr_context_wait_idle(&a, POWERVR_WAIT_IDLE));
   CHECK(waits == 6 && waited_point == 0);
   screen->base.fence_reference(&screen->base, &a.last_submit, NULL);
   CHECK(!live_handles);
}

static void
check_pending_wait_recovery(struct powervr_screen *screen)
{
   struct powervr_context producer = { .screen = screen };
   struct powervr_context consumer = { .screen = screen, .base.screen = &screen->base };
   list_inithead(&consumer.submitted);

   consumer.pending_waits[0] = powervr_fence_create(&producer, false);
   CHECK(consumer.pending_waits[0]);
   consumer.num_pending_waits = 1;
   struct pipe_fence_handle *fence = NULL;

   /* A transient observation error aborts the flush without faking a
    * completion or destroying the producer dependency.
    */
   wait_ret = -EINVAL;
   CHECK(!powervr_context_flush(&consumer, &fence, 0) && !fence);
   CHECK(consumer.num_pending_waits == 1 && live_handles == 1);
   CHECK(powervr_context_reset_status(&consumer) == PIPE_NO_RESET);
   CHECK(!powervr_context_flush_recording(&consumer));
   CHECK(!powervr_batch_ensure(&consumer) && !consumer.recording);
   CHECK(consumer.num_pending_waits == 1 && live_handles == 1);

   wait_ret = 0;
   CHECK(powervr_context_flush_recording(&consumer));
   CHECK(!consumer.num_pending_waits && !live_handles);
   accept_mock_batch(&consumer);
   CHECK(powervr_context_flush(&consumer, &fence, 0) && fence);
   CHECK(powervr_context_wait_idle(&consumer, POWERVR_WAIT_IDLE));
   screen->base.fence_reference(&screen->base, &fence, NULL);
   screen->base.fence_reference(&screen->base, &consumer.last_submit, NULL);
   CHECK(!live_handles);
}

/* The overlap pilot may only exempt geometry from the newest final when the
 * previous batch is a disjoint, safe render. The PR/final FIFO flags and the
 * writer publication are untouched; only the wait list changes.
 */
static void
test_geom_overlap_waits(struct powervr_screen *screen)
{
   struct powervr_context ctx = { .screen = screen };
   struct pvr_drm_point waits[4];
   struct powervr_batch render = { 0 };
   static struct pvr_drm_bo bo;

   ctx.base.screen = &screen->base;
   screen->geom_frag_overlap = true;
   list_inithead(&ctx.submitted);
   /* No timeline and no submitted work: nothing to wait on. */
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 0);
   ctx.timeline = powervr_timeline_create(screen);
   CHECK(ctx.timeline);
   powervr_batch_refs_init(&render);
   render.geom_overlap_safe = true;

   /* One unretired predecessor has no N-2 wait. */
   struct powervr_batch *first = accept_mock_batch(&ctx);
   first->geom_overlap_safe = true;
   first->rt = (struct powervr_dataset *)1;
   render.rt = (struct powervr_dataset *)3;
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 0);

   /* Two: exempt geometry from the newest final but keep the older one. */
   struct powervr_batch *second = accept_mock_batch(&ctx);
   second->geom_overlap_safe = true;
   second->rt = (struct powervr_dataset *)2;
   const uint64_t first_point = ((struct powervr_fence *)first->fence)->point.value;
   const uint64_t second_point = ((struct powervr_fence *)second->fence)->point.value;
   CHECK(first_point < second_point);
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (first_point));

   /* Not eligible: the original newest-final wait returns. */
   render.geom_overlap_safe = false;
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   render.geom_overlap_safe = true;

   /* Same HWRT dataset, unsafe predecessor, and a shared BO all reject. */
   render.rt = second->rt;
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   render.rt = (struct powervr_dataset *)3;
   second->geom_overlap_safe = false;
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   second->geom_overlap_safe = true;

   /* Read/read sharing is fine; either direction of write is not. */
   struct powervr_batch_bo_ref read = { .bo = &bo, .write = false };
   struct powervr_batch_bo_ref write = { .bo = &bo, .write = true };
   util_dynarray_append(&second->bos, read);
   util_dynarray_append(&render.bos, read);
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (first_point));
   util_dynarray_clear(&render.bos);
   util_dynarray_append(&render.bos, write);
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   util_dynarray_clear(&second->bos);
   util_dynarray_append(&second->bos, write);
   util_dynarray_clear(&render.bos);
   util_dynarray_append(&render.bos, read);
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   bo.shared = 1;
   util_dynarray_clear(&second->bos);
   util_dynarray_append(&second->bos, read);
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   bo.shared = 0;

   /* Pending server waits disable the relaxation. */
   ctx.num_pending_waits = 1;
   ctx.pending_waits[0] = second->fence;
   CHECK(powervr_context_submit_waits(&ctx, &render, waits) == 1);
   CHECK((waits[0].value) == (second_point));
   ctx.num_pending_waits = 0;

   util_dynarray_clear(&second->bos);
   util_dynarray_clear(&render.bos);
   /* The dataset pointers above are opaque tokens for the predicate; the
    * real teardown would unref them.
    */
   first->rt = second->rt = NULL;
   CHECK(powervr_context_wait_idle(&ctx, POWERVR_WAIT_IDLE));
   screen->base.fence_reference(&screen->base, &ctx.last_submit, NULL);
   powervr_timeline_unref(ctx.timeline);
   ctx.timeline = NULL;

   util_dynarray_fini(&render.bos);
   screen->geom_frag_overlap = false;
}

static void
test_internal_draw_visibility(void)
{
   struct powervr_query q = { 0 };
   struct powervr_context ctx = { .query.active = &q, .internal_draw = true };
   struct powervr_batch batch = { .vis_slot = 7 };
   uint32_t slot;

   CHECK(powervr_query_prepare_batch(&ctx, &batch, &slot) && slot == UINT32_MAX);
   ctx.internal_draw = false;
   CHECK(powervr_query_prepare_batch(&ctx, &batch, &slot) && slot == 7);
}

static void
test_shader_private(struct powervr_batch *batch)
{
   pco_data data = { 0 };
   struct pdsc_descriptor_arguments args = { 0 };
   unsigned count = 0;
   const unsigned instances = rogue_get_total_instance_count(&dev);
   const unsigned saved_uploads = uploads;
   const unsigned saved_cursor = cursor;
   arena_base = UINT64_C(0x1200000000);
   cursor = 64;

   CHECK(powervr_emit_stage_banks(batch, &data, MESA_SHADER_VERTEX, false,
                                  &args, &count));
   CHECK(!count && uploads == saved_uploads);

   data.common.scratch = 8;
   data.common.scratch_info = (pco_range){ .start = 11, .count = 3 };
   data.common.spilled_temps = 1;
   data.common.spill_info = (pco_range){ .start = 14, .count = 3 };
   CHECK(powervr_emit_stage_banks(batch, &data, MESA_SHADER_VERTEX, false,
                                  &args, &count));
   CHECK(count == 2 && uploads == saved_uploads + 4);
   CHECK(args.buffer[0].start == 11 && args.buffer[1].start == 14);
   unsigned end = 64;
   for (unsigned i = 0; i < count; i++) {
      CHECK(args.buffer[i].count == 3);
      const unsigned desc = args.buffer[i].addr - arena_base;
      uint32_t words[3];
      memcpy(words, arena + desc, sizeof(words));
      const uint64_t backing = ((uint64_t)words[1] << 32) | words[0];
      CHECK(backing >= arena_base + end && words[2] == (i ? 4 : 8));
      CHECK(backing + (uint64_t)instances * words[2] <= args.buffer[i].addr);
      end = desc + sizeof(words);
   }

   /* Another draw shares the storage if it fits, but not across stages. */
   struct pdsc_descriptor_arguments next = { 0 };
   unsigned next_count = 0;
   data.common.scratch = 4;
   CHECK(powervr_emit_stage_banks(batch, &data, MESA_SHADER_VERTEX, false,
                                  &next, &next_count));
   CHECK(next_count == 2 && uploads == saved_uploads + 4);
   for (unsigned i = 0; i < next_count; i++)
      CHECK(next.buffer[i].addr == args.buffer[i].addr);
   data.common.spilled_temps = 2;
   next_count = 0;
   CHECK(powervr_emit_stage_banks(batch, &data, MESA_SHADER_VERTEX, false,
                                  &next, &next_count));
   CHECK(uploads == saved_uploads + 6);
   CHECK(next.buffer[0].addr == args.buffer[0].addr);
   CHECK(next.buffer[1].addr != args.buffer[1].addr);
   next_count = 0;
   CHECK(powervr_emit_stage_banks(batch, &data, MESA_SHADER_FRAGMENT, false,
                                  &next, &next_count));
   CHECK(uploads == saved_uploads + 10);

   /* A backing allocation without its DMA source must not publish a span. */
   memset(batch->private_memory, 0, sizeof(batch->private_memory));
   fail_at = uploads + 2;
   CHECK(!powervr_emit_stage_banks(batch, &data, MESA_SHADER_VERTEX, false,
                                  &args, &count));
   CHECK(count == 2 && !batch->private_memory[MESA_SHADER_VERTEX][0].stride);
   fail_at = 0;
   cursor = saved_cursor;
   uploads = saved_uploads;
   arena_base = 0;
}

static bool
arena_contains_words(unsigned begin, unsigned end, const uint32_t *words,
                     unsigned size)
{
   for (unsigned i = align(begin, 4); i + size <= end; i += 4) {
      if (!memcmp(arena + i, words, size))
         return true;
   }
   return false;
}

static void
check_fs_static_reuse(struct powervr_context *ctx, struct powervr_batch *batch,
                      const struct pipe_draw_info *info,
                      const struct pipe_draw_start_count_bias *draw)
{
   pco_common_data *common = &shader.fs_data.common;
   const pco_descriptor_set_data old_set = common->desc_sets[0];
   const unsigned old_shareds = common->shareds;
   const pco_range old_meta = shader.fs_data.fs.meta;
   const bool old_inline = shader.key.fs_ubo_inline;
   uint32_t user[] = { 0xabcdef01, 0x12345678, 0xabcdef23, 0x23456789 };
   const uint32_t first = user[0];
   pco_binding_data bindings[2] = { { .range.count = ARRAY_SIZE(user) } };
   common->desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .range.count = ARRAY_SIZE(user),
      .bindings = bindings, .binding_count = ARRAY_SIZE(bindings),
   };
   common->shareds = ARRAY_SIZE(user) + 1;
   shader.key.fs_ubo_inline = true;
   shader.fs_data.fs.meta.start = ARRAY_SIZE(user);
   const struct pipe_constant_buffer cb = {
      .user_buffer = user, .buffer_size = sizeof(user),
   };
   const unsigned last = PIPE_MAX_CONSTANT_BUFFERS - 1;
   ctx->base.set_constant_buffer(&ctx->base, MESA_SHADER_FRAGMENT, last, &cb);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].user_cb_mask == BITFIELD_BIT(last));
   ctx->base.set_constant_buffer(&ctx->base, MESA_SHADER_FRAGMENT, 0, &cb);
   ctx->base.set_constant_buffer(&ctx->base, MESA_SHADER_FRAGMENT, last, NULL);
   CHECK(ctx->stage[MESA_SHADER_FRAGMENT].user_cb_mask == BITFIELD_BIT(0));
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);

   const unsigned begin = cursor;
   ctx->base.draw_vbo(&ctx->base, info, 0, NULL, draw, 1);
   const unsigned first_end = cursor;
   const struct powervr_fs_pds old = batch->prepared.fs;
   CHECK(arena_contains_words(begin, first_end, user, sizeof(user)));

   /* No intervening bind: snapshot the new payload while retaining the
    * kick and coefficient program and the previous user bytes.
    */
   user[0] ^= 0x11111111;
   ctx->base.draw_vbo(&ctx->base, info, 0, NULL, draw, 1);
   const struct powervr_fs_pds *now = &batch->prepared.fs;
   CHECK(now->kick_data == old.kick_data && now->coeff_data == old.coeff_data);
   CHECK(now->desc_data != old.desc_data && now->sizeinfo1 == old.sizeinfo1);
   CHECK(arena_contains_words(first_end, cursor, user, sizeof(user)));
   user[0] = first;
   CHECK(arena_contains_words(begin, first_end, user, sizeof(user)));

   struct powervr_rasterizer_state rast = { .base.flatshade_first = true };
   ctx->base.bind_rasterizer_state(&ctx->base, &rast);
   ctx->base.draw_vbo(&ctx->base, info, 0, NULL, draw, 1);
   CHECK(now->kick_data != old.kick_data && now->coeff_data != old.coeff_data);
   ctx->base.bind_rasterizer_state(&ctx->base, NULL);
   ctx->base.set_constant_buffer(&ctx->base, MESA_SHADER_FRAGMENT, 0, NULL);
   CHECK(!ctx->stage[MESA_SHADER_FRAGMENT].user_cb_mask);
   common->desc_sets[0] = old_set;
   common->shareds = old_shareds;
   shader.fs_data.fs.meta = old_meta;
   shader.key.fs_ubo_inline = old_inline;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

int main(void)
{
   test_internal_draw_visibility();
   static struct powervr_screen screen;
   static struct powervr_context ctx;
   static nir_shader nir;
   struct powervr_shader_state state = { .nir = &nir };
   struct powervr_dataset rt = { 0 };
   struct powervr_framebuffer_state fb = {
      .rt = &rt, .base = { .width = 64, .height = 64 },
   };
   struct powervr_batch batch = { .ctx = &ctx, .fb = &fb, .vis_slot = UINT32_MAX };
   struct powervr_resource res = { .dev_addr = PVR_DEV_ADDR(0x12fffffff0ull) };
   res.bo = (void *)&res;
   pipe_reference_init(&res.base.reference, 1);
   struct pipe_vertex_buffer vb = { .buffer.resource = &res.base };
   struct powervr_vertex_elements_state elems = {
      .count = 1,
      .elements = { { .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 16 } },
   };
   struct pipe_draw_info info = { .mode = MESA_PRIM_TRIANGLES, .instance_count = 1 };
   struct pipe_draw_start_count_bias draws[100];
   for (unsigned i = 0; i < ARRAY_SIZE(draws); i++)
      draws[i] = (struct pipe_draw_start_count_bias){ .count = 3 };

   CHECK(!pvr_device_info_init(&dev, PVR_BVNC_PACK(22, 87, 104, 18)));
   test_sparse_full_clear(&screen);
   test_stage_banks(&screen);
   simple_mtx_init(&screen.program_lock, mtx_plain);
   check_pds_patch_lookup();
   test_pds_template_images(&screen);
   uploads = 0;
   simple_mtx_init(&screen.writer_lock, mtx_plain);
   list_inithead(&screen.accesses);
   mock_fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
   CHECK(mock_fd >= 0 && powervr_sync_init(&screen));
   powervr_fence_screen_init(&screen.base);
   test_completion(&screen);
   check_pending_wait_recovery(&screen);
   test_geom_overlap_waits(&screen);
   test_invalidate(&screen);
   test_submit_ownership(&screen);
   test_color_resume(&screen);
   uploads = 0;
   ctx.screen = &screen;
   list_inithead(&ctx.submitted);
   ctx.recording = &batch;
   ctx.fb = &fb;
   ctx.vs = ctx.fs = &state;
   ctx.velems = &elems;
   ctx.viewport.scale[0] = ctx.viewport.scale[1] = 64;
   shader.key.perf_options = pco_get_perf_options();
   shader.refcount = 1;
   shader.vs_usc.dev_addr = PVR_DEV_ADDR(0x1000);
   shader.fs_usc.dev_addr = PVR_DEV_ADDR(0x2000);
   shader.vs_data.vs.attribs[VERT_ATTRIB_GENERIC0].count = 4;
   shader.vs_data.common.vtxins = 4;
   shader.vs_data.vs.vtxouts = 4;
   shader.fs_data.fs.uses.z = true;
   shader.fs_data.common.coeffs = 4;
   cursor = 64;
   powervr_draw_init(&ctx.base);
   powervr_state_init(&ctx.base);
   powervr_batch_refs_init(&batch);
   ctx.base.set_vertex_buffers(&ctx.base, 1, &vb);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   const unsigned packet = batch.vdm.size;
   const unsigned cold = uploads;
   const struct powervr_prepared_draw *p = &batch.prepared;
   CHECK(packet && p->valid == PVR_DRAW_ALL && cold >= 5);
   batch.rt_discard_mask = 1;
   batch.discard_zs = true;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 100);
   CHECK(!batch.rt_discard_mask && !batch.discard_zs);
   CHECK(batch.vdm.size == packet * 101 && probes == 1 && uploads == cold);
   for (unsigned i = 1; i <= 100; i++)
      CHECK(!memcmp(batch.vdm.data, (uint8_t *)batch.vdm.data + i * packet, packet));

   const struct powervr_prepared_draw old = *p;
   vb.buffer_offset = 64;
   ctx.base.set_vertex_buffers(&ctx.base, 1, &vb);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(probes == 1 && uploads == cold + 1);
   CHECK(p->bases[0].addr == 0x1300000030ull && p->vs.data_offset != old.vs.data_offset);
   CHECK(!memcmp(&p->fs, &old.fs, sizeof(p->fs)) && p->ppp.addr == old.ppp.addr);
   CHECK(batch.vdm.size == packet * 102);

   /* A failed PPP allocation after appending a new row publishes nothing. */
   const unsigned rows = batch.scissor_rows.size;
   ctx.scissor_enabled = true;
   ctx.scissor.maxx = ctx.scissor.maxy = 16;
   powervr_dirty_mark(&ctx, POWERVR_DIRTY_PPP_MISC);
   fail_at = uploads + 1;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size == packet * 102 && batch.scissor_rows.size == rows);
   CHECK(!p->valid && ctx.draw_dirty == POWERVR_DIRTY_ALL);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(probes == 2 && !ctx.draw_dirty && batch.scissor_rows.size == rows + 8);
   ctx.base.set_vertex_buffers(&ctx.base, 0, NULL);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size == packet * 103 && !p->valid);

   struct powervr_rasterizer_state discard = { .base.rasterizer_discard = true };
   ctx.base.set_vertex_buffers(&ctx.base, 1, &vb);
   ctx.base.bind_rasterizer_state(&ctx.base, &discard);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size == packet * 103);
   nir.info.writes_memory = true;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size > packet * 103);
   nir.info.writes_memory = false;
   ctx.base.bind_rasterizer_state(&ctx.base, NULL);

   /* A temporary wait error can be retried without losing a GL context.
    * An opportunistic poll error must not release the older frame's pins;
    * the next draw can still record and a good wait can later retire it.
    */
   ctx.base.screen = &screen.base;
   struct powervr_batch *prior = accept_mock_batch(&ctx);
   CHECK(powervr_batch_add_bo(prior, res.bo, false));
   const unsigned pinned = bo_refs;
   const unsigned before_waits = waits;
   wait_once_ret = -ENOMEM;
   CHECK(powervr_fence_wait(prior->fence, 0, POWERVR_WAIT_CLIENT));
   CHECK(waits == before_waits + 2 && waited_deadline == 0);
   wait_ret = -EINTR;
   wait_once_ret = -EAGAIN;
   CHECK(powervr_fence_wait_status(prior->fence, 0, POWERVR_WAIT_CLIENT) ==
         POWERVR_WAIT_ERROR);
   CHECK(waits == before_waits + 4 && waited_deadline == 0);
   wait_ret = 0;
   wait_once_ret = -EINVAL;
   powervr_context_reap_completed(&ctx);
   CHECK(powervr_context_submitted_count(&ctx) == 1 && live_handles == 1);
   CHECK(bo_refs == pinned);
   CHECK(powervr_context_reset_status(&ctx) == PIPE_NO_RESET);
   const unsigned before_draw = batch.vdm.size;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size > before_draw);
   CHECK(powervr_context_wait_idle(&ctx, POWERVR_WAIT_IDLE));
   screen.base.fence_reference(&screen.base, &ctx.last_submit, NULL);
   CHECK(!live_handles);

   /* A vertex shader without attributes needs only a small PDS program. */
   shader.vs_data.vs.attribs[VERT_ATTRIB_GENERIC0].count = 0;
   shader.vs_data.common.vtxins = 0;
   powervr_dirty_mark(&ctx, POWERVR_DIRTY_ALL);
   const unsigned before_attribless = batch.vdm.size;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size > before_attribless);
   shader.vs_data.vs.attribs[VERT_ATTRIB_GENERIC0].count = 4;
   shader.vs_data.common.vtxins = 4;
   powervr_dirty_mark(&ctx, POWERVR_DIRTY_ALL);

   check_fs_static_reuse(&ctx, &batch, &info, draws);
   test_stencil_facing(&ctx, &batch);
   test_point_line_scissor(&ctx, &batch);
   test_late_clear(&ctx, &batch);
   test_xfb_packets(&ctx, &batch, &res);
   test_shader_private(&batch);
   powervr_batch_refs_fini(&batch);
   CHECK(!bo_refs && res.base.reference.count == 1 && shader.refcount == 2);
   powervr_variant_unref(&ctx, &shader);
   util_dynarray_fini(&batch.variants);
   util_dynarray_fini(&batch.vdm);
   util_dynarray_fini(&batch.scissor_rows);
   powervr_vs_pds_cache_fini(&ctx.vs_pds_cache);
   for (unsigned i = 0; i < ARRAY_SIZE(screen.pds_templates); i++)
      ralloc_free(screen.pds_templates[i]);
   test_shared_sync(&screen);
   const char *regression = getenv("POWERVR_SYNC_REGRESSION");
   if (regression)
      test_sync_regression(&screen, regression);
   simple_mtx_destroy(&screen.program_lock);
   simple_mtx_destroy(&screen.writer_lock);
   powervr_sync_fini(&screen);
   close(mock_fd);
   return 0;
}
