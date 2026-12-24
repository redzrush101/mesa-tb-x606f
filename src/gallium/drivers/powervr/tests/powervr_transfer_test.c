/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

/* Staged twiddled maps expose CPU scratch only: they must not order against
 * GPU work at map time, and must still order before the first real write.
 * Includes the transfer implementation to exercise its static upload path
 * with a mocked BO and no DRM device.
 */
#include "powervr_transfer.c"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>

#include "winsys/pvr_drm_private.h"

static bool shared, deny_map, deny_order, deny_staging, failed;
static unsigned count_order, count_maps, count_unmaps, count_dma;
static unsigned count_exports;
static uint64_t sync_flags[8];
static int deny_sync, last_export_fd;
static bool last_write, last_dontblock;
static enum powervr_wait_reason last_reason;
static uint8_t backing[4096];
static struct pvr_drm_bo mock_bo;

void *__real_malloc(size_t size);
void *__wrap_malloc(size_t size);
void *__wrap_malloc(size_t size)
{
   if (deny_staging) {
      deny_staging = false;
      return NULL;
   }
   return __real_malloc(size);
}

bool powervr_context_sync_bo(struct powervr_context *ctx,
                             struct pvr_drm_bo *bo,
                             bool cpu_write,
                             bool dontblock,
                             enum powervr_wait_reason reason)
{
   assert(bo == &mock_bo);
   count_order++;
   last_write = cpu_write;
   last_dontblock = dontblock;
   last_reason = reason;
   return !deny_order;
}
enum pipe_reset_status powervr_context_reset_status(struct powervr_context *ctx)
{
   return failed ? PIPE_UNKNOWN_CONTEXT_RESET : PIPE_NO_RESET;
}
void powervr_context_mark_sync_failed(struct powervr_context *ctx) { failed = true; }
int pvr_drm_bo_map(struct pvr_drm_bo *bo, void *addr, void **out)
{
   assert(bo == &mock_bo);
   count_maps++;
   if (deny_map)
      return -ENOMEM;
   *out = backing;
   return 0;
}
int pvr_drm_bo_unmap(struct pvr_drm_bo *bo, bool reserve)
{
   assert(bo == &mock_bo);
   count_unmaps++;
   return 0;
}
bool pvr_drm_bo_is_shared(const struct pvr_drm_bo *bo) { return shared; }
int pvr_drm_bo_export(struct pvr_drm_bo *bo, int *out)
{
   count_exports++;
   *out = last_export_fd = open("/dev/null", O_RDWR);
   return *out < 0 ? -errno : 0;
}
void powervr_wait_record(struct powervr_sync_file *file,
                         enum powervr_wait_reason reason,
                         bool timeline, bool poll, uint64_t ns, int result)
{
   abort();
}
int __wrap_ioctl(int fd, unsigned long request, ...);
int __wrap_ioctl(int fd, unsigned long request, ...)
{
   assert(count_order > 0);
   assert(request == DMA_BUF_IOCTL_SYNC);
   va_list args;
   va_start(args, request);
   const struct dma_buf_sync *sync = va_arg(args, void *);
   va_end(args);
   assert(count_dma < ARRAY_SIZE(sync_flags));
   sync_flags[count_dma++] = sync->flags;
   if (deny_sync) {
      errno = deny_sync;
      return -1;
   }
   return 0;
}

static void reset(void)
{
   count_order = count_maps = count_unmaps = count_dma = count_exports = 0;
   deny_sync = 0;
   shared = deny_map = deny_order = deny_staging = failed = false;
   last_write = last_dontblock = false;
   last_reason = 0;
   memset(backing, 0x11, sizeof(backing));
}

static void
check_buffer_map_cache(void)
{
   struct powervr_screen screen = {0};
   struct powervr_context ctx = {.screen = &screen};
   struct powervr_resource res = {.bo = &mock_bo, .size = sizeof(backing)};
   res.base.target = PIPE_BUFFER;
   res.base.width0 = sizeof(backing);
   pipe_reference_init(&res.base.reference, 1);
   const struct pipe_box box = { .x = 16, .width = 16, .height = 1, .depth = 1 };
   const struct pipe_box flush = { .width = 4, .height = 1, .depth = 1 };
   struct pipe_transfer *transfer;

   reset();
   assert(powervr_buffer_map(&ctx.base, &res.base, 0, PIPE_MAP_WRITE, &box,
                              &transfer) == backing + box.x);
   const int idle_fd = last_export_fd;
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(count_order == 1 && count_maps == 1 && count_exports == 1 &&
          count_dma == 2 && !count_unmaps);

   /* A cached pointer cannot bypass a conflicting draw, including a
    * nonblocking request. A successful remap must enter a fresh epoch.
    */
   deny_order = true;
   assert(!powervr_buffer_map(&ctx.base, &res.base, 0,
                               PIPE_MAP_WRITE | PIPE_MAP_DONTBLOCK, &box,
                               &transfer));
   assert(!transfer && count_order == 2 && last_dontblock && count_dma == 2);
   deny_order = false;
   assert(powervr_buffer_map(&ctx.base, &res.base, 0,
                              PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT, &box,
                              &transfer) == backing + box.x);
   powervr_transfer_flush_region(&ctx.base, transfer, &flush);
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(count_order == 3 && count_maps == 1 && count_exports == 1 &&
          count_dma == 6 && !count_unmaps);
   for (unsigned i = 0; i < count_dma; i++)
      assert(sync_flags[i] == (DMA_BUF_SYNC_WRITE |
                               (i % 2 ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START)));

   /* Late sharing keeps using the external BO path and its sync ioctls. */
   shared = true;
   assert(powervr_buffer_map(&ctx.base, &res.base, 0, PIPE_MAP_WRITE, &box,
                              &transfer));
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(count_order == 4 && count_maps == 2 && count_exports == 2 &&
          count_dma == 8 && count_unmaps == 1);
   powervr_transfer_cache_fini(&ctx);
   assert(count_unmaps == 2 && fcntl(idle_fd, F_GETFD) == -1 && errno == EBADF);

   reset();
   deny_sync = EIO;
   assert(!powervr_buffer_map(&ctx.base, &res.base, 0, PIPE_MAP_WRITE, &box,
                               &transfer));
   assert(!transfer && count_dma == 1 && count_unmaps == 1 &&
          fcntl(last_export_fd, F_GETFD) == -1 && errno == EBADF);
   powervr_transfer_cache_fini(&ctx);
   assert(count_unmaps == 1);
}

int main(void)
{
   check_buffer_map_cache();
   struct powervr_screen screen = {0};
   struct powervr_context ctx = {.screen = &screen};
   struct powervr_resource res = {.bo = &mock_bo};
   assert(powervr_layout_init(&res.layout, PIPE_FORMAT_R8_UNORM, 8, 8, 1, 2, 1,
                              true, 4, 1));
   res.base.target = PIPE_TEXTURE_2D_ARRAY;
   res.base.width0 = res.base.height0 = 8;
   res.base.depth0 = 1;
   res.base.array_size = 2;
   res.base.last_level = 1;
   pipe_reference_init(&res.base.reference, 1);
   const struct pipe_box box = {.x = 1, .y = 1, .z = 1, .width = 2, .height = 2, .depth = 1};
   const struct pipe_box sub = {.x = 1, .y = 0, .width = 1, .height = 1, .depth = 1};
   const uint64_t off = powervr_layout_element_offset(&res.layout, 1, 1, 0, 2, 1);
   struct pipe_transfer *transfer;
   reset();
   uint8_t *map = powervr_texture_map(&ctx.base, &res.base, 1,
      PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT, &box, &transfer);
   assert(map && !count_order && count_maps == 1 && !count_dma);
   memset(map, 0x88, 4);
   assert(backing[off] == 0x11);
   powervr_transfer_flush_region(&ctx.base, transfer, &sub);
   assert(count_order == 1 && count_dma == 2 && backing[off] == 0x88);
   assert(last_write && !last_dontblock && last_reason == POWERVR_WAIT_UPLOAD);
   assert(backing[powervr_layout_element_offset(&res.layout, 1, 1, 0, 1, 1)] == 0x11);
   assert(backing[powervr_layout_element_offset(&res.layout, 1, 0, 0, 2, 1)] == 0x11);
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(count_order == 1 && count_unmaps == 1 && !failed);

   reset();
   assert(powervr_texture_map(&ctx.base, &res.base, 1,
      PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT, &box, &transfer));
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(!count_order && !count_dma && count_unmaps == 1);

   reset();
   map = powervr_texture_map(&ctx.base, &res.base, 1, PIPE_MAP_WRITE, &box,
                             &transfer);
   assert(map && !count_order);
   memset(map, 0x99, 4);
   deny_order = true;
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(failed && count_order == 1 && !count_dma && backing[off] == 0x11 &&
          count_unmaps == 1);

   reset();
   deny_map = true;
   assert(!powervr_texture_map(&ctx.base, &res.base, 1, PIPE_MAP_WRITE, &box,
                               &transfer));
   assert(!transfer && count_maps == 1 && !count_order && !count_dma);

   reset();
   deny_staging = true;
   assert(!powervr_texture_map(&ctx.base, &res.base, 1, PIPE_MAP_WRITE, &box,
                               &transfer));
   assert(!transfer && count_maps == 1 && count_unmaps == 1 && !count_order &&
          !count_dma && !failed);

   reset();
   map = powervr_texture_map(&ctx.base, &res.base, 1, PIPE_MAP_WRITE, &box,
                             &transfer);
   assert(map && !count_order);
   memset(map, 0x99, 4);
   powervr_transfer_unmap(&ctx.base, transfer);
   assert(!failed && count_order == 1 && count_dma == 2 && backing[off] == 0x99);

   reset();
   deny_order = true;
   assert(!powervr_texture_map(&ctx.base, &res.base, 1,
                               PIPE_MAP_WRITE | PIPE_MAP_DONTBLOCK, &box,
                               &transfer));
   assert(!transfer && count_order == 1 && last_dontblock && !count_maps);

   for (unsigned i = 0; i < 4; i++) {
      reset();
      unsigned usage = PIPE_MAP_WRITE | PIPE_MAP_FLUSH_EXPLICIT;
      shared = i == 0;
      res.base.flags = i == 1 ? PIPE_RESOURCE_FLAG_MAP_PERSISTENT : 0;
      res.base.bind = i == 3 ? PIPE_BIND_SHARED : 0;
      if (i == 2)
         usage |= PIPE_MAP_READ;
      assert(powervr_texture_map(&ctx.base, &res.base, 1, usage, &box,
                                 &transfer));
      assert(count_order == 1);
      powervr_transfer_unmap(&ctx.base, transfer);
      assert(count_unmaps == 1 && !failed);
   }
   return 0;
}
