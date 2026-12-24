/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_transfer.h"

#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include "drm-uapi/dma-buf.h"

#include "pipe/p_context.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "winsys/pvr_drm.h"

#include "powervr_context.h"
#include "powervr_blit.h"
#include "powervr_fence.h"
#include "powervr_resource.h"
#include "powervr_screen.h"

/* CPU mapping state of one BO access. The DMA-BUF sync epoch is tracked
 * separately from the mmap: staged transfers keep the map for their lifetime
 * but only hold a sync epoch around an actual copy.
 */
struct powervr_cpu_access {
   struct powervr_sync_file *stats;
   struct pvr_drm_bo *bo;
   void *map;
   int fd;
   uint64_t flags;
   bool started;
   bool cacheable;
};

struct powervr_transfer {
   struct pipe_transfer base;

   struct powervr_resource *res;
   struct powervr_cpu_access cpu;
   /* Byte offset of the returned pointer inside cpu.map. Never stored in the
    * 32-bit pipe_transfer.offset.
    */
   uint64_t map_offset;
   /* READ/WRITE flags the direct mapping was started with. */
   uint64_t sync_flags;
   /* The BO was ordered before the CPU touched it (or the caller promised
    * unsynchronized access).
    */
   bool ordered;

   /* Linear staging buffer for twiddled layouts. */
   void *staging;
   /* Block origin in the first staged slice. */
   unsigned bx, by;
};

static inline struct powervr_transfer *
powervr_transfer(struct pipe_transfer *ptrans)
{
   return (struct powervr_transfer *)ptrans;
}

uint64_t
powervr_transfer_sync_flags(unsigned usage)
{
   uint64_t flags = 0;

   /* READ and WRITE are independent: a map that both reads and writes must
    * request both directions, not just one.
    */
   if (usage & PIPE_MAP_READ)
      flags |= DMA_BUF_SYNC_READ;
   if (usage & PIPE_MAP_WRITE)
      flags |= DMA_BUF_SYNC_WRITE;

   return flags;
}

enum powervr_sync_result {
   POWERVR_SYNC_OK,
   POWERVR_SYNC_UNSUPPORTED,
   POWERVR_SYNC_ERROR,
};

static enum powervr_sync_result
powervr_dma_sync(struct powervr_cpu_access *cpu, uint64_t flags, bool start)
{
   struct dma_buf_sync sync = {
      .flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) | flags,
   };
   int ret;

   if (cpu->fd < 0 || !flags)
      return POWERVR_SYNC_OK;

   const int64_t before = unlikely(cpu->stats) ? os_time_get_nano() : 0;
   do {
      ret = ioctl(cpu->fd, DMA_BUF_IOCTL_SYNC, &sync);
   } while (ret && (errno == EINTR || errno == EAGAIN));

   const int error = ret ? errno : 0;
   if (unlikely(cpu->stats))
      powervr_wait_record(cpu->stats, start ? POWERVR_WAIT_DMA_START : POWERVR_WAIT_DMA_END,
                           false, false, os_time_get_nano() - before, -error);
   if (!ret)
      return POWERVR_SYNC_OK;

   if (error == ENOTTY || error == EOPNOTSUPP)
      return POWERVR_SYNC_UNSUPPORTED;

   /* EINVAL, EIO, EBADF and anything else are real failures, not "the
    * exporter does not implement sync".
    */
   mesa_loge("powervr: DMA-BUF sync %s failed (errno %d: %s)",
             start ? "start" : "end", error, strerror(error));
   return POWERVR_SYNC_ERROR;
}

/* Start a sync epoch. ordered says the caller already ordered the GPU
 * against the CPU (or promised unsynchronized access). Unsupported cache
 * maintenance is only tolerable for a private BO in that case: a shared BO
 * can be incoherent regardless of what this process knows.
 */
static bool
powervr_cpu_start(struct powervr_cpu_access *cpu, uint64_t flags, bool ordered)
{
   if (!flags)
      return true;

   if (cpu->started)
      return false;

   if (cpu->fd < 0) {
      if (pvr_drm_bo_export(cpu->bo, &cpu->fd)) {
         cpu->fd = -1;

         if (pvr_drm_bo_is_shared(cpu->bo) || !ordered)
            return false;

         /* Private native BO: no cache ioctl, but the GPU is ordered. */
         return true;
      }
   }

   switch (powervr_dma_sync(cpu, flags, true)) {
   case POWERVR_SYNC_OK:
      cpu->flags = flags;
      cpu->started = true;
      return true;
   case POWERVR_SYNC_UNSUPPORTED:
      if (pvr_drm_bo_is_shared(cpu->bo) || !ordered)
         return false;
      return true;
   case POWERVR_SYNC_ERROR:
      return false;
   }

   return false;
}

static bool
powervr_cpu_end(struct powervr_cpu_access *cpu)
{
   bool ok = true;

   if (!cpu->started)
      return true;

   if (powervr_dma_sync(cpu, cpu->flags, false) != POWERVR_SYNC_OK)
      ok = false;

   cpu->started = false;
   cpu->flags = 0;

   return ok;
}

static void
powervr_cpu_fini(struct powervr_cpu_access *cpu)
{
   powervr_cpu_end(cpu);

   if (cpu->fd >= 0)
      close(cpu->fd);

   if (cpu->map)
      pvr_drm_bo_unmap(cpu->bo, false);

   *cpu = (struct powervr_cpu_access){
      .fd = -1,
   };
}

static void
powervr_evict_idle_map(struct powervr_idle_map *idle)
{
   if (!idle->bo)
      return;

   close(idle->fd);
   pvr_drm_bo_unmap(idle->bo, false);
   idle->bo = NULL;
}

void
powervr_transfer_cache_fini(struct powervr_context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_maps); i++)
      powervr_evict_idle_map(&ctx->idle_maps[i]);
}

static void
powervr_cpu_cache_idle(struct powervr_context *ctx,
                        struct powervr_cpu_access *cpu)
{
   if (!cpu->cacheable || cpu->fd < 0 || pvr_drm_bo_is_shared(cpu->bo))
      return;

   struct powervr_idle_map *idle = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_maps); i++) {
      if (ctx->idle_maps[i].bo == cpu->bo)
         return;
      if (!ctx->idle_maps[i].bo && !idle)
         idle = &ctx->idle_maps[i];
   }
   if (!idle) {
      idle = &ctx->idle_maps[ctx->idle_map_next];
      ctx->idle_map_next = (ctx->idle_map_next + 1) % ARRAY_SIZE(ctx->idle_maps);
      powervr_evict_idle_map(idle);
   }

   assert(!cpu->started);
   *idle = (struct powervr_idle_map){ cpu->bo, cpu->map, cpu->fd };
   cpu->map = NULL;
   cpu->fd = -1;
}

static bool
powervr_cpu_begin(struct powervr_context *ctx, struct powervr_cpu_access *cpu,
                  struct pvr_drm_bo *bo, unsigned usage, bool ordered,
                  bool cacheable)
{
   *cpu = (struct powervr_cpu_access){
      .stats = ctx->screen->wait_stats ? ctx->screen->sync_file : NULL,
      .bo = bo,
      .fd = -1,
      .cacheable = cacheable,
   };

   if (!bo || powervr_context_reset_status(ctx) != PIPE_NO_RESET)
      return false;

   if (cacheable) {
      for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_maps); i++) {
         struct powervr_idle_map *idle = &ctx->idle_maps[i];
         if (idle->bo == bo) {
            cpu->map = idle->map;
            cpu->fd = idle->fd;
            idle->bo = NULL;
            break;
         }
      }
   }

   if (!cpu->map && pvr_drm_bo_map(bo, NULL, &cpu->map))
      return false;

   if (!powervr_cpu_start(cpu, powervr_transfer_sync_flags(usage), ordered)) {
      powervr_cpu_fini(cpu);
      return false;
   }

   return true;
}

/* ---------------------------------------------------------------------- */
/* Box validation                                                         */
/* ---------------------------------------------------------------------- */

/* A buffer box is one-dimensional and lives in level/layer/slice zero. */
static bool
powervr_buffer_box_valid(const struct pipe_resource *pres,
                         const struct pipe_box *box)
{
   if (box->x < 0 || box->y || box->z ||
       box->height != 1 || box->depth != 1)
      return false;

   if ((unsigned)box->x > pres->width0)
      return false;

   return box->width <= pres->width0 - (unsigned)box->x;
}

struct powervr_block_box {
   unsigned bx, by, bz;
   unsigned bw, bh, bd;
   unsigned layer;
   unsigned z;
};

/* Normalize a signed element box into block units against the logical
 * (minified) resource extent. Compressed origins must be block aligned and a
 * non-multiple extent is only allowed at the logical right/bottom edge.
 */
static bool
powervr_block_box_init(const struct powervr_layout *layout,
                       const struct pipe_resource *pres,
                       unsigned level,
                       const struct pipe_box *box,
                       struct powervr_block_box *out)
{
   const unsigned block_w = layout->block_w;
   const unsigned block_h = layout->block_h;
   const bool is_3d = pres->target == PIPE_TEXTURE_3D;
   const unsigned level_w = u_minify(pres->width0, level);
   const unsigned level_h = u_minify(pres->height0, level);
   const unsigned level_d = is_3d ? u_minify(pres->depth0, level)
                                 : pres->array_size;
   const unsigned depth = MAX2(box->depth, 1);
   const uint64_t x = (uint64_t)box->x;
   const uint64_t y = (uint64_t)box->y;
   const uint64_t z = (uint64_t)box->z;

   if (level >= layout->levels || level > pres->last_level)
      return false;

   if (box->x < 0 || box->y < 0 || box->z < 0)
      return false;

   if (!box->width || !box->height)
      return false;

   if (x > level_w || y > level_h || z > level_d ||
       box->width > level_w - x || box->height > level_h - y ||
       depth > level_d - z)
      return false;

   if (util_format_is_compressed(layout->format)) {
      if (x % block_w || y % block_h)
         return false;

      if ((box->width % block_w && x + box->width != level_w) ||
          (box->height % block_h && y + box->height != level_h))
         return false;
   }

   out->bx = x / block_w;
   out->by = y / block_h;
   out->bz = z;
   out->bw = DIV_ROUND_UP(box->width + (x % block_w), block_w);
   out->bh = DIV_ROUND_UP(box->height + (y % block_h), block_h);
   out->bd = depth;
   out->layer = is_3d ? 0 : z;
   out->z = is_3d ? z : 0;

   return true;
}

/* ---------------------------------------------------------------------- */
/* Transfer create/map                                                    */
/* ---------------------------------------------------------------------- */

static struct pipe_transfer *
powervr_transfer_create(struct pipe_context *pctx,
                        struct pipe_resource *pres,
                        unsigned level,
                        unsigned usage,
                        const struct pipe_box *box,
                        bool is_buffer)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_resource *res = powervr_resource(pres);
   struct powervr_transfer *trans;
   struct powervr_block_box block;
   bool ordered = false;
   bool dontblock = !!(usage & PIPE_MAP_DONTBLOCK);

   if (powervr_context_reset_status(ctx) != PIPE_NO_RESET) {
      mesa_loge("powervr: refusing a map after a sync failure");
      return NULL;
   }

   if (is_buffer) {
      if (!powervr_buffer_box_valid(pres, box))
         return NULL;

      /* A zero-width box is a no-op, not an error. */
      if (!box->width)
         return NULL;
   }

   trans = CALLOC_STRUCT(powervr_transfer);
   if (!trans)
      return NULL;

   pipe_resource_reference(&trans->base.resource, pres);
   trans->base.level = level;
   trans->base.usage = usage;
   trans->base.box = *box;
   trans->res = res;
   trans->cpu.fd = -1;
   trans->ordered = !(usage & PIPE_MAP_UNSYNCHRONIZED);

   if (!is_buffer &&
       !powervr_block_box_init(&res->layout, pres, level, box, &block))
      goto fail_transfer;

   /* A private write-only staging map exposes only the CPU scratch buffer,
    * not the backing BO. Keep the mmap/OOM checks here, but order before the
    * first actual destination write in powervr_transfer_upload_box(). This
    * also avoids splitting a pass for an explicit map that never flushes.
    * DONTBLOCK and other special map contracts keep the original path.
    */
   const unsigned staged_write_flags = PIPE_MAP_WRITE | PIPE_MAP_DISCARD_RANGE |
      PIPE_MAP_DISCARD_WHOLE_RESOURCE | PIPE_MAP_FLUSH_EXPLICIT | PIPE_MAP_ONCE;
   const unsigned special_storage = PIPE_RESOURCE_FLAG_MAP_PERSISTENT |
      PIPE_RESOURCE_FLAG_MAP_COHERENT | PIPE_RESOURCE_FLAG_MAP_CLIENT_POINTER;
   const bool defer = !is_buffer && res->layout.twiddled && res->layout.samples == 1 &&
      (usage & PIPE_MAP_WRITE) && !(usage & ~staged_write_flags) &&
      !(pres->flags & special_storage) && !(pres->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) &&
      !res->scanout && res->bo && !pvr_drm_bo_is_shared(res->bo);

   /* UNSYNCHRONIZED skips ordering, not cache maintenance. */
   if (!defer && !(usage & PIPE_MAP_UNSYNCHRONIZED)) {
      const bool cpu_write = !!(usage & PIPE_MAP_WRITE);

      const enum powervr_wait_reason reason = ctx->indirect_draw_readback
         ? POWERVR_WAIT_INDIRECT_DRAW
         : cpu_write ? POWERVR_WAIT_MAP_WRITE : POWERVR_WAIT_MAP_READ;
      if (!powervr_context_sync_bo(ctx, res->bo, cpu_write, dontblock, reason))
         goto fail_transfer;

      ordered = true;
   }

   /* Keep at most four idle native buffer maps of 1 MiB or less. Special
    * transfers use no context-local cache (THREAD_SAFE can be concurrent).
    * Neither the wait above nor the sync epoch below is cached.
    */
   const unsigned cache_flags = staged_write_flags | PIPE_MAP_DIRECTLY |
      PIPE_MAP_UNSYNCHRONIZED;
   const bool cacheable = is_buffer && (usage & PIPE_MAP_WRITE) &&
      !(usage & (~cache_flags | PIPE_MAP_ONCE)) && res->size <= 1024 * 1024 &&
      !(pres->flags & special_storage) && !(pres->bind & (PIPE_BIND_SHARED | PIPE_BIND_SCANOUT)) &&
      res->bo && !pvr_drm_bo_is_shared(res->bo);
   trans->sync_flags = powervr_transfer_sync_flags(usage);
   if (!powervr_cpu_begin(ctx, &trans->cpu, res->bo,
                          is_buffer || !res->layout.twiddled ? usage : 0,
                          ordered, cacheable))
      goto fail_transfer;

   if (is_buffer) {
      trans->base.stride = 0;
      trans->base.layer_stride = 0;
      trans->map_offset = box->x;
      return &trans->base;
   }

   const struct powervr_layout *layout = &res->layout;
   const unsigned block_bytes = layout->block_bytes;
   const struct powervr_mip_level *mip = &layout->level[level];
   const uint64_t pitch = powervr_layout_pitch(layout, level);

   if (layout->twiddled) {
      const unsigned stride = block.bw * block_bytes;
      const unsigned layer_stride = stride * block.bh;
      const uint64_t staging_size = (uint64_t)layer_stride * block.bd;

      trans->bx = block.bx;
      trans->by = block.by;
      trans->staging = malloc(MAX2(staging_size, 1));
      if (!trans->staging)
         goto fail_map;

      if (usage & PIPE_MAP_READ) {
         if (!powervr_cpu_start(&trans->cpu, DMA_BUF_SYNC_READ, ordered))
            goto fail_map;

         powervr_layout_copy_out(layout,
                                 (uint8_t *)trans->cpu.map + res->cpu_offset,
                                 level,
                                 block.layer,
                                 block.bx,
                                 block.by,
                                 block.z,
                                 block.bw,
                                 block.bh,
                                 block.bd,
                                 trans->staging,
                                 stride,
                                 layer_stride);

         if (!powervr_cpu_end(&trans->cpu))
            goto fail_map;
      }

      trans->base.stride = stride;
      trans->base.layer_stride = layer_stride;

      return &trans->base;
   }

   /* Linear direct mapping: one CPU origin and one level origin. */
   trans->base.stride = pitch;
   trans->base.layer_stride =
      pres->target == PIPE_TEXTURE_3D ? pitch * mip->height
                                     : layout->layer_stride;

   {
      const uint64_t layer_offset =
         pres->target == PIPE_TEXTURE_3D
            ? (uint64_t)block.bz * pitch * mip->height
            : (uint64_t)block.layer * trans->base.layer_stride;
      const uint64_t row_offset = (uint64_t)block.by * pitch;
      uint64_t offset = res->cpu_offset;

      if (offset > UINT64_MAX - mip->offset ||
          offset + mip->offset > UINT64_MAX - row_offset ||
          offset + mip->offset + row_offset > UINT64_MAX - layer_offset ||
          offset + mip->offset + row_offset + layer_offset >
             UINT64_MAX - (uint64_t)block.bx * block_bytes)
         goto fail_map;

      trans->map_offset = offset + mip->offset + row_offset + layer_offset +
                          (uint64_t)block.bx * block_bytes;
   }

   return &trans->base;

fail_map:
   free(trans->staging);
   powervr_cpu_fini(&trans->cpu);
fail_transfer:
   pipe_resource_reference(&trans->base.resource, NULL);
   FREE(trans);
   return NULL;
}

static void *
powervr_buffer_map(struct pipe_context *pctx,
                   struct pipe_resource *pres,
                   unsigned level,
                   unsigned usage,
                   const struct pipe_box *box,
                   struct pipe_transfer **transfer_out)
{
   struct pipe_transfer *trans =
      powervr_transfer_create(pctx, pres, level, usage, box, true);

   *transfer_out = trans;

   return trans ? (uint8_t *)powervr_transfer(trans)->cpu.map +
                     powervr_transfer(trans)->map_offset
                : NULL;
}

static void *
powervr_texture_map(struct pipe_context *pctx,
                    struct pipe_resource *pres,
                    unsigned level,
                    unsigned usage,
                    const struct pipe_box *box,
                    struct pipe_transfer **transfer_out)
{
   struct pipe_transfer *trans =
      powervr_transfer_create(pctx, pres, level, usage, box, false);

   *transfer_out = trans;

   if (!trans)
      return NULL;

   if (powervr_transfer(trans)->staging)
      return powervr_transfer(trans)->staging;

   return (uint8_t *)powervr_transfer(trans)->cpu.map +
          powervr_transfer(trans)->map_offset;
}

/* ---------------------------------------------------------------------- */
/* Staged uploads                                                         */
/* ---------------------------------------------------------------------- */

/* Upload one box of the staging buffer to the resource. The box is relative
 * to the transfer's box: it is validated here before any address is formed.
 */
static bool
powervr_transfer_upload_box(struct powervr_context *ctx,
                            struct powervr_transfer *trans,
                            const struct pipe_box *relative)
{
   const struct powervr_layout *layout = &trans->res->layout;
   const struct pipe_box *base = &trans->base.box;
   const unsigned block_w = layout->block_w;
   const unsigned block_h = layout->block_h;
   const unsigned block_bytes = layout->block_bytes;
   const unsigned depth = MAX2(relative->depth, 1);
   struct pipe_box absolute;
   struct powervr_block_box block;
   unsigned src_bx, src_by;

   if (relative->x < 0 || relative->y < 0 || relative->z < 0)
      return false;

   if ((unsigned)relative->x > base->width ||
       (unsigned)relative->y > base->height ||
       (unsigned)relative->z > MAX2(base->depth, 1) ||
       relative->width > base->width - (unsigned)relative->x ||
       relative->height > base->height - (unsigned)relative->y ||
       depth > MAX2(base->depth, 1) - (unsigned)relative->z)
      return false;

   if (!relative->width || !relative->height)
      return true;

   absolute = (struct pipe_box){
      .x = base->x + relative->x,
      .y = base->y + relative->y,
      .z = base->z + relative->z,
      .width = relative->width,
      .height = relative->height,
      .depth = depth,
   };

   if (!powervr_block_box_init(layout, trans->base.resource,
                              trans->base.level, &absolute, &block))
      return false;

   /* A compressed upload must cover whole blocks, except at the logical
    * edge that the box normalizer already accepted.
    */
   if (util_format_is_compressed(layout->format)) {
      if (absolute.x % block_w || absolute.y % block_h)
         return false;
   }

   if (!(trans->base.usage & PIPE_MAP_UNSYNCHRONIZED)) {
      if (!powervr_context_sync_bo(ctx, trans->res->bo, true, false,
                                   POWERVR_WAIT_UPLOAD))
         return false;
   }

   if (powervr_context_reset_status(ctx) != PIPE_NO_RESET ||
       !powervr_cpu_start(&trans->cpu, DMA_BUF_SYNC_WRITE, trans->ordered))
      return false;

   src_bx = block.bx - trans->bx;
   src_by = block.by - trans->by;

   powervr_layout_copy_in(layout,
                          (uint8_t *)trans->cpu.map + trans->res->cpu_offset,
                          trans->base.level,
                          block.layer,
                          block.bx,
                          block.by,
                          block.z,
                          block.bw,
                          block.bh,
                          block.bd,
                          (const uint8_t *)trans->staging +
                             (uint64_t)src_by * trans->base.stride +
                             (uint64_t)src_bx * block_bytes +
                             (uint64_t)relative->z * trans->base.layer_stride,
                          trans->base.stride,
                          trans->base.layer_stride);

   return powervr_cpu_end(&trans->cpu);
}

static void
powervr_transfer_unmap(struct pipe_context *pctx,
                       struct pipe_transfer *ptrans)
{
   struct powervr_transfer *trans = powervr_transfer(ptrans);
   struct powervr_context *ctx = powervr_context(pctx);

   if (trans->staging) {
      bool ok = true;

      if (trans->base.usage & PIPE_MAP_WRITE) {
         /* Explicit unmap performs zero dirty uploads: only the flushed
          * regions were promised to the resource.
          */
         if (!(trans->base.usage & PIPE_MAP_FLUSH_EXPLICIT)) {
            const struct pipe_box full = {
               .width = trans->base.box.width,
               .height = trans->base.box.height,
               .depth = MAX2(trans->base.box.depth, 1),
            };
            ok = powervr_transfer_upload_box(ctx, trans, &full);
         }

         if (!ok) {
            mesa_loge("powervr: staged transfer unmap could not upload");
            powervr_context_mark_sync_failed(ctx);
         }
      }

      free(trans->staging);
   } else {
      if (!powervr_cpu_end(&trans->cpu)) {
         mesa_loge("powervr: transfer end-of-access failed");
         powervr_context_mark_sync_failed(ctx);
      } else if (trans->cpu.cacheable && powervr_context_reset_status(ctx) == PIPE_NO_RESET) {
         powervr_cpu_cache_idle(ctx, &trans->cpu);
      }
   }

   powervr_cpu_fini(&trans->cpu);

   pipe_resource_reference(&ptrans->resource, NULL);
   FREE(trans);
}

/* A staged flush uploads exactly the requested region. A direct mapping
 * shares memory with the GPU: end the epoch so the CPU's lines are visible,
 * then re-acquire with the same READ/WRITE flags for the rest of the map.
 */
static void
powervr_transfer_flush_region(struct pipe_context *pctx,
                              struct pipe_transfer *ptrans,
                              const struct pipe_box *box)
{
   struct powervr_transfer *trans = powervr_transfer(ptrans);
   struct powervr_context *ctx = powervr_context(pctx);

   if (!(ptrans->usage & PIPE_MAP_WRITE))
      return;

   if (trans->staging) {
      if (!powervr_transfer_upload_box(ctx, trans, box)) {
         mesa_loge("powervr: staged flush of {%d,%d,%d %ux%ux%u} failed",
                   box->x, box->y, box->z, box->width, box->height,
                   box->depth);
         powervr_context_mark_sync_failed(ctx);
      }
      return;
   }

   if (!powervr_cpu_end(&trans->cpu) ||
       !powervr_cpu_start(&trans->cpu, trans->sync_flags, trans->ordered)) {
      mesa_loge("powervr: direct flush could not re-acquire the mapping");
      powervr_context_mark_sync_failed(ctx);
   }
}

/* ---------------------------------------------------------------------- */
/* Buffer subdata / copies                                                */
/* ---------------------------------------------------------------------- */

static void
powervr_buffer_subdata(struct pipe_context *pctx,
                       struct pipe_resource *pres,
                       unsigned usage,
                       unsigned offset,
                       unsigned size,
                       const void *data)
{
   struct pipe_box box = {
      .x = offset,
      .width = size,
      .height = 1,
      .depth = 1,
   };
   struct pipe_transfer *trans;
   void *map;

   map = powervr_buffer_map(pctx, pres, 0, usage | PIPE_MAP_WRITE, &box,
                            &trans);
   if (!map)
      return;

   memcpy(map, data, size);
   pctx->buffer_unmap(pctx, trans);
}

static bool
powervr_u64_mul(uint64_t a, uint64_t b, uint64_t *out)
{
   if (a && b > UINT64_MAX / a)
      return false;

   *out = a * b;
   return true;
}

static bool
powervr_u64_add(uint64_t a, uint64_t b, uint64_t *out)
{
   if (b > UINT64_MAX - a)
      return false;

   *out = a + b;
   return true;
}

/* Does the source byte span [src, src+span) overlap the mapped backing?
 * Conservative: the whole resource BO span counts, not only the copied texels.
 */
static bool
powervr_source_aliases_bo(const void *src,
                          uint64_t span,
                          const void *map,
                          uint64_t cpu_offset,
                          uint64_t bo_span)
{
   const uintptr_t s = (uintptr_t)src;
   const uintptr_t m = (uintptr_t)map;

   if (m > UINTPTR_MAX - cpu_offset)
      return true;

   const uintptr_t origin = m + cpu_offset;

   if (origin <= s)
      return s - origin < bo_span;

   return origin - s < span;
}

static void
powervr_texture_subdata(struct pipe_context *pctx,
                        struct pipe_resource *pres,
                        unsigned level,
                        unsigned usage,
                        const struct pipe_box *box,
                        const void *data,
                        unsigned stride,
                        uintptr_t layer_stride)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_resource *res = powervr_resource(pres);
   const struct powervr_layout *layout = &res->layout;
   struct powervr_block_box block;
   const uint8_t *src = data;
   uint64_t row_bytes, src_stride, src_layer_stride, per_layer, last;
   struct pipe_transfer *trans;
   uint8_t *map;

   /* Normalize and validate the box once; the direct and staged paths share
    * the same block geometry.
    */
   if (!powervr_block_box_init(layout, pres, level, box, &block))
      return;

   if (!block.bw || !block.bh || !block.bd)
      return;

   row_bytes = (uint64_t)block.bw * layout->block_bytes;
   src_stride = stride ? stride : row_bytes;
   src_layer_stride = layer_stride
                         ? (uint64_t)layer_stride
                         : (uint64_t)block.bh * src_stride;

   /* Reject short rows and spans that would read past the source instead of
    * silently clamping.
    */
   if (src_stride < row_bytes)
      return;

   if (!powervr_u64_mul(block.bh - 1, src_stride, &per_layer) ||
       !powervr_u64_add(per_layer, row_bytes, &per_layer))
      return;

   if (!powervr_u64_mul(block.bd - 1, src_layer_stride, &last) ||
       !powervr_u64_add(last, per_layer, &last))
      return;

   /* The final source byte must be representable. */
   if ((uintptr_t)src > UINTPTR_MAX - last)
      return;

   /* Legal direct write: single-sample storage we can map, with the source
    * span already validated. Compressed boxes are fine here because the block
    * geometry is exact; misalignment was rejected above.
    */
   if (layout->samples == 1) {
      bool ordered = !(usage & PIPE_MAP_UNSYNCHRONIZED);

      if (ordered && !powervr_context_sync_bo(ctx, res->bo, true, false,
                                              POWERVR_WAIT_UPLOAD))
         ordered = false;

      if (ordered) {
         struct powervr_cpu_access cpu;

         if (powervr_cpu_begin(ctx, &cpu, res->bo, PIPE_MAP_WRITE, true, false)) {
            if (powervr_source_aliases_bo(src, last, cpu.map,
                                          res->cpu_offset,
                                          layout->total_size)) {
               /* Staging snapshots the source before any destination write. */
               powervr_cpu_end(&cpu);
               powervr_cpu_fini(&cpu);
            } else {
               powervr_layout_copy_in(layout,
                                      (uint8_t *)cpu.map + res->cpu_offset,
                                      level,
                                      block.layer,
                                      block.bx,
                                      block.by,
                                      block.z,
                                      block.bw,
                                      block.bh,
                                      block.bd,
                                      src,
                                      src_stride,
                                      src_layer_stride);

               /* A failed END is a real failure: there is no fallback after
                * the destination was written.
                */
               if (!powervr_cpu_end(&cpu)) {
                  mesa_loge("powervr: direct subdata end-of-access failed");
                  powervr_context_mark_sync_failed(ctx);
               }
               powervr_cpu_fini(&cpu);
               return;
            }
         }
      }
   }

   /* Staged fallback: only reached before any destination write. */
   map = powervr_texture_map(pctx, pres, level, usage | PIPE_MAP_WRITE, box,
                             &trans);
   if (!map)
      return;

   for (unsigned z = 0; z < block.bd; z++) {
      for (unsigned y = 0; y < block.bh; y++) {
         memcpy(map + (uint64_t)z * trans->layer_stride +
                   (uint64_t)y * trans->stride,
                src + (uint64_t)z * src_layer_stride +
                   (uint64_t)y * src_stride,
                row_bytes);
      }
   }

   /* The caller handed us the whole box: promise it before unmap, even when
    * the transfer requested explicit flushing.
    */
   if (usage & PIPE_MAP_FLUSH_EXPLICIT)
      pctx->transfer_flush_region(pctx, trans, box);

   pctx->buffer_unmap(pctx, trans);
}

/* Copy between two buffers. The box validation happened before any texture
 * arithmetic in the caller.
 */
static void
powervr_buffer_copy_region(struct pipe_context *pctx,
                           struct pipe_resource *dst,
                           const struct pipe_box *dst_box,
                           struct pipe_resource *src,
                           const struct pipe_box *src_box)
{
   struct powervr_resource *src_res = powervr_resource(src);
   struct powervr_resource *dst_res = powervr_resource(dst);
   struct pipe_transfer *src_trans = NULL, *dst_trans = NULL;
   uint8_t *src_map, *dst_map;
   const unsigned bytes = src_box->width;

   if (src_res->bo == dst_res->bo) {
      /* One canonical BO: one mmap, both origins, memmove for overlap. */
      src_map = powervr_buffer_map(pctx, src, 0, PIPE_MAP_READ | PIPE_MAP_WRITE,
                                   src_box, &src_trans);
      if (!src_map)
         return;

      dst_map = (uint8_t *)powervr_transfer(src_trans)->cpu.map +
                dst_res->cpu_offset + dst_box->x;

      memmove(dst_map, src_map, bytes);
      pctx->buffer_unmap(pctx, src_trans);
      return;
   }

   src_map = powervr_buffer_map(pctx, src, 0, PIPE_MAP_READ, src_box,
                                &src_trans);
   if (!src_map)
      return;

   dst_map = powervr_buffer_map(pctx, dst, 0, PIPE_MAP_WRITE, dst_box,
                                &dst_trans);
   if (!dst_map) {
      pctx->buffer_unmap(pctx, src_trans);
      return;
   }

   memcpy(dst_map, src_map, bytes);

   pctx->buffer_unmap(pctx, dst_trans);
   pctx->buffer_unmap(pctx, src_trans);
}

static void
powervr_resource_copy_region(struct pipe_context *pctx,
                             struct pipe_resource *dst,
                             unsigned dst_level,
                             unsigned dst_x,
                             unsigned dst_y,
                             unsigned dst_z,
                             struct pipe_resource *src,
                             unsigned src_level,
                             const struct pipe_box *src_box)
{
   struct pipe_transfer *src_trans = NULL, *dst_trans = NULL;
   struct powervr_block_box src_block, dst_block;
   const struct powervr_layout *src_layout = &powervr_resource(src)->layout;
   const struct powervr_layout *dst_layout = &powervr_resource(dst)->layout;

   if (src->target == PIPE_BUFFER || dst->target == PIPE_BUFFER) {
      struct pipe_box dst_box = {
         .x = dst_x,
         .y = dst_y,
         .z = dst_z,
         .width = src_box->width,
         .height = src_box->height,
         .depth = src_box->depth,
      };

      if (src->target != PIPE_BUFFER || dst->target != PIPE_BUFFER)
         return;

      if (!powervr_buffer_box_valid(src, src_box) ||
          !powervr_buffer_box_valid(dst, &dst_box))
         return;

      powervr_buffer_copy_region(pctx, dst, &dst_box, src, src_box);
      return;
   }

   /* Equal block geometry and byte size: this is a byte copy, never a format
    * conversion.
    */
   if (src_layout->block_w != dst_layout->block_w ||
       src_layout->block_h != dst_layout->block_h ||
       src_layout->block_bytes != dst_layout->block_bytes)
      return;

   struct pipe_box dst_box = {
      .x = dst_x,
      .y = dst_y,
      .z = dst_z,
      .width = src_box->width,
      .height = src_box->height,
      .depth = src_box->depth,
   };

   if (!powervr_block_box_init(src_layout, src, src_level, src_box,
                               &src_block) ||
       !powervr_block_box_init(dst_layout, dst, dst_level, &dst_box,
                               &dst_block))
      return;

   const uint8_t *src_map =
      powervr_texture_map(pctx, src, src_level, PIPE_MAP_READ, src_box,
                          &src_trans);
   if (!src_map)
      return;

   uint8_t *dst_map = powervr_texture_map(pctx, dst, dst_level, PIPE_MAP_WRITE,
                                         &dst_box, &dst_trans);
   if (!dst_map) {
      pctx->buffer_unmap(pctx, src_trans);
      return;
   }

   const unsigned row_bytes = src_block.bw * src_layout->block_bytes;
   /* Same BO: snapshot the source before the first destination write, since
    * row copies may overlap.
    */
   uint8_t *scratch = NULL;

   if (powervr_resource(src)->bo == powervr_resource(dst)->bo) {
      const uint64_t scratch_size =
         (uint64_t)row_bytes * src_block.bh * src_block.bd;

      scratch = malloc(MAX2(scratch_size, 1));
      if (!scratch) {
         pctx->buffer_unmap(pctx, dst_trans);
         pctx->buffer_unmap(pctx, src_trans);
         return;
      }

      for (unsigned dz = 0; dz < src_block.bd; dz++) {
         for (unsigned dy = 0; dy < src_block.bh; dy++) {
            memcpy(scratch + ((uint64_t)dz * src_block.bh + dy) * row_bytes,
                   src_map + (uint64_t)dz * src_trans->layer_stride +
                      (uint64_t)dy * src_trans->stride,
                   row_bytes);
         }
      }
   }

   for (unsigned dz = 0; dz < src_block.bd; dz++) {
      for (unsigned dy = 0; dy < src_block.bh; dy++) {
         const uint8_t *src_row =
            scratch ? scratch + ((uint64_t)dz * src_block.bh + dy) * row_bytes
                    : src_map + (uint64_t)dz * src_trans->layer_stride +
                         (uint64_t)dy * src_trans->stride;
         uint8_t *dst_row = dst_map + (uint64_t)dz * dst_trans->layer_stride +
                            (uint64_t)dy * dst_trans->stride;

         memcpy(dst_row, src_row, row_bytes);
      }
   }

   free(scratch);

   pctx->buffer_unmap(pctx, dst_trans);
   pctx->buffer_unmap(pctx, src_trans);
}

/* ---------------------------------------------------------------------- */
/* Mipmap generation                                                      */
/* ---------------------------------------------------------------------- */

/* Generate the mip chain with a 2x box filter. Texture maps hand back logical
 * texels for both linear and twiddled layouts, so the filter does not need to
 * know the storage order. Formats the hardware cannot filter are rejected so
 * the state tracker can pick another path.
 */
static bool
powervr_generate_mipmap_cpu(struct pipe_context *pctx,
                            struct pipe_resource *pres,
                            enum pipe_format format,
                            unsigned base_level,
                            unsigned last_level,
                            unsigned first_layer,
                            unsigned last_layer)
{
   const struct util_format_description *desc =
      util_format_description(format);
   const unsigned block_bytes = util_format_get_blocksize(format);

   if (desc->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       util_format_is_depth_or_stencil(format) ||
       util_format_is_pure_integer(format) ||
       pres->target == PIPE_TEXTURE_3D ||
       pres->target == PIPE_TEXTURE_1D ||
       pres->target == PIPE_TEXTURE_1D_ARRAY)
      return false;

   for (unsigned level = base_level + 1; level <= last_level; level++) {
      const unsigned src_level = level - 1;
      const unsigned sw = u_minify(pres->width0, src_level);
      const unsigned sh = u_minify(pres->height0, src_level);
      const unsigned dw = u_minify(pres->width0, level);
      const unsigned dh = u_minify(pres->height0, level);

      for (unsigned layer = first_layer; layer <= last_layer; layer++) {
         const struct pipe_box src_box = {
            .width = sw,
            .height = sh,
            .depth = 1,
            .z = layer,
         };
         const struct pipe_box dst_box = {
            .width = dw,
            .height = dh,
            .depth = 1,
            .z = layer,
         };
         struct pipe_transfer *src_trans = NULL, *dst_trans = NULL;
         const uint8_t *src_map;
         uint8_t *dst_map;

         src_map = pctx->texture_map(pctx, pres, src_level, PIPE_MAP_READ,
                                     &src_box, &src_trans);
         if (!src_map)
            return false;

         dst_map = pctx->texture_map(pctx, pres, level, PIPE_MAP_WRITE,
                                     &dst_box, &dst_trans);
         if (!dst_map) {
            pctx->buffer_unmap(pctx, src_trans);
            return false;
         }

         for (unsigned y = 0; y < dh; y++) {
            for (unsigned x = 0; x < dw; x++) {
               float rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
               unsigned samples = 0;

               for (unsigned dy = 0; dy < 2; dy++) {
                  const unsigned sy = MIN2(2 * y + dy, sh - 1);

                  for (unsigned dx = 0; dx < 2; dx++) {
                     const unsigned sx = MIN2(2 * x + dx, sw - 1);
                     float texel[4];

                     util_format_unpack_rgba(format,
                                             texel,
                                             src_map +
                                                (uint64_t)sy *
                                                   src_trans->stride +
                                                (uint64_t)sx * block_bytes,
                                             1);
                     for (unsigned c = 0; c < 4; c++)
                        rgba[c] += texel[c];
                     samples++;
                  }
               }

               for (unsigned c = 0; c < 4; c++)
                  rgba[c] /= samples;

               util_format_pack_rgba(format,
                                     dst_map +
                                        (uint64_t)y * dst_trans->stride +
                                        (uint64_t)x * block_bytes,
                                     rgba,
                                     1);
            }
         }

         pctx->buffer_unmap(pctx, dst_trans);
         pctx->buffer_unmap(pctx, src_trans);
      }
   }

   return true;
}

/* Keep the whole chain on the GPU. Finishing even the smallest levels on the
 * CPU would stall for every texture regenerated during a frame.
 */
static bool
powervr_generate_mipmap(struct pipe_context *pctx,
                        struct pipe_resource *pres,
                        enum pipe_format format,
                        unsigned base_level,
                        unsigned last_level,
                        unsigned first_layer,
                        unsigned last_layer)
{
   if (base_level > last_level || last_level > pres->last_level ||
       first_layer > last_layer || last_layer >= pres->array_size)
      return false;

   return powervr_generate_mipmap_gpu(pctx, pres, format, base_level, last_level,
                                      first_layer, last_layer) ||
          powervr_generate_mipmap_cpu(pctx, pres, format, base_level, last_level,
                                      first_layer, last_layer);
}

/* ---------------------------------------------------------------------- */
/* CPU multisample resolve                                                */
/* ---------------------------------------------------------------------- */

static bool
powervr_blit_clip(const struct pipe_blit_info *info, struct pipe_box *dst)
{
   const struct pipe_box *box = &info->dst.box;
   const struct pipe_resource *res = info->dst.resource;
   const struct pipe_scissor_state *s = &info->scissor;
   const unsigned level = info->dst.level;
   const int64_t x0 = MAX2((int64_t)box->x, info->scissor_enable ? s->minx : 0);
   const int64_t y0 = MAX2((int64_t)box->y, info->scissor_enable ? s->miny : 0);
   int64_t x1 = MIN2((int64_t)box->x + box->width, u_minify(res->width0, level));
   int64_t y1 = MIN2((int64_t)box->y + box->height, u_minify(res->height0, level));

   if (info->scissor_enable) {
      x1 = MIN2(x1, s->maxx);
      y1 = MIN2(y1, s->maxy);
   }
   if (x1 <= x0 || y1 <= y0)
      return false;

   *dst = (struct pipe_box){
      .x = x0, .y = y0, .z = box->z,
      .width = x1 - x0, .height = y1 - y0, .depth = box->depth,
   };
   return true;
}

/* Copy raw Z/S bytes (no conversion through float). In both packed
 * formats the stencil byte follows depth; partial masks preserve the rest.
 */
static bool
powervr_zs_copy_range(enum pipe_format format, unsigned mask,
                      unsigned *offset, unsigned *bytes)
{
   const unsigned aspects = util_format_get_mask(format);
   *offset = 0;
   *bytes = util_format_get_blocksize(format);
   if (!(mask & PIPE_MASK_ZS) || (mask & ~aspects))
      return false;
   if (mask != aspects) {
      unsigned depth_bytes;
      if (format == PIPE_FORMAT_Z24_UNORM_S8_UINT)
         depth_bytes = 3;
      else if (format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT)
         depth_bytes = 4;
      else
         return false;
      *offset = mask == PIPE_MASK_S ? depth_bytes : 0;
      *bytes = mask == PIPE_MASK_S ? 1 : depth_bytes;
   }
   return true;
}

/* Nearest source texel at the destination pixel center. For a reversed
 * axis the first texel is at src_origin - 1, not src_origin.
 */
static int64_t
powervr_blit_nearest(int dst, int origin, int extent, int src, int size)
{
   const int64_t step = (2 * ((int64_t)dst - origin) + 1) * abs(size) /
                        (2 * (int64_t)extent);
   return size < 0 ? src - 1 - step : src + step;
}

static uint64_t
powervr_blit_offset(const struct powervr_layout *layout, unsigned level,
                    const struct powervr_block_box *box, unsigned x, unsigned y)
{
   if (layout->samples > 1) {
      const struct powervr_mip_level *mip = &layout->level[level];
      /* GE8320 strided ZLS and color store each pixel's samples together.
       * The ISP tile extents describe traversal, not the memory swizzle.
       */
      return mip->offset + ((uint64_t)y * mip->pitch +
                            (uint64_t)x * layout->block_bytes) * layout->samples;
   }
   return powervr_layout_element_offset(layout, level, box->layer, box->z, x, y);
}

static bool
powervr_blit_int_color(const struct pipe_blit_info *info)
{
   const enum pipe_format src = info->src.format;
   const enum pipe_format dst = info->dst.format;

   return !util_format_is_depth_or_stencil(src) &&
          !util_format_is_depth_or_stencil(dst) &&
          ((util_format_is_pure_sint(src) && util_format_is_pure_sint(dst)) ||
           (util_format_is_pure_uint(src) && util_format_is_pure_uint(dst)));
}

/* Copy one selected subresource. For MSAA, average non-integer color or
 * select sample zero for integer color and Z/S.
 */
bool
powervr_blit_cpu_copy(const struct pipe_blit_info *info,
                      uint8_t *dst_map, const uint8_t *src_map)
{
   struct pipe_resource *src = info->src.resource, *dst = info->dst.resource;
   const struct powervr_layout *sl = &powervr_resource(src)->layout;
   const struct powervr_layout *dl = &powervr_resource(dst)->layout;
   const struct pipe_box *s = &info->src.box, *d = &info->dst.box;
   const unsigned samples = sl->samples;
   const unsigned bs = sl->block_bytes;
   const bool zs = util_format_is_depth_or_stencil(src->format);
   const bool sample0 = info->sample0_only || util_format_is_pure_integer(src->format);
   const bool convert = samples == 1 && powervr_blit_int_color(info) &&
                        (src->format != dst->format || info->swizzle_enable);
   struct powervr_block_box src_block, dst_block;
   struct pipe_box area;
   unsigned offset = 0, bytes = bs;

   if (s->width == INT_MIN || s->height == INT_MIN ||
       s->depth != 1 || d->depth != 1 || dl->samples != 1 ||
       sl->block_w != 1 || sl->block_h != 1 ||
       dl->block_w != 1 || dl->block_h != 1 ||
       (!convert && dl->block_bytes != bs) ||
       info->src.format != src->format || info->dst.format != dst->format ||
       (info->swizzle_enable && !convert) ||
       (samples > 1 && (sl->twiddled || s->z ||
                        abs(s->width) != d->width || abs(s->height) != d->height)))
      return false;

   if (zs) {
      if (src->format != dst->format ||
          !powervr_zs_copy_range(src->format, info->mask, &offset, &bytes))
         return false;
   } else if (info->mask != PIPE_MASK_RGBA ||
              util_format_is_depth_or_stencil(dst->format) ||
              (sample0 && !convert && src->format != dst->format)) {
      return false;
   }

   if (info->swizzle_enable) {
      for (unsigned c = 0; c < 4; c++) {
         if (info->swizzle[c] > PIPE_SWIZZLE_1)
            return false;
      }
   }

   if (info->dst.level > dst->last_level || !s->width || !s->height)
      return false;
   if (!powervr_blit_clip(info, &area))
      return true;

   /* Only the selected layer/slice is validated here. Out-of-bounds source
    * pixels are clipped at sampling time, preserving the original mapping.
    */
   const struct pipe_box slice = { .z = s->z, .width = 1, .height = 1, .depth = 1 };
   if (!powervr_block_box_init(sl, src, info->src.level, &slice, &src_block) ||
       !powervr_block_box_init(dl, dst, info->dst.level, &area, &dst_block))
      return false;

   const unsigned sw = u_minify(src->width0, info->src.level);
   const unsigned sh = u_minify(src->height0, info->src.level);
   for (int y = area.y; y < area.y + area.height; y++) {
      const int64_t sy = powervr_blit_nearest(y, d->y, d->height, s->y, s->height);
      if (sy < 0 || sy >= sh)
         continue;
      for (int x = area.x; x < area.x + area.width; x++) {
         const int64_t sx = powervr_blit_nearest(x, d->x, d->width, s->x, s->width);
         if (sx < 0 || sx >= sw)
            continue;
         const uint8_t *in = src_map + powervr_blit_offset(sl, info->src.level,
                                                          &src_block, sx, sy);
         uint8_t *out = dst_map + powervr_layout_element_offset(dl, info->dst.level,
                                                               dst_block.layer,
                                                               dst_block.z, x, y);
         if (convert) {
            union pipe_color_union rgba, swizzled;
            util_format_unpack_rgba(src->format, rgba.ui, in, 1);
            if (info->swizzle_enable) {
               util_format_apply_color_swizzle(&swizzled, &rgba, info->swizzle, true);
               rgba = swizzled;
            }
            util_format_pack_rgba(dst->format, out, rgba.ui, 1);
         } else if (zs || sample0) {
            memcpy(out + offset, in + offset, bytes);
         } else {
            float sum[4] = { 0 }, rgba[4];
            for (unsigned n = 0; n < samples; n++) {
               util_format_unpack_rgba(src->format, rgba, in + n * bs, 1);
               for (unsigned c = 0; c < 4; c++)
                  sum[c] += rgba[c];
            }
            for (unsigned c = 0; c < 4; c++)
               sum[c] /= samples;
            util_format_pack_rgba(dst->format, out, sum, 1);
         }
      }
   }
   return true;
}

static bool
powervr_blit_cpu(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_resource *src = powervr_resource(info->src.resource);
   struct powervr_resource *dst = powervr_resource(info->dst.resource);
   const bool zs = util_format_is_depth_or_stencil(src->base.format);
   const bool int_color = src->layout.samples == 1 &&
                          dst->base.usage != PIPE_USAGE_STAGING &&
                          powervr_blit_int_color(info) &&
                          (info->src.format != info->dst.format || info->swizzle_enable ||
                           info->src.box.width != info->dst.box.width ||
                           info->src.box.height != info->dst.box.height);
   struct powervr_cpu_access src_cpu = { .fd = -1 }, dst_cpu = { .fd = -1 };
   bool ok = false;

   /* Keep raw 1:1 copies and the row-wise integer ReadPixels staging path.
    * Other single-sample color uses the GPU or a linear flipped readback.
    */
   if ((!zs && !int_color && src->layout.samples == 1 &&
        (src->layout.twiddled || dst->layout.twiddled ||
         info->src.box.width != info->dst.box.width ||
         (int64_t)info->src.box.height != -(int64_t)info->dst.box.height)) ||
       dst->layout.samples != 1 ||
       info->filter != PIPE_TEX_FILTER_NEAREST || info->dst_sample ||
       info->alpha_blend || (info->swizzle_enable && !int_color) ||
       info->num_window_rectangles ||
       (info->render_condition_enable && ctx->query.render_cond_query) ||
       info->src.format != src->base.format || info->dst.format != dst->base.format ||
       src->bo == dst->bo)
      return false;

   if (!powervr_context_sync_bo(ctx, src->bo, false, false, POWERVR_WAIT_CPU_RESOLVE) ||
       !powervr_context_sync_bo(ctx, dst->bo, true, false, POWERVR_WAIT_CPU_RESOLVE))
      return false;

   if (powervr_cpu_begin(ctx, &src_cpu, src->bo, PIPE_MAP_READ, true, false) &&
       powervr_cpu_begin(ctx, &dst_cpu, dst->bo, PIPE_MAP_READ | PIPE_MAP_WRITE,
                         true, false)) {
      ok = powervr_blit_cpu_copy(info, (uint8_t *)dst_cpu.map + dst->cpu_offset,
                                (const uint8_t *)src_cpu.map + src->cpu_offset);
      ok = powervr_cpu_end(&src_cpu) && ok;
      ok = powervr_cpu_end(&dst_cpu) && ok;
   }
   powervr_cpu_fini(&src_cpu);
   powervr_cpu_fini(&dst_cpu);
   return ok;
}

/* ReadPixels can stage a narrower integer surface into RGBA32 of the same
 * signedness. The GPU blitter doesn't handle integer conversion.
 */
static bool
powervr_integer_rgba_pair(enum pipe_format src, enum pipe_format dst)
{
   switch (src) {
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32G32_UINT:
      return dst == PIPE_FORMAT_R32G32B32A32_UINT;
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_SINT:
      return dst == PIPE_FORMAT_R32G32B32A32_SINT;
   default:
      return false;
   }
}

static bool
powervr_blit_integer_convert(struct pipe_context *pctx,
                             const struct pipe_blit_info *info)
{
   struct pipe_resource *src = info->src.resource;
   struct pipe_resource *dst = info->dst.resource;

   if (!src || !dst || src == dst)
      return false;

   if (!powervr_integer_rgba_pair(info->src.format, info->dst.format))
      return false;

   /* ReadPixels stages one layer into a 2D texture. The texture map
    * validates src.box.z and detiles the selected layer, face or 3D slice.
    */
   if (src->target == PIPE_BUFFER || dst->target != PIPE_TEXTURE_2D ||
       MAX2(src->nr_samples, 1) != 1 || MAX2(dst->nr_samples, 1) != 1 ||
       info->filter != PIPE_TEX_FILTER_NEAREST ||
       info->mask != PIPE_MASK_RGBA || info->scissor_enable ||
       info->swizzle_enable || info->alpha_blend)
      return false;

   const struct pipe_box *sbox = &info->src.box;
   const struct pipe_box *dbox = &info->dst.box;

   if (sbox->width != dbox->width || sbox->height != dbox->height ||
       sbox->width <= 0 || sbox->height <= 0 || sbox->depth != 1 ||
       dbox->depth != 1 || dbox->z != 0)
      return false;

   struct pipe_transfer *src_trans = NULL, *dst_trans = NULL;
   const uint8_t *src_map;
   uint8_t *dst_map;
   bool ok = false;

   /* Synchronized maps: they order against GPU work and wait for the BO. */
   src_map = powervr_texture_map(pctx, src, info->src.level, PIPE_MAP_READ,
                                 sbox, &src_trans);
   if (!src_map)
      return false;

   dst_map = powervr_texture_map(pctx, dst, info->dst.level, PIPE_MAP_WRITE,
                                 dbox, &dst_trans);
   if (!dst_map) {
      pctx->buffer_unmap(pctx, src_trans);
      return false;
   }

   /* Unpack to 32-bit integers directly, including sign extension and
    * the integer default components, without rounding via floats.
    */
   for (unsigned y = 0; y < (unsigned)sbox->height; y++) {
      util_format_unpack_rgba(info->src.format,
                              dst_map + (uint64_t)y * dst_trans->stride,
                              src_map + (uint64_t)y * src_trans->stride,
                              sbox->width);
   }

   ok = true;

   pctx->buffer_unmap(pctx, dst_trans);
   pctx->buffer_unmap(pctx, src_trans);

   return ok;
}

static void
powervr_blit(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct pipe_box src_box = info->src.box;

   if (!info->src.resource || !info->dst.resource)
      return;
   if (info->src.resource->nr_samples > 1 && info->dst.resource->nr_samples <= 1) {
      struct powervr_context *ctx = powervr_context(pctx);
      if (ctx->sync_failed)
         return;
      if (info->dst_sample || info->num_window_rectangles ||
          ctx->query.render_cond_query || info->src.level ||
          info->dst.level > info->dst.resource->last_level) {
         mesa_loge("powervr: unsupported MS resolve state");
         return;
      }
      if ((info->sample0_only || !powervr_blit_gpu(pctx, info)) &&
          !powervr_blit_cpu(pctx, info))
         mesa_loge("powervr: unsupported or failed MS resolve; refusing raw copy");
      return;
   }

   /* The GPU also handles ordinary flipped color blits. Only map the
    * resources if it declines (e.g. depth/stencil or a linear readback).
    */
   if (powervr_blit_gpu(pctx, info) || powervr_blit_cpu(pctx, info))
      return;

   if (powervr_blit_integer_convert(pctx, info))
      return;

   struct pipe_box dst_box;
   if (info->src.format != info->dst.format ||
       src_box.width != info->dst.box.width || src_box.width <= 0 ||
       src_box.height != info->dst.box.height || src_box.height <= 0 ||
       src_box.depth != info->dst.box.depth ||
       info->mask != PIPE_MASK_RGBA || info->num_window_rectangles ||
       info->alpha_blend || info->swizzle_enable ||
       info->dst.level > info->dst.resource->last_level ||
       !powervr_blit_clip(info, &dst_box))
      return;

   /* A raw copy ignores scissor; clip the boxes together without changing
    * the source/destination slice selection or their relative origin.
    */
   const int64_t sx = (int64_t)src_box.x + dst_box.x - info->dst.box.x;
   const int64_t sy = (int64_t)src_box.y + dst_box.y - info->dst.box.y;
   if (sx < 0 || sx > INT_MAX || sy < 0 || sy > INT_MAX)
      return;
   src_box.x = sx;
   src_box.y = sy;
   src_box.width = dst_box.width;
   src_box.height = dst_box.height;
   powervr_resource_copy_region(pctx, info->dst.resource, info->dst.level,
                                 dst_box.x, dst_box.y, dst_box.z,
                                 info->src.resource, info->src.level, &src_box);
}

static void
powervr_flush_resource(struct pipe_context *pctx, struct pipe_resource *resource)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_resource *res = powervr_resource(resource);

   if (ctx->recording && !powervr_context_flush(ctx, NULL, 0)) {
      mesa_loge("powervr: flush_resource could not flush the recording batch");
      powervr_context_mark_sync_failed(ctx);
      return;
   }

   if (!powervr_share_bo(ctx->screen, res->bo)) {
      mesa_loge("powervr: flush_resource could not publish buffer accesses");
      powervr_context_mark_sync_failed(ctx);
   }
}

void powervr_transfer_init(struct pipe_context *pctx)
{
   pctx->buffer_map = powervr_buffer_map;
   pctx->texture_map = powervr_texture_map;
   pctx->buffer_unmap = powervr_transfer_unmap;
   pctx->texture_unmap = powervr_transfer_unmap;
   pctx->transfer_flush_region = powervr_transfer_flush_region;
   pctx->buffer_subdata = powervr_buffer_subdata;
   pctx->texture_subdata = powervr_texture_subdata;
   pctx->resource_copy_region = powervr_resource_copy_region;
   pctx->blit = powervr_blit;
   pctx->generate_mipmap = powervr_generate_mipmap;
   pctx->flush_resource = powervr_flush_resource;
}
