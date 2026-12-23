/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_transfer.h"

#include <assert.h>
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

struct powervr_transfer {
   struct pipe_transfer base;

   struct powervr_resource *res;
   void *map;

   /* Linear staging buffer for twiddled layouts. */
   void *staging;
   uint64_t staging_size;

   bool dma_sync;
   int dma_fd;
};

static inline struct powervr_transfer *
powervr_transfer(struct pipe_transfer *ptrans)
{
   return (struct powervr_transfer *)ptrans;
}

static void
powervr_transfer_dma_sync(struct powervr_transfer *trans, bool start)
{
   const bool write = trans->base.usage & PIPE_MAP_WRITE;
   struct dma_buf_sync sync = {
      .flags = (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END) |
               (write ? DMA_BUF_SYNC_WRITE : DMA_BUF_SYNC_READ),
   };

   if (!trans->dma_sync || trans->dma_fd < 0)
      return;

   if (ioctl(trans->dma_fd, DMA_BUF_IOCTL_SYNC, &sync)) {
      /* Not every exporter supports implicit sync; the GPU wait already
       * ordered the data. Keep the descriptor usable.
       */
   }
}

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
   int ret;

   trans = CALLOC_STRUCT(powervr_transfer);
   if (!trans)
      return NULL;

   pipe_resource_reference(&trans->base.resource, pres);
   trans->base.level = level;
   trans->base.usage = usage;
   trans->base.box = *box;
   trans->res = res;

   /* Any pending GPU writes must be visible before the CPU maps. An
    * unsynchronized map (used by u_upload for write-only staging) promises
    * that the caller handles ordering, so it must not force a flush and wait.
    */
   if (!(usage & PIPE_MAP_UNSYNCHRONIZED)) {
      if (!powervr_context_flush(ctx, NULL, 0) ||
          !powervr_context_wait_on_bo(ctx, res->bo)) {
         pipe_resource_reference(&trans->base.resource, NULL);
         FREE(trans);
         return NULL;
      }
   }

   ret = pvr_drm_bo_map(res->bo, NULL, &trans->map);
   if (ret) {
      pipe_resource_reference(&trans->base.resource, NULL);
      FREE(trans);
      return NULL;
   }

   trans->dma_fd = -1;
   /* CPU mappings must be cache-synchronized against GPU writes even for
    * driver-owned buffers: the mapping is cached and a completed GPU job does
    * not evict the CPU's stale lines. The exporter may not implement the
    * ioctl, in which case the GPU wait above still ordered the data.
    */
   if (pvr_drm_bo_export(res->bo, &trans->dma_fd) == 0)
      trans->dma_sync = true;

   powervr_transfer_dma_sync(trans, true);

   if (is_buffer) {
      trans->base.stride = 0;
      trans->base.layer_stride = 0;
      trans->base.offset = box->x;
      return &trans->base;
   }

   const struct powervr_layout *layout = &res->layout;
   const unsigned block_w = layout->block_w;
   const unsigned block_h = layout->block_h;
   const unsigned block_bytes = layout->block_bytes;
   const unsigned bx = box->x / block_w;
   const unsigned by = box->y / block_h;
   const unsigned bw = DIV_ROUND_UP(box->width + box->x % block_w, block_w);
   const unsigned bh = DIV_ROUND_UP(box->height + box->y % block_h, block_h);
   const unsigned bd = MAX2(box->depth, 1);
   const struct powervr_mip_level *mip = &layout->level[level];
   const uint64_t level_base = res->cpu_offset + mip->offset;

   if (layout->twiddled) {
      const unsigned stride = bw * block_bytes;
      const unsigned layer_stride = stride * bh;

      trans->staging_size = (uint64_t)layer_stride * bd;
      trans->staging = malloc(trans->staging_size);
      if (!trans->staging) {
         powervr_transfer_dma_sync(trans, false);
         if (trans->dma_fd >= 0)
            close(trans->dma_fd);
         pvr_drm_bo_unmap(res->bo, false);
         pipe_resource_reference(&trans->base.resource, NULL);
         FREE(trans);
         return NULL;
      }

      if (usage & PIPE_MAP_READ) {
         /* box->z is a slice for 3D textures and an array layer otherwise. */
         const bool is_3d = pres->target == PIPE_TEXTURE_3D;

         powervr_layout_copy_out(layout,
                                 (uint8_t *)trans->map + res->cpu_offset,
                                 level,
                                 is_3d ? 0 : box->z,
                                 bx,
                                 by,
                                 is_3d ? box->z : 0,
                                 bw,
                                 bh,
                                 bd,
                                 trans->staging,
                                 stride,
                                 layer_stride);
      }

      trans->base.stride = stride;
      trans->base.layer_stride = layer_stride;
      trans->base.offset = 0;

      return &trans->base;
   }

   trans->base.stride = mip->pitch;
   trans->base.layer_stride = res->level[level].layer_stride;
   trans->base.offset = level_base +
                        (uint64_t)box->y / block_h * mip->pitch +
                        (uint64_t)box->z * trans->base.layer_stride +
                        (uint64_t)bx * block_bytes;

   return &trans->base;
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

   return trans ? (uint8_t *)powervr_transfer(trans)->map + trans->offset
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

   return (uint8_t *)powervr_transfer(trans)->map + trans->offset;
}

static void
powervr_transfer_unmap(struct pipe_context *pctx,
                       struct pipe_transfer *ptrans)
{
   struct powervr_transfer *trans = powervr_transfer(ptrans);

   if (trans->staging) {
      if (trans->base.usage & PIPE_MAP_WRITE) {
         const struct powervr_layout *layout = &trans->res->layout;

         const struct pipe_box *box = &trans->base.box;
         const unsigned block_w = layout->block_w;
         const unsigned block_h = layout->block_h;
         /* box->z is a slice for 3D textures and an array layer otherwise. */
         const bool is_3d = ptrans->resource->target == PIPE_TEXTURE_3D;

         powervr_layout_copy_in(layout,
                                (uint8_t *)trans->map + trans->res->cpu_offset,
                                ptrans->level,
                                is_3d ? 0 : box->z,
                                box->x / block_w,
                                box->y / block_h,
                                is_3d ? box->z : 0,
                                DIV_ROUND_UP(box->width + box->x % block_w,
                                             block_w),
                                DIV_ROUND_UP(box->height + box->y % block_h,
                                             block_h),
                                MAX2(box->depth, 1),
                                trans->staging,
                                ptrans->stride,
                                ptrans->layer_stride);
      }

      free(trans->staging);
   }

   powervr_transfer_dma_sync(trans, false);

   if (trans->dma_fd >= 0)
      close(trans->dma_fd);

   pvr_drm_bo_unmap(trans->res->bo, false);

   pipe_resource_reference(&ptrans->resource, NULL);
   FREE(trans);
}

/* A twiddled transfer is staged and copied back as a whole on unmap, so a
 * partial flush needs no work of its own. A direct mapping shares memory
 * with the GPU: push the CPU's lines out and re-acquire so the flushed range
 * is visible before unmap.
 */
static void
powervr_transfer_flush_region(struct pipe_context *pctx,
                              struct pipe_transfer *ptrans,
                              UNUSED const struct pipe_box *box)
{
   struct powervr_transfer *trans = powervr_transfer(ptrans);

   if (trans->staging || !(ptrans->usage & PIPE_MAP_WRITE))
      return;

   powervr_transfer_dma_sync(trans, false);
   powervr_transfer_dma_sync(trans, true);
}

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
   struct pipe_transfer *trans;
   uint8_t *map;
   unsigned cpp = util_format_get_blocksize(pres->format);
   unsigned row_bytes = DIV_ROUND_UP(box->width, powervr_resource(pres)->layout.block_w) *
                        cpp;
   unsigned nblocksy = util_format_get_nblocksy(pres->format, box->height);

   map = powervr_texture_map(pctx, pres, level, usage | PIPE_MAP_WRITE, box,
                             &trans);
   if (!map)
      return;

   for (unsigned z = 0; z < MAX2(box->depth, 1); z++) {
      for (unsigned y = 0; y < nblocksy; y++) {
         memcpy(map + (uint64_t)z * trans->layer_stride +
                   (uint64_t)y * trans->stride,
                (const uint8_t *)data + (uint64_t)z * layer_stride +
                   (uint64_t)y * stride,
                row_bytes);
      }
   }

   pctx->buffer_unmap(pctx, trans);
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
   struct pipe_transfer *src_trans, *dst_trans;
   uint8_t *src_map, *dst_map;
   unsigned cpp = util_format_get_blocksize(src->format);
   unsigned src_bw = powervr_resource(src)->layout.block_w;
   unsigned row_bytes = DIV_ROUND_UP(src_box->width, src_bw) * cpp;
   unsigned nblocksy = util_format_get_nblocksy(src->format, src_box->height);

   if (util_format_get_blocksize(dst->format) != cpp)
      return;

   src_map = powervr_texture_map(pctx, src, src_level, PIPE_MAP_READ,
                                 src_box, &src_trans);
   if (!src_map)
      return;

   struct pipe_box dst_box = {
      .x = dst_x,
      .y = dst_y,
      .z = dst_z,
      .width = src_box->width,
      .height = src_box->height,
      .depth = src_box->depth,
   };
   dst_map = powervr_texture_map(pctx, dst, dst_level, PIPE_MAP_WRITE,
                                 &dst_box, &dst_trans);
   if (!dst_map) {
      pctx->buffer_unmap(pctx, src_trans);
      return;
   }

   for (unsigned z = 0; z < MAX2(src_box->depth, 1); z++) {
      for (unsigned y = 0; y < nblocksy; y++) {
         memcpy(dst_map + (uint64_t)z * dst_trans->layer_stride +
                   (uint64_t)y * dst_trans->stride,
                src_map + (uint64_t)z * src_trans->layer_stride +
                   (uint64_t)y * src_trans->stride,
                row_bytes);
      }
   }

   pctx->buffer_unmap(pctx, dst_trans);
   pctx->buffer_unmap(pctx, src_trans);
}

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

/* Prefer the GPU downsample; the CPU box filter maps every level and stalls
 * on the GPU, which is far too slow for textures regenerated per frame.
 *
 * The GPU path is bounded to destinations that still cover a whole 16x16 tile:
 * the PBE end-of-tile store of a smaller surface can overrun the level
 * allocation, which faults when the level sits at a page boundary. The
 * remaining few levels are tiny and cheap on the CPU.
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
   unsigned gpu_last = base_level;

   for (unsigned level = base_level + 1; level <= last_level; level++) {
      if (u_minify(pres->width0, level) < 16 ||
          u_minify(pres->height0, level) < 16)
         break;

      gpu_last = level;
   }

   if (gpu_last > base_level &&
       !powervr_generate_mipmap_gpu(pctx, pres, format, base_level, gpu_last,
                                   first_layer, last_layer))
      gpu_last = base_level;

   if (gpu_last >= last_level)
      return true;

   return powervr_generate_mipmap_cpu(pctx, pres, format, gpu_last, last_level,
                                     first_layer, last_layer);
}

/* Resolve a multisampled color source into a single-sample destination on the
 * CPU. The MS storage is a linear allocation of sample planes (the layout
 * accounts for the sample count), so each sample is read at its own plane
 * offset and averaged. Only used until the PBE downscale resolve path covers
 * blits.
 */
static bool
powervr_resolve_ms(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct pipe_resource *src = info->src.resource;
   struct pipe_resource *dst = info->dst.resource;
   struct powervr_resource *src_res = powervr_resource(src);
   struct powervr_resource *dst_res = powervr_resource(dst);
   /* Single-sample resources report zero samples, but the copy below is
    * written in terms of sample groups and must always average one sample.
    */
   const unsigned samples = MAX2(src->nr_samples, 1);
   const unsigned bs = util_format_get_blocksize(src->format);
   const unsigned sw = info->src.box.width;
   /* A negative source height means the image is flipped: the region starts
    * at box.y and extends downwards.
    */
   const bool flip = info->src.box.height < 0;
   const unsigned sh = flip ? -info->src.box.height : info->src.box.height;
   void *src_map = NULL, *dst_map = NULL;
   bool ok = false;

   if (dst->nr_samples > 1)
      return false;

   /* A single-sample flip is still a copy; anything else is left to the
    * GPU blit.
    */
   if (samples <= 1 && !flip)
      return false;

   if (util_format_get_blocksize(dst->format) != bs ||
       info->src.box.depth != info->dst.box.depth ||
       sw != info->dst.box.width || sh != info->dst.box.height)
      return false;

   if (src_res->layout.twiddled || dst_res->layout.twiddled)
      return false;

   if (util_format_is_depth_or_stencil(src->format))
      return false;

   /* Any pending GPU writes must be visible before the CPU reads them. */
   if (!powervr_context_flush(ctx, NULL, 0) ||
       !powervr_context_wait_on_bo(ctx, src_res->bo) ||
       !powervr_context_wait_on_bo(ctx, dst_res->bo))
      return false;

   if (pvr_drm_bo_map(src_res->bo, NULL, &src_map) ||
       pvr_drm_bo_map(dst_res->bo, NULL, &dst_map))
      goto out;

   const unsigned src_pitch = src_res->level[info->src.level].pitch;
   const unsigned dst_pitch = dst_res->level[info->dst.level].pitch;
   /* Multisample storage interleaves the samples of a pixel: the four
    * sample values of pixel x follow each other, and the row is the
    * single-sample pitch times the sample count. Verified on GE8320 with a
    * per-pixel gradient: consecutive dwords repeat in groups of `samples`.
    */
   const uint64_t src_row_stride = (uint64_t)src_pitch * samples;
   const uint8_t *src_base = (const uint8_t *)src_map + src_res->cpu_offset +
                             src_res->level[info->src.level].offset;
   uint8_t *dst_base = (uint8_t *)dst_map + dst_res->cpu_offset +
                       dst_res->level[info->dst.level].offset;

   for (unsigned y = 0; y < sh; y++) {
      const int src_y = flip ? info->src.box.y - 1 - (int)y
                             : info->src.box.y + (int)y;
      const uint8_t *src_row =
         src_base + (uint64_t)src_y * src_row_stride +
         (uint64_t)info->src.box.x * bs * samples;
      uint8_t *dst_row = dst_base +
                         (uint64_t)(info->dst.box.y + y) * dst_pitch +
                         (uint64_t)info->dst.box.x * bs;

      for (unsigned x = 0; x < sw; x++) {
         float sum[4] = { 0 };
         float rgba[4];

         for (unsigned s = 0; s < samples; s++) {
            util_format_unpack_rgba(src->format, rgba,
                                    src_row + ((uint64_t)x * samples + s) * bs,
                                    1);
            for (unsigned c = 0; c < 4; c++)
               sum[c] += rgba[c];
         }

         for (unsigned c = 0; c < 4; c++)
            sum[c] /= samples;

         util_format_pack_rgba(dst->format, dst_row + (uint64_t)x * bs,
                               sum, 1);
      }
   }

   ok = true;

out:
   if (src_map)
      pvr_drm_bo_unmap(src_res->bo, false);
   if (dst_map)
      pvr_drm_bo_unmap(dst_res->bo, false);

   return ok;
}

/* R32/RG32 integer surfaces read back into RGBA32 of the same signedness:
 * the GPU blit rejects integer formats and the generic path below silently
 * returns for a format mismatch, leaving the staging buffer unwritten. */
static bool
powervr_integer_rgba_pair(enum pipe_format src, enum pipe_format dst)
{
   switch (src) {
   case PIPE_FORMAT_R32_UINT:
      return dst == PIPE_FORMAT_R32G32B32A32_UINT;
   case PIPE_FORMAT_R32_SINT:
      return dst == PIPE_FORMAT_R32G32B32A32_SINT;
   case PIPE_FORMAT_R32G32_UINT:
      return dst == PIPE_FORMAT_R32G32B32A32_UINT;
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

   /* Only the plain 1:1, single-layer, single-sample, nearest copy. */
   if (src->target != PIPE_TEXTURE_2D || dst->target != PIPE_TEXTURE_2D ||
       MAX2(src->nr_samples, 1) != 1 || MAX2(dst->nr_samples, 1) != 1 ||
       info->filter != PIPE_TEX_FILTER_NEAREST ||
       info->mask != PIPE_MASK_RGBA || info->scissor_enable ||
       info->swizzle_enable || info->alpha_blend)
      return false;

   const struct pipe_box *sbox = &info->src.box;
   const struct pipe_box *dbox = &info->dst.box;

   if (sbox->width != dbox->width || sbox->height != dbox->height ||
       sbox->width <= 0 || sbox->height <= 0 || sbox->depth != 1 ||
       dbox->depth != 1 || sbox->z != 0 || dbox->z != 0)
      return false;

   struct pipe_transfer *src_trans = NULL, *dst_trans = NULL;
   const uint8_t *src_map;
   uint8_t *dst_map;
   bool ok = false;

   /* Synchronized maps: they flush recording work and wait for the BO. */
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

   /* Raw integer words, never through floats. Alpha is integer 1. The
    * mapped pointers are relative to each box origin.
    */
   const unsigned src_dwords = util_format_get_blocksize(info->src.format) / 4;
   const unsigned dst_dwords = util_format_get_blocksize(info->dst.format) / 4;

   for (unsigned y = 0; y < (unsigned)sbox->height; y++) {
      const uint32_t *src_row =
         (const uint32_t *)(src_map + (uint64_t)y * src_trans->stride);
      uint32_t *dst_row = (uint32_t *)(dst_map + (uint64_t)y * dst_trans->stride);

      for (unsigned x = 0; x < (unsigned)sbox->width; x++) {
         const uint32_t *s = src_row + (uint64_t)x * src_dwords;
         uint32_t *d = dst_row + (uint64_t)x * dst_dwords;

         d[0] = s[0];
         d[1] = src_dwords > 1 ? s[1] : 0;
         d[2] = 0;
         d[3] = 1;
      }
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

   if (powervr_resolve_ms(pctx, info))
      return;

   if (powervr_blit_gpu(pctx, info))
      return;

   if (powervr_blit_integer_convert(pctx, info))
      return;

   if (info->src.format != info->dst.format ||
       info->src.box.width != info->dst.box.width ||
       info->src.box.height != info->dst.box.height ||
       info->mask != PIPE_MASK_RGBA)
      return;

   powervr_resource_copy_region(pctx,
                                 info->dst.resource,
                                 info->dst.level,
                                 info->dst.box.x,
                                 info->dst.box.y,
                                 info->dst.box.z,
                                 info->src.resource,
                                 info->src.level,
                                 &src_box);
}

static void
powervr_flush_resource(struct pipe_context *pctx, struct pipe_resource *resource)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_resource *res = powervr_resource(resource);

   powervr_context_flush(ctx, NULL, 0);

   /* Publish the latest writer completion on the exported dma-buf before an
    * external consumer (Wayland) sees it. The KMD does not attach the writer
    * to the BO's reservation object, so use the implicit fence ioctl when the
    * exporter supports it.
    */
   if (!res->is_imported) {
      int fd;

      if (pvr_drm_bo_export(res->bo, &fd) == 0) {
         int fence_fd = -1;

         if (ctx->last_submit) {
            fence_fd = ctx->base.screen->fence_get_fd(ctx->base.screen,
                                                     ctx->last_submit);
         }

         if (fence_fd >= 0) {
            struct dma_buf_import_sync_file import = {
               .flags = DMA_BUF_SYNC_WRITE,
               .fd = fence_fd,
            };

            if (ioctl(fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import)) {
               /* Unsupported: wait only at the external flush point. */
               powervr_fence_wait(ctx->screen,
                                  ctx->last_submit,
                                  OS_TIMEOUT_INFINITE);
            }
            close(fence_fd);
         }

         close(fd);
      }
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
