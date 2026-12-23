/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include "drm-uapi/drm_fourcc.h"

#include "frontend/winsys_handle.h"
#include "renderonly/renderonly.h"
#include "util/format/u_format.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "common/pvr_limits.h"
#include "winsys/pvr_drm.h"

#include "powervr_context.h"
#include "powervr_screen.h"
#include "powervr_resource.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)
#include "csbgen/rogue/texstate.h"

static bool
powervr_resource_layout(struct pipe_screen *pscreen,
                        const struct pipe_resource *templat,
                        struct powervr_resource *res, uint64_t *size)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   const unsigned page_size = pvr_drm_heap_page_size(
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL));
   const bool sampled =
      templat->bind & (PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE);
   /* Single-level 2D images can be addressed linearly (STRIDE); mipmaps,
    * cube/array/3D storage and block-compressed sampling must be twiddled.
    * The PBE needs the linear layout, so a texture that is both rendered to
    * and sampled keeps using the linear layout until it needs twiddling.
    */
   const bool array = templat->target == PIPE_TEXTURE_2D_ARRAY;
   const bool needs_twiddle =
      sampled && (templat->target != PIPE_TEXTURE_2D ||
                  templat->last_level > 0 || templat->depth0 > 1 ||
                  templat->array_size > 1 ||
                  util_format_is_compressed(templat->format));
   const bool twiddled = needs_twiddle;

   if (templat->target == PIPE_BUFFER) {
      /* A buffer has one level, one layer and one sample; its range limit is
       * the logical width, independent of any rounding in the layout.
       */
      const unsigned width = templat->width0;
      const uint32_t pitch = MAX2(width, 1);

      memset(&res->layout, 0, sizeof(res->layout));
      res->layout.format = templat->format;
      res->layout.samples = 1;
      res->layout.block_w = 1;
      res->layout.block_h = 1;
      res->layout.block_bytes = 1;
      res->layout.levels = 1;
      res->layout.array_size = 1;
      res->layout.level[0] = (struct powervr_mip_level){
         .width = width,
         .height = 1,
         .depth = 1,
         .pitch = pitch,
      };
      res->layout.layer_stride = pitch;
      res->layout.total_size = MAX2(width, 1);

      *size = MAX2(width, 1);
      return true;
   }

   if (templat->width0 == 0 || templat->height0 == 0 ||
       (array && (!templat->array_size || templat->array_size > PVR_MAX_ARRAY_LAYERS)))
      return false;

   /* Multisampled storage is a single-level 2D or 2D-array allocation
    * addressed by the PBE/TPU with the sample count in the descriptor.
    * Mipmapped or 3D MSAA is not supported.
    */
   if (templat->nr_samples > 1 &&
       ((templat->target != PIPE_TEXTURE_2D &&
         templat->target != PIPE_TEXTURE_2D_ARRAY) ||
        templat->last_level != 0 || templat->depth0 != 1))
      return false;

   if (templat->target != PIPE_TEXTURE_2D &&
       templat->target != PIPE_TEXTURE_CUBE &&
       templat->target != PIPE_TEXTURE_CUBE_ARRAY &&
       templat->target != PIPE_TEXTURE_2D_ARRAY &&
       templat->target != PIPE_TEXTURE_3D)
      return false;

   if (!twiddled &&
       (templat->target != PIPE_TEXTURE_2D || templat->last_level != 0 ||
        templat->depth0 != 1 || templat->array_size != 1))
      return false;

   if (!pscreen->is_format_supported(pscreen, templat->format,
                                     templat->target, templat->nr_samples,
                                     templat->nr_samples, templat->bind))
      return false;

   if (!powervr_layout_init_target(&res->layout, templat->format,
                                   templat->width0, templat->height0,
                                   templat->depth0, templat->array_size,
                                   templat->last_level, twiddled, page_size,
                                   templat->nr_samples,
                                   templat->target == PIPE_TEXTURE_3D))
      return false;

   /* PCO's software array index adds a 32-bit byte offset to the 64-bit
    * descriptor VA. Keep the whole image within that offset domain.
    */
   if (array && !powervr_layout_array_offsets_fit(&res->layout))
      return false;

   /* ZLS works on 32x32 pixel tiles, so depth/stencil storage must cover a
    * 32-pixel aligned extent even when the surface is smaller.
    */
   if (!twiddled && util_format_is_depth_or_stencil(templat->format)) {
      const unsigned block_bytes = util_format_get_blocksize(templat->format);
      const unsigned pitch =
         align(util_format_get_stride(templat->format, templat->width0),
               MAX2(64u, 32u * block_bytes));
      const unsigned height = align(templat->height0, 32);

      if (!powervr_layout_set_linear_2d_pitch(&res->layout, pitch, height))
         return false;
   }

   *size = MAX2(res->layout.total_size, 1);

   return true;
}

static void
powervr_resource_destroy(struct pipe_screen *pscreen, struct pipe_resource *pres)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct powervr_resource *res = powervr_resource(pres);

   if (res->vma) {
      pvr_drm_vma_unmap(res->vma);
      pvr_drm_vma_free(res->vma);
   }

   if (res->bo)
      pvr_drm_bo_unref(res->bo);

   if (res->scanout)
      renderonly_scanout_destroy(res->scanout, screen->ro);

   FREE(res);
}

/* Fill a resource from a linear external handle: one 2D level, one layer,
 * one sample. The physical layout is the same for GPU, CPU and export; only
 * the caller-owned BO/VMA differ per path.
 */
bool
powervr_resource_adopt_linear_handle(struct powervr_resource *res,
                                     const struct winsys_handle *handle,
                                     uint32_t page_size, uint64_t bo_size)
{
   const struct pipe_resource *templat = &res->base;
   const uint64_t stride = handle->stride;
   const uint64_t in_page = handle->offset & (page_size - 1);
   const uint64_t page_offset = handle->offset - in_page;
   uint64_t modifier, rounded;

   if (templat->target != PIPE_TEXTURE_2D || templat->last_level != 0 ||
       templat->depth0 != 1 || templat->array_size != 1 ||
       MAX2(templat->nr_samples, 1) > 1)
      return false;

   /* Match the advertised texture limit, including when EGL imports an
    * image without going through GL texture allocation validation.
    */
   const unsigned max_dim = templat->screen->caps.max_texture_2d_size;
   if (!templat->width0 || !templat->height0 ||
       templat->width0 > max_dim || templat->height0 > max_dim) {
      mesa_logw("powervr: linear import rejected: dimensions");
      return false;
   }

   if (templat->format == PIPE_FORMAT_NONE)
      return false;
   const unsigned block_bytes = util_format_get_blocksize(templat->format);

   /* TPU STRIDE encodes blocks minus one in 15 bits; TEXADDR drops the
    * bottom two bits. Render targets can also be sampled for tile loads.
    */
   if (!block_bytes || !stride || stride > UINT32_MAX ||
       stride < util_format_get_stride(templat->format, templat->width0) ||
       stride % 4 || stride % block_bytes || stride / block_bytes > (1u << 15) ||
       handle->offset % 4) {
      mesa_logw("powervr: linear import rejected: pitch or offset");
      return false;
   }

   /* Direct PBE stores also need an even pixel pitch. */
   if ((templat->bind & PIPE_BIND_RENDER_TARGET) &&
       stride % (2 * block_bytes))
      return false;

   modifier = handle->modifier == DRM_FORMAT_MOD_INVALID
                 ? DRM_FORMAT_MOD_LINEAR
                 : handle->modifier;
   if (modifier != DRM_FORMAT_MOD_LINEAR)
      return false;

   if (!powervr_layout_init(&res->layout, templat->format, templat->width0,
                            templat->height0, 1, 1, 0, false, page_size, 1))
      return false;

   if (!powervr_layout_set_linear_2d_pitch(
          &res->layout, stride,
          util_format_get_nblocksy(templat->format, templat->height0)))
      return false;

   res->modifier = modifier;
   res->cpu_offset = handle->offset;
   res->size = res->layout.total_size;

   /* The whole resource and the page-rounded map must fit the backing BO. */
   if (handle->offset > bo_size ||
       res->size > bo_size - handle->offset ||
       in_page > UINT64_MAX - res->size ||
       in_page + res->size > UINT64_MAX - (page_size - 1))
      return false;

   rounded = ALIGN_POT(in_page + res->size, page_size);
   if (rounded > bo_size - page_offset)
      return false;

   return true;
}

static struct pipe_resource *
powervr_resource_create(struct pipe_screen *pscreen,
                        const struct pipe_resource *templat)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct pvr_drm_heap *heap;
   struct powervr_resource *res;
   uint64_t size, vma_size;
   uint32_t page_size;
   int ret;

   res = CALLOC_STRUCT(powervr_resource);
   if (!res)
      return NULL;

   res->base = *templat;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);
   res->modifier = DRM_FORMAT_MOD_LINEAR;

   if (!powervr_resource_layout(pscreen, templat, res, &size))
      goto err_free;

   heap = pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   page_size = pvr_drm_heap_page_size(heap);

   if (screen->ro && (templat->bind & PIPE_BIND_SCANOUT)) {
      struct pipe_resource scanout_templat = *templat;
      struct winsys_handle handle = { 0 };
      int fd;

      scanout_templat.screen = pscreen;
      res->scanout = renderonly_scanout_for_resource(&scanout_templat,
                                                     screen->ro, &handle);
      if (!res->scanout)
         goto err_free;

      if (handle.type != WINSYS_HANDLE_TYPE_FD)
         goto err_scanout;

      fd = handle.handle;
      ret = pvr_drm_bo_import(screen->drm, fd, &res->bo);
      close(fd);
      if (ret)
         goto err_scanout;

      if (!powervr_resource_adopt_linear_handle(res, &handle, page_size,
                                                pvr_drm_bo_size(res->bo)))
         goto err_bo;

      /* Imported for rendering only: the display owns the buffer. */
      pvr_drm_bo_mark_shared(res->bo);
      size = res->size;
   } else {
      ret = pvr_drm_bo_create(screen->drm, size, page_size,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              &res->bo);
      if (ret)
         goto err_free;
   }

   res->size = size;

   /* Reserve only the span the VMA actually maps: intra-page physical offset
    * plus the resource, not the full physical offset.
    */
   vma_size = ALIGN_POT((res->cpu_offset & (page_size - 1)) + res->size,
                       page_size);

   ret = pvr_drm_vma_alloc(heap, vma_size, page_size, &res->vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(res->vma, res->bo, res->cpu_offset, res->size,
                         &res->dev_addr);
   if (ret)
      goto err_vma;

   return &res->base;

err_vma:
   pvr_drm_vma_free(res->vma);
   res->vma = NULL;

err_bo:
   pvr_drm_bo_unref(res->bo);
   res->bo = NULL;

err_scanout:
   if (res->scanout)
      renderonly_scanout_destroy(res->scanout, screen->ro);

err_free:
   FREE(res);
   return NULL;
}

static struct pipe_resource *
powervr_resource_create_with_modifiers(struct pipe_screen *pscreen,
                                       const struct pipe_resource *templat,
                                       const uint64_t *modifiers,
                                       int count)
{
   bool linear = count == 0;

   for (int i = 0; i < count; i++) {
      if (modifiers[i] == DRM_FORMAT_MOD_LINEAR ||
          modifiers[i] == DRM_FORMAT_MOD_INVALID) {
         linear = true;
         break;
      }
   }

   if (!linear)
      return NULL;

   return powervr_resource_create(pscreen, templat);
}

static struct pipe_resource *
powervr_resource_from_handle(struct pipe_screen *pscreen,
                             const struct pipe_resource *templat,
                             struct winsys_handle *handle,
                             UNUSED unsigned usage)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct pvr_drm_heap *heap;
   struct powervr_resource *res;
   uint32_t page_size;
   uint64_t vma_size;
   int ret;

   if (handle->type != WINSYS_HANDLE_TYPE_FD)
      return NULL;

   if (templat->target != PIPE_TEXTURE_2D ||
       templat->last_level != 0 || templat->depth0 != 1 ||
       templat->array_size != 1 || templat->nr_samples > 1)
      return NULL;

   if (!pscreen->is_format_supported(pscreen, templat->format, templat->target,
                                     templat->nr_samples, templat->nr_samples,
                                     templat->bind))
      return NULL;

   res = CALLOC_STRUCT(powervr_resource);
   if (!res)
      return NULL;

   res->base = *templat;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);

   ret = pvr_drm_bo_import(screen->drm, handle->handle, &res->bo);
   if (ret)
      goto err_free;

   heap = pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   page_size = pvr_drm_heap_page_size(heap);

   if (!powervr_resource_adopt_linear_handle(res, handle, page_size,
                                             pvr_drm_bo_size(res->bo)))
      goto err_bo;

   pvr_drm_bo_mark_shared(res->bo);

   vma_size = ALIGN_POT((res->cpu_offset & (page_size - 1)) + res->size,
                       page_size);

   ret = pvr_drm_vma_alloc(heap, vma_size, page_size, &res->vma);
   if (ret)
      goto err_bo;

   /* The kernel places the physical page offset itself and only adds the
    * intra-page offset, so capture the returned address instead of adding
    * the full physical offset a second time.
    */
   ret = pvr_drm_vma_map(res->vma, res->bo, res->cpu_offset, res->size,
                         &res->dev_addr);
   if (ret)
      goto err_vma;

   if (screen->ro) {
      /* Give renderonly a handle in the display fd. Importing a
       * non-displayable buffer is allowed to fail.
       */
      res->scanout =
         renderonly_create_gpu_import_for_resource(&res->base, screen->ro, NULL);
   }

   return &res->base;

err_vma:
   pvr_drm_vma_free(res->vma);
   res->vma = NULL;

err_bo:
   pvr_drm_bo_unref(res->bo);
   res->bo = NULL;

err_free:
   FREE(res);
   return NULL;
}

static bool
powervr_resource_get_handle(struct pipe_screen *pscreen,
                            struct pipe_context *pctx,
                            struct pipe_resource *pres,
                            struct winsys_handle *handle,
                            UNUSED unsigned usage)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct powervr_resource *res = powervr_resource(pres);
   int fd;

   if (p_atomic_read(&screen->submit_unproven))
      return false;

   if (handle->type == WINSYS_HANDLE_TYPE_KMS && screen->ro)
      return renderonly_get_handle(res->scanout, handle);

   if (handle->type != WINSYS_HANDLE_TYPE_FD)
      return false;

   /* A public handle may be observed outside this process. Publish the
    * accepted writer completions first; without a context only work that was
    * already submitted can be published (the caller must submit a recording
    * batch before handing the handle out).
    */
   simple_mtx_lock(&screen->writer_lock);
   pvr_drm_bo_mark_shared(res->bo);
   simple_mtx_unlock(&screen->writer_lock);

   if (pctx) {
      struct powervr_context *ctx = powervr_context(pctx);

      if (ctx->recording &&
          !powervr_context_flush(ctx, NULL, 0))
         return false;
   }

   if (!powervr_publish_bo_writers(screen, res->bo))
      return false;

   if (pvr_drm_bo_export(res->bo, &fd))
      return false;

   handle->handle = fd;
   handle->stride = powervr_layout_pitch(&res->layout, 0);
   handle->offset = res->cpu_offset;
   handle->modifier = res->modifier;

   return true;
}

static bool
powervr_resource_get_param(UNUSED struct pipe_screen *pscreen,
                           UNUSED struct pipe_context *pctx,
                           struct pipe_resource *pres,
                           unsigned plane, unsigned layer, unsigned level,
                           enum pipe_resource_param param,
                           UNUSED unsigned usage, uint64_t *value)
{
   struct powervr_resource *res = powervr_resource(pres);

   if (plane != 0 || layer != 0 || level > pres->last_level ||
       level >= res->layout.levels)
      return false;

   switch (param) {
   case PIPE_RESOURCE_PARAM_STRIDE:
      *value = powervr_layout_pitch(&res->layout, level);
      return true;

   case PIPE_RESOURCE_PARAM_OFFSET:
      if (res->layout.level[level].offset > UINT64_MAX - res->cpu_offset)
         return false;
      *value = res->cpu_offset + res->layout.level[level].offset;
      return true;

   case PIPE_RESOURCE_PARAM_MODIFIER:
      *value = res->modifier;
      return true;

   case PIPE_RESOURCE_PARAM_NPLANES:
      *value = 1;
      return true;

   default:
      return false;
   }
}

void
powervr_resource_screen_init(struct pipe_screen *pscreen)
{
   pscreen->resource_create = powervr_resource_create;
   pscreen->resource_create_with_modifiers =
      powervr_resource_create_with_modifiers;
   pscreen->resource_destroy = powervr_resource_destroy;
   pscreen->resource_from_handle = powervr_resource_from_handle;
   pscreen->resource_get_handle = powervr_resource_get_handle;
   pscreen->resource_get_param = powervr_resource_get_param;
}
