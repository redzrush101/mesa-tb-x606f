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
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "winsys/pvr_drm.h"

#include "powervr_screen.h"
#include "powervr_resource.h"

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
   const bool needs_twiddle =
      sampled && (templat->target != PIPE_TEXTURE_2D ||
                  templat->last_level > 0 || templat->depth0 > 1 ||
                  templat->array_size > 1 ||
                  util_format_is_compressed(templat->format));
   const bool twiddled = needs_twiddle;

   if (templat->target == PIPE_BUFFER) {
      res->level[0].offset = 0;
      res->level[0].pitch = templat->width0;
      res->level[0].layer_stride = templat->width0;
      *size = MAX2(templat->width0, 1);
      return true;
   }

   if (templat->width0 == 0 || templat->height0 == 0)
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

   powervr_layout_init(&res->layout,
                       templat->format,
                       templat->width0,
                       templat->height0,
                       templat->depth0,
                       templat->array_size,
                       templat->last_level,
                       twiddled,
                       page_size,
                       templat->nr_samples);

   /* ZLS works on 32x32 pixel tiles, so depth/stencil storage must cover a
    * 32-pixel aligned extent even when the surface is smaller.
    */
   if (!twiddled && util_format_is_depth_or_stencil(templat->format)) {
      const unsigned block_bytes = util_format_get_blocksize(templat->format);
      const unsigned pitch =
         align(util_format_get_stride(templat->format, templat->width0),
               MAX2(64u, 32u * block_bytes));
      const unsigned height = align(templat->height0, 32);
      /* Multisample Z/S storage carries one plane per sample: the padded
       * layer and the total byte size must include the sample multiplier,
       * matching powervr_layout_init(). The ZLS metadata is sized from this
       * same validated extent.
       */
      const unsigned samples = MAX2(templat->nr_samples, 1);

      res->layout.level[0].pitch = pitch;
      res->layout.level[0].height = height;
      res->layout.layer_stride = (uint64_t)pitch * height * samples;
      res->layout.total_size = res->layout.layer_stride;
   }

   *size = MAX2(res->layout.total_size, 1);

   for (unsigned level = 0; level <= templat->last_level; level++) {
      const struct powervr_mip_level *mip = &res->layout.level[level];

      res->level[level].offset = mip->offset;
      res->level[level].pitch =
         mip->pitch ? mip->pitch : mip->width * res->layout.block_bytes;
      res->level[level].layer_stride = res->layout.layer_stride;
   }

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

static struct pipe_resource *
powervr_resource_create(struct pipe_screen *pscreen,
                        const struct pipe_resource *templat)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct pvr_drm_heap *heap;
   struct powervr_resource *res;
   uint64_t size;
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

      scanout_templat.screen = pscreen;
      res->scanout = renderonly_scanout_for_resource(&scanout_templat,
                                                     screen->ro, &handle);
      if (!res->scanout)
         goto err_free;

      if (handle.type != WINSYS_HANDLE_TYPE_FD ||
          handle.stride < util_format_get_stride(templat->format,
                                                templat->width0)) {
         if (handle.type == WINSYS_HANDLE_TYPE_FD)
            close(handle.handle);
         goto err_scanout;
      }

      ret = pvr_drm_bo_import(screen->drm, handle.handle, &res->bo);
      close(handle.handle);
      if (ret)
         goto err_scanout;

      res->level[0].pitch = handle.stride;
      res->level[0].layer_stride = (uint64_t)handle.stride * templat->height0;
      size = res->level[0].layer_stride;
   } else {
      ret = pvr_drm_bo_create(screen->drm, size, page_size,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              &res->bo);
      if (ret)
         goto err_free;
   }

   res->size = size;

   ret = pvr_drm_vma_alloc(heap, size, page_size, &res->vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(res->vma, res->bo, 0, size, &res->dev_addr);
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
   uint64_t modifier, size;
   uint32_t page_size;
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

   modifier = handle->modifier == DRM_FORMAT_MOD_INVALID
                 ? DRM_FORMAT_MOD_LINEAR
                 : handle->modifier;
   if (modifier != DRM_FORMAT_MOD_LINEAR)
      return NULL;

   if (handle->stride < util_format_get_stride(templat->format,
                                              templat->width0) ||
       handle->stride % 4)
      return NULL;

   /* Direct PBE stores need an even pixel pitch and a 4-byte aligned
    * surface address.
    */
   if (templat->bind & PIPE_BIND_RENDER_TARGET) {
      if (handle->stride % (2 * util_format_get_blocksize(templat->format)) ||
          (handle->offset % 4))
         return NULL;
   }

   res = CALLOC_STRUCT(powervr_resource);
   if (!res)
      return NULL;

   res->base = *templat;
   res->base.screen = pscreen;
   pipe_reference_init(&res->base.reference, 1);
   res->modifier = modifier;
   res->is_imported = true;

   res->level[0].offset = handle->offset;
   res->level[0].pitch = handle->stride;
   res->level[0].layer_stride = (uint64_t)handle->stride * templat->height0;
   res->cpu_offset = handle->offset;
   size = res->level[0].layer_stride;

   ret = pvr_drm_bo_import(screen->drm, handle->handle, &res->bo);
   if (ret)
      goto err_free;

   heap = pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   page_size = pvr_drm_heap_page_size(heap);

   powervr_layout_init(&res->layout, templat->format, templat->width0,
                       templat->height0, 1, 1, 0, false, page_size, templat->nr_samples);
   res->layout.level[0].pitch = handle->stride;
   res->layout.layer_stride = res->level[0].layer_stride;
   res->layout.total_size = res->level[0].layer_stride;

   ret = pvr_drm_vma_alloc(heap, handle->offset + size, page_size, &res->vma);
   if (ret)
      goto err_bo;

   /* The kernel places the physical page offset itself and only adds the
    * intra-page offset, so capture the returned address instead of adding
    * the full physical offset a second time.
    */
   ret = pvr_drm_vma_map(res->vma, res->bo, handle->offset, size,
                         &res->dev_addr);
   if (ret)
      goto err_vma;

   res->size = size;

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
                            UNUSED struct pipe_context *pctx,
                            struct pipe_resource *pres,
                            struct winsys_handle *handle,
                            UNUSED unsigned usage)
{
   struct powervr_screen *screen = powervr_screen(pscreen);
   struct powervr_resource *res = powervr_resource(pres);
   int fd;

   if (handle->type == WINSYS_HANDLE_TYPE_KMS && screen->ro)
      return renderonly_get_handle(res->scanout, handle);

   if (handle->type != WINSYS_HANDLE_TYPE_FD)
      return false;

   if (pvr_drm_bo_export(res->bo, &fd))
      return false;

   handle->handle = fd;
   handle->stride = res->level[0].pitch;
   handle->offset = res->level[0].offset;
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

   if (plane != 0 || layer != 0 || level > pres->last_level)
      return false;

   switch (param) {
   case PIPE_RESOURCE_PARAM_STRIDE:
      *value = res->level[level].pitch;
      return true;

   case PIPE_RESOURCE_PARAM_OFFSET:
      *value = res->level[level].offset;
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
