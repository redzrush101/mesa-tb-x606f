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
#include <fcntl.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_bo.h"
#include "pvr_macros.h"
#include "pvr_winsys_helper.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "vk_alloc.h"
#include "vk_log.h"
#include "winsys/pvr_drm.h"

static void pvr_drm_buffer_acquire(struct pvr_drm_winsys_bo *const bo)
{
   p_atomic_inc(&bo->ref_count);
}

static void pvr_drm_buffer_release(struct pvr_drm_winsys_bo *const bo,
                                   bool unref)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(bo->base.ws);
   const VkAllocationCallbacks *const alloc = bo->base.ws->alloc;
   struct pvr_drm_bo *const drm_bo = bo->drm;

   u_rwlock_rdlock(&drm_ws->dmabuf_bo_lock);

   if (p_atomic_dec_return(&bo->ref_count) == 0) {
      /* The frontend record is shared between all Vulkan objects importing
       * the same GEM handle, so clear the attachment before freeing it.
       */
      pvr_drm_bo_set_frontend(drm_bo, NULL);

      vk_free(alloc, bo);
   }

   if (unref)
      pvr_drm_bo_unref(drm_bo);

   u_rwlock_rdunlock(&drm_ws->dmabuf_bo_lock);
}

static uint64_t pvr_drm_get_alloc_flags(uint32_t ws_flags)
{
   uint64_t drm_flags = 0U;

   if (ws_flags & PVR_WINSYS_BO_FLAG_GPU_UNCACHED)
      drm_flags |= DRM_PVR_BO_BYPASS_DEVICE_CACHE;

   if (ws_flags & PVR_WINSYS_BO_FLAG_PM_FW_PROTECT)
      drm_flags |= DRM_PVR_BO_PM_FW_PROTECT;

   if (ws_flags & PVR_WINSYS_BO_FLAG_CPU_ACCESS)
      drm_flags |= DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS;

   return drm_flags;
}

static VkResult pvr_drm_winsys_bo_attach(struct pvr_drm_winsys *const drm_ws,
                                        struct pvr_drm_bo *const drm_bo,
                                        uint64_t size,
                                        bool is_imported,
                                        struct pvr_winsys_bo **const bo_out)
{
   struct pvr_drm_winsys_bo *bo = pvr_drm_bo_frontend(drm_bo);

   if (!bo) {
      bo = vk_zalloc(drm_ws->base.alloc,
                     sizeof(*bo),
                     8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (!bo) {
         pvr_drm_bo_unref(drm_bo);
         return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      bo->drm = drm_bo;
      bo->base.ws = &drm_ws->base;
      bo->base.size = size;
      bo->base.is_imported = is_imported;

      p_atomic_set(&bo->ref_count, 1);

      pvr_drm_bo_set_frontend(drm_bo, bo);
   } else {
      pvr_drm_buffer_acquire(bo);
   }

   *bo_out = &bo->base;

   return VK_SUCCESS;
}

static VkResult
pvr_drm_display_buffer_create(struct pvr_drm_winsys *const drm_ws,
                              uint64_t size,
                              struct pvr_winsys_bo **const bo_out)
{
   uint32_t handle;
   VkResult result;
   int ret;
   int fd;

   result =
      pvr_winsys_helper_display_buffer_create(&drm_ws->base, size, &handle);
   if (result != VK_SUCCESS)
      return result;

   ret = drmPrimeHandleToFD(drm_ws->base.display_fd,
                            handle,
                            DRM_CLOEXEC | DRM_RDWR,
                            &fd);
   pvr_winsys_helper_display_buffer_destroy(&drm_ws->base, handle);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = pvr_drm_winsys_buffer_create_from_fd(&drm_ws->base, fd, bo_out);
   close(fd);
   if (result != VK_SUCCESS)
      return result;

   assert((*bo_out)->size >= size);

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_buffer_create(struct pvr_winsys *ws,
                                      uint64_t size,
                                      uint64_t alignment,
                                      enum pvr_winsys_bo_type type,
                                      uint32_t ws_flags,
                                      struct pvr_winsys_bo **const bo_out)
{
   const uint64_t drm_flags = pvr_drm_get_alloc_flags(ws_flags);
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_bo *drm_bo;
   int ret;

   assert(util_is_power_of_two_nonzero64(alignment));
   size = ALIGN_POT(size, alignment);
   size = ALIGN_POT(size, ws->page_size);

   if (type == PVR_WINSYS_BO_TYPE_DISPLAY)
      return pvr_drm_display_buffer_create(drm_ws, size, bo_out);

   ret = pvr_drm_bo_create(drm_ws->drm, size, alignment, drm_flags, &drm_bo);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   return pvr_drm_winsys_bo_attach(drm_ws, drm_bo, size, false, bo_out);
}

VkResult
pvr_drm_winsys_buffer_create_from_fd(struct pvr_winsys *ws,
                                     int fd,
                                     struct pvr_winsys_bo **const bo_out)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);
   struct pvr_drm_bo *drm_bo;
   VkResult result;
   off_t size;
   int ret;

   size = lseek(fd, 0, SEEK_END);
   if (size == (off_t)-1)
      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   u_rwlock_wrlock(&drm_ws->dmabuf_bo_lock);

   ret = pvr_drm_bo_import(drm_ws->drm, fd, &drm_bo);
   if (ret) {
      u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

      return vk_error(NULL, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   result =
      pvr_drm_winsys_bo_attach(drm_ws, drm_bo, (uint64_t)size, true, bo_out);

   u_rwlock_wrunlock(&drm_ws->dmabuf_bo_lock);

   return result;
}

void pvr_drm_winsys_buffer_destroy(struct pvr_winsys_bo *bo)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);

   pvr_drm_buffer_release(drm_bo, true);
}

VkResult pvr_drm_winsys_buffer_get_fd(struct pvr_winsys_bo *bo,
                                      int *const fd_out)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   int ret;

   ret = pvr_drm_bo_export(drm_bo->drm, fd_out);
   if (ret)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_buffer_map(struct pvr_winsys_bo *bo, void *addr)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   void *map;
   int ret;

   /* The frontend serializes mapping per memory object; a live mapping is a
    * caller error, reported instead of asserted away in release builds.
    */
   if (bo->map)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   ret = pvr_drm_bo_map(drm_bo->drm, addr, &map);
   if (ret)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   pvr_drm_buffer_acquire(drm_bo);

   bo->map = map;

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_buffer_unmap(struct pvr_winsys_bo *bo, bool reserve)
{
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   int ret;

   if (!bo->map)
      return VK_SUCCESS;

   ret = pvr_drm_bo_unmap(drm_bo->drm, reserve);
   if (ret) {
      /* Keep bo->map and the frontend mapping reference: the kernel mapping
       * is still owned and may be retried.
       */
      return vk_error(NULL, VK_ERROR_UNKNOWN);
   }

   bo->map = NULL;

   pvr_drm_buffer_release(drm_bo, false);

   return VK_SUCCESS;
}

VkResult pvr_drm_winsys_heap_alloc(struct pvr_winsys_heap *heap,
                                   uint64_t size,
                                   uint64_t alignment,
                                   struct pvr_winsys_vma **const vma_out)
{
   struct pvr_drm_winsys_heap *drm_heap = to_pvr_drm_winsys_heap(heap);
   struct pvr_drm_winsys_vma *drm_vma;
   int ret;

   drm_vma = vk_alloc(heap->ws->alloc,
                     sizeof(*drm_vma),
                     8,
                     VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!drm_vma)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   ret = pvr_drm_vma_alloc(drm_heap->drm, size, alignment, &drm_vma->drm);
   if (ret) {
      vk_free(heap->ws->alloc, drm_vma);

      if (ret == -ENOMEM)
         return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   drm_vma->base.heap = heap;
   drm_vma->base.dev_addr = pvr_drm_vma_addr(drm_vma->drm);
   drm_vma->base.size = pvr_drm_vma_size(drm_vma->drm);
   drm_vma->base.bo = NULL;
   drm_vma->base.bo_offset = 0;
   drm_vma->base.mapped_size = 0;

   *vma_out = &drm_vma->base;

   return VK_SUCCESS;
}

void pvr_drm_winsys_heap_free(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys_vma *drm_vma = to_pvr_drm_winsys_vma(vma);
   struct pvr_winsys *ws = vma->heap->ws;

   if (vma->bo) {
      struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(vma->bo);

      /* A failed unmap kept the frontend BO reference and wrapper metadata.
       * Consuming the VMA moves the shared mapping into the quarantine, then
       * releases exactly that retained reference and frees only the VK
       * wrapper.
       */
      pvr_drm_vma_free(drm_vma->drm);
      pvr_drm_buffer_release(drm_bo, false);

      vma->bo = NULL;
      vma->bo_offset = 0;
      vma->mapped_size = 0;
   } else {
      pvr_drm_vma_free(drm_vma->drm);
   }

   vk_free(ws->alloc, drm_vma);
}

VkResult pvr_drm_winsys_vma_map(struct pvr_winsys_vma *vma,
                                struct pvr_winsys_bo *bo,
                                uint64_t offset,
                                uint64_t size,
                                pvr_dev_addr_t *const dev_addr_out)
{
   struct pvr_drm_winsys_vma *drm_vma = to_pvr_drm_winsys_vma(vma);
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(bo);
   pvr_dev_addr_t dev_addr;
   int ret;

   ret = pvr_drm_vma_map(drm_vma->drm,
                         drm_bo->drm,
                         offset,
                         size,
                         dev_addr_out ? &dev_addr : NULL);
   if (ret)
      return vk_error(NULL, VK_ERROR_MEMORY_MAP_FAILED);

   pvr_drm_buffer_acquire(drm_bo);

   vma->bo = bo;
   vma->bo_offset = offset;
   /* The shared helper owns the page rounding; do not duplicate it here. */
   vma->mapped_size = pvr_drm_vma_mapped_size(drm_vma->drm);

   if (dev_addr_out)
      *dev_addr_out = dev_addr;

   return VK_SUCCESS;
}

void pvr_drm_winsys_vma_unmap(struct pvr_winsys_vma *vma)
{
   struct pvr_drm_winsys_vma *drm_vma = to_pvr_drm_winsys_vma(vma);
   struct pvr_drm_winsys_bo *drm_bo = to_pvr_drm_winsys_bo(vma->bo);

   if (pvr_drm_vma_unmap(drm_vma->drm)) {
      /* Retain the wrapper BO/ref and map metadata for a retry or for
       * heap_free to consume into the quarantine.
       */
      return;
   }

   pvr_drm_buffer_release(drm_bo, false);

   vma->bo = NULL;
   vma->bo_offset = 0;
   vma->mapped_size = 0;
}
