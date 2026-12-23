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

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_device_info.h"
#include "pvr_drm.h"
#include "pvr_drm_bo.h"
#include "pvr_drm_job_compute.h"
#include "pvr_drm_job_null.h"
#include "pvr_drm_job_render.h"
#include "pvr_drm_job_transfer.h"
#include "pvr_drm_public.h"
#include "pvr_macros.h"
#include "pvr_winsys.h"
#include "pvr_winsys_helper.h"
#include "vk_alloc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"
#include "winsys/pvr_drm.h"

/*
 * Bridge the Vulkan allocation callbacks to the frontend allocator expected by
 * the shared DRM backend. The allocation scope values are kept in sync
 * between both enumerations, so no translation is required.
 */
static void *
pvr_drm_alloc_cb(void *cookie, size_t size, size_t align, unsigned scope)
{
   const VkAllocationCallbacks *alloc = cookie;

   if (!alloc)
      alloc = vk_default_allocator();

   return vk_alloc(alloc, size, align, (VkSystemAllocationScope)scope);
}

static void pvr_drm_free_cb(void *cookie, void *ptr)
{
   const VkAllocationCallbacks *alloc = cookie;

   if (!alloc)
      alloc = vk_default_allocator();

   vk_free(alloc, ptr);
}

static VkResult pvr_drm_winsys_result(const int ret)
{
   switch (ret) {
   case 0:
      return VK_SUCCESS;
   case -ENODEV:
   case -EPROTO:
      return vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
   case -ENOMEM:
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
   case -ENOSPC:
      return vk_error(NULL, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   default:
      return vk_error(NULL, VK_ERROR_INITIALIZATION_FAILED);
   }
}

static void pvr_drm_winsys_heap_init(struct pvr_drm_winsys *const drm_ws,
                                     struct pvr_drm_winsys_heap *const heap,
                                     enum drm_pvr_heap_id heap_id)
{
   struct pvr_drm_heap *drm_heap = pvr_drm_heap(drm_ws->drm, heap_id);

   heap->drm = drm_heap;

   heap->base.ws = &drm_ws->base;
   heap->base.base_addr = pvr_drm_heap_base_addr(drm_heap);
   heap->base.static_data_carveout_addr = heap->base.base_addr;
   heap->base.size = pvr_drm_heap_size(drm_heap);
   heap->base.static_data_carveout_size =
      pvr_drm_heap_static_data_carveout_size(drm_heap);
   heap->base.page_size = pvr_drm_heap_page_size(drm_heap);
   heap->base.log2_page_size = pvr_drm_heap_log2_page_size(drm_heap);

   const struct pvr_drm_static_data_offsets *offsets =
      pvr_drm_heap_static_data(drm_heap);

   heap->base.static_data_offsets = (struct pvr_winsys_static_data_offsets) {
      .eot = offsets->eot,
      .fence = offsets->fence,
      .vdm_sync = offsets->vdm_sync,
      .yuv_csc = offsets->yuv_csc,
   };
}

static void pvr_drm_winsys_heaps_init(struct pvr_drm_winsys *const drm_ws)
{
   pvr_drm_winsys_heap_init(drm_ws,
                            &drm_ws->general_heap,
                            DRM_PVR_HEAP_GENERAL);
   pvr_drm_winsys_heap_init(drm_ws,
                            &drm_ws->pds_heap,
                            DRM_PVR_HEAP_PDS_CODE_DATA);
   pvr_drm_winsys_heap_init(drm_ws,
                            &drm_ws->usc_heap,
                            DRM_PVR_HEAP_USC_CODE);
   pvr_drm_winsys_heap_init(drm_ws,
                            &drm_ws->vis_test_heap,
                            DRM_PVR_HEAP_VIS_TEST);
   pvr_drm_winsys_heap_init(drm_ws,
                            &drm_ws->transfer_frag_heap,
                            DRM_PVR_HEAP_TRANSFER_FRAG);

   drm_ws->rgn_hdr_heap_present = pvr_drm_heap_base_addr(
                                     pvr_drm_heap(drm_ws->drm,
                                                  DRM_PVR_HEAP_RGNHDR))
                                     .addr;

   if (drm_ws->rgn_hdr_heap_present)
      pvr_drm_winsys_heap_init(drm_ws,
                               &drm_ws->rgn_hdr_heap,
                               DRM_PVR_HEAP_RGNHDR);
}

static void pvr_drm_winsys_destroy(struct pvr_winsys *ws)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(ws);

   pvr_drm_close(drm_ws->drm);

   u_rwlock_destroy(&drm_ws->dmabuf_bo_lock);

   vk_free(ws->alloc, drm_ws);
}

static VkResult
pvr_drm_winsys_device_info_init(struct pvr_winsys *ws,
                                struct pvr_device_info *const dev_info,
                                struct pvr_device_runtime_info *const runtime_info)
{
   struct pvr_drm_winsys *const drm_ws = to_pvr_drm_winsys(ws);
   int ret;

   ret = pvr_drm_device_info_init(drm_ws->drm);
   if (ret)
      return pvr_drm_winsys_result(ret);

   *dev_info = *pvr_drm_info(drm_ws->drm);
   *runtime_info = *pvr_drm_runtime(drm_ws->drm);

   return VK_SUCCESS;
}

static void pvr_drm_winsys_get_heaps_info(struct pvr_winsys *ws,
                                          struct pvr_winsys_heaps *heaps)
{
   struct pvr_drm_winsys *drm_ws = to_pvr_drm_winsys(ws);

   heaps->general_heap = &drm_ws->general_heap.base;
   heaps->pds_heap = &drm_ws->pds_heap.base;
   heaps->transfer_frag_heap = &drm_ws->transfer_frag_heap.base;
   heaps->usc_heap = &drm_ws->usc_heap.base;
   heaps->vis_test_heap = &drm_ws->vis_test_heap.base;

   if (drm_ws->rgn_hdr_heap_present)
      heaps->rgn_hdr_heap = &drm_ws->rgn_hdr_heap.base;
   else
      heaps->rgn_hdr_heap = &drm_ws->general_heap.base;
}

static const struct pvr_winsys_ops drm_winsys_ops = {
   .destroy = pvr_drm_winsys_destroy,
   .device_info_init = pvr_drm_winsys_device_info_init,
   .get_heaps_info = pvr_drm_winsys_get_heaps_info,
   .buffer_create = pvr_drm_winsys_buffer_create,
   .buffer_create_from_fd = pvr_drm_winsys_buffer_create_from_fd,
   .buffer_destroy = pvr_drm_winsys_buffer_destroy,
   .buffer_get_fd = pvr_drm_winsys_buffer_get_fd,
   .buffer_map = pvr_drm_winsys_buffer_map,
   .buffer_unmap = pvr_drm_winsys_buffer_unmap,
   .heap_alloc = pvr_drm_winsys_heap_alloc,
   .heap_free = pvr_drm_winsys_heap_free,
   .vma_map = pvr_drm_winsys_vma_map,
   .vma_unmap = pvr_drm_winsys_vma_unmap,
   .free_list_create = pvr_drm_winsys_free_list_create,
   .free_list_destroy = pvr_drm_winsys_free_list_destroy,
   .render_target_dataset_create = pvr_drm_render_target_dataset_create,
   .render_target_dataset_destroy = pvr_drm_render_target_dataset_destroy,
   .render_ctx_create = pvr_drm_winsys_render_ctx_create,
   .render_ctx_destroy = pvr_drm_winsys_render_ctx_destroy,
   .render_submit = pvr_drm_winsys_render_submit,
   .compute_ctx_create = pvr_drm_winsys_compute_ctx_create,
   .compute_ctx_destroy = pvr_drm_winsys_compute_ctx_destroy,
   .compute_submit = pvr_drm_winsys_compute_submit,
   .transfer_ctx_create = pvr_drm_winsys_transfer_ctx_create,
   .transfer_ctx_destroy = pvr_drm_winsys_transfer_ctx_destroy,
   .transfer_submit = pvr_drm_winsys_transfer_submit,
   .null_job_submit = pvr_drm_winsys_null_job_submit,
};

VkResult pvr_drm_winsys_create(const int render_fd,
                               const int display_fd,
                               UNUSED drmVersionPtr version,
                               const VkAllocationCallbacks *alloc,
                               VkSystemAllocationScope alloc_scope,
                               struct pvr_winsys **const ws_out)
{
   struct pvr_drm_alloc drm_alloc = {
      .cookie = (void *)alloc,
      .alloc = pvr_drm_alloc_cb,
      .free = pvr_drm_free_cb,
   };
   struct pvr_drm_winsys *drm_ws;
   const struct pvr_device_info *dev_info;
   VkResult result;
   int ret;

   drm_ws = vk_zalloc(alloc, sizeof(*drm_ws), 8, alloc_scope);
   if (!drm_ws)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   drm_ws->base.render_fd = render_fd;
   drm_ws->base.display_fd = display_fd;
   drm_ws->base.alloc = alloc;
   drm_ws->base.alloc_scope = alloc_scope;
   drm_ws->base.ops = &drm_winsys_ops;

   os_get_page_size(&drm_ws->base.page_size);
   drm_ws->base.log2_page_size = util_logbase2(drm_ws->base.page_size);

   drm_ws->base.syncobj_type = vk_drm_syncobj_get_type(render_fd);
   drm_ws->base.sync_types[0] = &drm_ws->base.syncobj_type;
   drm_ws->base.sync_types[1] = NULL;

   ret = u_rwlock_init(&drm_ws->dmabuf_bo_lock);
   if (ret) {
      result = vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_free_drm_ws;
   }

   ret = pvr_drm_open_borrowed_fd(render_fd, alloc_scope, &drm_alloc,
                                  &drm_ws->drm);
   if (ret) {
      result = pvr_drm_winsys_result(ret);
      goto err_destroy_dmabuf_bo_lock;
   }

   dev_info = pvr_drm_info(drm_ws->drm);
   drm_ws->base.features.supports_async_submit_boundary =
      pvr_get_packed_bvnc(dev_info) == PVR_BVNC_PACK(22, 87, 104, 18);

   pvr_drm_winsys_heaps_init(drm_ws);

   result = pvr_winsys_helper_fill_drm_static_memory(drm_ws->drm, dev_info);
   if (result != VK_SUCCESS)
      goto err_close_drm;

   *ws_out = &drm_ws->base;

   return VK_SUCCESS;

err_close_drm:
   pvr_drm_close(drm_ws->drm);

err_destroy_dmabuf_bo_lock:
   u_rwlock_destroy(&drm_ws->dmabuf_bo_lock);

err_free_drm_ws:
   vk_free(alloc, drm_ws);

   return result;
}
