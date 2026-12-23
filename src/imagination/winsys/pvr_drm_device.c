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
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "hwdef/rogue_hw_defs.h"
#include "pvr_device_info.h"
#include "pvr_drm.h"
#include "pvr_drm_private.h"
#include "pvr_types.h"
#include "util/bitscan.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/u_atomic.h"

static void pvr_drm_heap_finish(struct pvr_drm_heap *const heap)
{
   if (p_atomic_read(&heap->ref_count) != 0) {
      mesa_loge("Heap %u in use, can't deinit", heap->id);
      return;
   }

   pthread_mutex_destroy(&heap->lock);
   util_vma_heap_finish(&heap->vma_heap);
}

static void pvr_drm_finish_heaps(struct pvr_drm *const drm)
{
   if (drm->rgn_hdr_heap_present)
      pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_RGNHDR]);

   pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_TRANSFER_FRAG]);
   pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_VIS_TEST]);
   pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_USC_CODE]);
   pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_PDS_CODE_DATA]);
   pvr_drm_heap_finish(&drm->heaps[DRM_PVR_HEAP_GENERAL]);
}

int pvr_drm_fd(const struct pvr_drm *const drm)
{
   return drm->render_fd;
}

const struct pvr_device_info *
pvr_drm_info(const struct pvr_drm *const drm)
{
   return &drm->info;
}

const struct pvr_device_runtime_info *
pvr_drm_runtime(const struct pvr_drm *const drm)
{
   return &drm->runtime;
}

struct pvr_drm_heap *pvr_drm_heap(struct pvr_drm *const drm,
                                  enum drm_pvr_heap_id heap_id)
{
   assert(heap_id < DRM_PVR_HEAP_COUNT);

   return &drm->heaps[heap_id];
}

pvr_dev_addr_t pvr_drm_heap_base_addr(const struct pvr_drm_heap *const heap)
{
   return heap->base_addr;
}

uint64_t pvr_drm_heap_size(const struct pvr_drm_heap *const heap)
{
   return heap->size;
}

uint64_t
pvr_drm_heap_static_data_carveout_size(const struct pvr_drm_heap *const heap)
{
   return heap->static_data_carveout_size;
}

uint32_t pvr_drm_heap_page_size(const struct pvr_drm_heap *const heap)
{
   return heap->page_size;
}

uint32_t pvr_drm_heap_log2_page_size(const struct pvr_drm_heap *const heap)
{
   return heap->log2_page_size;
}

const struct pvr_drm_static_data_offsets *
pvr_drm_heap_static_data(const struct pvr_drm_heap *const heap)
{
   return &heap->static_data_offsets;
}

/**
 * Linear search a uint32_t array for a value.
 *
 * \param array Pointer to array start.
 * \param len   Number of uint32_t terms to compare.
 * \param val   The value to search for.
 * \return
 *  * true if val is found, or
 *  * false.
 */
static bool
pvr_u32_in_array(const uint32_t *array, const size_t len, const uint32_t val)
{
   for (int i = 0; i < len; i++) {
      if (array[i] == val)
         return true;
   }

   return false;
}

static int pvr_drm_get_fw_info(struct pvr_drm *const drm)
{
   /* Default to oldest firmware version when FW info dev query is unsupported. */
   struct drm_pvr_dev_query_fw_info query_fw_info = {
      .major_version = 1,
      .minor_version = 0,
   };

   int ret = 0;

   if (drm->drm_version >= PVR_DRM_VERSION_PACK(1, 1, 0)) {
      struct drm_pvr_ioctl_dev_query_args args = {
         .type = DRM_PVR_DEV_QUERY_FW_INFO_GET,
         .size = sizeof(query_fw_info),
         .pointer = (__u64)&query_fw_info
      };

      ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
      if (ret)
         return ret;
   }

   assert(PVR_FW_VERSION_VALID(query_fw_info.major_version,
                               query_fw_info.minor_version));

   drm->runtime.fw_info.fw_version =
      PVR_FW_VERSION_PACK(query_fw_info.major_version,
                          query_fw_info.minor_version);

   return ret;
}

static int pvr_drm_override_quirks(struct pvr_drm *const drm)
{
   struct drm_pvr_dev_query_quirks query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_QUIRKS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query,
   };

   /* clang-format off */
#define PVR_QUIRKS(x) \
   x(48545) \
   x(49927) \
   x(51764) \
   x(62269)
   /* clang-format on */

#define PVR_QUIRK_EXPAND_COMMA(number) number,

   const uint32_t supported_quirks[] = { PVR_QUIRKS(PVR_QUIRK_EXPAND_COMMA) };

#undef PVR_QUIRK_EXPAND_COMMA

   int ret;

   /* Get the length and allocate enough for it */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out;

   /* It's possible there are no quirks, so we can skip the rest. */
   if (!query.count) {
      ret = 0;
      goto out;
   }

   query.quirks = (__u64)pvr_drm_zalloc(drm,
                                       sizeof(uint32_t) * query.count,
                                       PVR_DRM_ALLOC_SCOPE_COMMAND);
   if (!query.quirks) {
      ret = -ENOMEM;
      goto out;
   }

   /* Get the data */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out_free_quirks;

#define PVR_QUIRK_EXPAND_SET(number)  \
   drm->info.quirks.has_brn##number = \
      pvr_u32_in_array((uint32_t *)query.quirks, query.count, number);

   /*
    * For each quirk, check that if it is a "must have" that it is set in
    * dev_info, then set the dev_info value to the one received from the kernel.
    */
   PVR_QUIRKS(PVR_QUIRK_EXPAND_SET);

#undef PVR_QUIRK_EXPAND_SET
#undef PVR_QUIRKS

   /* Check all musthave quirks are supported */
   for (int i = 0; i < query.musthave_count; i++) {
      if (!pvr_u32_in_array(supported_quirks,
                            ARRAY_SIZE(supported_quirks),
                            ((uint32_t *)query.quirks)[i])) {
         ret = -EPROTO;
         goto out_free_quirks;
      }
   }

   ret = 0;

out_free_quirks:
   pvr_drm_free(drm, (void *)query.quirks);

out:
   return ret;
}

static int pvr_drm_override_enhancements(struct pvr_drm *const drm)
{
   struct drm_pvr_dev_query_enhancements query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_ENHANCEMENTS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };

   int ret;

   /* Get the length and allocate enough for it */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out;

   /* It's possible there are no enhancements, so we can skip the rest. */
   if (!query.count) {
      ret = 0;
      goto out;
   }

   query.enhancements = (__u64)pvr_drm_zalloc(drm,
                                             sizeof(uint32_t) * query.count,
                                             PVR_DRM_ALLOC_SCOPE_COMMAND);
   if (!query.enhancements) {
      ret = -ENOMEM;
      goto out;
   }

   /* Get the data */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out_free_enhancements;

   /* clang-format off */
#define PVR_ENHANCEMENT_SET(number) \
   drm->info.enhancements.has_ern##number = \
      pvr_u32_in_array((uint32_t *)query.enhancements, query.count, number)
   /* clang-format on */

   PVR_ENHANCEMENT_SET(35421);

#undef PVR_ENHANCEMENT_SET

   ret = 0;

out_free_enhancements:
   pvr_drm_free(drm, (void *)query.enhancements);

out:
   return ret;
}

static void
pvr_drm_override_features(struct pvr_drm *const drm)
{
   /* GS RTA support requires support in the FW */
   const uint32_t fw_gs_rta_support_min_version = PVR_FW_VERSION_PACK(1, 1);

   if (PVR_HAS_FEATURE(&drm->info, gs_rta_support) &&
       drm->runtime.fw_info.fw_version < fw_gs_rta_support_min_version) {
      mesa_logw("Missing FW support for GS RTA support, feature disabled. "
                "Upgrade to a newer FW version. Min Required %d.%d",
                PVR_FW_VERSION_UNPACK_MAJOR(fw_gs_rta_support_min_version),
                PVR_FW_VERSION_UNPACK_MINOR(fw_gs_rta_support_min_version));
      drm->info.features.has_gs_rta_support = false;
   }
}

static int
pvr_drm_get_runtime_info(struct pvr_drm *const drm,
                         struct drm_pvr_dev_query_runtime_info *const value)
{
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_RUNTIME_INFO_GET,
      .size = sizeof(*value),
      .pointer = (__u64)value
   };

   return pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
}

static int
pvr_drm_get_gpu_info(struct pvr_drm *const drm,
                     struct drm_pvr_dev_query_gpu_info *const value)
{
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_GPU_INFO_GET,
      .size = sizeof(*value),
      .pointer = (__u64)value
   };

   return pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
}

/**
 * Queries the runtime information and applies the kernel quirks and
 * enhancements to the device information.
 *
 * The device information queried at open time is intentionally left without
 * the kernel-provided quirks so that early users (static memory setup) see the
 * same values as before.
 */
int pvr_drm_device_info_init(struct pvr_drm *const drm)
{
   struct drm_pvr_dev_query_runtime_info kmd_runtime_info = { 0 };
   struct drm_pvr_dev_query_gpu_info gpu_info = { 0 };
   int ret;

   ret = pvr_device_info_init(&drm->info, drm->bvnc);
   if (ret)
      return -ENODEV;

   ret = pvr_drm_override_quirks(drm);
   if (ret)
      return ret;

   ret = pvr_drm_override_enhancements(drm);
   if (ret)
      return ret;

   ret = pvr_drm_get_fw_info(drm);
   if (ret)
      return ret;

   pvr_drm_override_features(drm);

   /* TODO: When kernel support is added, fetch the actual core count. */
   if (PVR_HAS_FEATURE(&drm->info, gpu_multicore_support))
      pvr_drm_finishme("Core count fetching is unimplemented. Setting 1 for now.");
   drm->runtime.core_count = 1;

   ret = pvr_drm_get_gpu_info(drm, &gpu_info);
   if (ret)
      return ret;

   drm->runtime.num_phantoms = gpu_info.num_phantoms;

   ret = pvr_drm_get_runtime_info(drm, &kmd_runtime_info);
   if (ret)
      return ret;

   drm->runtime.min_free_list_size =
      kmd_runtime_info.free_list_min_pages << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   drm->runtime.max_free_list_size =
      kmd_runtime_info.free_list_max_pages << ROGUE_BIF_PM_PHYSICAL_PAGE_SHIFT;
   drm->runtime.reserved_shared_size =
      kmd_runtime_info.common_store_alloc_region_size;
   drm->runtime.total_reserved_partition_size =
      kmd_runtime_info.common_store_partition_space_size;
   drm->runtime.max_coeffs = kmd_runtime_info.max_coeffs;
   drm->runtime.cdm_max_local_mem_size_regs =
      kmd_runtime_info.cdm_max_local_mem_size_regs;

   return 0;
}

struct pvr_static_data_area_description {
   struct pvr_drm_static_data_offsets offsets;
   size_t total_size;
};

static int pvr_drm_get_heap_static_data_descriptions(
   struct pvr_drm *const drm,
   struct pvr_static_data_area_description *const desc_out,
   const uint32_t pvr_heap_count)
{
   struct drm_pvr_dev_query_static_data_areas query = { 0 };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_STATIC_DATA_AREAS_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };
   struct drm_pvr_static_data_area *array;
   int ret;

   /* Get the array length */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out;

   array = pvr_drm_alloc(drm,
                        sizeof(*array) * query.static_data_areas.count,
                        PVR_DRM_ALLOC_SCOPE_COMMAND);
   if (!array) {
      ret = -ENOMEM;
      goto out;
   }

   PVR_DRM_VG(VALGRIND_MAKE_MEM_DEFINED(array,
                                       sizeof(*array) *
                                          query.static_data_areas.count));

   query.static_data_areas =
      (struct drm_pvr_obj_array)DRM_PVR_OBJ_ARRAY(query.static_data_areas.count,
                                                  array);

   /* Get the array */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      goto out_free_array;

   for (size_t i = 0; i < query.static_data_areas.count; i++) {
      /* Unknown heaps might cause a write outside the array bounds. */
      if (array[i].location_heap_id >= pvr_heap_count)
         continue;

      switch (array[i].area_usage) {
      case DRM_PVR_STATIC_DATA_AREA_EOT:
         desc_out[array[i].location_heap_id].offsets.eot = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_FENCE:
         desc_out[array[i].location_heap_id].offsets.fence = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_VDM_SYNC:
         desc_out[array[i].location_heap_id].offsets.vdm_sync = array[i].offset;
         break;

      case DRM_PVR_STATIC_DATA_AREA_YUV_CSC:
         desc_out[array[i].location_heap_id].offsets.yuv_csc = array[i].offset;
         break;

      default:
         mesa_logd("Unknown drm static area id. ID: %d.", array[i].area_usage);
         continue;
      }

      desc_out[array[i].location_heap_id].total_size += array[i].size;
   }

   ret = 0;

out_free_array:
   pvr_drm_free(drm, array);

out:
   return ret;
}

static int pvr_drm_setup_heaps(struct pvr_drm *const drm)
{
   struct pvr_drm_heap *const heaps[] = {
      [DRM_PVR_HEAP_GENERAL] = &drm->heaps[DRM_PVR_HEAP_GENERAL],
      [DRM_PVR_HEAP_PDS_CODE_DATA] = &drm->heaps[DRM_PVR_HEAP_PDS_CODE_DATA],
      [DRM_PVR_HEAP_USC_CODE] = &drm->heaps[DRM_PVR_HEAP_USC_CODE],
      [DRM_PVR_HEAP_RGNHDR] = &drm->heaps[DRM_PVR_HEAP_RGNHDR],
      [DRM_PVR_HEAP_VIS_TEST] = &drm->heaps[DRM_PVR_HEAP_VIS_TEST],
      [DRM_PVR_HEAP_TRANSFER_FRAG] = &drm->heaps[DRM_PVR_HEAP_TRANSFER_FRAG],
   };

/* PVR_HEAP_COUNT_MAX_SUPPORTED tracks the largest range that includes all
 * heap indices supported by this driver.
 *
 * PVR_HEAP_COUNT_MIN_REQUIRED tracks the largest range that includes only
 * heap indices strictly required by this driver.
 *
 * PVR_HEAP_COUNT_MAX_SUPPORTED and PVR_HEAP_COUNT_MIN_REQUIRED depend on
 * UM only and shouldn't be confused with optional heaps.
 * DRM_IOCTL_PVR_DEV_QUERY with DRM_PVR_DEV_QUERY_GPU_INFO_GET will always
 * return indices for optional heaps if they lie within a range requested
 * by UM with query.heaps.count.
 */
#define PVR_HEAP_COUNT_MAX_SUPPORTED (ARRAY_SIZE(heaps))
#define PVR_HEAP_COUNT_MIN_REQUIRED (DRM_PVR_HEAP_TRANSFER_FRAG + 1)

   struct pvr_static_data_area_description
      static_data_descriptions[PVR_HEAP_COUNT_MAX_SUPPORTED] = { 0 };
   struct drm_pvr_heap array[PVR_HEAP_COUNT_MAX_SUPPORTED] = { 0 };
   struct drm_pvr_dev_query_heap_info query = {
      .heaps = DRM_PVR_OBJ_ARRAY(ARRAY_SIZE(array), array),
   };
   struct drm_pvr_ioctl_dev_query_args args = {
      .type = DRM_PVR_DEV_QUERY_HEAP_INFO_GET,
      .size = sizeof(query),
      .pointer = (__u64)&query
   };
   int ret;
   int i = 0;

   static_assert(PVR_HEAP_COUNT_MAX_SUPPORTED <= DRM_PVR_HEAP_COUNT &&
                 PVR_HEAP_COUNT_MAX_SUPPORTED >= PVR_HEAP_COUNT_MIN_REQUIRED,
                 "Max supported heap count not in the expected range");
   static_assert(ARRAY_SIZE(array) == ARRAY_SIZE(static_data_descriptions),
                 "DRM heap array length must match static area array");
   static_assert(ARRAY_SIZE(array) == ARRAY_SIZE(heaps),
                 "DRM heap array length must match winsys heap array");

   /* Copy all heaps from the kernel into the array */
   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_DEV_QUERY, &args);
   if (ret)
      return ret;

   if (query.heaps.count < PVR_HEAP_COUNT_MIN_REQUIRED) {
      mesa_loge("Unsupported number of PVR DRM heaps");
      return -EINVAL;
   }
#undef PVR_HEAP_COUNT_MIN_REQUIRED

   /* The kernel should never return more heaps than requested. */
   if (query.heaps.count > PVR_HEAP_COUNT_MAX_SUPPORTED) {
      mesa_logw("Unexpected number of PVR DRM heaps");
      query.heaps.count = PVR_HEAP_COUNT_MAX_SUPPORTED;
   }
#undef PVR_HEAP_COUNT_MAX_SUPPORTED

   ret = pvr_drm_get_heap_static_data_descriptions(drm,
                                                  static_data_descriptions,
                                                  ARRAY_SIZE(static_data_descriptions));
   if (ret)
      return ret;

   for (; i < query.heaps.count; i++) {
      const bool present = array[i].size;
      const pvr_dev_addr_t base_addr = PVR_DEV_ADDR(array[i].base);
      const pvr_dev_addr_t vma_heap_begin_addr =
         PVR_DEV_ADDR_OFFSET(base_addr, static_data_descriptions[i].total_size);
      const uint64_t vma_heap_size =
         array[i].size - static_data_descriptions[i].total_size;

      /* Optional heaps */
      switch (i) {
      case DRM_PVR_HEAP_RGNHDR:
         drm->rgn_hdr_heap_present = present;
         if (!present)
            continue;
         break;
      default:
         break;
      }

      /* Required heaps */
      if (!present) {
         mesa_loge("Required heap not present: %d.", i);
         ret = -EINVAL;
         goto err_pvr_drm_heap_finish_all_heaps;
      }

      assert(base_addr.addr);
      assert(static_data_descriptions[i].total_size <= array[i].size);

      heaps[i]->id = i;
      heaps[i]->drm = drm;
      heaps[i]->base_addr = base_addr;
      heaps[i]->static_data_carveout_addr = base_addr;
      heaps[i]->size = array[i].size;
      heaps[i]->static_data_carveout_size =
         static_data_descriptions[i].total_size;
      heaps[i]->page_size = 1 << array[i].page_size_log2;
      heaps[i]->log2_page_size = array[i].page_size_log2;

      /* For now we don't support the heap page size being different from the
       * host page size.
       */
      assert(heaps[i]->page_size == drm->page_size);
      assert(heaps[i]->log2_page_size == drm->log2_page_size);

      heaps[i]->static_data_offsets = static_data_descriptions[i].offsets;

      util_vma_heap_init(&heaps[i]->vma_heap,
                         vma_heap_begin_addr.addr,
                         vma_heap_size);

      heaps[i]->vma_heap.alloc_high = false;

      /* It's expected that the heap destroy function to be the last thing that
       * is called, so we start the ref_count at 0.
       */
      p_atomic_set(&heaps[i]->ref_count, 0);

      if (pthread_mutex_init(&heaps[i]->lock, NULL)) {
         ret = -ENOMEM;
         goto err_pvr_drm_heap_finish_all_heaps;
      }
   }

   return 0;

err_pvr_drm_heap_finish_all_heaps:
   /* Undo from where we left off */
   while (--i >= 0) {
      /* Optional heaps */
      switch (i) {
      case DRM_PVR_HEAP_RGNHDR:
         if (drm->rgn_hdr_heap_present)
            break;
         continue;
      default:
         break;
      }

      pvr_drm_heap_finish(heaps[i]);
   }

   return ret;
}

static int
pvr_drm_buffer_create_and_map(struct pvr_drm *const drm,
                              struct pvr_drm_heap *const heap,
                              const pvr_dev_addr_t dev_addr,
                              uint64_t size,
                              uint64_t alignment,
                              struct pvr_drm_vma **const vma_out)
{
   struct pvr_drm_vma *vma;
   struct pvr_drm_bo *bo;
   int ret;

   /* Address should not be NULL, this function is used to allocate and map
    * carveout addresses and is only supposed to be used internally.
    */
   assert(dev_addr.addr);

   ret = pvr_drm_bo_create(drm,
                           size,
                           alignment,
                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                           &bo);
   if (ret)
      return ret;

   ret = pvr_drm_vma_alloc_carveout(heap, dev_addr, size, alignment, &vma);
   if (ret)
      goto err_pvr_drm_bo_unref;

   ret = pvr_drm_vma_map(vma, bo, 0, size, NULL);
   if (ret)
      goto err_pvr_drm_vma_free;

   /* Note this won't destroy bo as it's being used by VMA. Once vma is
    * unmapped, bo will be destroyed automatically.
    */
   pvr_drm_bo_unref(bo);

   *vma_out = vma;

   return 0;

err_pvr_drm_vma_free:
   pvr_drm_vma_free(vma);

err_pvr_drm_bo_unref:
   pvr_drm_bo_unref(bo);

   return ret;
}

int pvr_drm_static_memory_alloc(struct pvr_drm *const drm)
{
   struct pvr_drm_heap *heap;
   int ret;

   heap = &drm->heaps[DRM_PVR_HEAP_GENERAL];
   ret = pvr_drm_buffer_create_and_map(drm,
                                       heap,
                                       heap->static_data_carveout_addr,
                                       heap->static_data_carveout_size,
                                       heap->page_size,
                                       &drm->general_vma);
   if (ret)
      return ret;

   heap = &drm->heaps[DRM_PVR_HEAP_PDS_CODE_DATA];
   ret = pvr_drm_buffer_create_and_map(drm,
                                       heap,
                                       heap->static_data_carveout_addr,
                                       heap->static_data_carveout_size,
                                       heap->page_size,
                                       &drm->pds_vma);
   if (ret)
      goto err_free_general;

   heap = &drm->heaps[DRM_PVR_HEAP_USC_CODE];
   ret = pvr_drm_buffer_create_and_map(drm,
                                       heap,
                                       heap->static_data_carveout_addr,
                                       heap->static_data_carveout_size,
                                       heap->page_size,
                                       &drm->usc_vma);
   if (ret)
      goto err_free_pds;

   return 0;

err_free_pds:
   pvr_drm_vma_unmap(drm->pds_vma);
   pvr_drm_vma_free(drm->pds_vma);
   drm->pds_vma = NULL;

err_free_general:
   pvr_drm_vma_unmap(drm->general_vma);
   pvr_drm_vma_free(drm->general_vma);
   drm->general_vma = NULL;

   return ret;
}

void pvr_drm_static_memory_free(struct pvr_drm *const drm)
{
   struct pvr_drm_vma *vmas[] = {
      drm->usc_vma,
      drm->pds_vma,
      drm->general_vma,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(vmas); i++) {
      if (!vmas[i])
         continue;

      pvr_drm_vma_unmap(vmas[i]);
      pvr_drm_vma_free(vmas[i]);
   }

   drm->usc_vma = NULL;
   drm->pds_vma = NULL;
   drm->general_vma = NULL;
}

struct pvr_drm_vma *pvr_drm_static_vma(struct pvr_drm *const drm,
                                       enum drm_pvr_heap_id heap_id)
{
   switch (heap_id) {
   case DRM_PVR_HEAP_GENERAL:
      return drm->general_vma;
   case DRM_PVR_HEAP_PDS_CODE_DATA:
      return drm->pds_vma;
   case DRM_PVR_HEAP_USC_CODE:
      return drm->usc_vma;
   default:
      return NULL;
   }
}

static int pvr_drm_get_version(struct pvr_drm *const drm)
{
   drmVersionPtr version = drmGetVersion(drm->render_fd);

   if (!version)
      return -ENODEV;

   assert(PVR_DRM_VERSION_VALID(version->version_major,
                                version->version_minor,
                                version->version_patchlevel));

   drm->drm_version = PVR_DRM_VERSION_PACK(version->version_major,
                                          version->version_minor,
                                          version->version_patchlevel);

   drmFreeVersion(version);

   return 0;
}

static int pvr_drm_create(int render_fd,
                          bool owns_fd,
                          unsigned alloc_scope,
                          const struct pvr_drm_alloc *const alloc,
                          struct pvr_drm **const drm_out)
{
   struct drm_pvr_ioctl_create_vm_context_args create_vm_context_args = { 0 };
   struct drm_pvr_ioctl_destroy_vm_context_args destroy_vm_context_args = { 0 };
   struct drm_pvr_dev_query_gpu_info gpu_info = { 0 };
   struct pvr_drm *drm;
   int ret;

   drm = alloc->alloc(alloc->cookie, sizeof(*drm), 8, alloc_scope);
   if (!drm)
      return -ENOMEM;

   memset(drm, 0, sizeof(*drm));

   drm->render_fd = render_fd;
   drm->owns_fd = owns_fd;
   drm->alloc = *alloc;
   drm->alloc_scope = alloc_scope;

   ret = pvr_drm_get_version(drm);
   if (ret)
      goto err_free_drm;

   os_get_page_size(&drm->page_size);
   drm->log2_page_size = util_logbase2(drm->page_size);

   ret = u_rwlock_init(&drm->bo_lock);
   if (ret) {
      ret = -ENOMEM;
      goto err_free_drm;
   }

   simple_mtx_init(&drm->vma_quarantine_lock, mtx_plain);
   list_inithead(&drm->quarantined_vmas);

   util_sparse_array_init(&drm->bo_map, sizeof(struct pvr_drm_bo), 512);

   ret = pvr_drm_get_gpu_info(drm, &gpu_info);
   if (ret)
      goto err_util_sparse_array_finish_bo_map;

   drm->bvnc = gpu_info.gpu_id;

   ret = pvr_device_info_init(&drm->info, drm->bvnc);
   if (ret) {
      ret = -ENODEV;
      goto err_util_sparse_array_finish_bo_map;
   }

   ret = pvr_drm_ioctl(render_fd,
                       DRM_IOCTL_PVR_CREATE_VM_CONTEXT,
                       &create_vm_context_args);
   if (ret)
      goto err_util_sparse_array_finish_bo_map;

   drm->vm_context = create_vm_context_args.handle;

   ret = pvr_drm_setup_heaps(drm);
   if (ret)
      goto err_pvr_destroy_vm_context;

   ret = pvr_drm_static_memory_alloc(drm);
   if (ret)
      goto err_pvr_finish_heaps;

   *drm_out = drm;

   return 0;

err_pvr_finish_heaps:
   /* The VM must be destroyed before the heaps and BO storage that back it.
    * On init failure nothing has been handed out, so a failed destroy is
    * only logged in addition to the existing unwind.
    */
   destroy_vm_context_args.handle = drm->vm_context;
   if (pvr_drm_ioctl(render_fd,
                     DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
                     &destroy_vm_context_args))
      mesa_loge("Failed to destroy VM context during init unwind");
   pvr_drm_finish_heaps(drm);
   goto err_util_sparse_array_finish_bo_map;

err_pvr_destroy_vm_context:
   destroy_vm_context_args.handle = drm->vm_context;
   pvr_drm_ioctl(render_fd,
                 DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
                 &destroy_vm_context_args);

err_util_sparse_array_finish_bo_map:
   util_sparse_array_finish(&drm->bo_map);
   simple_mtx_destroy(&drm->vma_quarantine_lock);
   u_rwlock_destroy(&drm->bo_lock);

err_free_drm:
   alloc->free(alloc->cookie, drm);

   return ret;
}

int pvr_drm_open_fd(int render_fd,
                    unsigned alloc_scope,
                    const struct pvr_drm_alloc *const alloc,
                    struct pvr_drm **const drm_out)
{
   int fd;
   int ret;

   assert(render_fd >= 0);

   fd = fcntl(render_fd, F_DUPFD_CLOEXEC, 0);
   if (fd < 0)
      return -errno;

   ret = pvr_drm_create(fd, true, alloc_scope, alloc, drm_out);
   if (ret)
      close(fd);

   return ret;
}

int pvr_drm_open_borrowed_fd(int render_fd,
                            unsigned alloc_scope,
                            const struct pvr_drm_alloc *const alloc,
                            struct pvr_drm **const drm_out)
{
   assert(render_fd >= 0);

   return pvr_drm_create(render_fd, false, alloc_scope, alloc, drm_out);
}

/* Retry the kernel unmap of every quarantined VMA once. Successes are drained
 * as normal frees; failures stay owned. No bo_lock or heap lock is held
 * across the retry.
 */
static void
pvr_drm_quarantine_retry(struct pvr_drm *const drm)
{
   struct list_head retry;

   list_inithead(&retry);

   simple_mtx_lock(&drm->vma_quarantine_lock);
   list_splice(&drm->quarantined_vmas, &retry);
   simple_mtx_unlock(&drm->vma_quarantine_lock);

   list_for_each_entry_safe (struct pvr_drm_vma, vma, &retry,
                             quarantine_link) {
      if (pvr_drm_vma_unmap(vma)) {
         /* Still unproven: keep the ownership.
          */
         simple_mtx_lock(&drm->vma_quarantine_lock);
         list_addtail(&vma->quarantine_link, &drm->quarantined_vmas);
         simple_mtx_unlock(&drm->vma_quarantine_lock);
         continue;
      }

      list_del(&vma->quarantine_link);
      vma->quarantined = false;
      pvr_drm_vma_free(vma);
   }
}

/* The VM context is confirmed destroyed: residual quarantined records are no
 * longer mappings, so their BO references and reservations are released
 * exactly once even if an unmap never succeeded.
 */
static void
pvr_drm_quarantine_discard(struct pvr_drm *const drm)
{
   struct list_head dead;

   list_inithead(&dead);

   simple_mtx_lock(&drm->vma_quarantine_lock);
   list_splice(&drm->quarantined_vmas, &dead);
   simple_mtx_unlock(&drm->vma_quarantine_lock);

   list_for_each_entry_safe (struct pvr_drm_vma, vma, &dead, quarantine_link) {
      struct pvr_drm_bo *bo = vma->bo;

      list_del(&vma->quarantine_link);
      vma->quarantined = false;
      vma->bo = NULL;
      vma->bo_offset = 0;
      vma->mapped_size = 0;

      if (bo)
         pvr_drm_bo_unref(bo);

      pvr_drm_vma_free(vma);
   }
}

void pvr_drm_close(struct pvr_drm *const drm)
{
   struct drm_pvr_ioctl_destroy_vm_context_args destroy_vm_context_args = {
      .handle = drm->vm_context,
   };
   int ret;

   /* Static frees can enqueue a failed unmap into the quarantine. */
   pvr_drm_static_memory_free(drm);

   /* One retry before the VM goes away. */
   pvr_drm_quarantine_retry(drm);

   /* Attempt VM destruction before the heaps and BO sparse array are torn
    * down: residual quarantined VMAs are only safe to release afterwards.
    */
   ret = pvr_drm_ioctl(drm->render_fd,
                       DRM_IOCTL_PVR_DESTROY_VM_CONTEXT,
                       &destroy_vm_context_args);
   if (ret) {
      /* The VM may still be alive and can still touch quarantined mappings.
       * Retain the whole state: a dup fd close would not prove destruction.
       */
      mesa_loge("Failed to destroy VM context (errno %d); retaining "
                "quarantined VMAs and BO handles", -ret);
      return;
   }

   pvr_drm_quarantine_discard(drm);

   pvr_drm_finish_heaps(drm);

   util_sparse_array_finish(&drm->bo_map);
   u_rwlock_destroy(&drm->bo_lock);
   simple_mtx_destroy(&drm->vma_quarantine_lock);

   if (drm->owns_fd)
      close(drm->render_fd);

   pvr_drm_free(drm, drm);
}

int pvr_drm_fl_create(struct pvr_drm *const drm,
                      const struct pvr_drm_fl_desc *const desc,
                      struct pvr_drm_fl **const fl_out)
{
   struct drm_pvr_ioctl_create_free_list_args free_list_args = {
      .free_list_gpu_addr = desc->backing->dev_addr.addr,
      .initial_num_pages = desc->initial_pages,
      .max_num_pages = desc->max_pages,
      .grow_num_pages = desc->grow_pages,
      .grow_threshold = desc->grow_threshold,
      .vm_context_handle = drm->vm_context,
   };
   struct pvr_drm_fl *fl;
   int ret;

   fl = pvr_drm_zalloc(drm, sizeof(*fl), PVR_DRM_ALLOC_SCOPE_DEVICE);
   if (!fl)
      return -ENOMEM;

   fl->drm = drm;
   fl->parent = desc->parent;

   ret = pvr_drm_ioctl(drm->render_fd,
                       DRM_IOCTL_PVR_CREATE_FREE_LIST,
                       &free_list_args);
   if (ret) {
      pvr_drm_free(drm, fl);
      return ret;
   }

   fl->handle = free_list_args.handle;

   *fl_out = fl;

   return 0;
}

void pvr_drm_fl_destroy(struct pvr_drm_fl *const fl)
{
   struct drm_pvr_ioctl_destroy_free_list_args args = {
      .handle = fl->handle,
   };
   int ret;

   ret = pvr_drm_ioctl(fl->drm->render_fd,
                       DRM_IOCTL_PVR_DESTROY_FREE_LIST,
                       &args);
   if (ret)
      mesa_loge("Error destroying free list (errno %d: %s)",
                -ret,
                strerror(-ret));

   pvr_drm_free(fl->drm, fl);
}

int pvr_drm_hwrt_create(struct pvr_drm *const drm,
                        const struct pvr_drm_hwrt_desc *const desc,
                        struct pvr_drm_hwrt **const hwrt_out)
{
   const uint32_t parent_free_list_handle =
      desc->global ? desc->global->handle : 0;

   struct drm_pvr_ioctl_create_hwrt_dataset_args args = {
      .geom_data_args = {
         .tpc_dev_addr = desc->tpc.addr,
         .tpc_size = desc->tpc_size,
         .tpc_stride = desc->tpc_stride,
         .vheap_table_dev_addr = desc->vheap_table.addr,
         .rtc_dev_addr = desc->rtc.addr,
      },

      .rt_data_args = {
         [0] = {
            .pm_mlist_dev_addr = desc->rt_data[0].pm_mlist.addr,
            .macrotile_array_dev_addr =
               desc->rt_data[0].macrotile_array.addr,
            .region_header_dev_addr = desc->rt_data[0].rgn_header.addr,
         },
         [1] = {
            .pm_mlist_dev_addr = desc->rt_data[1].pm_mlist.addr,
            .macrotile_array_dev_addr =
               desc->rt_data[1].macrotile_array.addr,
            .region_header_dev_addr = desc->rt_data[1].rgn_header.addr,
         },
      },

      .free_list_handles = {
         [PVR_DRM_HWRT_FREE_LIST_LOCAL] = desc->local->handle,
         [PVR_DRM_HWRT_FREE_LIST_GLOBAL] = parent_free_list_handle,
      },

      .width = desc->width,
      .height = desc->height,
      .samples = desc->samples,
      .layers = desc->layers,

      .isp_merge_lower_x = desc->isp_merge_lower_x,
      .isp_merge_lower_y = desc->isp_merge_lower_y,
      .isp_merge_scale_x = desc->isp_merge_scale_x,
      .isp_merge_scale_y = desc->isp_merge_scale_y,
      .isp_merge_upper_x = desc->isp_merge_upper_x,
      .isp_merge_upper_y = desc->isp_merge_upper_y,

      .region_header_size = desc->rgn_header_size,
   };

   struct pvr_drm_hwrt *hwrt;
   int ret;

   hwrt = pvr_drm_zalloc(drm, sizeof(*hwrt), PVR_DRM_ALLOC_SCOPE_DEVICE);
   if (!hwrt)
      return -ENOMEM;

   hwrt->drm = drm;

   ret = pvr_drm_ioctl(drm->render_fd,
                       DRM_IOCTL_PVR_CREATE_HWRT_DATASET,
                       &args);
   if (ret) {
      pvr_drm_free(drm, hwrt);
      return ret;
   }

   hwrt->handle = args.handle;

   *hwrt_out = hwrt;

   return 0;
}

void pvr_drm_hwrt_destroy(struct pvr_drm_hwrt *const hwrt)
{
   struct drm_pvr_ioctl_destroy_hwrt_dataset_args args = {
      .handle = hwrt->handle,
   };
   int ret;

   ret = pvr_drm_ioctl(hwrt->drm->render_fd,
                       DRM_IOCTL_PVR_DESTROY_HWRT_DATASET,
                       &args);
   if (ret)
      mesa_loge("Error destroying render target dataset (errno %d: %s)",
                -ret,
                strerror(-ret));

   pvr_drm_free(hwrt->drm, hwrt);
}

int pvr_drm_ctx_create(struct pvr_drm *const drm,
                       const struct pvr_drm_ctx_desc *const desc,
                       struct pvr_drm_ctx **const ctx_out)
{
   struct drm_pvr_ioctl_create_context_args ctx_args = {
      .type = desc->type,
      .flags = desc->flags,
      .priority = desc->priority,
      .static_context_state = (__u64)desc->static_state,
      .static_context_state_len = desc->static_state_len,
      .vm_context_handle = drm->vm_context,
      .callstack_addr = desc->callstack.addr,
   };
   struct pvr_drm_ctx *ctx;
   int ret;

   ctx = pvr_drm_zalloc(drm, sizeof(*ctx), PVR_DRM_ALLOC_SCOPE_DEVICE);
   if (!ctx)
      return -ENOMEM;

   ctx->drm = drm;
   ctx->type = desc->type;

   if (desc->type == DRM_PVR_CTX_TYPE_RENDER) {
      ret = drmSyncobjCreate(drm->render_fd, 0, &ctx->geom_to_pr_syncobj);
      if (ret < 0) {
         ret = -errno;
         goto err_free_ctx;
      }
   }

   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_CREATE_CONTEXT, &ctx_args);
   if (ret)
      goto err_destroy_syncobj;

   ctx->handle = ctx_args.handle;

   *ctx_out = ctx;

   return 0;

err_destroy_syncobj:
   if (ctx->type == DRM_PVR_CTX_TYPE_RENDER) {
      if (drmSyncobjDestroy(drm->render_fd, ctx->geom_to_pr_syncobj) < 0) {
         mesa_loge("DRM_IOCTL_SYNCOBJ_DESTROY failed: %s - leaking it",
                   strerror(errno));
      }
   }

err_free_ctx:
   pvr_drm_free(drm, ctx);

   return ret;
}

void pvr_drm_ctx_destroy(struct pvr_drm_ctx *const ctx)
{
   struct drm_pvr_ioctl_destroy_context_args args = {
      .handle = ctx->handle,
   };
   int ret;

   if (ctx->type == DRM_PVR_CTX_TYPE_RENDER) {
      if (drmSyncobjDestroy(ctx->drm->render_fd,
                            ctx->geom_to_pr_syncobj) < 0) {
         mesa_loge("DRM_IOCTL_SYNCOBJ_DESTROY failed: %s - leaking it",
                   strerror(errno));
      }
   }

   ret = pvr_drm_ioctl(ctx->drm->render_fd,
                       DRM_IOCTL_PVR_DESTROY_CONTEXT,
                       &args);
   if (ret)
      mesa_loge("Error destroying context (errno %d: %s)",
                -ret,
                strerror(-ret));

   pvr_drm_free(ctx->drm, ctx);
}
