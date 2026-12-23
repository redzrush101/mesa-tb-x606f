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
#include <string.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_drm.h"
#include "pvr_drm_private.h"
#include "util/bitscan.h"
#include "util/macros.h"

static int pvr_mmap(void *addr,
                    const size_t len,
                    const int prot,
                    int flags,
                    const int fd,
                    const off_t offset,
                    void **const map_out)
{
   void *map;

   if (addr)
      flags |= MAP_FIXED;

   map = mmap(addr, len, prot, flags, fd, offset);
   if (map == MAP_FAILED) {
      mesa_loge("mmap failed (errno %d: %s)", errno, strerror(errno));
      return -errno;
   }

   *map_out = map;

   return 0;
}

static int pvr_munmap(void *const addr, const size_t len, bool reserve)
{
   if (reserve) {
      void *ret = mmap(addr,
                       len,
                       PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                       -1,
                       0);

      if (ret == MAP_FAILED) {
         mesa_loge("mmap(reserve) failed (errno %d: %s)",
                   errno,
                   strerror(errno));
         return -errno;
      }

      return 0;
   }

   if (munmap(addr, len)) {
      mesa_loge("munmap failed (errno %d: %s)", errno, strerror(errno));
      return -errno;
   }

   return 0;
}

static int pvr_drm_create_gem_bo(struct pvr_drm *const drm,
                                 uint32_t drm_flags,
                                 uint64_t size,
                                 uint32_t *const handle_out)
{
   struct drm_pvr_ioctl_create_bo_args args = {
      .size = size,
      .flags = drm_flags,
   };
   int ret;

   ret = pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_PVR_CREATE_BO, &args);
   if (ret) {
      mesa_loge("Failed to create gem bo (errno %d: %s)", -ret, strerror(-ret));
      return ret;
   }

   *handle_out = args.handle;

   return 0;
}

static int pvr_drm_destroy_gem_bo(struct pvr_drm *const drm, uint32_t handle)
{
   struct drm_gem_close args = {
      .handle = handle,
   };

   /* The kernel driver doesn't have a corresponding DRM_IOCTL_PVR_DESTROY_BO
    * IOCTL as DRM provides a common IOCTL for doing this.
    */
   return pvr_drm_ioctl(drm->render_fd, DRM_IOCTL_GEM_CLOSE, &args);
}

static int pvr_drm_get_bo_mmap_offset(struct pvr_drm *const drm,
                                      uint32_t handle,
                                      uint64_t *const offset_out)
{
   struct drm_pvr_ioctl_get_bo_mmap_offset_args args = {
      .handle = handle,
   };
   int ret;

   ret = pvr_drm_ioctl(drm->render_fd,
                       DRM_IOCTL_PVR_GET_BO_MMAP_OFFSET,
                       &args);
   if (ret)
      return ret;

   *offset_out = args.offset;

   return 0;
}

static void pvr_drm_bo_acquire(struct pvr_drm_bo *const bo)
{
   p_atomic_inc(&bo->ref_count);
}

static inline struct pvr_drm_bo *
pvr_drm_lookup_bo(struct pvr_drm *const drm, uint32_t handle)
{
   return (struct pvr_drm_bo *)util_sparse_array_get(&drm->bo_map, handle);
}

void pvr_drm_bo_ref(struct pvr_drm_bo *const bo)
{
   pvr_drm_bo_acquire(bo);
}

uint64_t pvr_drm_bo_size(const struct pvr_drm_bo *const bo)
{
   return bo->size;
}

void pvr_drm_bo_mark_shared(struct pvr_drm_bo *const bo)
{
   if (bo)
      p_atomic_set(&bo->shared, 1);
}

bool pvr_drm_bo_is_shared(const struct pvr_drm_bo *const bo)
{
   return bo && p_atomic_read((uint32_t *)&bo->shared);
}

int pvr_drm_bo_create(struct pvr_drm *const drm,
                      uint64_t size,
                      uint64_t alignment,
                      uint64_t flags,
                      struct pvr_drm_bo **const bo_out)
{
   struct pvr_drm_bo *bo;
   uint32_t handle = 0;
   int ret;

   assert(util_is_power_of_two_nonzero64(alignment));
   size = ALIGN_POT(size, alignment);
   size = ALIGN_POT(size, drm->page_size);

   ret = pvr_drm_create_gem_bo(drm, flags, size, &handle);
   if (ret)
      return ret;

   bo = pvr_drm_lookup_bo(drm, handle);
   assert(bo && bo->handle == 0);

   bo->drm = drm;
   bo->size = size;
   bo->handle = handle;
   bo->flags = flags;

   p_atomic_set(&bo->ref_count, 1);

   *bo_out = bo;

   return 0;
}

int pvr_drm_bo_import(struct pvr_drm *const drm,
                      int fd,
                      struct pvr_drm_bo **const bo_out)
{
   struct pvr_drm_bo *bo;
   uint32_t handle;
   off_t size;
   int ret;

   size = lseek(fd, 0, SEEK_END);
   if (size == (off_t)-1)
      return -EINVAL;

   /* Importing the same dma-buf several times will yield the same GEM
    * handle. Thus, there is a potential race when destroying a BO and importing
    * the same dma-buf from different threads. We must not permit the creation
    * of a dma-buf BO and its release to happen in parallel.
    */
   u_rwlock_wrlock(&drm->bo_lock);

   ret = drmPrimeFDToHandle(drm->render_fd, fd, &handle);
   if (ret) {
      u_rwlock_wrunlock(&drm->bo_lock);
      return -errno;
   }

   bo = pvr_drm_lookup_bo(drm, handle);

   if (p_atomic_read(&bo->ref_count) == 0) {
      bo->drm = drm;
      bo->size = (uint64_t)size;
      bo->is_imported = true;
      bo->handle = handle;

      p_atomic_set(&bo->ref_count, 1);
   } else {
      pvr_drm_bo_acquire(bo);
   }

   /* Every import is potentially shared with another process, including a
    * repeat import that aliases an existing canonical BO.
    */
   p_atomic_set(&bo->shared, 1);

   u_rwlock_wrunlock(&drm->bo_lock);

   *bo_out = bo;

   return 0;
}

int pvr_drm_bo_export(struct pvr_drm_bo *const bo, int *const fd_out)
{
   if (drmPrimeHandleToFD(bo->drm->render_fd,
                          bo->handle,
                          DRM_CLOEXEC | DRM_RDWR,
                          fd_out)) {
      return -errno;
   }

   return 0;
}

int pvr_drm_bo_map(struct pvr_drm_bo *const bo,
                   void *const addr,
                   void **const map_out)
{
   struct pvr_drm *const drm = bo->drm;
   uint64_t offset = 0;
   void *map = NULL;
   int ret;

   /* Serialize mapping state. A placed mapping is exclusive, while ordinary
    * mappings can be shared by several users of the same canonical BO (for
    * example aliased dma-buf imports).
    */
   u_rwlock_wrlock(&drm->bo_lock);

   if (bo->map) {
      if (addr || bo->map_refs == 0) {
         ret = -EBUSY;
         goto err_unlock;
      }

      bo->map_refs++;
      *map_out = bo->map;

      u_rwlock_wrunlock(&drm->bo_lock);
      return 0;
   }

   ret = pvr_drm_get_bo_mmap_offset(drm, bo->handle, &offset);
   if (ret)
      goto err_unlock;

   ret = pvr_mmap(addr,
                  bo->size,
                  PROT_READ | PROT_WRITE,
                  MAP_SHARED,
                  drm->render_fd,
                  offset,
                  &map);
   if (ret)
      goto err_unlock;

   PVR_DRM_VG(VALGRIND_MALLOCLIKE_BLOCK(map, bo->size, 0, true));

   pvr_drm_bo_acquire(bo);
   bo->map = map;
   bo->map_refs = 1;

   *map_out = map;

   u_rwlock_wrunlock(&drm->bo_lock);
   return 0;

err_unlock:
   u_rwlock_wrunlock(&drm->bo_lock);
   return ret;
}

int pvr_drm_bo_unmap(struct pvr_drm_bo *const bo, bool reserve)
{
   struct pvr_drm *const drm = bo->drm;
   int ret;

   u_rwlock_wrlock(&drm->bo_lock);

   assert(bo->map);
   assert(bo->map_refs > 0);

   /* A reserve unmap replaces the mapping with a PROT_NONE reservation, so
    * it is only valid for the exclusive placed mapping that owns it.
    */
   assert(!reserve || bo->map_refs == 1);

   if (bo->map_refs > 1) {
      bo->map_refs--;
      u_rwlock_wrunlock(&drm->bo_lock);
      return 0;
   }

   ret = pvr_munmap(bo->map, bo->size, reserve);

   PVR_DRM_VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));

   bo->map = NULL;
   bo->map_refs = 0;

   u_rwlock_wrunlock(&drm->bo_lock);

   /* Outside bo_lock: unref takes the lock itself. */
   pvr_drm_bo_unref(bo);

   return ret;
}

void pvr_drm_bo_unref(struct pvr_drm_bo *const bo)
{
   struct pvr_drm *const drm = bo->drm;

   u_rwlock_rdlock(&drm->bo_lock);

   if (p_atomic_dec_return(&bo->ref_count) == 0) {
      uint32_t handle = bo->handle;
      int ret;

      /* Our BO structs are stored in a sparse array in the winsys structure,
       * so we don't want to free the BO pointer, instead we want to reset it
       * to 0, to signal that array entry as being free.
       *
       * We must do the reset before we actually free the BO in the kernel,
       * since otherwise there is a chance the application creates another BO in
       * a different thread and gets the same array entry, causing a race.
       */
      memset(bo, 0, sizeof(*bo));

      ret = pvr_drm_destroy_gem_bo(drm, handle);
      if (ret)
         mesa_loge("Failed to destroy gem bo (errno %d: %s)",
                   -ret,
                   strerror(-ret));
   }

   u_rwlock_rdunlock(&drm->bo_lock);
}

void pvr_drm_bo_set_frontend(struct pvr_drm_bo *const bo, void *const frontend)
{
   bo->frontend = frontend;
}

void *pvr_drm_bo_frontend(const struct pvr_drm_bo *const bo)
{
   return bo->frontend;
}

static int pvr_drm_heap_alloc(struct pvr_drm_heap *const heap,
                              uint64_t size,
                              uint64_t alignment,
                              struct pvr_drm_vma *const vma)
{
   assert(util_is_power_of_two_nonzero64(alignment));

   /* pvr_srv_winsys_buffer_create() page aligns the size. We must do the same
    * here to ensure enough heap space is allocated to be able to map the
    * buffer to the GPU.
    * We have to do this for the powervr kernel mode driver as well, as it
    * returns a page aligned size when allocating buffers.
    */
   alignment = MAX2(alignment, heap->page_size);

   size = ALIGN_POT(size, alignment);
   vma->size = size;

   pthread_mutex_lock(&heap->lock);
   vma->dev_addr =
      PVR_DEV_ADDR(util_vma_heap_alloc(&heap->vma_heap, size, heap->page_size));
   pthread_mutex_unlock(&heap->lock);

   if (!vma->dev_addr.addr)
      return -ENOSPC;

   p_atomic_inc(&heap->ref_count);

   return 0;
}

int pvr_drm_vma_alloc(struct pvr_drm_heap *const heap,
                      uint64_t size,
                      uint64_t alignment,
                      struct pvr_drm_vma **const vma_out)
{
   struct pvr_drm_vma *vma;
   int ret;

   vma = pvr_drm_zalloc(heap->drm,
                        sizeof(*vma),
                        PVR_DRM_ALLOC_SCOPE_DEVICE);
   if (!vma)
      return -ENOMEM;

   vma->heap = heap;

   ret = pvr_drm_heap_alloc(heap, size, alignment, vma);
   if (ret)
      goto err_free_vma;

   *vma_out = vma;

   return 0;

err_free_vma:
   pvr_drm_free(heap->drm, vma);

   return ret;
}

/* This function must be used to allocate from a heap carveout and must only be
 * used within the winsys code. This also means whoever is using it, must know
 * what they are doing.
 */
int pvr_drm_vma_alloc_carveout(struct pvr_drm_heap *const heap,
                               const pvr_dev_addr_t carveout_dev_addr,
                               uint64_t size,
                               uint64_t alignment,
                               struct pvr_drm_vma **const vma_out)
{
   struct pvr_drm_vma *vma;
   int ret = 0;

   assert(util_is_power_of_two_nonzero64(alignment));

   vma = pvr_drm_zalloc(heap->drm, sizeof(*vma), heap->drm->alloc_scope);
   if (!vma)
      return -ENOMEM;

   /* The powervr kernel mode driver returns a page aligned size when
    * allocating buffers.
    */
   alignment = MAX2(alignment, heap->page_size);
   size = ALIGN_POT(size, alignment);

   /* TODO: Should we keep track of the allocations in the carveout? */

   vma->heap = heap;
   vma->dev_addr = carveout_dev_addr;
   vma->size = size;

   p_atomic_inc(&heap->ref_count);

   *vma_out = vma;

   return ret;
}

void pvr_drm_vma_free(struct pvr_drm_vma *const vma)
{
   struct pvr_drm_heap *const heap = vma->heap;
   const uint64_t carveout_addr = heap->static_data_carveout_addr.addr;

   /* A vma with an existing device mapping should not be freed. */
   assert(!vma->bo);

   /* Check if we are dealing with carveout address range. */
   if (vma->dev_addr.addr >= carveout_addr &&
       vma->dev_addr.addr < (carveout_addr + heap->static_data_carveout_size)) {
      /* For the carveout addresses just decrement the reference count. */
      p_atomic_dec(&heap->ref_count);
   } else {
      /* Free allocated virtual space. */
      pthread_mutex_lock(&heap->lock);
      util_vma_heap_free(&heap->vma_heap, vma->dev_addr.addr, vma->size);
      pthread_mutex_unlock(&heap->lock);

      p_atomic_dec(&heap->ref_count);
   }

   pvr_drm_free(heap->drm, vma);
}

int pvr_drm_vma_map(struct pvr_drm_vma *const vma,
                    struct pvr_drm_bo *const bo,
                    uint64_t offset,
                    uint64_t size,
                    pvr_dev_addr_t *const dev_addr_out)
{
   const uint32_t virt_offset = offset & (vma->heap->page_size - 1);
   const uint64_t aligned_virt_size =
      ALIGN_POT(virt_offset + size, vma->heap->page_size);
   const uint32_t phys_page_offset = offset - virt_offset;

   struct drm_pvr_ioctl_vm_map_args args = {
      .device_addr = vma->dev_addr.addr,
      .flags = 0U,
      .handle = bo->handle,
      .offset = phys_page_offset,
      .size = aligned_virt_size,
      .vm_context_handle = vma->heap->drm->vm_context,
   };
   int ret;

   /* Address should not be mapped already. */
   assert(!vma->bo);

   /* Check if bo and vma can accommodate the given size and offset. */
   if (ALIGN_POT(offset + size, vma->heap->page_size) > bo->size ||
       aligned_virt_size > vma->size) {
      return -EINVAL;
   }

   ret = pvr_drm_ioctl(vma->heap->drm->render_fd,
                       DRM_IOCTL_PVR_VM_MAP,
                       &args);
   if (ret)
      return ret;

   pvr_drm_bo_acquire(bo);

   vma->bo = bo;
   vma->bo_offset = offset;
   vma->mapped_size = aligned_virt_size;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, virt_offset);

   return 0;
}

int pvr_drm_vma_unmap(struct pvr_drm_vma *const vma)
{
   struct drm_pvr_ioctl_vm_unmap_args args = {
      .vm_context_handle = vma->heap->drm->vm_context,
      .device_addr = vma->dev_addr.addr,
      .size = vma->mapped_size,
   };
   int ret;

   /* Address should be mapped. */
   assert(vma->bo);

   ret = pvr_drm_ioctl(vma->heap->drm->render_fd,
                       DRM_IOCTL_PVR_VM_UNMAP,
                       &args);
   if (ret)
      mesa_loge("Unmap failed (errno %d: %s)", -ret, strerror(-ret));

   pvr_drm_bo_unref(vma->bo);

   vma->bo = NULL;

   return ret;
}

pvr_dev_addr_t pvr_drm_vma_addr(const struct pvr_drm_vma *const vma)
{
   return vma->dev_addr;
}

uint64_t pvr_drm_vma_size(const struct pvr_drm_vma *const vma)
{
   return vma->size;
}

struct pvr_drm_heap *pvr_drm_vma_heap(const struct pvr_drm_vma *const vma)
{
   return vma->heap;
}

struct pvr_drm_bo *pvr_drm_vma_bo(const struct pvr_drm_vma *const vma)
{
   return vma->bo;
}
