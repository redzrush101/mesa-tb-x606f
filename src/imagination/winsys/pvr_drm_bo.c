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

uint64_t pvr_drm_resident_bytes(const struct pvr_drm *const drm)
{
   return p_atomic_read(&drm->resident_bytes.value);
}

uint64_t pvr_drm_resident_peak_bytes(const struct pvr_drm *const drm)
{
   return p_atomic_read(&drm->resident_peak_bytes.value);
}

void pvr_drm_resident_charge(struct pvr_drm *const drm, uint64_t size)
{
   uint64_t total = p_atomic_add_return(&drm->resident_bytes.value, size);
   uint64_t peak = p_atomic_read(&drm->resident_peak_bytes.value);

   while (total > peak) {
      uint64_t prev =
         p_atomic_cmpxchg(&drm->resident_peak_bytes.value, peak, total);

      if (prev == peak)
         break;
      peak = prev;
   }
}

void pvr_drm_resident_release(struct pvr_drm *const drm, uint64_t size)
{
   p_atomic_add(&drm->resident_bytes.value, -size);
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

   if (!size || !util_is_power_of_two_nonzero64(alignment))
      return -EINVAL;

   /* Checked rounding: both steps can overflow a 64-bit size. */
   if (size > UINT64_MAX - (alignment - 1) ||
       ALIGN_POT(size, alignment) > UINT64_MAX - (drm->page_size - 1))
      return -EOVERFLOW;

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
   pvr_drm_resident_charge(drm, size);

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
      pvr_drm_resident_charge(drm, bo->size);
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
   uint64_t host_page_size = 0;
   void *map = NULL;
   int ret;

   /* Serialize mapping state. A placed mapping is exclusive, while ordinary
    * mappings can be shared by several users of the same canonical BO (for
    * example aliased dma-buf imports).
    */
   u_rwlock_wrlock(&drm->bo_lock);

   if (bo->map_unmap_failed) {
      /* The previous kernel unmap failed: the old mapping may still be live,
       * so a new one must not be placed over it.
       */
      ret = -EBUSY;
      goto err_unlock;
   }

   if (bo->map) {
      /* A placed mapping rejects both ordinary aliases and a second placed
       * map; an ordinary mapping rejects a placed request.
       */
      if (addr || bo->map_placed) {
         ret = -EBUSY;
         goto err_unlock;
      }

      if (bo->map_refs == UINT32_MAX) {
         ret = -EOVERFLOW;
         goto err_unlock;
      }

      bo->map_refs++;
      *map_out = bo->map;

      u_rwlock_wrunlock(&drm->bo_lock);
      return 0;
   }

   /* mmap length is size_t; a BO larger than the CPU address space cannot be
    * mapped, whatever its GPU VA width is.
    */
   if (bo->size > SIZE_MAX) {
      ret = -EOVERFLOW;
      goto err_unlock;
   }

   if (addr) {
      const uintptr_t base = (uintptr_t)addr;

      if (!os_get_page_size(&host_page_size) || !host_page_size ||
          base % host_page_size || base > UINTPTR_MAX - bo->size) {
         ret = -EINVAL;
         goto err_unlock;
      }
   }

   ret = pvr_drm_get_bo_mmap_offset(drm, bo->handle, &offset);
   if (ret)
      goto err_unlock;

   /* mmap takes a nonnegative off_t. */
   if (offset > (uint64_t)INT64_MAX) {
      ret = -EOVERFLOW;
      goto err_unlock;
   }

   ret = pvr_mmap(addr,
                  (size_t)bo->size,
                  PROT_READ | PROT_WRITE,
                  MAP_SHARED,
                  drm->render_fd,
                  (off_t)offset,
                  &map);
   if (ret)
      goto err_unlock;

   /* MAP_FIXED can still return another address on a broken request; never
    * commit a placed mapping that is not at the requested address.
    */
   if (addr && map != addr) {
      munmap(map, (size_t)bo->size);
      ret = -EINVAL;
      goto err_unlock;
   }

   PVR_DRM_VG(VALGRIND_MALLOCLIKE_BLOCK(map, bo->size, 0, true));

   pvr_drm_bo_acquire(bo);
   bo->map = map;
   bo->map_refs = 1;
   bo->map_placed = addr != NULL;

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

   if (!bo->map || !bo->map_refs) {
      ret = -EINVAL;
      goto err_unlock;
   }

   /* A reserve unmap replaces the mapping with a PROT_NONE reservation, so
    * it is only valid for the exclusive placed mapping that owns it.
    */
   if (reserve && (!bo->map_placed || bo->map_refs != 1)) {
      ret = -EINVAL;
      goto err_unlock;
   }

   if (bo->map_refs > 1) {
      bo->map_refs--;
      u_rwlock_wrunlock(&drm->bo_lock);
      return 0;
   }

   ret = pvr_munmap(bo->map, (size_t)bo->size, reserve);

   if (ret) {
      /* Retain the owner and reject new maps: a later retry from the owner
       * may still succeed, but an alias over an unproven unmap would be a
       * use-after-free.
       */
      bo->map_unmap_failed = true;
      u_rwlock_wrunlock(&drm->bo_lock);
      return ret;
   }

   PVR_DRM_VG(VALGRIND_FREELIKE_BLOCK(bo->map, 0));

   bo->map = NULL;
   bo->map_refs = 0;
   bo->map_placed = false;
   bo->map_unmap_failed = false;

   u_rwlock_wrunlock(&drm->bo_lock);

   /* Outside bo_lock: unref takes the lock itself. */
   pvr_drm_bo_unref(bo);

   return 0;

err_unlock:
   u_rwlock_wrunlock(&drm->bo_lock);
   return ret;
}

void pvr_drm_bo_unref(struct pvr_drm_bo *const bo)
{
   struct pvr_drm *const drm = bo->drm;

   u_rwlock_rdlock(&drm->bo_lock);

   if (p_atomic_dec_return(&bo->ref_count) == 0) {
      uint32_t handle = bo->handle;
      uint64_t size = bo->size;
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
      if (ret) {
         /* The GEM object was not released: keep its accounted bytes rather
          * than pretending the storage is gone.
          */
         mesa_loge("Failed to destroy gem bo (errno %d: %s)",
                   -ret,
                   strerror(-ret));
      } else {
         pvr_drm_resident_release(drm, size);
      }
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
   uint64_t effective_alignment, rounded_size, addr;

   if (!size)
      return -EINVAL;

   if (!util_is_power_of_two_nonzero64(alignment))
      return -EINVAL;

   effective_alignment = MAX2(alignment, heap->page_size);

   /* The reserved span is page rounded; the VA alignment only affects where
    * it is placed. A larger alignment must not inflate the reservation.
    */
   if (size > UINT64_MAX - (heap->page_size - 1))
      return -EOVERFLOW;

   rounded_size = ALIGN_POT(size, heap->page_size);

   pthread_mutex_lock(&heap->lock);
   addr = util_vma_heap_alloc(&heap->vma_heap, rounded_size,
                              effective_alignment);
   pthread_mutex_unlock(&heap->lock);

   if (!addr)
      return -ENOSPC;

   /* Publishing the address must not wrap the heap's address range. */
   if (addr > UINT64_MAX - rounded_size) {
      pthread_mutex_lock(&heap->lock);
      util_vma_heap_free(&heap->vma_heap, addr, rounded_size);
      pthread_mutex_unlock(&heap->lock);
      return -EOVERFLOW;
   }

   vma->dev_addr = PVR_DEV_ADDR(addr);
   vma->size = rounded_size;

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
   uint64_t effective_alignment, rounded_size;
   const uint64_t carveout_base = heap->static_data_carveout_addr.addr;
   const uint64_t carveout_size = heap->static_data_carveout_size;
   const uint64_t base = carveout_dev_addr.addr;

   if (!size || !util_is_power_of_two_nonzero64(alignment))
      return -EINVAL;

   effective_alignment = MAX2(alignment, heap->page_size);

   if (size > UINT64_MAX - (heap->page_size - 1))
      return -EOVERFLOW;

   rounded_size = ALIGN_POT(size, heap->page_size);

   /* The kernel reports raw static-data byte size (e.g. 0x480), while VM
    * mappings are always page-rounded (0x1000). Check the raw request against
    * carveout_size and the rounded mapping against the page-rounded carveout
    * and heap bounds.
    */
   if (!carveout_size || carveout_size > UINT64_MAX - (heap->page_size - 1) ||
       base < carveout_base || base - carveout_base > carveout_size ||
       size > carveout_size - (base - carveout_base) ||
       rounded_size > ALIGN_POT(carveout_size, heap->page_size) -
                         (base - carveout_base) ||
       base < heap->base_addr.addr ||
       base - heap->base_addr.addr > heap->size ||
       rounded_size > heap->size - (base - heap->base_addr.addr) ||
       base % effective_alignment || rounded_size % heap->page_size)
      return -EINVAL;

   vma = pvr_drm_zalloc(heap->drm, sizeof(*vma), heap->drm->alloc_scope);
   if (!vma)
      return -ENOMEM;

   vma->heap = heap;
   vma->dev_addr = carveout_dev_addr;
   vma->size = rounded_size;
   /* Explicit marker: the free path must never insert this into the heap. */
   vma->carveout = true;

   p_atomic_inc(&heap->ref_count);

   *vma_out = vma;

   return 0;
}

void pvr_drm_vma_free(struct pvr_drm_vma *const vma)
{
   struct pvr_drm_heap *const heap = vma->heap;

   if (vma->bo) {
      /* Still mapped after a failed unmap: keep the BO reference, heap
       * reference and reserved VA. The record itself becomes the owner.
       */
      struct pvr_drm *const drm = heap->drm;

      simple_mtx_lock(&drm->vma_quarantine_lock);
      vma->quarantined = true;
      list_addtail(&vma->quarantine_link, &drm->quarantined_vmas);
      simple_mtx_unlock(&drm->vma_quarantine_lock);
      return;
   }

   if (vma->carveout) {
      /* Carveout addresses are not part of the heap free space. */
      p_atomic_dec(&heap->ref_count);
   } else {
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
   const uint32_t page_size = vma->heap->page_size;
   uint64_t in_page, page_offset, bytes;
   int ret;

   if (!vma || !bo || !size)
      return -EINVAL;

   if (vma->heap->drm != bo->drm)
      return -EINVAL;

   if (!util_is_power_of_two_nonzero64(page_size) ||
       vma->dev_addr.addr % page_size)
      return -EINVAL;

   /* Reject an already-mapped VMA, even after an unsuccessful unmap: its
    * previous mapping is still owned. */
   if (vma->bo)
      return -EBUSY;

   if (offset > bo->size || size > bo->size - offset)
      return -EINVAL;

   in_page = offset & (page_size - 1);
   page_offset = offset - in_page;

   if (in_page > UINT64_MAX - size)
      return -EOVERFLOW;

   bytes = ALIGN_POT(in_page + size, page_size);
   if (bytes > bo->size - page_offset || bytes > vma->size)
      return -EINVAL;

   if (vma->dev_addr.addr > UINT64_MAX - bytes ||
       vma->dev_addr.addr + in_page > UINT64_MAX - (bytes - in_page))
      return -EOVERFLOW;

   struct drm_pvr_ioctl_vm_map_args args = {
      .device_addr = vma->dev_addr.addr,
      .flags = 0U,
      .handle = bo->handle,
      .offset = page_offset,
      .size = bytes,
      .vm_context_handle = vma->heap->drm->vm_context,
   };

   ret = pvr_drm_ioctl(vma->heap->drm->render_fd,
                       DRM_IOCTL_PVR_VM_MAP,
                       &args);
   if (ret)
      return ret;

   /* Get the BO reference only after the kernel accepted the mapping. */
   pvr_drm_bo_acquire(bo);

   vma->bo = bo;
   vma->bo_offset = offset;
   vma->mapped_size = bytes;

   if (dev_addr_out)
      *dev_addr_out = PVR_DEV_ADDR_OFFSET(vma->dev_addr, in_page);

   return 0;
}

int pvr_drm_vma_unmap(struct pvr_drm_vma *const vma)
{
   struct pvr_drm_bo *bo;
   struct drm_pvr_ioctl_vm_unmap_args args;
   int ret;

   if (!vma || !vma->bo || !vma->mapped_size)
      return -EINVAL;

   args = (struct drm_pvr_ioctl_vm_unmap_args){
      .vm_context_handle = vma->heap->drm->vm_context,
      .device_addr = vma->dev_addr.addr,
      .size = vma->mapped_size,
   };

   do {
      ret = pvr_drm_ioctl(vma->heap->drm->render_fd,
                          DRM_IOCTL_PVR_VM_UNMAP,
                          &args);
   } while (ret == -EINTR);

   if (ret) {
      /* Keep .bo, .bo_offset, .mapped_size and the heap reference intact:
       * the caller can retry, and the VA is never recycled on failure.
       */
      mesa_loge("Failed to unmap VA 0x%" PRIx64 " size 0x%" PRIx64
                " (errno %d)",
                vma->dev_addr.addr, vma->mapped_size, -ret);
      return ret;
   }

   bo = vma->bo;
   vma->bo = NULL;
   vma->bo_offset = 0;
   vma->mapped_size = 0;
   pvr_drm_bo_unref(bo);

   return 0;
}

uint64_t pvr_drm_vma_mapped_size(const struct pvr_drm_vma *const vma)
{
   return vma->mapped_size;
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
