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

#ifndef PVR_DRM_PRIVATE_H
#define PVR_DRM_PRIVATE_H

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_device_info.h"
#include "pvr_drm.h"
#include "pvr_types.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_misc.h"
#include "util/list.h"
#include "util/rwlock.h"
#include "util/simple_mtx.h"
#include "util/sparse_array.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"
#include "util/vma.h"

#if defined(HAVE_VALGRIND)
#   include <valgrind.h>
#   include <memcheck.h>
#   define PVR_DRM_VG(x) x
#else
#   define PVR_DRM_VG(x) ((void)0)
#endif

#define PVR_DRM_VERSION_MAJOR_SHIFT 20
#define PVR_DRM_VERSION_MINOR_SHIFT 10
#define PVR_DRM_VERSION_PATCH_SHIFT 0

#define PVR_DRM_VERSION_MAJOR_MASK UINT32_C(0xFFF00000)
#define PVR_DRM_VERSION_MINOR_MASK UINT32_C(0x000FFC00)
#define PVR_DRM_VERSION_PATCH_MASK UINT32_C(0x000003FF)

/**
 * Packs the drm version.
 *
 * The packed layout is as follows:
 *
 * \verbatim
 *    +--------+--------+--------+
 *    | 31..20 | 19..10 | 9..0   |
 *    +========+========+========+
 *    | MAJOR  | MINOR  | PATCH  |
 *    +--------+--------+--------+
 * \endverbatim
 */
#define PVR_DRM_VERSION_PACK(major, minor, patch)                     \
   ((((major) << PVR_DRM_VERSION_MAJOR_SHIFT) &                       \
     PVR_DRM_VERSION_MAJOR_MASK) |                                    \
    (((minor) << PVR_DRM_VERSION_MINOR_SHIFT) &                       \
     PVR_DRM_VERSION_MINOR_MASK) |                                    \
    (((patch) << PVR_DRM_VERSION_PATCH_SHIFT) & PVR_DRM_VERSION_PATCH_MASK))

#define PVR_DRM_VERSION_VALID(major, minor, patch)                        \
   ((((major) & ~(PVR_DRM_VERSION_MAJOR_MASK >> PVR_DRM_VERSION_MAJOR_SHIFT)) == 0) && \
    (((minor) & ~(PVR_DRM_VERSION_MINOR_MASK >> PVR_DRM_VERSION_MINOR_SHIFT)) == 0) && \
    (((patch) & ~(PVR_DRM_VERSION_PATCH_MASK >> PVR_DRM_VERSION_PATCH_SHIFT)) == 0))

struct pvr_drm_heap {
   struct pvr_drm *drm;
   enum drm_pvr_heap_id id;

   pvr_dev_addr_t base_addr;
   pvr_dev_addr_t static_data_carveout_addr;

   uint64_t size;
   uint64_t static_data_carveout_size;

   uint32_t page_size;
   uint32_t log2_page_size;

   struct util_vma_heap vma_heap;
   int ref_count;
   pthread_mutex_t lock;

   struct pvr_drm_static_data_offsets static_data_offsets;
};

struct pvr_drm_bo {
   struct pvr_drm *drm;

   void *map;
   /* Number of CPU mappings sharing map. Fixed-address (placed) mappings and
    * reserve mappings are exclusive and always have a count of one.
    */
   uint32_t map_refs;
   /* map is a fixed-address (placed) mapping. */
   bool map_placed;
   /* The last kernel unmap failed: the mapping owner is retained and no new
    * map may be created until a retry succeeds.
    */
   bool map_unmap_failed;
   void *frontend;

   uint64_t size;
   uint64_t flags;

   uint32_t handle;
   uint32_t ref_count;

   /* Imported, scanout/display or exported: may be observed outside this
    * process. Accessed with p_atomic_*.
    */
   uint32_t shared;

   bool is_imported;
};

struct pvr_drm_vma {
   struct pvr_drm_heap *heap;

   struct pvr_drm_bo *bo;
   uint64_t bo_offset;

   pvr_dev_addr_t dev_addr;
   uint64_t size;
   uint64_t mapped_size;

   /* Carveout VMAs are not part of the normal VMA heap free space. */
   bool carveout;

   /* A VMA whose kernel unmap failed stays owned (BO reference, heap
    * reference and reserved VA) on this list until a retry or VM teardown.
    */
   struct list_head quarantine_link;
   bool quarantined;
};

struct pvr_drm_fl {
   struct pvr_drm *drm;
   struct pvr_drm_fl *parent;
   uint32_t handle;
};

struct pvr_drm_hwrt {
   struct pvr_drm *drm;
   uint32_t handle;
};

struct pvr_drm_ctx {
   struct pvr_drm *drm;
   uint32_t handle;
   uint32_t type;

   /* Only used by render contexts. */
   uint32_t geom_to_pr_syncobj;
};

struct pvr_drm {
   int render_fd;
   bool owns_fd;

   uint32_t vm_context;

   uint64_t page_size;
   uint32_t log2_page_size;

   /* Packed drm version. */
   uint32_t drm_version;

   /* Packed BVNC. */
   uint64_t bvnc;

   /*
    * Queried device information. pvr_drm_info() is valid after open, while
    * pvr_drm_runtime() is only filled by pvr_drm_device_info_init().
    */
   struct pvr_device_info info;
   struct pvr_device_runtime_info runtime;

   struct pvr_drm_alloc alloc;

   /* Scope of the top-level device allocation, chosen by the frontend. */
   unsigned alloc_scope;

   /*
    * Protects imported BO creation/freeing, which includes the bo_map member
    * below.
    */
   struct u_rwlock bo_lock;

   /*
    * This array holds all our 'struct pvr_drm_bo' allocations. We use this so
    * we can add a refcount to our BOs and check if a particular BO was already
    * allocated in this device using its GEM handle. This is necessary to
    * properly manage BO imports, because the kernel doesn't refcount the
    * underlying BO memory.
    *
    * Specifically, when self-importing (i.e. importing a BO into the same
    * device that created it), the kernel will give us the same BO handle for
    * both BOs and we must only free it once when both references are freed.
    * Otherwise, if we are not self-importing, we get two different BO handles,
    * and we want to free each one individually.
    */
   struct util_sparse_array bo_map;

   struct pvr_drm_heap heaps[DRM_PVR_HEAP_COUNT];
   bool rgn_hdr_heap_present;

   /* VMAs whose unmap failed: ownership is retained, never recycled.
    * Serialized by vma_quarantine_lock.
    */
   simple_mtx_t vma_quarantine_lock;
   struct list_head quarantined_vmas;

   /* VMA's for carveout memory regions. */
   struct pvr_drm_vma *general_vma;
   struct pvr_drm_vma *pds_vma;
   struct pvr_drm_vma *usc_vma;

   /* Account the canonical GEM object once. Accessed with p_atomic_*: no
    * lock covers every allocation path.
    */
   p_atomic_uint64_t resident_bytes;
   p_atomic_uint64_t resident_peak_bytes;
};

/* Charge/release accounted GEM bytes of one canonical BO. Creation and first
 * import charge; only a successful GEM close releases.
 */
void pvr_drm_resident_charge(struct pvr_drm *drm, uint64_t size);
void pvr_drm_resident_release(struct pvr_drm *drm, uint64_t size);

static inline void *pvr_drm_alloc(struct pvr_drm *drm,
                                  size_t size,
                                  unsigned scope)
{
   return drm->alloc.alloc(drm->alloc.cookie, size, 8, scope);
}

static inline void *pvr_drm_zalloc(struct pvr_drm *drm,
                                   size_t size,
                                   unsigned scope)
{
   void *ptr = pvr_drm_alloc(drm, size, scope);

   if (ptr)
      memset(ptr, 0, size);

   return ptr;
}

static inline void pvr_drm_free(struct pvr_drm *drm, void *ptr)
{
   if (ptr)
      drm->alloc.free(drm->alloc.cookie, ptr);
}

static inline int pvr_drm_ioctl(int fd, unsigned long request, void *arg)
{
   if (drmIoctl(fd, request, arg))
      return -errno;

   return 0;
}

/**
 * Print a FINISHME message, including its source location.
 *
 * Suppressed when PVR_IGNORE_FINISHME_WARNINGS environment variable is set.
 */
#define pvr_drm_finishme(format, ...)                                  \
   do {                                                               \
      static bool reported = false;                                   \
      if (!reported) {                                                \
         if (!debug_get_bool_option("PVR_IGNORE_FINISHME_WARNINGS",   \
                                    false)) {                         \
            mesa_logw("%s:%d: FINISHME: " format,                      \
                      __FILE__,                                       \
                      __LINE__,                                       \
                      ##__VA_ARGS__);                                 \
         }                                                            \
         reported = true;                                             \
      }                                                               \
   } while (false)

#endif /* PVR_DRM_PRIVATE_H */
