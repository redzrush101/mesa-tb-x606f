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

#ifndef PVR_DRM_H
#define PVR_DRM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "drm-uapi/pvr_drm.h"
#include "pvr_types.h"

struct pvr_device_info;
struct pvr_device_runtime_info;

struct pvr_drm;
struct pvr_drm_bo;
struct pvr_drm_ctx;
struct pvr_drm_fl;
struct pvr_drm_heap;
struct pvr_drm_hwrt;
struct pvr_drm_vma;

/**
 * \brief Allocation scope hint passed to #pvr_drm_alloc::alloc.
 *
 * The values are opaque to the DRM backend and only forwarded to the
 * frontend allocator. They are ordered so a frontend can forward its own
 * scope enumeration without translation.
 */
enum pvr_drm_alloc_scope {
   PVR_DRM_ALLOC_SCOPE_COMMAND = 0,
   PVR_DRM_ALLOC_SCOPE_CACHE = 1,
   PVR_DRM_ALLOC_SCOPE_DEVICE = 2,
   PVR_DRM_ALLOC_SCOPE_INSTANCE = 3,
   PVR_DRM_ALLOC_SCOPE_OBJECT = 4,
};

/**
 * \brief Host allocator used by the DRM backend.
 *
 * The backend never frees a pointer with a different allocator than the one
 * that produced it. \c cookie is passed through unchanged.
 */
struct pvr_drm_alloc {
   void *cookie;
   void *(*alloc)(void *cookie, size_t size, size_t align, unsigned scope);
   void (*free)(void *cookie, void *ptr);
};

/**
 * \brief Offsets, from the heap base, at which static data is uploaded.
 *
 * Some of these might be invalid since the kernel might not return all of
 * them for each heap as they might not be applicable. The caller must know
 * which ones to use.
 */
struct pvr_drm_static_data_offsets {
   uint64_t eot;
   uint64_t fence;
   uint64_t vdm_sync;
   uint64_t yuv_csc;
};

/**
 * \brief A sync object point.
 *
 * A zero \c handle means "no sync object" and is skipped by the backend.
 * Binary sync objects ignore \c value.
 */
struct pvr_drm_point {
   uint32_t handle;
   bool timeline;
   uint64_t value;
};

struct pvr_drm_syncs {
   const struct pvr_drm_point *waits;
   const struct pvr_drm_point *signals;
   unsigned wait_count;
   unsigned signal_count;
};

/**
 * \brief One firmware command stream to submit.
 *
 * \c flags are the job type specific DRM_PVR_SUBMIT_JOB_* bits.
 */
struct pvr_drm_stream {
   const void *bytes;
   uint32_t size_B;
   uint32_t flags;
};

/**
 * \brief A render submit: geometry, partial render and optional final
 * fragment job.
 *
 * A zero \c frag.size_B means no final fragment job is submitted. A zero
 * \c geom_to_pr.handle means the render context's internal geometry to
 * partial render sync object is used and signalled by the geometry job.
 */
struct pvr_drm_render_submit {
   struct pvr_drm_hwrt *hwrt;
   uint32_t data_index;

   struct pvr_drm_stream geom, pr, frag;

   struct pvr_drm_point geom_to_pr;

   struct pvr_drm_syncs geom_syncs, pr_syncs, frag_syncs;
};

struct pvr_drm_fl_desc {
   struct pvr_drm_vma *backing;
   struct pvr_drm_fl *parent;
   uint32_t initial_pages, max_pages, grow_pages, grow_threshold;
};

struct pvr_drm_hwrt_desc {
   struct pvr_drm_fl *local, *global;

   uint32_t width, height, samples, layers;

   uint32_t isp_merge_lower_x, isp_merge_lower_y;
   uint32_t isp_merge_upper_x, isp_merge_upper_y;
   uint32_t isp_merge_scale_x, isp_merge_scale_y;

   uint32_t tpc_stride, tpc_size;
   uint32_t rgn_header_size;

   pvr_dev_addr_t vheap_table, rtc, tpc;

   struct {
      pvr_dev_addr_t pm_mlist, macrotile_array, rgn_header;
   } rt_data[2];
};

struct pvr_drm_ctx_desc {
   /* DRM_PVR_CTX_TYPE_* */
   uint32_t type;
   /* DRM_PVR_CTX_PRIORITY_* */
   int32_t priority;
   uint32_t flags;

   const void *static_state;
   uint32_t static_state_len;

   /* Only valid for DRM_PVR_CTX_TYPE_RENDER. */
   pvr_dev_addr_t callstack;
};

/* Device lifecycle. All functions return 0 or a negative errno. */

int pvr_drm_open_fd(int render_fd,
                    unsigned alloc_scope,
                    const struct pvr_drm_alloc *alloc,
                    struct pvr_drm **drm_out);
int pvr_drm_open_borrowed_fd(int render_fd,
                            unsigned alloc_scope,
                            const struct pvr_drm_alloc *alloc,
                            struct pvr_drm **drm_out);
void pvr_drm_close(struct pvr_drm *drm);

int pvr_drm_fd(const struct pvr_drm *drm);
const struct pvr_device_info *pvr_drm_info(const struct pvr_drm *drm);
const struct pvr_device_runtime_info *
pvr_drm_runtime(const struct pvr_drm *drm);
int pvr_drm_device_info_init(struct pvr_drm *drm);

struct pvr_drm_heap *pvr_drm_heap(struct pvr_drm *drm,
                                  enum drm_pvr_heap_id heap_id);
pvr_dev_addr_t pvr_drm_heap_base_addr(const struct pvr_drm_heap *heap);
uint64_t pvr_drm_heap_size(const struct pvr_drm_heap *heap);
uint64_t pvr_drm_heap_static_data_carveout_size(const struct pvr_drm_heap *heap);
uint32_t pvr_drm_heap_page_size(const struct pvr_drm_heap *heap);
uint32_t pvr_drm_heap_log2_page_size(const struct pvr_drm_heap *heap);
const struct pvr_drm_static_data_offsets *
pvr_drm_heap_static_data(const struct pvr_drm_heap *heap);

/* Static data carveout memory. */

int pvr_drm_static_memory_alloc(struct pvr_drm *drm);
void pvr_drm_static_memory_free(struct pvr_drm *drm);
struct pvr_drm_vma *pvr_drm_static_vma(struct pvr_drm *drm,
                                       enum drm_pvr_heap_id heap_id);

/* Install the firmware programs shared by all frontends into the static data
 * carveouts. Must be called after pvr_drm_device_info_init().
 */
int pvr_drm_static_memory_fill(struct pvr_drm *drm,
                               const struct pvr_device_info *dev_info);

/* Buffer objects. */

int pvr_drm_bo_create(struct pvr_drm *drm,
                      uint64_t size,
                      uint64_t alignment,
                      uint64_t flags,
                      struct pvr_drm_bo **bo_out);
int pvr_drm_bo_import(struct pvr_drm *drm,
                      int prime_fd,
                      struct pvr_drm_bo **bo_out);
int pvr_drm_bo_export(struct pvr_drm_bo *bo, int *fd_out);
int pvr_drm_bo_map(struct pvr_drm_bo *bo, void *addr, void **map_out);
int pvr_drm_bo_unmap(struct pvr_drm_bo *bo, bool reserve);
void pvr_drm_bo_ref(struct pvr_drm_bo *bo);
void pvr_drm_bo_unref(struct pvr_drm_bo *bo);
uint64_t pvr_drm_bo_size(const struct pvr_drm_bo *bo);

/* Accounted GEM bytes of this DRM instance: canonical BO creation plus first
 * imports, minus real GEM closes. This is a conservative byte count, not a
 * measure of physical residency.
 */
uint64_t pvr_drm_resident_bytes(const struct pvr_drm *drm);
uint64_t pvr_drm_resident_peak_bytes(const struct pvr_drm *drm);

/* BOs that may be observed outside this process (imports, scanout/display
 * and exported handles) are shared: CPU cache maintenance can no longer be
 * assumed coherent just because the exporter does not implement it.
 */
void pvr_drm_bo_mark_shared(struct pvr_drm_bo *bo);
bool pvr_drm_bo_is_shared(const struct pvr_drm_bo *bo);

/*
 * Frontend attachment point for the per-GEM-handle identity record. The DRM
 * backend keeps one record per handle; frontends can attach their own object
 * so repeated imports of the same dma-buf keep a single frontend identity.
 */
void pvr_drm_bo_set_frontend(struct pvr_drm_bo *bo, void *frontend);
void *pvr_drm_bo_frontend(const struct pvr_drm_bo *bo);

/* Device virtual memory. */

int pvr_drm_vma_alloc(struct pvr_drm_heap *heap,
                      uint64_t size,
                      uint64_t alignment,
                      struct pvr_drm_vma **vma_out);
int pvr_drm_vma_alloc_carveout(struct pvr_drm_heap *heap,
                               pvr_dev_addr_t carveout_dev_addr,
                               uint64_t size,
                               uint64_t alignment,
                               struct pvr_drm_vma **vma_out);
int pvr_drm_vma_map(struct pvr_drm_vma *vma,
                    struct pvr_drm_bo *bo,
                    uint64_t offset,
                    uint64_t size,
                    pvr_dev_addr_t *dev_addr_out);
int pvr_drm_vma_unmap(struct pvr_drm_vma *vma);
void pvr_drm_vma_free(struct pvr_drm_vma *vma);
uint64_t pvr_drm_vma_mapped_size(const struct pvr_drm_vma *vma);
pvr_dev_addr_t pvr_drm_vma_addr(const struct pvr_drm_vma *vma);
uint64_t pvr_drm_vma_size(const struct pvr_drm_vma *vma);
struct pvr_drm_heap *pvr_drm_vma_heap(const struct pvr_drm_vma *vma);
struct pvr_drm_bo *pvr_drm_vma_bo(const struct pvr_drm_vma *vma);

/* Kernel objects. */

int pvr_drm_fl_create(struct pvr_drm *drm,
                      const struct pvr_drm_fl_desc *desc,
                      struct pvr_drm_fl **fl_out);
void pvr_drm_fl_destroy(struct pvr_drm_fl *fl);

int pvr_drm_hwrt_create(struct pvr_drm *drm,
                        const struct pvr_drm_hwrt_desc *desc,
                        struct pvr_drm_hwrt **hwrt_out);
void pvr_drm_hwrt_destroy(struct pvr_drm_hwrt *hwrt);

int pvr_drm_ctx_create(struct pvr_drm *drm,
                       const struct pvr_drm_ctx_desc *desc,
                       struct pvr_drm_ctx **ctx_out);
void pvr_drm_ctx_destroy(struct pvr_drm_ctx *ctx);

/* Job submission. */

int pvr_drm_render_submit(struct pvr_drm_ctx *ctx,
                          const struct pvr_drm_render_submit *submit);
int pvr_drm_submit(struct pvr_drm_ctx *ctx,
                   const struct pvr_drm_stream *streams,
                   const struct pvr_drm_syncs *syncs,
                   unsigned count);
/* Checked submission: retry once on a known transient pre-push rejection.
 * If acceptance is unproven, set uncertain and leave ownership to the caller.
 */
int pvr_drm_render_submit_checked(struct pvr_drm_ctx *ctx,
                                  const struct pvr_drm_render_submit *submit,
                                  bool *uncertain);
int pvr_drm_submit_checked(struct pvr_drm_ctx *ctx,
                           const struct pvr_drm_stream *stream,
                           const struct pvr_drm_syncs *syncs,
                           bool *uncertain);
int pvr_drm_sync_join(struct pvr_drm *drm,
                      const struct pvr_drm_point *waits,
                      unsigned wait_count,
                      struct pvr_drm_point signal);

#endif /* PVR_DRM_H */
