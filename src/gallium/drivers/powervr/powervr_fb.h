/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_FB_H
#define POWERVR_FB_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

#include "pvr_types.h"

struct pvr_drm_bo;
struct pvr_drm_fl;
struct pvr_drm_hwrt;
struct pvr_drm_vma;
struct powervr_context;
struct powervr_screen;

/* One hardware render target dataset. GE8320 datasets are GPU metadata, not
 * images, so geometry can only be repurposed when no batch is using it.
 */
struct powervr_dataset {
   struct powervr_screen *screen;
   unsigned refcount;

   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t layers;

   struct pvr_drm_fl *local_fl;
   struct pvr_drm_vma *local_fl_vma;
   struct pvr_drm_hwrt *hwrt;

   struct pvr_drm_bo *mlist_bo;
   struct pvr_drm_vma *mlist_vma;

   struct pvr_drm_bo *tpc_bo;
   struct pvr_drm_vma *tpc_vma;

   struct pvr_drm_bo *vheap_bo;
   struct pvr_drm_vma *vheap_vma;

   struct pvr_drm_bo *rgn_bo;
   struct pvr_drm_vma *rgn_vma;

   uint64_t mlist_size;
   uint64_t tpc_size;
   uint64_t rgn_stride;
   uint32_t tpc_stride;

   pvr_dev_addr_t vheap_addr;
   pvr_dev_addr_t tpc_addr;
   pvr_dev_addr_t mlist_addr[2];
   pvr_dev_addr_t rgn_addr[2];

   /* Two data slots; rotate only after an accepted submit with a final
    * fragment job.
    */
   uint32_t rt_data_index;
};

struct powervr_attachment {
   enum pipe_format format;
   uint32_t level;
   uint32_t first_layer;
   uint32_t last_layer;

   pvr_dev_addr_t addr;
   uint32_t pitch;
   /* Logical extent of the surface (clipping). */
   uint32_t width;
   uint32_t height;
   /* Physical extent of the allocated mip level (twiddle/PBE addressing). */
   uint32_t phys_width;
   uint32_t phys_height;
   uint32_t phys_depth; /* Nonzero for a 3D-twiddled mip. */

   /* Byte size of one layer, used by the ZLS load/store strides. */
   uint64_t layer_size;

   /* Memory channel order is BGRA rather than RGBA. */
   bool bgra;
   bool is_x8;
   bool twiddled;
   bool present;
   /* Dense index among the present color attachments (PBE/EOT emit). */
   uint32_t emit_index;
};

/* Retired framebuffer states kept for exact rebinds (A/B/A and multipass
 * rotation). An entry is only reusable once no in-flight batch references it.
 */
#define POWERVR_FB_IDLE_ENTRIES 4

struct powervr_idle_fb {
   struct powervr_framebuffer_state *fb;
   uint64_t bytes;
   uint64_t last_used;
};

struct powervr_framebuffer_state {
   struct pipe_framebuffer_state base;
   unsigned refcount;

   struct powervr_dataset *rt;
   struct powervr_attachment att[PIPE_MAX_COLOR_BUFS];
   /* Gallium color buffer span (holes included). */
   unsigned nr_atts;
   /* Number of non-hole attachments. */
   unsigned nr_present;

   /* Depth/stencil attachment (packed formats use one allocation). */
   struct powervr_attachment zs;
   bool has_zs;
};

struct powervr_dataset *
powervr_dataset_create(struct powervr_context *ctx,
                       uint32_t width,
                       uint32_t height,
                       uint32_t samples,
                       uint32_t layers,
                       bool *recover_budget);
void powervr_dataset_ref(struct powervr_dataset *rt);
void powervr_dataset_unref(struct powervr_dataset *rt);

void powervr_framebuffer_state_set(struct pipe_context *pctx,
                                   const struct pipe_framebuffer_state *fb);
struct powervr_framebuffer_state *
powervr_framebuffer_state_create(struct powervr_context *ctx,
                                 const struct pipe_framebuffer_state *fb);
void powervr_framebuffer_state_ref(struct powervr_framebuffer_state *fb);
void powervr_framebuffer_state_unref(struct powervr_framebuffer_state *fb);

/* Release idle framebuffer states that are not referenced elsewhere. */
void powervr_framebuffer_trim_idle(struct powervr_context *ctx);

/* Context-local idle list of complete framebuffer states, keyed by exact
 * immutable attachment identity. Insert takes over one reference.
 */
void powervr_framebuffer_idle_insert(struct powervr_context *ctx,
                                     struct powervr_framebuffer_state *fb);
struct powervr_framebuffer_state *
powervr_framebuffer_idle_lookup(struct powervr_context *ctx,
                                const struct pipe_framebuffer_state *fb);
void powervr_framebuffer_idle_fini(struct powervr_context *ctx);

/* Dense index of the first present color attachment. The PBE pixel outputs
 * and the background load program are laid out over present attachments
 * only, so this may differ from the Gallium slot 0 when RT0 is a hole.
 */
static inline unsigned
powervr_framebuffer_first_rt(const struct powervr_framebuffer_state *fb)
{
   for (unsigned i = 0; i < fb->nr_atts; i++) {
      if (fb->att[i].present)
         return i;
   }

   return PIPE_MAX_COLOR_BUFS;
}

#endif /* POWERVR_FB_H */
