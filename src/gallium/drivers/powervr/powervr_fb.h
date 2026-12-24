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

#include "powervr_pool.h"

struct pvr_drm_fl;
struct pvr_drm_hwrt;
struct powervr_context;
struct powervr_screen;

/* One hardware render target dataset. GE8320 datasets are GPU metadata, not
 * images, so geometry can only be repurposed when no batch is using it.
 */
struct powervr_dataset {
   struct powervr_screen *screen;

   uint32_t width;
   uint32_t height;
   uint32_t samples;
   uint32_t layers;

   struct pvr_drm_fl *local_fl;
   struct pvr_drm_vma *local_fl_vma;
   struct pvr_drm_hwrt *hwrt;

   struct powervr_local_bo mlist;
   struct powervr_local_bo tpc;
   struct powervr_local_bo vheap;
   struct powervr_local_bo rgn;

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

   bool is_x8;
   bool twiddled;
   bool present;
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

/* Output register layout is immutable for the lifetime of the framebuffer.
 * Batch load/store masks select slots without changing their prefixes.
 */
struct powervr_color_slot {
   enum pipe_format format;
   uint8_t reg;
   uint8_t clear_reg;
   uint8_t dwords;
};

struct powervr_framebuffer_state {
   struct pipe_framebuffer_state base;
   unsigned refcount;

   struct powervr_dataset *rt;
   struct powervr_attachment att[PIPE_MAX_COLOR_BUFS];
   struct powervr_color_slot color[PIPE_MAX_COLOR_BUFS];
   uint32_t color_mask;
   unsigned color_dwords;
   unsigned clear_dwords;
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

void powervr_framebuffer_state_set(struct pipe_context *pctx,
                                   const struct pipe_framebuffer_state *fb);
struct powervr_framebuffer_state *
powervr_framebuffer_state_create(struct powervr_context *ctx,
                                 const struct pipe_framebuffer_state *fb);
void powervr_fb_add_color_slot(struct powervr_framebuffer_state *fb, unsigned i);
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

#endif /* POWERVR_FB_H */
