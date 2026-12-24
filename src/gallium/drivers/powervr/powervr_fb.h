/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_FB_H
#define POWERVR_FB_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"
#include "util/list.h"

#include "pvr_types.h"

#include "powervr_pool.h"

struct pvr_drm_fl;
struct pvr_drm_hwrt;
struct powervr_context;
struct powervr_screen;

/* Creating a dataset costs the CPU milliseconds, so keep idle ones. */
#define POWERVR_MAX_IDLE_DATASETS 64

/* One hardware render target dataset. It holds GPU metadata, not images, so
 * any render target of the same size can use it when no batch does.
 */
struct powervr_dataset {
   struct list_head link; /* Idle list, most recently used first. */
   uint32_t width, height, samples, layers;

   struct pvr_drm_fl *local_fl;
   struct pvr_drm_vma *local_fl_vma;
   struct pvr_drm_hwrt *hwrt;

   struct powervr_local_bo mlist;
   struct powervr_local_bo tpc;
   struct powervr_local_bo vheap;
   struct powervr_local_bo rgn;

   uint64_t rgn_stride;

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
   struct powervr_context *ctx;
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

void powervr_framebuffer_state_set(struct pipe_context *pctx,
                                   const struct pipe_framebuffer_state *fb);
struct powervr_framebuffer_state *
powervr_framebuffer_state_create(struct powervr_context *ctx,
                                 const struct pipe_framebuffer_state *fb);
void powervr_fb_add_color_slot(struct powervr_framebuffer_state *fb, unsigned i);
void powervr_framebuffer_state_ref(struct powervr_framebuffer_state *fb);
void powervr_framebuffer_state_unref(struct powervr_framebuffer_state *fb);

/* Destroy the datasets that no framebuffer uses. */
void powervr_dataset_trim_idle(struct powervr_context *ctx);

#endif /* POWERVR_FB_H */
