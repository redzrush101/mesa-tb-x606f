/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_RESOURCE_H
#define POWERVR_RESOURCE_H

#include <stdint.h>

#include "pipe/p_state.h"

#include "pvr_types.h"

#include "powervr_layout.h"

struct pvr_drm_bo;
struct pvr_drm_vma;
struct renderonly_scanout;

struct powervr_slice {
   uint64_t offset;
   unsigned pitch;
   uint64_t layer_stride;
};

struct powervr_resource {
   struct pipe_resource base;

   struct pvr_drm_bo *bo;
   struct pvr_drm_vma *vma;
   struct renderonly_scanout *scanout;

   uint64_t modifier;
   uint64_t size;

   /* Byte offset of the resource inside the BO for CPU mappings. The GPU
    * address already points at the mapped range.
    */
   uint64_t cpu_offset;

   bool is_imported;

   /* GPU virtual address of the mapped resource (including any intra-page
    * offset that the kernel placed in the VMA).
    */
   pvr_dev_addr_t dev_addr;

   struct powervr_layout layout;
   struct powervr_slice level[PIPE_MAX_TEXTURE_LEVELS];
};

static inline struct powervr_resource *
powervr_resource(struct pipe_resource *pres)
{
   return (struct powervr_resource *)pres;
}

void powervr_resource_screen_init(struct pipe_screen *pscreen);

#endif /* POWERVR_RESOURCE_H */
