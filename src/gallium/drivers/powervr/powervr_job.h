/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_JOB_H
#define POWERVR_JOB_H

#include <stdint.h>

#include "pipe/p_defines.h"

#include "pvr_types.h"
#include "winsys/pvr_drm.h"

#include "powervr_pool.h"

struct powervr_screen;

#define POWERVR_SR_STATE_SIZE 16384
#define POWERVR_SR_RESERVE_SIZE 48
#define POWERVR_PT_STATE_SIZE 128

/* TPU border colour palette: 64 entries of 4096 bytes. */
#define POWERVR_BORDER_TABLE_ENTRIES 64
#define POWERVR_BORDER_TABLE_ENTRY_SIZE 4096
#define POWERVR_BORDER_TABLE_SIZE \
   (POWERVR_BORDER_TABLE_ENTRIES * POWERVR_BORDER_TABLE_ENTRY_SIZE)

struct powervr_job_programs {
   struct powervr_pds_upload sr_store_pds;
   struct powervr_pds_upload sr_load_pds;
   struct powervr_pds_upload pt_store_pds;
   struct powervr_pds_upload pt_load_pds;

   struct powervr_local_bo sr_state;
   struct powervr_local_bo pt_state;

   uint32_t usc_unified_size;
};

struct powervr_job_ctx {
   struct pvr_drm_ctx *ctx;

   struct powervr_local_bo callstack;
   struct powervr_local_bo vdm_state;
   struct powervr_local_bo geom_state;
   struct powervr_local_bo border;

   /* Shared-storing code and the store/resume USC binaries stay resident for
    * the lifetime of the render context; release them in fini.
    */
   struct powervr_pool_alloc sr_code;
   struct powervr_pool_alloc sr_store_usc;
   struct powervr_pool_alloc sr_load_usc;

   struct powervr_job_programs programs[2];
};

bool powervr_job_ctx_init(struct powervr_screen *screen,
                          struct powervr_job_ctx *job);
void powervr_job_ctx_fini(struct powervr_job_ctx *job);

#endif /* POWERVR_JOB_H */
