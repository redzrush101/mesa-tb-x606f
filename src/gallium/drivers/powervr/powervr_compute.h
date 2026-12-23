/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_COMPUTE_H
#define POWERVR_COMPUTE_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"

#include "pvr_types.h"
#include "winsys/pvr_drm.h"

#include "powervr_pool.h"

struct pipe_context;
struct pipe_grid_info;
struct pipe_resource;
struct powervr_context;
struct powervr_compute_pending;
struct powervr_screen;
struct pvr_device_info;

/* One shared-register A/B context state: the PDS store and resume programs
 * and the USC code they kick, referenced by the compute context's static
 * state for its whole lifetime.
 */
struct powervr_compute_sr {
   struct powervr_pool_alloc store_usc;
   struct powervr_pool_alloc load_usc;
   struct powervr_pds_upload store_pds;
   struct powervr_pds_upload load_pds;

   struct pvr_drm_bo *state_bo;
   struct pvr_drm_vma *state_vma;
};

struct powervr_compute_ctx {
   struct pvr_drm_ctx *ctx;

   /* Shared register file that the context switches to and from. */
   struct pvr_drm_bo *state_bo;
   struct pvr_drm_vma *state_vma;

   /* Zero-filled page system used to initialize shared memory. */
   struct pvr_drm_bo *zero_bo;
   struct pvr_drm_vma *zero_vma;
   pvr_dev_addr_t zero_addr;

   struct powervr_compute_sr sr[2];

   struct powervr_pds_upload fence_terminate_pds;

   uint32_t usc_unified_size;

   /* Highest shared-register count seen by a dispatch; the firmware uses it
    * to size the context preserve area.
    */
   uint32_t max_shared_regs;

   /* Submissions whose completion wait failed: their storage may still be in
    * use by the GPU, so it is retained until teardown proves completion.
    */
   struct powervr_compute_pending *pending;

   /* A completion wait failed permanently: the GPU state is unknown, so no
    * further dispatch may be launched until teardown.
    */
   bool failed;
};

/* A PDS data section size is handled in dwords, while the CDM context store /
 * terminate / resume fields take 16-byte units: convert through bytes and
 * round up instead of dividing dwords by a byte unit.
 */
uint32_t powervr_cdm_pds_data_units(uint32_t data_dw);

/* Emit the ordinary PDS fence kernel followed by STREAM_TERMINATE. */
void powervr_cdm_emit_end(uint32_t **dw, const struct powervr_pds_upload *fence);

/* Byte lengths of the CDM firmware stream: main (before the extended header)
 * and total submitted size.
 */
void powervr_compute_fw_stream_lengths(const struct pvr_device_info *dev_info,
                                       uint32_t *main_len_out,
                                       uint32_t *total_len_out);

/* Validate a glDispatchComputeIndirect argument block: a buffer resource with
 * a dword-aligned 12-byte record fully inside its range.
 */
bool powervr_indirect_args_valid(const struct pipe_resource *res,
                                 uint64_t offset);

bool powervr_compute_ctx_init(struct powervr_screen *screen,
                              struct powervr_compute_ctx *compute);
void powervr_compute_ctx_fini(struct powervr_compute_ctx *compute);
void powervr_compute_ctx_drain(struct powervr_context *ctx);
/* Non-blocking reap of retained compute submissions whose fence signalled. */
void powervr_compute_ctx_reap(struct powervr_context *ctx);
/* Checked wait on the oldest retained compute submission and release it.
 * Returns false (and retains it) when completion cannot be proven. */
bool powervr_compute_ctx_wait_oldest(struct powervr_context *ctx);
/* Does any retained (failed-wait) compute submission touch bo with a
 * conflicting access? */
bool powervr_compute_ctx_accesses_bo(struct powervr_context *ctx,
                                     struct pvr_drm_bo *bo,
                                     bool write);

void powervr_compute_init(struct pipe_context *pctx);
void powervr_launch_grid(struct pipe_context *pctx,
                         const struct pipe_grid_info *info);

#endif /* POWERVR_COMPUTE_H */
