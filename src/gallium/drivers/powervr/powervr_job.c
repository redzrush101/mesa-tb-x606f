/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_job.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <xf86drm.h>

#include "drm-uapi/pvr_drm.h"

#include "util/log.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

#include "common/pvr_device_info.h"
#include "common/pvr_rogue_fw.h"
#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"
#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_compute.h"
#include "pdsc/programs/pdsc_descriptor.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)
#include "csbgen/rogue/vdm.h"
#include "csbgen/rogue/cdm.h"
#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/kmd_stream.h"
#include "csbgen/rogue/lls.h"
#include "pdsc/programs/pdsc_fence.h"
#include "pdsc/programs/pdsc_pt.h"
#include "pco/pco_data.h"
#include "pco_uscgen_programs.h"
#include "pds/pvr_pds.h"
#include "winsys/pvr_drm.h"

#include "powervr_batch.h"
#include "powervr_compute.h"
#include "powervr_context.h"
#include "powervr_draw.h"
#include "powervr_fence.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"

#define POWERVR_VDM_CALLSTACK_SIZE 8
#define POWERVR_VDM_STATE_SIZE 92
#define POWERVR_GEOM_STATE_SIZE 484
#define POWERVR_CONTEXT_ALIGNMENT 64

static bool
powervr_bo_vma_create(struct powervr_screen *screen,
                      uint64_t size,
                      uint64_t alignment,
                      uint64_t flags,
                      bool cpu_map,
                      struct pvr_drm_bo **bo_out,
                      struct pvr_drm_vma **vma_out,
                      void **map_out,
                      pvr_dev_addr_t *dev_addr_out)
{
   struct pvr_drm_heap *heap =
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   int ret;

   ret = pvr_drm_bo_create(screen->drm, size, alignment, flags, bo_out);
   if (ret)
      return false;

   ret = pvr_drm_vma_alloc(heap, size, alignment, vma_out);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(*vma_out, *bo_out, 0, size, dev_addr_out);
   if (ret)
      goto err_vma;

   if (cpu_map) {
      void *map;

      ret = pvr_drm_bo_map(*bo_out, NULL, &map);
      if (ret)
         goto err_unmap;

      if (map_out)
         *map_out = map;
   }

   return true;

err_unmap:
   pvr_drm_vma_unmap(*vma_out);

err_vma:
   pvr_drm_vma_free(*vma_out);

err_bo:
   pvr_drm_bo_unref(*bo_out);

   return false;
}

static void
powervr_bo_vma_destroy(struct pvr_drm_bo *bo,
                      struct pvr_drm_vma *vma,
                      bool mapped)
{
   if (mapped)
      pvr_drm_bo_unmap(bo, false);

   pvr_drm_vma_unmap(vma);
   pvr_drm_vma_free(vma);
   pvr_drm_bo_unref(bo);
}

static bool
powervr_job_programs_init(struct powervr_screen *screen,
                          struct powervr_job_programs *programs,
                          pdsc_program *sr_store,
                          pdsc_program *sr_load,
                          uint32_t sr_code_offset,
                          uint32_t sr_usc_store_offset,
                          uint32_t sr_usc_load_offset,
                          uint32_t sr_store_temps,
                          uint32_t sr_load_temps)
{
   const uint32_t sr_state_size =
      POWERVR_SR_STATE_SIZE + POWERVR_SR_RESERVE_SIZE;
   pvr_dev_addr_t sr_addr, pt_addr;
   struct powervr_pds_upload pds;
   pdsc_program *pt_program;
   uint32_t *data;

   if (!powervr_bo_vma_create(screen,
                              sr_state_size,
                              64,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              true,
                              &programs->sr_state_bo,
                              &programs->sr_state_vma,
                              (void **)&data,
                              &sr_addr))
      return false;

   memset(data, 0, sr_state_size);

   if (!powervr_bo_vma_create(screen,
                              POWERVR_PT_STATE_SIZE,
                              16,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              true,
                              &programs->pt_state_bo,
                              &programs->pt_state_vma,
                              (void **)&data,
                              &pt_addr))
      goto err_sr;

   memset(data, 0, POWERVR_PT_STATE_SIZE);

   programs->usc_unified_size =
      DIV_ROUND_UP(64, ROGUE_VDMCTRL_PDS_STATE0_USC_UNIFIED_SIZE_UNIT_SIZE);

   /* Store program. */
   if (!powervr_pool_upload_pds(&screen->pds_pool,
                           sr_store,
                           0,
                           pdsc_program_data(sr_store),
                           pdsc_program_data_size(sr_store),
                           &pds))
      goto err_pt;

   programs->sr_store_pds = pds;
   pdsc_patch_shared_storing(
      sr_store,
      &(struct pdsc_shared_storing_arguments){
         .values = { sr_addr.addr, sr_addr.addr + POWERVR_SR_RESERVE_SIZE },
         .temps = sr_store_temps,
         .addr = sr_usc_store_offset,
      },
      pds.map);

   if (!powervr_pool_upload_pds(&screen->pds_pool,
                           sr_load,
                           0,
                           pdsc_program_data(sr_load),
                           pdsc_program_data_size(sr_load),
                           &pds))
      goto err_sr_store;

   programs->sr_load_pds = pds;
   pdsc_patch_shared_storing(
      sr_load,
      &(struct pdsc_shared_storing_arguments){
         .values = { sr_addr.addr, sr_addr.addr + POWERVR_SR_RESERVE_SIZE },
         .temps = sr_load_temps,
         .addr = sr_usc_load_offset,
      },
      pds.map);

   /* PT store. */
   pt_program = pdsc_precomp_pt_store_variant(NULL, 0);
   if (!powervr_pool_upload_pds(&screen->pds_pool,
                           pt_program,
                           0,
                           pdsc_program_data(pt_program),
                           pdsc_program_data_size(pt_program),
                           &pds)) {
      ralloc_free(pt_program);
      goto err_sr_load;
   }

   programs->pt_store_pds = pds;
   pdsc_patch_pt_store(
      pt_program,
      &(struct pdsc_pt_arguments){
         .buffer_addr = pt_addr.addr,
         .buffer_count = POWERVR_PT_STATE_SIZE,
      },
      pds.map);
   ralloc_free(pt_program);

   /* PT load. */
   pt_program = pdsc_precomp_pt_load_variant(NULL, 0);
   if (!powervr_pool_upload_pds(&screen->pds_pool,
                           pt_program,
                           0,
                           pdsc_program_data(pt_program),
                           pdsc_program_data_size(pt_program),
                           &pds)) {
      ralloc_free(pt_program);
      goto err_pt_store;
   }

   programs->pt_load_pds = pds;
   pdsc_patch_pt_load(
      pt_program,
      &(struct pdsc_pt_arguments){
         .buffer_addr = pt_addr.addr,
         .buffer_count = POWERVR_PT_STATE_SIZE,
      },
      pds.map);
   ralloc_free(pt_program);

   return true;

err_pt_store:
   powervr_pool_alloc_unref(&programs->pt_store_pds.alloc);

err_sr_load:
   powervr_pool_alloc_unref(&programs->sr_load_pds.alloc);

err_sr_store:
   powervr_pool_alloc_unref(&programs->sr_store_pds.alloc);

err_pt:
   powervr_bo_vma_destroy(programs->pt_state_bo, programs->pt_state_vma, true);

err_sr:
   powervr_bo_vma_destroy(programs->sr_state_bo, programs->sr_state_vma, true);

   return false;
}

bool powervr_job_ctx_init(struct powervr_screen *screen,
                          struct powervr_job_ctx *job)
{
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct pvr_drm_ctx_desc desc;
   struct powervr_job_programs *programs;
   struct pvr_rogue_render_ctx_static_state static_state;
   struct pvr_rogue_render_ctx_static_state_params params = { 0 };
   pdsc_program *shared_storing;
   struct powervr_pds_upload sr_code;
   struct powervr_pool_alloc sr_store_usc, sr_load_usc;
   uint32_t sr_code_offset, sr_store_off, sr_load_off;
   unsigned completed_programs = 0;
   uint8_t static_state_stream[192];
   const pco_precomp_data *precomp;
   pvr_dev_addr_t addr;
   int ret;

   memset(job, 0, sizeof(*job));
   job->engine = POWERVR_JOB_RENDER;

   if (!powervr_bo_vma_create(screen,
                              POWERVR_VDM_CALLSTACK_SIZE,
                              POWERVR_CONTEXT_ALIGNMENT,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              false,
                              &job->callstack_bo,
                              &job->callstack_vma,
                              NULL,
                              &addr))
      return false;

   if (!powervr_bo_vma_create(screen,
                              POWERVR_VDM_STATE_SIZE,
                              16,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              true,
                              &job->vdm_state_bo,
                              &job->vdm_state_vma,
                              NULL,
                              NULL))
      goto err_callstack;

   if (!powervr_bo_vma_create(screen,
                              POWERVR_GEOM_STATE_SIZE,
                              16,
                              DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                              true,
                              &job->geom_state_bo,
                              &job->geom_state_vma,
                              NULL,
                              NULL))
      goto err_vdm;

   {
      void *border_map;

      if (!powervr_bo_vma_create(screen,
                                 POWERVR_BORDER_TABLE_SIZE,
                                 64,
                                 DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                                 true,
                                 &job->border_bo,
                                 &job->border_vma,
                                 &border_map,
                                 &addr))
         goto err_geom;

      job->border_map = border_map;
      powervr_border_table_init(job, pvr_drm_info(screen->drm), addr);
   }

   /* Shared storing PDS code, referenced by the static context state. */
   shared_storing = pdsc_precomp_shared_storing_variant(NULL, 0);
   const bool sr_code_ok = powervr_pool_upload_pds(&screen->pds_pool,
                                                   shared_storing,
                                                   64,
                                                   NULL,
                                                   0,
                                                   &sr_code);

   /* The upload copied the program; the context state references the copy. */
   ralloc_free(shared_storing);
   if (!sr_code_ok)
      goto err_border;

   sr_code_offset = sr_code.code_offset;

   const pvr_dev_addr_t usc_base =
      pvr_drm_heap_base_addr(pvr_drm_heap(screen->drm, DRM_PVR_HEAP_USC_CODE));

   precomp = (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
   if (!powervr_pool_upload_usc(&screen->usc_pool,
                                precomp->binary,
                                precomp->size_dwords * sizeof(uint32_t),
                                &sr_store_usc))
      goto err_sr_code;
   sr_store_off = sr_store_usc.dev_addr.addr - usc_base.addr;

   precomp = (const pco_precomp_data *)pco_usclib_common[CS_LOAD_SR_256_COMMON];
   if (!powervr_pool_upload_usc(&screen->usc_pool,
                                precomp->binary,
                                precomp->size_dwords * sizeof(uint32_t),
                                &sr_load_usc))
      goto err_sr_store_usc;
   sr_load_off = sr_load_usc.dev_addr.addr - usc_base.addr;

   for (unsigned i = 0; i < ARRAY_SIZE(job->programs); i++) {
      programs = &job->programs[i];

      precomp = (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
      pdsc_program *sr_program = pdsc_precomp_shared_storing_variant(NULL, 0);
      if (!powervr_job_programs_init(screen,
                                     programs,
                                     sr_program,
                                     sr_program,
                                     sr_code_offset,
                                     sr_store_off,
                                     sr_load_off,
                                     precomp->temps,
                                     ((const pco_precomp_data *)
                                         pco_usclib_common[CS_LOAD_SR_256_COMMON])
                                        ->temps)) {
         ralloc_free(sr_program);
         goto err_sr_load_usc;
      }
      ralloc_free(sr_program);
      completed_programs++;

      params.programs[i].store_pds = (struct pvr_rogue_pds_program_info){
         .data_size = programs->sr_store_pds.data_size,
         .data_addr = programs->sr_store_pds.data_offset,
      };
      params.programs[i].resume_pds = (struct pvr_rogue_pds_program_info){
         .data_size = programs->sr_load_pds.data_size,
         .data_addr = programs->sr_load_pds.data_offset,
      };
      params.programs[i].store_pt = (struct pvr_rogue_pds_program_info){
         .data_size = programs->pt_store_pds.data_size,
         .data_addr = programs->pt_store_pds.data_offset,
      };
      params.programs[i].resume_pt = (struct pvr_rogue_pds_program_info){
         .data_size = programs->pt_load_pds.data_size,
         .data_addr = programs->pt_load_pds.data_offset,
      };
      params.programs[i].usc_unified_size = programs->usc_unified_size;
   }

   params.vdm_ctx_state_base = pvr_drm_vma_addr(job->vdm_state_vma);
   params.geom_ctx_state_base = pvr_drm_vma_addr(job->geom_state_vma);
   params.sr_code_addr = PVR_DEV_ADDR(sr_code_offset);

   pvr_rogue_render_ctx_static_state_init(&params, &static_state);

   /* Serialize the 192-byte static context state stream: header length,
    * the VDM/geometry state bases, an unused resume address and two geometry
    * groups of ten u64 words each.
    */
   {
      uint64_t *stream = (uint64_t *)static_state_stream;

      memset(stream, 0, sizeof(static_state_stream));
      stream[0] = sizeof(static_state_stream);
      stream[1] = static_state.vdm_ctx_state_base_addr;
      stream[2] = 0;
      stream[3] = static_state.geom_ctx_state_base_addr;

      for (uint32_t i = 0; i < ARRAY_SIZE(static_state.geom_state); i++) {
         uint64_t *group = &stream[4 + i * 10];

         group[0] = static_state.geom_state[i].vdm_ctx_store_task0;
         group[1] = static_state.geom_state[i].vdm_ctx_store_task1;
         group[2] = static_state.geom_state[i].vdm_ctx_store_task2;
         /* store_task{3,4} unused. */
         group[5] = static_state.geom_state[i].vdm_ctx_resume_task0;
         group[6] = static_state.geom_state[i].vdm_ctx_resume_task1;
         group[7] = static_state.geom_state[i].vdm_ctx_resume_task2;
      }
   }

   desc = (struct pvr_drm_ctx_desc){
      .type = DRM_PVR_CTX_TYPE_RENDER,
      .priority = DRM_PVR_CTX_PRIORITY_NORMAL,
      .static_state = static_state_stream,
      .static_state_len = sizeof(static_state_stream),
      .callstack = pvr_drm_vma_addr(job->callstack_vma),
   };

   ret = pvr_drm_ctx_create(screen->drm, &desc, &job->ctx);
   if (ret)
      goto err_programs;

   /* The context state and the shared-storing PDS programs reference these
    * allocations for their whole lifetime; hand them to the job so fini can
    * release them.
    */
   job->sr_code = sr_code.alloc;
   job->sr_store_usc = sr_store_usc;
   job->sr_load_usc = sr_load_usc;

   (void)dev_info;

   return true;

err_programs:
   /* Only groups that powervr_job_programs_init() completed are fully
    * initialized: a failed group already unwound its own allocations and
    * must not be visited again.
    */
   for (unsigned i = 0; i < completed_programs; i++) {
      powervr_pool_alloc_unref(&job->programs[i].pt_load_pds.alloc);
      powervr_pool_alloc_unref(&job->programs[i].pt_store_pds.alloc);
      powervr_pool_alloc_unref(&job->programs[i].sr_load_pds.alloc);
      powervr_pool_alloc_unref(&job->programs[i].sr_store_pds.alloc);
      powervr_bo_vma_destroy(job->programs[i].pt_state_bo,
                             job->programs[i].pt_state_vma,
                             true);
      powervr_bo_vma_destroy(job->programs[i].sr_state_bo,
                             job->programs[i].sr_state_vma,
                             true);
   }

err_sr_load_usc:
   powervr_pool_alloc_unref(&sr_load_usc);

err_sr_store_usc:
   powervr_pool_alloc_unref(&sr_store_usc);

err_sr_code:
   powervr_pool_alloc_unref(&sr_code.alloc);

err_border:
   powervr_bo_vma_destroy(job->border_bo, job->border_vma, true);

err_geom:
   powervr_bo_vma_destroy(job->geom_state_bo, job->geom_state_vma, true);

err_vdm:
   powervr_bo_vma_destroy(job->vdm_state_bo, job->vdm_state_vma, true);

err_callstack:
   powervr_bo_vma_destroy(job->callstack_bo, job->callstack_vma, false);

   return false;
}

void powervr_job_ctx_fini(struct powervr_job_ctx *job)
{
   if (job->ctx)
      pvr_drm_ctx_destroy(job->ctx);

   for (unsigned i = 0; i < ARRAY_SIZE(job->programs); i++) {
      struct powervr_job_programs *programs = &job->programs[i];

      if (!programs->sr_state_bo)
         continue;

      powervr_pool_alloc_unref(&programs->pt_load_pds.alloc);
      powervr_pool_alloc_unref(&programs->pt_store_pds.alloc);
      powervr_pool_alloc_unref(&programs->sr_load_pds.alloc);
      powervr_pool_alloc_unref(&programs->sr_store_pds.alloc);

      powervr_bo_vma_destroy(programs->pt_state_bo,
                             programs->pt_state_vma, true);
      powervr_bo_vma_destroy(programs->sr_state_bo,
                             programs->sr_state_vma, true);
   }

   if (job->sr_load_usc.block)
      powervr_pool_alloc_unref(&job->sr_load_usc);
   if (job->sr_store_usc.block)
      powervr_pool_alloc_unref(&job->sr_store_usc);
   if (job->sr_code.block)
      powervr_pool_alloc_unref(&job->sr_code);

   powervr_bo_vma_destroy(job->border_bo, job->border_vma, true);
   powervr_bo_vma_destroy(job->geom_state_bo, job->geom_state_vma, true);
   powervr_bo_vma_destroy(job->vdm_state_bo, job->vdm_state_vma, true);
   powervr_bo_vma_destroy(job->callstack_bo, job->callstack_vma, false);
}
/* ---------------------------------------------------------------------- */
/* Compute (CDM)                                                           */
/* ---------------------------------------------------------------------- */

/* The CDM control stream must not place link/terminate blocks in the last
 * guard bytes of its page-aligned allocation.
 */
#define POWERVR_CDM_GUARD_SIZE 64
#define POWERVR_CDM_STREAM_SIZE 1024
#define POWERVR_COMPUTE_ZERO_SIZE 16384

uint32_t
powervr_cdm_pds_data_units(uint32_t data_dw)
{
   return DIV_ROUND_UP(PVR_DW_TO_BYTES(data_dw),
                       ROGUE_CR_CDM_CONTEXT_PDS1_DATA_SIZE_UNIT_SIZE);
}

/* Pack one command and advance the dword cursor. The block body runs once
 * with `v` in scope, mirroring the render stream macros.
 */
#define POWERVR_CDM_PACK(dw, name)                                           \
   for (struct ROGUE_CDMCTRL_##name v = { ROGUE_CDMCTRL_##name##_header },    \
                            *_once = &v;                                     \
        __builtin_expect(_once != NULL, 1);                                   \
        ({                                                                   \
           ROGUE_CDMCTRL_##name##_pack((dw), &v);                             \
           (dw) += ROGUE_CDMCTRL_##name##_length;                             \
           _once = NULL;                                                     \
        }))

static bool
powervr_compute_bo_create(struct powervr_screen *screen,
                          uint64_t size,
                          uint64_t alignment,
                          struct pvr_drm_bo **bo_out,
                          struct pvr_drm_vma **vma_out,
                          pvr_dev_addr_t *addr_out)
{
   struct pvr_drm_heap *heap = pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   struct pvr_drm_bo *bo = NULL;
   struct pvr_drm_vma *vma = NULL;
   pvr_dev_addr_t addr = PVR_DEV_ADDR_INVALID;
   int ret;

   /* Publish only fully created objects: a failed call leaves every
    * out-parameter null so the caller's cleanup cannot revisit a release.
    */
   *bo_out = NULL;
   *vma_out = NULL;
   if (addr_out)
      *addr_out = PVR_DEV_ADDR_INVALID;

   ret = pvr_drm_bo_create(screen->drm,
                           size,
                           alignment,
                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                           &bo);
   if (ret)
      return false;

   ret = pvr_drm_vma_alloc(heap, size, alignment, &vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(vma, bo, 0, size, &addr);
   if (ret)
      goto err_vma;

   *bo_out = bo;
   *vma_out = vma;
   if (addr_out)
      *addr_out = addr;

   return true;

err_vma:
   pvr_drm_vma_free(vma);

err_bo:
   pvr_drm_bo_unref(bo);
   return false;
}

/* A minimal stand-in for powervr_batch: the descriptor upload helpers only
 * need the context and the shared reference lists.
 */
static void
powervr_compute_batch_init(struct powervr_batch *batch,
                           struct powervr_context *ctx)
{
   memset(batch, 0, sizeof(*batch));
   batch->ctx = ctx;
   powervr_batch_refs_init(batch);
}

static void
powervr_compute_batch_fini(struct powervr_batch *batch)
{
   powervr_batch_refs_fini(batch);
}

static void
powervr_compute_sr_fini(struct powervr_compute_sr *sr)
{
   /* Idempotent: every field is cleared as soon as it is released, so a
    * second fini (an error path followed by the context fini) is a no-op.
    */
   if (sr->load_pds.alloc.block) {
      powervr_pool_alloc_unref(&sr->load_pds.alloc);
      sr->load_pds = (struct powervr_pds_upload){ 0 };
   }
   if (sr->store_pds.alloc.block) {
      powervr_pool_alloc_unref(&sr->store_pds.alloc);
      sr->store_pds = (struct powervr_pds_upload){ 0 };
   }
   if (sr->load_usc.block) {
      powervr_pool_alloc_unref(&sr->load_usc);
      sr->load_usc = (struct powervr_pool_alloc){ 0 };
   }
   if (sr->store_usc.block) {
      powervr_pool_alloc_unref(&sr->store_usc);
      sr->store_usc = (struct powervr_pool_alloc){ 0 };
   }

   if (sr->state_vma) {
      pvr_drm_vma_unmap(sr->state_vma);
      pvr_drm_vma_free(sr->state_vma);
      sr->state_vma = NULL;
   }

   if (sr->state_bo) {
      pvr_drm_bo_unref(sr->state_bo);
      sr->state_bo = NULL;
   }
}

static bool
powervr_compute_sr_init(struct powervr_screen *screen,
                        struct powervr_compute_sr *sr,
                        uint32_t *store_data_size_out)
{
   const pco_precomp_data *store_precomp =
      (const pco_precomp_data *)pco_usclib_common[CS_STORE_SR_1024_COMMON];
   const pco_precomp_data *load_precomp =
      (const pco_precomp_data *)pco_usclib_common[CS_LOAD_SR_256_COMMON];
   const pvr_dev_addr_t usc_base =
      pvr_drm_heap_base_addr(pvr_drm_heap(screen->drm, DRM_PVR_HEAP_USC_CODE));
   struct powervr_compute_sr s = { 0 };
   pdsc_program *store, *load;
   uint32_t store_off, load_off;
   pvr_dev_addr_t state_addr;

   if (!powervr_compute_bo_create(screen,
                                  ROGUE_LLS_USC_SHARED_REGS_BUFFER_SIZE +
                                     ROGUE_LLS_SHARED_REGS_RESERVE_SIZE,
                                  64,
                                  &s.state_bo,
                                  &s.state_vma,
                                  &state_addr))
      return false;

   if (!powervr_pool_upload_usc(&screen->usc_pool,
                               store_precomp->binary,
                               store_precomp->size_dwords * sizeof(uint32_t),
                               &s.store_usc))
      goto err;

   store_off = s.store_usc.dev_addr.addr - usc_base.addr;

   if (!powervr_pool_upload_usc(&screen->usc_pool,
                               load_precomp->binary,
                               load_precomp->size_dwords * sizeof(uint32_t),
                               &s.load_usc))
      goto err;

   load_off = s.load_usc.dev_addr.addr - usc_base.addr;

   store = pdsc_precomp_shared_storing_variant(NULL, 0);
   if (!powervr_pool_upload_pds(&screen->pds_pool,
                                store,
                                0,
                                pdsc_program_data(store),
                                pdsc_program_data_size(store),
                                &s.store_pds)) {
      ralloc_free(store);
      goto err;
   }

   pdsc_patch_shared_storing(
      store,
      &(struct pdsc_shared_storing_arguments){
         .values = { state_addr.addr,
                     state_addr.addr + ROGUE_LLS_SHARED_REGS_RESERVE_SIZE },
         .temps = store_precomp->temps,
         .addr = store_off,
      },
      s.store_pds.map);
   ralloc_free(store);

   load = pdsc_precomp_shared_storing_variant(NULL, 0);
   if (!powervr_pool_upload_pds(&screen->pds_pool,
                                load,
                                0,
                                pdsc_program_data(load),
                                pdsc_program_data_size(load),
                                &s.load_pds)) {
      ralloc_free(load);
      goto err;
   }

   pdsc_patch_shared_storing(
      load,
      &(struct pdsc_shared_storing_arguments){
         .values = { state_addr.addr,
                     state_addr.addr + ROGUE_LLS_SHARED_REGS_RESERVE_SIZE },
         .temps = load_precomp->temps,
         .addr = load_off,
      },
      s.load_pds.map);
   ralloc_free(load);

   /* Everything is complete: publish the group in one step. */
   *store_data_size_out = s.store_pds.data_size;
   *sr = s;
   return true;

err:
   powervr_compute_sr_fini(&s);
   return false;
}

bool
powervr_compute_ctx_init(struct powervr_screen *screen,
                         struct powervr_compute_ctx *compute)
{
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   struct pvr_drm_ctx_desc desc = { 0 };
   uint64_t static_state[8] = { 0 };
   uint32_t *dw = (uint32_t *)&static_state[1];
   uint32_t store_data_size = 0;
   pvr_dev_addr_t state_addr;
   int ret;

   memset(compute, 0, sizeof(*compute));

   compute->usc_unified_size =
      DIV_ROUND_UP(64, ROGUE_VDMCTRL_PDS_STATE0_USC_UNIFIED_SIZE_UNIT_SIZE);

   if (!powervr_compute_bo_create(screen,
                                  rogue_get_cdm_context_resume_buffer_size(
                                     dev_info),
                                  rogue_get_cdm_context_resume_buffer_alignment(
                                     dev_info),
                                  &compute->state_bo,
                                  &compute->state_vma,
                                  &state_addr))
      return false;

   for (unsigned i = 0; i < ARRAY_SIZE(compute->sr); i++) {
      if (!powervr_compute_sr_init(screen,
                                   &compute->sr[i],
                                   &store_data_size))
         goto err_sr;
   }

   /* A zero-filled source for shared-memory initialization. */
   {
      void *map;

      if (!powervr_compute_bo_create(screen,
                                     POWERVR_COMPUTE_ZERO_SIZE,
                                     4096,
                                     &compute->zero_bo,
                                     &compute->zero_vma,
                                     &compute->zero_addr))
         goto err_sr;

      if (pvr_drm_bo_map(compute->zero_bo, NULL, &map))
         goto err_zero;

      memset(map, 0, POWERVR_COMPUTE_ZERO_SIZE);
      pvr_drm_bo_unmap(compute->zero_bo, false);
   }

   /* Fence terminate program: releases the shared partitions at the end of
    * a compute job.
    */
   {
      pdsc_program *p = pdsc_precomp_fence_terminate_variant(NULL, 0);

      if (!powervr_pool_upload_pds(&screen->pds_pool,
                                   p,
                                   0,
                                   pdsc_program_data(p),
                                   pdsc_program_data_size(p),
                                   &compute->fence_terminate_pds)) {
         ralloc_free(p);
         goto err_zero;
      }

      pdsc_patch_fence_terminate(p, compute->fence_terminate_pds.map);
      ralloc_free(p);
   }

   /* Static compute context state, 64 bytes: header plus seven 64-bit command
    * slots.
    */
   {
      struct ROGUE_CR_CDM_CONTEXT_PDS0 pds0;
      struct ROGUE_CR_CDM_CONTEXT_PDS1 pds1;

      pds0 = (struct ROGUE_CR_CDM_CONTEXT_PDS0){
         ROGUE_CR_CDM_CONTEXT_PDS0_header
      };
      pds0.data_addr = PVR_DEV_ADDR(compute->sr[0].store_pds.data_offset);
      pds0.code_addr = PVR_DEV_ADDR(compute->sr[0].store_pds.code_offset);
      ROGUE_CR_CDM_CONTEXT_PDS0_pack(dw, &pds0);
      dw += ROGUE_CR_CDM_CONTEXT_PDS0_length;

      pds1 = (struct ROGUE_CR_CDM_CONTEXT_PDS1){
         ROGUE_CR_CDM_CONTEXT_PDS1_header
      };
      pds1.pds_seq_dep = true;
      pds1.usc_seq_dep = false;
      pds1.target = true;
      pds1.unified_size = compute->usc_unified_size;
      pds1.common_shared = false;
      pds1.common_size = 0;
      pds1.temp_size = 0;
      pds1.data_size = powervr_cdm_pds_data_units(store_data_size);
      pds1.fence = true;
      ROGUE_CR_CDM_CONTEXT_PDS1_pack(dw, &pds1);
      dw += 2;

      {
         struct ROGUE_CR_CDM_TERMINATE_PDS term = {
            ROGUE_CR_CDM_TERMINATE_PDS_header
         };
         struct ROGUE_CR_CDM_TERMINATE_PDS1 term1 = {
            ROGUE_CR_CDM_TERMINATE_PDS1_header
         };

         term.data_addr =
            PVR_DEV_ADDR(compute->fence_terminate_pds.data_offset);
         term.code_addr =
            PVR_DEV_ADDR(compute->fence_terminate_pds.code_offset);
         ROGUE_CR_CDM_TERMINATE_PDS_pack(dw, &term);
         dw += ROGUE_CR_CDM_TERMINATE_PDS_length;

         term1.pds_seq_dep = true;
         term1.usc_seq_dep = false;
         term1.target = !PVR_HAS_FEATURE(dev_info, compute_morton_capable);
         term1.unified_size = 0;
         term1.common_shared = true;
         term1.common_size = 0;
         term1.temp_size = 0;
         term1.data_size =
            powervr_cdm_pds_data_units(compute->fence_terminate_pds.data_size);
         term1.fence = true;
         ROGUE_CR_CDM_TERMINATE_PDS1_pack(dw, &term1);
         dw += 2;
      }

      pds0 = (struct ROGUE_CR_CDM_CONTEXT_PDS0){
         ROGUE_CR_CDM_CONTEXT_PDS0_header
      };
      pds0.data_addr = PVR_DEV_ADDR(compute->sr[0].load_pds.data_offset);
      pds0.code_addr = PVR_DEV_ADDR(compute->sr[0].load_pds.code_offset);
      ROGUE_CR_CDM_CONTEXT_PDS0_pack(dw, &pds0);
      dw += ROGUE_CR_CDM_CONTEXT_PDS0_length;

      pds0 = (struct ROGUE_CR_CDM_CONTEXT_PDS0){
         ROGUE_CR_CDM_CONTEXT_PDS0_header
      };
      pds0.data_addr = PVR_DEV_ADDR(compute->sr[1].store_pds.data_offset);
      pds0.code_addr = PVR_DEV_ADDR(compute->sr[1].store_pds.code_offset);
      ROGUE_CR_CDM_CONTEXT_PDS0_pack(dw, &pds0);
      dw += ROGUE_CR_CDM_CONTEXT_PDS0_length;

      pds0 = (struct ROGUE_CR_CDM_CONTEXT_PDS0){
         ROGUE_CR_CDM_CONTEXT_PDS0_header
      };
      pds0.data_addr = PVR_DEV_ADDR(compute->sr[1].load_pds.data_offset);
      pds0.code_addr = PVR_DEV_ADDR(compute->sr[1].load_pds.code_offset);
      ROGUE_CR_CDM_CONTEXT_PDS0_pack(dw, &pds0);
      dw += ROGUE_CR_CDM_CONTEXT_PDS0_length;

      static_state[0] = sizeof(static_state);
   }

   desc = (struct pvr_drm_ctx_desc){
      .type = DRM_PVR_CTX_TYPE_COMPUTE,
      .priority = DRM_PVR_CTX_PRIORITY_NORMAL,
      .static_state = static_state,
      .static_state_len = sizeof(static_state),
   };

   ret = pvr_drm_ctx_create(screen->drm, &desc, &compute->ctx);
   if (ret)
      goto err_fence_terminate;

   return true;

err_fence_terminate:
   powervr_pool_alloc_unref(&compute->fence_terminate_pds.alloc);

err_zero:
   if (compute->zero_vma) {
      pvr_drm_vma_unmap(compute->zero_vma);
      pvr_drm_vma_free(compute->zero_vma);
      compute->zero_vma = NULL;
   }

   if (compute->zero_bo) {
      pvr_drm_bo_unref(compute->zero_bo);
      compute->zero_bo = NULL;
   }

err_sr:
   for (unsigned i = 0; i < ARRAY_SIZE(compute->sr); i++)
      powervr_compute_sr_fini(&compute->sr[i]);

   if (compute->state_vma) {
      pvr_drm_vma_unmap(compute->state_vma);
      pvr_drm_vma_free(compute->state_vma);
      compute->state_vma = NULL;
   }

   if (compute->state_bo) {
      pvr_drm_bo_unref(compute->state_bo);
      compute->state_bo = NULL;
   }

   return false;
}

void
powervr_compute_ctx_fini(struct powervr_compute_ctx *compute)
{
   if (compute->ctx)
      pvr_drm_ctx_destroy(compute->ctx);

   if (compute->fence_terminate_pds.alloc.block)
      powervr_pool_alloc_unref(&compute->fence_terminate_pds.alloc);

   for (unsigned i = 0; i < ARRAY_SIZE(compute->sr); i++)
      powervr_compute_sr_fini(&compute->sr[i]);

   if (compute->zero_vma) {
      pvr_drm_vma_unmap(compute->zero_vma);
      pvr_drm_vma_free(compute->zero_vma);
   }

   if (compute->zero_bo)
      pvr_drm_bo_unref(compute->zero_bo);

   if (compute->state_vma) {
      pvr_drm_vma_unmap(compute->state_vma);
      pvr_drm_vma_free(compute->state_vma);
   }

   if (compute->state_bo)
      pvr_drm_bo_unref(compute->state_bo);
}

/* Workgroup geometry. */
static uint32_t
powervr_compute_flat_slot_size(const struct pvr_device_runtime_info *runtime,
                               const struct pvr_device_info *dev_info,
                               uint32_t coeff_regs_count,
                               bool use_barrier,
                               uint32_t total_workitems)
{
   uint32_t max_workgroups_per_task = ROGUE_CDM_MAX_PACKED_WORKGROUPS_PER_TASK;
   uint32_t max_avail_coeff_regs = runtime->cdm_max_local_mem_size_regs;

   if (coeff_regs_count > 0) {
      max_workgroups_per_task =
         MIN2((max_avail_coeff_regs / coeff_regs_count),
              max_workgroups_per_task);
   }

   /* More coefficients than the CDM has cannot fit even one workgroup:
   * report it instead of selecting a bogus task shape. */
   if (!max_workgroups_per_task)
      return 0;

   if (total_workitems >= ROGUE_MAX_INSTANCES_PER_TASK)
      return ROGUE_MAX_INSTANCES_PER_TASK;

   if (PVR_HAS_QUIRK(dev_info, 49032) || use_barrier) {
      max_workgroups_per_task =
         MIN2(max_workgroups_per_task,
              ROGUE_MAX_INSTANCES_PER_TASK / total_workitems);
      return total_workitems * max_workgroups_per_task;
   }

   return MIN2(total_workitems * max_workgroups_per_task,
               ROGUE_MAX_INSTANCES_PER_TASK);
}

static uint32_t
powervr_compute_flat_pad_workgroup_size(
   const struct pvr_device_runtime_info *runtime,
   const struct pvr_device_info *dev_info,
   uint32_t workgroup_size,
   uint32_t coeff_regs_count)
{
   uint32_t max_avail_coeff_regs = runtime->cdm_max_local_mem_size_regs;
   uint32_t coeff_regs_count_aligned =
      ALIGN_POT(coeff_regs_count,
                ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE >> 2);

   if (workgroup_size > ROGUE_MAX_INSTANCES_PER_TASK ||
       coeff_regs_count_aligned > (max_avail_coeff_regs / 8)) {
      if (workgroup_size >= rogue_get_compute_max_work_group_size(dev_info))
         return 0;

      return ALIGN_POT(workgroup_size, ROGUE_MAX_INSTANCES_PER_TASK);
   }

   return workgroup_size;
}

static void
powervr_cdm_kernel(uint32_t **dw,
                   pvr_dev_addr_t pds_data,
                   pvr_dev_addr_t pds_code,
                   uint32_t common_size_dw,
                   uint32_t unified_size_dw,
                   uint32_t temp_dw,
                   uint32_t data_dw,
                   enum ROGUE_CDMCTRL_USC_TARGET usc_target,
                   enum ROGUE_CDMCTRL_SD_TYPE sd_type,
                   bool common_shared,
                   bool fence,
                   const uint32_t grid[3],
                   const uint32_t local[3],
                   uint32_t max_instances,
                   pvr_dev_addr_t indirect)
{
   const bool indirect_present = indirect.addr != 0;

   POWERVR_CDM_PACK(*dw, KERNEL0) {
      v.indirect_present = indirect_present;
      v.usc_common_size =
         DIV_ROUND_UP(common_size_dw * 4,
                      ROGUE_CDMCTRL_KERNEL0_USC_COMMON_SIZE_UNIT_SIZE);
      v.usc_unified_size =
         DIV_ROUND_UP(unified_size_dw * 4,
                      ROGUE_CDMCTRL_KERNEL0_USC_UNIFIED_SIZE_UNIT_SIZE);
      v.pds_temp_size =
         DIV_ROUND_UP(temp_dw * 4,
                      ROGUE_CDMCTRL_KERNEL0_PDS_TEMP_SIZE_UNIT_SIZE);
      v.pds_data_size =
         DIV_ROUND_UP(data_dw * 4,
                      ROGUE_CDMCTRL_KERNEL0_PDS_DATA_SIZE_UNIT_SIZE);
      v.usc_target = usc_target;
      v.fence = fence;
   }

   POWERVR_CDM_PACK(*dw, KERNEL1) {
      v.data_addr = pds_data;
      v.sd_type = sd_type;
      v.usc_common_shared = common_shared;
   }

   POWERVR_CDM_PACK(*dw, KERNEL2) {
      v.code_addr = pds_code;
      v.one_wg_per_task = false;
   }

   if (indirect_present) {
      POWERVR_CDM_PACK(*dw, KERNEL6) {
         v.indirect_addrmsb = indirect;
      }

      POWERVR_CDM_PACK(*dw, KERNEL7) {
         v.indirect_addrlsb = indirect;
      }
   } else {
      POWERVR_CDM_PACK(*dw, KERNEL3) {
         v.workgroup_x = grid[0] - 1;
      }

      POWERVR_CDM_PACK(*dw, KERNEL4) {
         v.workgroup_y = grid[1] - 1;
      }

      POWERVR_CDM_PACK(*dw, KERNEL5) {
         v.workgroup_z = grid[2] - 1;
      }
   }

   POWERVR_CDM_PACK(*dw, KERNEL8) {
      /* Zero encodes a full task of 32 instances. */
      v.max_instances =
         max_instances == ROGUE_MAX_INSTANCES_PER_TASK ? 0 : max_instances;
      v.workgroup_size_x = local[0] - 1;
      v.workgroup_size_y = local[1] - 1;
      v.workgroup_size_z = local[2] - 1;
   }
}

void
powervr_cdm_emit_end(uint32_t **dw, const struct powervr_pds_upload *fence)
{
   const uint32_t one[3] = { 1, 1, 1 };

   /* A zero-size shared allocation releases the dispatch's shareds.
    * With no coefficients and one work-item, the slot fits the CDM limit.
    */
   powervr_cdm_kernel(dw,
                      PVR_DEV_ADDR(fence->data_offset),
                      PVR_DEV_ADDR(fence->code_offset),
                      0, 0, 0, fence->data_size,
                      ROGUE_CDMCTRL_USC_TARGET_ANY,
                      ROGUE_CDMCTRL_SD_TYPE_PDS,
                      true, true, one, one,
                      ROGUE_CDM_MAX_PACKED_WORKGROUPS_PER_TASK,
                      PVR_DEV_ADDR_INVALID);
   POWERVR_CDM_PACK(*dw, STREAM_TERMINATE) {}
}

static uint32_t
powervr_compute_fw_stream(struct powervr_context *ctx,
                          struct powervr_compute_ctx *compute,
                          pvr_dev_addr_t ctrl_stream,
                          uint32_t max_shared_regs,
                          uint32_t *stream)
{
   const struct pvr_device_info *dev_info = pvr_drm_info(ctx->screen->drm);
   uint32_t *dw = stream;
   uint32_t *main_end;
   uint32_t main_len, len;

   dw += ROGUE_KMD_STREAM_HDR_length;

   {
      struct ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM v = {
         ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM_header
      };

      v.border_colour_table_address = PVR_DEV_ADDR(ctx->job.border_addr);
      ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM_pack(dw, &v);
      dw += ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM_length;
   }

   {
      struct ROGUE_CR_CDM_CTRL_STREAM_BASE v = {
         ROGUE_CR_CDM_CTRL_STREAM_BASE_header
      };

      v.addr = ctrl_stream;
      ROGUE_CR_CDM_CTRL_STREAM_BASE_pack(dw, &v);
      dw += ROGUE_CR_CDM_CTRL_STREAM_BASE_length;
   }

   {
      struct ROGUE_CR_CDM_CONTEXT_STATE_BASE v = {
         ROGUE_CR_CDM_CONTEXT_STATE_BASE_header
      };

      v.addr = pvr_drm_vma_addr(compute->state_vma);
      ROGUE_CR_CDM_CONTEXT_STATE_BASE_pack(dw, &v);
      dw += ROGUE_CR_CDM_CONTEXT_STATE_BASE_length;
   }

   {
      struct ROGUE_CR_CDM_CONTEXT_PDS1 v = {
         ROGUE_CR_CDM_CONTEXT_PDS1_header
      };

      v.pds_seq_dep = false;
      v.usc_seq_dep = false;
      v.target = false;
      v.unified_size = compute->usc_unified_size;
      v.common_shared = true;
      v.common_size =
         DIV_ROUND_UP(PVR_DW_TO_BYTES(max_shared_regs),
                      ROGUE_CR_CDM_CONTEXT_PDS1_COMMON_SIZE_UNIT_SIZE);
      v.temp_size = 0;
      v.data_size = powervr_cdm_pds_data_units(compute->sr[0].load_pds.data_size);
      v.fence = false;

      ROGUE_CR_CDM_CONTEXT_PDS1_pack(dw, &v);
      dw += ROGUE_CR_CDM_CONTEXT_PDS1_length;
   }

   main_end = dw;

   if (PVR_HAS_QUIRK(dev_info, 49927)) {
      struct ROGUE_KMD_STREAM_EXTHDR_COMPUTE0 hdr = {
         ROGUE_KMD_STREAM_EXTHDR_COMPUTE0_header
      };
      struct ROGUE_CR_TPU tpu = { ROGUE_CR_TPU_header };

      hdr.has_brn49927 = true;
      ROGUE_KMD_STREAM_EXTHDR_COMPUTE0_pack(dw, &hdr);
      dw += ROGUE_KMD_STREAM_EXTHDR_COMPUTE0_length;

      tpu.tag_cem_4k_face_packing = true;
      ROGUE_CR_TPU_pack(dw, &tpu);
      dw += ROGUE_CR_TPU_length;
   }

   /* The header length covers only the main stream: the firmware locates the
    * extended header at that offset. The submit size is the total. */
   main_len = (uint8_t *)main_end - (uint8_t *)stream;
   len = (uint8_t *)dw - (uint8_t *)stream;

   {
      struct ROGUE_KMD_STREAM_HDR v = { .length = main_len };

      ROGUE_KMD_STREAM_HDR_pack(stream, &v);
   }

   return len;
}

/* Byte lengths of the CDM firmware stream: the main stream before the
 * extended header and the total submitted size. */
void
powervr_compute_fw_stream_lengths(const struct pvr_device_info *dev_info,
                                  uint32_t *main_len_out,
                                  uint32_t *total_len_out)
{
   uint32_t main_len = (ROGUE_KMD_STREAM_HDR_length +
                        ROGUE_CR_TPU_BORDER_COLOUR_TABLE_CDM_length +
                        ROGUE_CR_CDM_CTRL_STREAM_BASE_length +
                        ROGUE_CR_CDM_CONTEXT_STATE_BASE_length +
                        ROGUE_CR_CDM_CONTEXT_PDS1_length) * sizeof(uint32_t);
   uint32_t total_len = main_len;

   if (PVR_HAS_QUIRK(dev_info, 49927)) {
      total_len += (ROGUE_KMD_STREAM_EXTHDR_COMPUTE0_length +
                    ROGUE_CR_TPU_length) * sizeof(uint32_t);
   }

   *main_len_out = main_len;
   *total_len_out = total_len;
}

/* One PDS DMA kernel carrying the set-0/1/2/3 descriptor banks into the
 * shared register file. shmem_addr, when valid, is a two-dword buffer holding
 * the base address of the spilled shared-memory backing allocation.
 */
static bool
powervr_compute_desc_kernel(struct powervr_context *ctx,
                            struct powervr_batch *batch,
                            struct powervr_variant *variant,
                            pvr_dev_addr_t shmem_addr,
                            uint32_t **dw)
{
   const struct pvr_device_info *dev_info = pvr_drm_info(ctx->screen->drm);
   const struct pvr_device_runtime_info *runtime = pvr_drm_runtime(ctx->screen->drm);
   pco_data *cs_data = &variant->cs_data;
   struct powervr_pds_upload desc;
   pdsc_program *p = pdsc_precomp_descriptor_variant(NULL, 0);
   struct pdsc_descriptor_arguments args = { 0 };
   unsigned buffer = 0;

   if (!powervr_batch_pds_upload(batch,
                                 p,
                                 0,
                                 pdsc_program_data(p),
                                 pdsc_program_data_size(p),
                                 &desc)) {
      ralloc_free(p);
      return false;
   }

   if (!powervr_emit_desc_set0(batch, variant, MESA_SHADER_COMPUTE,
                                variant->key.cs_ubo_inline, &args, &buffer) ||
       !powervr_emit_desc_set1(batch, variant, MESA_SHADER_COMPUTE, &args,
                                &buffer) ||
       !powervr_emit_texture_state(batch, cs_data, MESA_SHADER_COMPUTE, &args,
                                    &buffer) ||
       !powervr_emit_desc_set3(batch, variant, MESA_SHADER_COMPUTE, &args,
                                &buffer)) {
      ralloc_free(p);
      return false;
   }

   /* Spilled shared memory: publish the backing allocation's base address in
    * the two common registers reserved by powervr_setup_cs_shmem().
    */
   if (shmem_addr.addr) {
      if (buffer >= PDSC_DESCRIPTOR_PROGRAM_MAX_BUFFERS) {
         ralloc_free(p);
         return false;
      }

      args.buffer[buffer].start = cs_data->cs.shmem.start;
      args.buffer[buffer].count = sizeof(uint64_t) / sizeof(uint32_t);
      args.buffer[buffer].addr = shmem_addr.addr;
      buffer++;
   }

   args.sec_shader_addr = 0;
   pdsc_patch_descriptor(p, &args, desc.map);

   {
      const uint32_t grid[3] = { 1, 1, 1 };
      const uint32_t local[3] = { 1, 1, 1 };
      const uint32_t max_instances =
         powervr_compute_flat_slot_size(runtime,
                                        dev_info,
                                        cs_data->common.shareds,
                                        false,
                                        1);

      if (!max_instances) {
         mesa_loge("powervr: descriptor kernel does not fit the CDM");
         ralloc_free(p);
         return false;
      }

      powervr_cdm_kernel(dw,
                         PVR_DEV_ADDR(desc.data_offset),
                         PVR_DEV_ADDR(desc.code_offset),
                         cs_data->common.shareds,
                         0,
                         pdsc_program_temps_used(p),
                         desc.data_size,
                         ROGUE_CDMCTRL_USC_TARGET_ALL,
                         ROGUE_CDMCTRL_SD_TYPE_NONE,
                         true,
                         false,
                         grid,
                         local,
                         max_instances,
                         PVR_DEV_ADDR_INVALID);
   }

   ralloc_free(p);
   return true;
}

/* A compute submission whose completion wait failed: the GPU may still read
 * the control stream, descriptor data and shader, so nothing is freed until a
 * later wait proves completion.
 */
struct powervr_compute_pending {
   struct powervr_compute_pending *next;
   struct powervr_batch batch;
   struct powervr_variant *variant;
   struct pipe_fence_handle *fence;
};

void
powervr_compute_ctx_drain(struct powervr_context *ctx)
{
   struct powervr_compute_ctx *compute = &ctx->compute;

   while (compute->pending) {
      struct powervr_compute_pending *pending = compute->pending;

      if (!powervr_fence_wait(ctx->screen, pending->fence,
                             OS_TIMEOUT_INFINITE)) {
         /* Still cannot prove completion: keep the entry so a later drain can
          * retry, and never free storage the GPU may still access.
          */
         mesa_loge("powervr: retained compute completion unready");
         return;
      }

      compute->pending = pending->next;
      powervr_compute_batch_fini(&pending->batch);
      powervr_variant_unref(ctx, pending->variant);
      ctx->screen->base.fence_reference(&ctx->screen->base,
                                        &pending->fence, NULL);
      free(pending);
   }

   powervr_writer_records_prune(ctx->screen);
}

/* Non-blocking variant for resident-pressure recovery: release only owners
 * whose completion is already signalled.
 */
void
powervr_compute_ctx_reap(struct powervr_context *ctx)
{
   struct powervr_compute_ctx *compute = &ctx->compute;

   while (compute->pending &&
          powervr_fence_wait(ctx->screen, compute->pending->fence, 0)) {
      struct powervr_compute_pending *pending = compute->pending;

      compute->pending = pending->next;
      powervr_compute_batch_fini(&pending->batch);
      powervr_variant_unref(ctx, pending->variant);
      ctx->screen->base.fence_reference(&ctx->screen->base,
                                        &pending->fence, NULL);
      free(pending);
   }
}

bool
powervr_compute_ctx_wait_oldest(struct powervr_context *ctx)
{
   struct powervr_compute_ctx *compute = &ctx->compute;
   struct powervr_compute_pending **link = &compute->pending;
   struct powervr_compute_pending *pending;

   if (!compute->pending)
      return true;

   /* The retained list is LIFO, so the oldest owner is its tail. */
   while ((*link)->next)
      link = &(*link)->next;

   pending = *link;

   if (!powervr_fence_wait(ctx->screen, pending->fence,
                          OS_TIMEOUT_INFINITE)) {
      mesa_loge("powervr: retained compute completion wait failed");
      powervr_context_mark_sync_failed(ctx);
      return false;
   }

   *link = pending->next;
   powervr_compute_batch_fini(&pending->batch);
   powervr_variant_unref(ctx, pending->variant);
   ctx->screen->base.fence_reference(&ctx->screen->base,
                                     &pending->fence, NULL);
   free(pending);

   return true;
}

bool
powervr_compute_ctx_accesses_bo(struct powervr_context *ctx,
                                struct pvr_drm_bo *bo,
                                bool write)
{
   struct powervr_compute_ctx *compute = &ctx->compute;

   for (struct powervr_compute_pending *pending = compute->pending;
        pending; pending = pending->next) {
      util_dynarray_foreach (&pending->batch.bos,
                             struct powervr_batch_bo_ref, ref) {
         if (ref->bo == bo && (write || ref->write))
            return true;
      }
   }

   return false;
}

bool
powervr_indirect_args_valid(const struct pipe_resource *res, uint64_t offset)
{
   const uint64_t record_size = 3 * sizeof(uint32_t);

   if (!res || res->target != PIPE_BUFFER)
      return false;

   /* KERNEL6/7 carry the workgroup counts as a device address; the low bits
    * are not part of the field.
    */
   if (offset & (sizeof(uint32_t) - 1))
      return false;

   if (res->width0 < record_size)
      return false;

   return offset <= res->width0 - record_size;
}

void
powervr_launch_grid(struct pipe_context *pctx,
                    const struct pipe_grid_info *info)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   const struct pvr_device_runtime_info *runtime = pvr_drm_runtime(screen->drm);
   struct powervr_compute_ctx *compute = &ctx->compute;
   struct powervr_batch batch;
   struct powervr_variant *variant;
   struct powervr_pds_upload cs_pds;
   pdsc_program *cs_prog;
   pvr_dev_addr_t indirect_addr = PVR_DEV_ADDR_INVALID;
   struct pipe_resource *indirect_res = NULL;
   uint32_t *cdm_map, *dw;
   uint32_t grid[3];
   uint32_t local_size, work_size, coeff_regs, unified_regs, max_instances;
   uint32_t syncobj = 0;
   bool prevent_overlap = false;
   uint32_t fw_stream[20] = { 0 };
   uint32_t fw_len;
   uint64_t cdm_bytes;
   int ret;

   if (!ctx->cs || !compute->ctx)
      return;

   if (compute->failed) {
      mesa_loge("powervr: compute context lost; refusing new dispatch");
      return;
   }

   if (ctx->sync_failed) {
      mesa_loge("powervr: refusing a dispatch after a sync failure");
      return;
   }

   variant = powervr_compute_variant_get(ctx, ctx->cs);
   if (!variant)
      return;

   if (info->indirect) {
      if (!powervr_indirect_args_valid(info->indirect,
                                       info->indirect_offset)) {
         mesa_loge("powervr: invalid indirect dispatch arguments");
         powervr_variant_unref(ctx, variant);
         return;
      }

      indirect_res = info->indirect;
      indirect_addr = PVR_DEV_ADDR_OFFSET(powervr_resource(indirect_res)->dev_addr,
                                         info->indirect_offset);
   } else {
      if (!info->grid[0] || !info->grid[1] || !info->grid[2]) {
         powervr_variant_unref(ctx, variant);
         return;
      }
   }

   /* Order the dispatch after every render job already in flight. A queued
    * cross-context wait must also be consumed when no render batch is
    * recording: an empty flush performs the checked drain.
    */
   if (ctx->recording || ctx->num_pending_waits) {
      if (!powervr_context_flush(ctx, NULL, 0)) {
         powervr_variant_unref(ctx, variant);
         return;
      }
   }

   /* The binary predecessor has no GPU-side wait in this path; stop on a
    * failed completion instead of launching work over live memory.
    */
   if (!screen->async_chain_enabled && ctx->last_submit) {
      if (!pctx->screen->fence_finish(pctx->screen, NULL, ctx->last_submit,
                                     OS_TIMEOUT_INFINITE)) {
         mesa_loge("powervr: predecessor wait failed; not dispatching");
         powervr_variant_unref(ctx, variant);
         return;
      }
   }

   powervr_compute_batch_init(&batch, ctx);

   /* The indirect argument buffer is read by the GPU: keep it (and its BO
    * access) owned by the submission until completion. */
   if (indirect_res)
      powervr_batch_add_resource(&batch, indirect_res);

   cs_prog = pdsc_precomp_compute_shader_variant(NULL, 0);
   if (!powervr_batch_pds_upload(&batch,
                                 cs_prog,
                                 0,
                                 pdsc_program_data(cs_prog),
                                 pdsc_program_data_size(cs_prog),
                                 &cs_pds)) {
      ralloc_free(cs_prog);
      goto err_batch;
   }

   {
      pco_data *cs_data = &variant->cs_data;
      const pco_range *sys_vals = cs_data->common.sys_vals;
      pvr_dev_addr_t num_wgs_addr;

      if (indirect_addr.addr) {
         num_wgs_addr = indirect_addr;
      } else {
         struct powervr_pool_alloc alloc;
         uint32_t *map = powervr_batch_upload(&batch,
                                             &screen->general_pool,
                                             sizeof(uint32_t) * 3,
                                             4,
                                             &alloc);

         if (!map)
            goto err_cs_pds;

         memcpy(map, info->grid, sizeof(uint32_t) * 3);
         num_wgs_addr = alloc.dev_addr;
      }

      struct pdsc_compute_arguments args = {
         .global_base_group = { info->grid_base[0],
                                info->grid_base[1],
                                info->grid_base[2] },
         .zero_addr = compute->zero_addr.addr,
         .zero_start = cs_data->cs.shmem.start,
         .zero_count = (cs_data->cs.zero_shmem && !cs_data->cs.global_shmem)
                          ? cs_data->cs.shmem.count
                          : 0,
         .num_wgs_addr = num_wgs_addr.addr,
         .num_wgs_start = sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start,
         .num_wgs_count = sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count,
         .wgid_start = sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start,
         .wgid_count = sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count,
         .cs_lid_start = sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].start,
         .cs_lid_count = sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count,
         .cond_render_addr = 0,
         .cond_render_invert = false,
         .shader_temps = cs_data->common.temps,
         .shader_addr = variant->cs_usc.dev_addr.addr + variant->cs_entry,
         .coeff_update_shader_temps = 0,
         .coeff_update_shader_addr = 0,
      };

      pdsc_patch_compute_shader(cs_prog, &args, cs_pds.map);
   }

   /* Control stream. */
   {
      struct powervr_pool_alloc cdm_alloc;
      pvr_dev_addr_t shmem_addr = PVR_DEV_ADDR_INVALID;

      cdm_map = powervr_batch_upload(&batch,
                                     &screen->general_pool,
                                     POWERVR_CDM_STREAM_SIZE,
                                     4,
                                     &cdm_alloc);
      if (!cdm_map)
         goto err_cs_pds;

      /* The whole reservation stays zeroed: the terminate block must not sit
       * in the guard tail and a reused arena span carries stale bytes.
       */
      memset(cdm_map, 0, POWERVR_CDM_STREAM_SIZE);
      dw = cdm_map;

      /* PCO may lower shared accesses to global memory. Allocate the backing
       * buffer (per slot or per cluster, as in the Vulkan path), zero it when
       * required and hand the descriptor program the address of a two-dword
       * buffer holding its base address.
       */
      {
         pco_data *cs_data = &variant->cs_data;

         if (cs_data->cs.global_shmem) {
            const unsigned usc_slots =
               PVR_GET_FEATURE_VALUE(dev_info, usc_slots, 0U);
            const unsigned num_clusters =
               PVR_GET_FEATURE_VALUE(dev_info, num_clusters, 0U);
            const unsigned local_workitems =
               cs_data->cs.workgroup_size[0] *
               cs_data->cs.workgroup_size[1] *
               cs_data->cs.workgroup_size[2];
            uint64_t shmem_size =
               (uint64_t)cs_data->cs.shmem.count * MAX2(num_clusters, 1U);
            struct powervr_pool_alloc shmem_alloc, addr_alloc;
            void *shmem_map, *addr_map;

            if (local_workitems <= ROGUE_MAX_INSTANCES_PER_TASK)
               shmem_size *= MAX2(usc_slots, 1U);

            shmem_map = powervr_batch_upload(&batch,
                                             &screen->general_pool,
                                             MAX2(shmem_size, 1),
                                             64,
                                             &shmem_alloc);
            if (!shmem_map)
               goto err_cs_pds;

            if (cs_data->cs.zero_shmem)
               memset(shmem_map, 0, shmem_size);

            addr_map = powervr_batch_upload(&batch,
                                            &screen->general_pool,
                                            sizeof(uint64_t),
                                            8,
                                            &addr_alloc);
            if (!addr_map)
               goto err_cs_pds;

            memcpy(addr_map, &shmem_alloc.dev_addr, sizeof(uint64_t));
            shmem_addr = addr_alloc.dev_addr;
         }
      }

      if (!powervr_compute_desc_kernel(ctx, &batch, variant, shmem_addr, &dw))
         goto err_cs_pds;

      {
         pco_data *cs_data = &variant->cs_data;

         coeff_regs = cs_data->common.coeffs + cs_data->common.shareds;

         if (cs_data->cs.global_shmem &&
             (cs_data->cs.workgroup_size[0] * cs_data->cs.workgroup_size[1] *
                 cs_data->cs.workgroup_size[2] >
              ROGUE_MAX_INSTANCES_PER_TASK))
            coeff_regs = MAX2(coeff_regs,
                              runtime->cdm_max_local_mem_size_regs);

         /* The budget must be checked before a slot shape is selected. */
         if (coeff_regs > runtime->cdm_max_local_mem_size_regs) {
            mesa_loge("powervr: compute needs %u coefficient registers "
                      "(limit %u)",
                      coeff_regs, (unsigned)runtime->cdm_max_local_mem_size_regs);
            goto err_cs_pds;
         }

         work_size = cs_data->cs.workgroup_size[0] *
                     cs_data->cs.workgroup_size[1] *
                     cs_data->cs.workgroup_size[2];
         work_size = MAX2(work_size, ROGUE_MAX_INSTANCES_PER_TASK);
         work_size = powervr_compute_flat_pad_workgroup_size(runtime,
                                                             dev_info,
                                                             work_size,
                                                             coeff_regs);
         if (!work_size) {
            mesa_loge("powervr: compute workgroup does not fit the CDM");
            goto err_cs_pds;
         }

         unified_regs = cs_data->common.vtxins;
         local_size = work_size;
         max_instances = powervr_compute_flat_slot_size(
            runtime,
            dev_info,
            coeff_regs,
            cs_data->common.uses.barriers,
            work_size);
         if (!max_instances) {
            mesa_loge("powervr: no compute task slot fits the coefficient "
                      "budget");
            goto err_cs_pds;
         }

         prevent_overlap = cs_data->common.uses.barriers ||
                           cs_data->common.uses.atomics;

         grid[0] = info->grid[0];
         grid[1] = info->grid[1];
         grid[2] = info->grid[2];

         powervr_cdm_kernel(&dw,
                            PVR_DEV_ADDR(cs_pds.data_offset),
                            PVR_DEV_ADDR(cs_pds.code_offset),
                            coeff_regs,
                            unified_regs,
                            pdsc_program_temps_used(cs_prog),
                            cs_pds.data_size,
                            ROGUE_CDMCTRL_USC_TARGET_ANY,
                            cs_data->common.shareds > 0
                               ? ROGUE_CDMCTRL_SD_TYPE_USC
                               : ROGUE_CDMCTRL_SD_TYPE_NONE,
                            false,
                            false,
                            grid,
                            (const uint32_t[]){ local_size, 1, 1 },
                            max_instances,
                            indirect_addr);
      }

      /* The static context's fence_terminate program is not this task. */
      {
         struct powervr_pds_upload fence;
         pdsc_program *p = pdsc_precomp_fence_variant(NULL, 0);
         if (!p)
            goto err_cs_pds;

         if (!powervr_batch_pds_upload(&batch, p, 0, pdsc_program_data(p),
                                       pdsc_program_data_size(p), &fence)) {
            ralloc_free(p);
            goto err_cs_pds;
         }
         pdsc_patch_fence(p, fence.map);
         ralloc_free(p);
         powervr_cdm_emit_end(&dw, &fence);
      }

      cdm_bytes = (uint8_t *)dw - (uint8_t *)cdm_map;
      /* Keep the terminate block out of the guard tail of the reserved
       * stream. A checked error, not an assert: the guard rule is a hardware
       * requirement and release builds must enforce it too.
       */
      if (cdm_bytes >
          (uint64_t)POWERVR_CDM_STREAM_SIZE - POWERVR_CDM_GUARD_SIZE) {
         mesa_loge("powervr: CDM stream uses %" PRIu64 " bytes, past the guard",
                   cdm_bytes);
         goto err_cs_pds;
      }

      compute->max_shared_regs = MAX2(compute->max_shared_regs, coeff_regs);


      fw_len = powervr_compute_fw_stream(ctx,
                                         compute,
                                         cdm_alloc.dev_addr,
                                         MAX2(compute->max_shared_regs,
                                              coeff_regs),
                                         fw_stream);

      {
         struct ROGUE_KMD_STREAM_HDR hdr;
         uint32_t main_len, total_len;

         powervr_compute_fw_stream_lengths(dev_info, &main_len, &total_len);
         ROGUE_KMD_STREAM_HDR_unpack(fw_stream, &hdr);

         if (hdr.length != main_len || fw_len != total_len ||
             fw_len > sizeof(fw_stream)) {
            mesa_loge("powervr: CDM stream length mismatch: main %u/%u, "
                      "total %u/%u",
                      hdr.length, main_len, fw_len, total_len);
            goto err_cs_pds;
         }
      }
   }

   /* Submit and wait: the dispatch result must be visible to any following
    * render or CPU access, and a chained compute job waits on the previous
    * timeline point so it cannot overlap an older render batch.
    */
   {
      struct pvr_drm_stream stream = {
         .bytes = fw_stream,
         .size_B = fw_len,
         .flags = prevent_overlap
                     ? DRM_PVR_SUBMIT_JOB_COMPUTE_CMD_PREVENT_ALL_OVERLAP
                     : 0,
      };
      struct pvr_drm_point signal = { 0 }, wait = { 0 };
      struct pvr_drm_syncs syncs = { 0 };
      const int fd = pvr_drm_fd(screen->drm);

      if (screen->async_chain_enabled && ctx->timeline_tail) {
         wait = (struct pvr_drm_point){
            .handle = screen->timeline_handle,
            .timeline = true,
            .value = ctx->timeline_tail,
         };
         syncs.waits = &wait;
         syncs.wait_count = 1;
      }

      ret = drmSyncobjCreate(fd, 0, &syncobj);
      if (ret) {
         mesa_loge("powervr: compute sync object creation failed (%d)", ret);
         goto err_cs_pds;
      }

      signal = (struct pvr_drm_point){
         .handle = syncobj,
         .timeline = false,
      };
      syncs.signals = &signal;
      syncs.signal_count = 1;

      /* Own the completion record and the pending owner before the kernel
       * can accept the job: no post-acceptance allocation may fail.
       */
      struct pipe_fence_handle *completion =
         powervr_fence_create(screen, signal);

      if (!completion)
         goto err_cs_pds;

      /* The fence owns the binary sync object now. */
      syncobj = 0;

      struct powervr_compute_pending *owner = malloc(sizeof(*owner));

      if (!owner) {
         screen->base.fence_reference(&screen->base, &completion, NULL);
         goto err_cs_pds;
      }

      ret = pvr_drm_submit(compute->ctx, &stream, &syncs, 1);
      if (ret) {
         mesa_loge("powervr: compute submit failed (%d)", ret);
         free(owner);
         screen->base.fence_reference(&screen->base, &completion, NULL);
         goto err_cs_pds;
      }

      /* Accepted: register the true CDM writers before waiting, so a failed
       * wait cannot lose them.
       */
      {
         unsigned writes = 0;

         util_dynarray_foreach (&batch.bos,
                                struct powervr_batch_bo_ref, ref) {
            if (ref->write)
               writes++;
         }

         simple_mtx_lock(&screen->writer_lock);
         struct powervr_writer_record *record =
            powervr_writer_record_create(screen, &batch, completion);

         if (record) {
            powervr_writer_record_insert(screen, record);
         } else if (writes) {
            mesa_loge("powervr: could not record accepted CDM writers");
            powervr_context_mark_sync_failed(ctx);
         }
         simple_mtx_unlock(&screen->writer_lock);
      }

      /* A checked wait on the completion fence. A failure retains every
       * owner: the GPU may still run this dispatch.
       */
      if (!powervr_fence_wait(screen, completion, OS_TIMEOUT_INFINITE)) {
         mesa_loge("powervr: compute completion wait failed");

         compute->failed = true;

         owner->batch = batch;
         owner->variant = variant;
         owner->fence = completion;
         owner->next = compute->pending;
         compute->pending = owner;

         /* Ownership moved to the retained list. */
         memset(&batch, 0, sizeof(batch));
         variant = NULL;
      } else {
         powervr_writer_records_prune(screen);
         screen->base.fence_reference(&screen->base, &completion, NULL);
         free(owner);
      }
   }

err_cs_pds:
   ralloc_free(cs_prog);

err_batch:
   powervr_compute_batch_fini(&batch);
   powervr_variant_unref(ctx, variant);
   if (syncobj)
      drmSyncobjDestroy(pvr_drm_fd(screen->drm), syncobj);
}

void
powervr_compute_init(struct pipe_context *pctx)
{
   pctx->launch_grid = powervr_launch_grid;
}
