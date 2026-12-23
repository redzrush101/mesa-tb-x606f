/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_xfb.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "compiler/shader_enums.h"
#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_math.h"

#include "pco/pco.h"
#include "pco/pco_data.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_precomp_programs.h"
#include "pdsc/programs/pdsc_xfb_end.h"
#include "pdsc/programs/pdsc_xfb_init.h"
#include "pdsc/programs/pdsc_xfb_main.h"

#include "pvr_limits.h"
#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/ppp.h"
#include "csbgen/rogue/vdm.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_ppp.h"
#include "powervr_resource.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_vdm.h"

/* Patch IDs past the shared init/main ranges so the combined program can
 * carry both instruction groups.
 */
#define POWERVR_XFB_STM_PATCH_ID 16

/* EOP lives in bit 43 of the 64-bit STM SRC3, i.e. bit 11 of its high word. */
#define POWERVR_XFB_SRC3_EOP_BIT_HI32 BITFIELD_BIT(11)

struct powervr_xfb_target {
   struct pipe_stream_output_target base;

   /* Bytes already written into the bound range by completed segments. */
   uint64_t written;
};

/* One capture run: consecutive varyings of the same buffer whose UVS
 * registers and destination offsets are contiguous.
 */
struct powervr_xfb_varying {
   uint32_t reg_start;
   uint32_t reg_count;
   uint32_t buffer;
   uint32_t offset;
   uint32_t stride;
};

struct powervr_xfb_state {
   struct pipe_stream_output_target *targets[PIPE_MAX_SO_BUFFERS];
   unsigned num_targets;
   enum mesa_prim output_prim;

   /* Bookkeeping between the init record and the matching end record. */
   bool in_draw;
   uint32_t varying_count;
   struct powervr_xfb_varying varyings[PVR_XFB_MAX_TOTAL_VARYINGS];
   uint32_t group_count;
   uint32_t group_varyings[PVR_XFB_MAX_BUFFERS];
   uint32_t buffer_stride[PVR_XFB_MAX_BUFFERS];
   uint32_t prim_vertices;

   /* Draw state of the open capture, reused by the end record. */
   struct powervr_ppp_params ppp;

   /* CPU-side primitive accounting for the active transform feedback
    * queries. The GPU counters stay authoritative for buffer offsets.
    */
   bool query_active;
   unsigned query_type;
   unsigned query_index;
   uint64_t query_generated;
   uint64_t query_written;
   uint64_t query_bytes[PVR_XFB_MAX_BUFFERS];
   bool query_overflow;

   /* Bytes written by the draws recorded since the targets were bound.
    * Folded into the target at the next binding change (pause, end,
    * rebind) so the next segment starts where this one stopped.
    */
   uint64_t draw_bytes[PVR_XFB_MAX_BUFFERS];

   /* Set while the draw that opened a capture is recorded. */
   bool captured;
};

static struct powervr_xfb_state *
powervr_xfb(struct powervr_context *ctx)
{
   return ctx->xfb;
}

static uint32_t
powervr_xfb_prim_vertices(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_LOOP:
   case MESA_PRIM_LINE_STRIP:
      return 2;
   default:
      return 3;
   }
}

/* ---------------------------------------------------------------------- */
/* Stream output targets                                                  */
/* ---------------------------------------------------------------------- */

static struct pipe_stream_output_target *
powervr_create_stream_output_target(struct pipe_context *pctx,
                                    struct pipe_resource *res,
                                    unsigned buffer_offset,
                                    unsigned buffer_size)
{
   struct powervr_xfb_target *target = CALLOC_STRUCT(powervr_xfb_target);

   if (!target)
      return NULL;

   target->base.context = pctx;
   target->base.buffer_offset = buffer_offset;
   target->base.buffer_size = buffer_size;
   pipe_resource_reference(&target->base.buffer, res);
   pipe_reference_init(&target->base.reference, 1);

   return &target->base;
}

static void
powervr_stream_output_target_destroy(struct pipe_context *pctx,
                                     struct pipe_stream_output_target *target)
{
   if (!target)
      return;

   pipe_resource_reference(&target->buffer, NULL);
   FREE(target);
}

static uint32_t
powervr_stream_output_target_offset(struct pipe_stream_output_target *target)
{
   struct powervr_xfb_target *t = (struct powervr_xfb_target *)target;

   return target->buffer_offset + t->written;
}

/* Wait for all submitted stream-out work so the shared counters are final. */
static void
powervr_xfb_sync(struct powervr_context *ctx)
{
   struct pipe_fence_handle *fence = NULL;

   powervr_context_flush(ctx, &fence, 0);
   if (fence) {
      ctx->base.screen->fence_finish(ctx->base.screen,
                                    NULL,
                                    fence,
                                    OS_TIMEOUT_INFINITE);
      ctx->base.screen->fence_reference(ctx->base.screen, &fence, NULL);
   }
}

static void
powervr_set_stream_output_targets(struct pipe_context *pctx,
                                  unsigned num_targets,
                                  struct pipe_stream_output_target **targets,
                                  const unsigned *offsets,
                                  enum mesa_prim mode)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return;

   /* The counters are written asynchronously by the end program; settle the
    * previous segment before reusing or rebinding them.
    */
   powervr_xfb_sync(ctx);

   /* Fold the bytes written by the draws of this segment into the target
    * before rebinding, so a resume with offset ~0 continues where it
    * stopped.
    */
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct powervr_xfb_target *old =
         (struct powervr_xfb_target *)xfb->targets[i];

      if (old) {
         old->written = MIN2(old->written + xfb->draw_bytes[i],
                             old->base.buffer_size);
      }

      xfb->draw_bytes[i] = 0;
   }

   for (unsigned i = 0; i < num_targets; i++) {
      struct powervr_xfb_target *t =
         (struct powervr_xfb_target *)targets[i];

      pipe_so_target_reference(&xfb->targets[i], targets[i]);

      if (offsets && offsets[i] != (unsigned)-1)
         t->written = offsets[i];
   }

   for (unsigned i = num_targets; i < PIPE_MAX_SO_BUFFERS; i++)
      pipe_so_target_reference(&xfb->targets[i], NULL);

   xfb->num_targets = num_targets;
   xfb->output_prim = mode;

   powervr_dirty_mark(ctx, POWERVR_DIRTY_XFB);
}

/* ---------------------------------------------------------------------- */
/* Capture configuration                                                  */
/* ---------------------------------------------------------------------- */

/* Sort the stream-out outputs by buffer and offset, then merge runs that are
 * contiguous in both UVS registers and destination bytes. Mirrors
 * pvr_xfb_build_varyings().
 */
static uint32_t
powervr_xfb_build_varyings(const pco_vs_data *vs,
                           struct powervr_xfb_varying *varyings)
{
   const nir_xfb_info *info = vs->xfb_info;
   uint32_t indices[PVR_XFB_MAX_TOTAL_VARYINGS];
   uint32_t count = 0;

   assert(info && info->output_count <= PVR_XFB_MAX_TOTAL_VARYINGS);

   for (uint32_t i = 0; i < info->output_count; i++)
      indices[i] = i;

   /* Stable insertion sort on (buffer, offset). */
   for (uint32_t i = 1; i < info->output_count; i++) {
      const uint32_t key = indices[i];
      const nir_xfb_output_info *out = &info->outputs[key];
      uint32_t j = i;

      while (j > 0) {
         const nir_xfb_output_info *prev = &info->outputs[indices[j - 1]];

         if (prev->buffer < out->buffer ||
             (prev->buffer == out->buffer && prev->offset <= out->offset))
            break;

         indices[j] = indices[j - 1];
         j--;
      }

      indices[j] = key;
   }

   const nir_xfb_output_info *first = &info->outputs[indices[0]];

   struct powervr_xfb_varying run = {
      .reg_start = vs->varyings[first->location].start + first->component_offset,
      .reg_count = util_bitcount(first->component_mask),
      .buffer = first->buffer,
      .offset = first->offset,
      .stride = info->buffers[first->buffer].stride,
   };

   for (uint32_t i = 1; i < info->output_count; i++) {
      const nir_xfb_output_info *out = &info->outputs[indices[i]];
      const uint32_t reg_start =
         vs->varyings[out->location].start + out->component_offset;
      const uint32_t reg_count = util_bitcount(out->component_mask);

      if (run.buffer == out->buffer &&
          run.reg_start + run.reg_count == reg_start &&
          run.offset + run.reg_count * sizeof(uint32_t) == out->offset &&
          run.stride == info->buffers[out->buffer].stride &&
          run.reg_count + reg_count <= run.stride / sizeof(uint32_t)) {
         run.reg_count += reg_count;
         continue;
      }

      varyings[count++] = run;
      run = (struct powervr_xfb_varying){
         .reg_start = reg_start,
         .reg_count = reg_count,
         .buffer = out->buffer,
         .offset = out->offset,
         .stride = info->buffers[out->buffer].stride,
      };
   }

   varyings[count++] = run;

   return count;
}

/* ---------------------------------------------------------------------- */
/* PDS record emission                                                    */
/* ---------------------------------------------------------------------- */

/* ---------------------------------------------------------------------- */
/* Draw hooks                                                             */
/* ---------------------------------------------------------------------- */

bool
powervr_xfb_active(struct powervr_context *ctx)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   return xfb && xfb->num_targets > 0 && ctx->vs &&
          ctx->vs->base.stream_output.num_outputs > 0;
}

static pdsc_program *
powervr_xfb_gen(struct powervr_xfb_state *xfb)
{
   pdsc_program *p = pdsc_program_create(NULL, 0, "xfb_capture");
   pdsc_ref stm_ptemps64[PVR_XFB_MAX_PTEMPS_SETS];
   char buf[64];

   for (unsigned i = 0; i < ARRAY_SIZE(stm_ptemps64); i++) {
      snprintf(buf, sizeof(buf), "stm_ptemps64__%u", i * 2);
      stm_ptemps64[i] = pdsc_decl_ptemp64(p, buf, i * 2, true);
   }

   pdsc_ref stm_consts[PVR_XFB_MAX_TOTAL_VARYINGS];
   for (unsigned i = 0; i < xfb->varying_count; i++) {
      snprintf(buf, sizeof(buf), "stm_src2_%u", i);
      stm_consts[i] =
         pdsc_alloc_const32(p, buf, PDSC_TYPE_IMM, POWERVR_XFB_STM_PATCH_ID + i);
   }

   ALLOC_TEMP64(p, eop_mask);
   pdsc_limm(p, pdsc_ref_lo32(eop_mask), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(eop_mask),
             pdsc_ref_imm(POWERVR_XFB_SRC3_EOP_BIT_HI32));

   for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
      pdsc_ld(p,
              stm_ptemps64[g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING],
              PVR_XFB_INIT_REF_ID_PTEMPS_LD_DEST_0 + g,
              PVR_XFB_INIT_PATCH_ID_PTEMP_LD_SRC0_0 + g,
              false);
   }
   pdsc_wdf(p);

   for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
      const unsigned gvc = xfb->group_varyings[g];
      const unsigned src0_idx = g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING;
      const unsigned src1_idx = src0_idx + 1;
      const unsigned src3_idx = src0_idx + 2;
      unsigned varying_idx = 0;

      for (unsigned h = 0; h < g; h++)
         varying_idx += xfb->group_varyings[h];

      if (!gvc)
         continue;

      for (unsigned v = 0; v + 1 < gvc; v++) {
         pdsc_stm(p,
                  stm_ptemps64[src0_idx],
                  stm_ptemps64[src1_idx],
                  stm_consts[varying_idx],
                  stm_ptemps64[src3_idx]);
         varying_idx++;
      }

      pdsc_sftlp64(p,
                   stm_ptemps64[src3_idx],
                   stm_ptemps64[src3_idx],
                   eop_mask,
                   pdsc_ref_null(),
                   .lop = PDSC_LOP_XOR);
      pdsc_stm(p,
               stm_ptemps64[src0_idx],
               stm_ptemps64[src1_idx],
               stm_consts[varying_idx],
               stm_ptemps64[src3_idx]);
      pdsc_sftlp64(p,
                   stm_ptemps64[src3_idx],
                   stm_ptemps64[src3_idx],
                   eop_mask,
                   pdsc_ref_null(),
                   .lop = PDSC_LOP_XOR);
   }

   pdsc_halt(p);

   pdsc_finalize_program(p);
   pdsc_validate_program(p);
   pdsc_encode_program(p);

   return p;
}

static bool
powervr_xfb_setup_main(struct powervr_batch *batch,
                       struct powervr_variant *variant,
                       struct powervr_ppp_params *ppp)
{
   struct powervr_xfb_state *xfb = powervr_xfb(batch->ctx);
   pdsc_program *p = powervr_xfb_gen(xfb);
   struct powervr_pds_upload upload;
   struct pdsc_stm_src2 src2[PVR_XFB_MAX_TOTAL_VARYINGS];
   struct powervr_pool_alloc ptemp_alloc[PVR_XFB_MAX_BUFFERS];
   pvr_dev_addr_t ptemp_addrs[PVR_XFB_MAX_BUFFERS];
   bool ok = false;

   for (unsigned i = 0; i < xfb->varying_count; i++) {
      src2[i] = (struct pdsc_stm_src2){
         .vioff = xfb->varyings[i].reg_start,
         .dmasize = xfb->varyings[i].reg_count,
         .vooff = xfb->varyings[i].offset / sizeof(uint32_t),
      };
   }

   /* Upload the ptemp images and patch both the LD sources and the STM
    * source-2 constants of the combined program.
    */
   {
      pdsc_patch patches[PVR_XFB_MAX_BUFFERS + PVR_XFB_MAX_TOTAL_VARYINGS];
      unsigned count = 0;

      for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
         struct powervr_xfb_target *target =
            (struct powervr_xfb_target *)xfb->targets[g];
         uint64_t *values;
         uint32_t stride = xfb->buffer_stride[g];

         values = powervr_batch_upload(
            batch, &batch->ctx->screen->general_pool,
            sizeof(uint64_t) * PVR_XFB_PTEMP_ENTRIES_PER_VARYING, 16,
            &ptemp_alloc[g]);
         if (!values)
            goto out;

         ptemp_addrs[g] = ptemp_alloc[g].dev_addr;

         if (target && xfb->group_varyings[g]) {
            const uint64_t buffer_addr =
               powervr_resource(target->base.buffer)->dev_addr.addr +
               target->base.buffer_offset + target->written;

            struct pdsc_stm_src0 src0 = {
               .ptemp_prim_needed_written = pdsc_ref_ptemp64(
                  g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING * 2 + 2),
               .ptemp_address = pdsc_ref_ptemp64(
                  g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING * 2),
               .address = buffer_addr,
            };
            values[0] = pdsc_stm_src0_pack(p, &src0);

            struct pdsc_stm_src3 src3 = {
               .primtype = (enum pdsc_primtype)xfb->prim_vertices,
               .vosize = stride / sizeof(uint32_t),
               .eop = false,
               .limit = powervr_resource(target->base.buffer)->dev_addr.addr +
                        target->base.buffer_offset + target->base.buffer_size,
            };
            values[2] = pdsc_stm_src3_pack(p, &src3);
         }

         values[1] = 0;

         struct pdsc_ld64_src0 ld = {
            .slcmode = PDSC_SLC_MODE_LD_CACHED,
            .ccslc = PDSC_CCSLC_LD_NORMAL,
            .ccmcu = PDSC_CCMCU_LD_NORMAL,
            .dest = pdsc_load_ref(p,
                                  PVR_XFB_INIT_REF_ID_PTEMPS_LD_DEST_0 + g),
            .cmode = PDSC_CMODE_LD_CACHED,
            .count8 = PVR_XFB_PTEMP_ENTRIES_PER_VARYING,
            .srcadd = ptemp_addrs[g].addr,
         };

         patches[count++] = (pdsc_patch){
            .patch_id = PVR_XFB_INIT_PATCH_ID_PTEMP_LD_SRC0_0 + g,
            .value = pdsc_ld64_src0_pack(p, &ld),
         };
      }

      for (unsigned i = 0; i < xfb->varying_count; i++) {
         patches[count++] = (pdsc_patch){
            .patch_id = POWERVR_XFB_STM_PATCH_ID + i,
            .value = pdsc_stm_src2_pack(p, &src2[i]),
         };
      }

      pdsc_patch_program(p, count, patches, NULL);
   }

   if (!powervr_batch_pds_upload(batch, p,
                                 pdsc_program_data_size(p),
                                 pdsc_program_data(p),
                                 pdsc_program_data_size(p),
                                 &upload))
      goto out;

   ppp->so = (struct powervr_ppp_stream_out){
      .program = true,
      .mem_output = true,
      .ta_output = batch->fb->nr_atts > 0,
      .sync = false,
      .pds_data_size = PVR_DW_TO_BYTES(upload.data_size),
      .pds_temp_size = pdsc_program_temps_used(p),
      .pds_data_addr = upload.data_offset,
   };

   ok = true;

out:
   ralloc_free(p);
   return ok;
}

bool
powervr_xfb_prepare_draw(struct powervr_batch *batch,
                         struct powervr_variant *variant,
                         struct powervr_ppp_params *ppp)
{
   struct powervr_xfb_state *xfb = powervr_xfb(batch->ctx);
   const pco_vs_data *vs = &variant->vs_data.vs;

   if (!xfb || !xfb->num_targets || !vs->xfb_info ||
       !vs->xfb_info->output_count)
      return true;

   xfb->varying_count = powervr_xfb_build_varyings(vs, xfb->varyings);
   if (!xfb->varying_count)
      return true;

   /* Group the sorted varyings by capture buffer. All four buffer groups
    * are programmed so a sparse binding set keeps the counter dword indices
    * equal to the buffer indices.
    */
   xfb->group_count = PVR_XFB_MAX_BUFFERS;
   memset(xfb->group_varyings, 0, sizeof(xfb->group_varyings));
   memset(xfb->buffer_stride, 0, sizeof(xfb->buffer_stride));

   for (unsigned i = 0; i < xfb->varying_count; i++) {
      const uint32_t buffer = xfb->varyings[i].buffer;

      xfb->group_varyings[buffer]++;
      xfb->buffer_stride[buffer] = xfb->varyings[i].stride;
   }

   xfb->prim_vertices = powervr_xfb_prim_vertices(xfb->output_prim);
   xfb->ppp = *ppp;
   xfb->captured = true;

   for (unsigned i = 0; i < PVR_XFB_MAX_BUFFERS; i++) {
      if (xfb->targets[i])
         powervr_batch_add_resource(batch, xfb->targets[i]->buffer);
   }


   if (!powervr_xfb_setup_main(batch, variant, ppp))
      return false;

   xfb->in_draw = true;

   return true;
}

bool
powervr_xfb_finish_draw(struct powervr_batch *batch)
{
   struct powervr_xfb_state *xfb = powervr_xfb(batch->ctx);

   if (!xfb || !xfb->in_draw)
      return true;

   xfb->in_draw = false;

   return true;
}

/* ---------------------------------------------------------------------- */
/* Transform feedback queries                                            */
/* ---------------------------------------------------------------------- */

static uint64_t
powervr_xfb_prims_for_draw(enum mesa_prim mode, unsigned count)
{
   switch (mode) {
   case MESA_PRIM_POINTS:
      return count;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_LOOP:
   case MESA_PRIM_LINE_STRIP:
      return count / 2;
   case MESA_PRIM_TRIANGLES:
      return count / 3;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return count > 2 ? count - 2 : 0;
   default:
      return count / 3;
   }
}

void
powervr_xfb_account_draw(struct powervr_context *ctx,
                         enum mesa_prim mode,
                         unsigned count,
                         unsigned instance_count)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);
   uint64_t prims;
   uint64_t vertices;

   if (!xfb)
      return;

   prims = powervr_xfb_prims_for_draw(mode, count) * MAX2(instance_count, 1);
   vertices = prims * powervr_xfb_prim_vertices(mode);

   /* Track the target write pointers even without a query: the stream-out
    * hardware advances them and the next segment must resume there.
    */
   if (xfb->captured) {
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct powervr_xfb_target *t =
         (struct powervr_xfb_target *)xfb->targets[i];

      if (!t || !xfb->buffer_stride[i])
         continue;

      const uint64_t bytes = vertices * xfb->buffer_stride[i];
      const uint64_t used = t->written + xfb->draw_bytes[i];
      const uint64_t room = t->base.buffer_size > used
                               ? t->base.buffer_size - used
                               : 0;

      xfb->draw_bytes[i] += MIN2(bytes, room);
   }
   xfb->captured = false;
   }

   if (!xfb->query_active)
      return;

   xfb->query_generated += prims;

   /* Check the writable range of every bound buffer. XFB drops whole
    * primitives, so the lowest buffer capacity limits the written count.
    */
   uint64_t writable = prims;
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct powervr_xfb_target *t =
         (struct powervr_xfb_target *)xfb->targets[i];
      uint32_t stride;

      if (!t)
         continue;

      stride = xfb->buffer_stride[i];
      if (!stride)
         continue;

      const uint64_t bytes_per_prim =
         (uint64_t)stride * powervr_xfb_prim_vertices(mode);
      const uint64_t used = t->written + xfb->query_bytes[i];
      const uint64_t capacity =
         t->base.buffer_size > used
            ? (t->base.buffer_size - used) / MAX2(bytes_per_prim, 1)
            : 0;

      writable = MIN2(writable, capacity);
   }

   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct powervr_xfb_target *t =
         (struct powervr_xfb_target *)xfb->targets[i];

      if (t && xfb->buffer_stride[i]) {
         xfb->query_bytes[i] +=
            writable * xfb->buffer_stride[i] * powervr_xfb_prim_vertices(mode);
      }
   }

   xfb->query_written += writable;
   xfb->query_overflow |= writable != prims;
}

bool
powervr_xfb_query_begin(struct powervr_context *ctx,
                        unsigned type,
                        unsigned index)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return false;

   powervr_xfb_sync(ctx);

   xfb->query_active = true;
   xfb->query_type = type;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_XFB | POWERVR_DIRTY_QUERY);
   xfb->query_index = index;
   xfb->query_generated = 0;
   xfb->query_written = 0;
   memset(xfb->query_bytes, 0, sizeof(xfb->query_bytes));
   xfb->query_overflow = false;

   return true;
}

void
powervr_xfb_query_end(struct powervr_context *ctx)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return;

   /* Geometry recorded so far must be submitted before the counters can
    * be considered final.
    */
   powervr_xfb_sync(ctx);
   xfb->query_active = false;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_XFB | POWERVR_DIRTY_QUERY);
}

bool
powervr_xfb_query_result(struct powervr_context *ctx,
                         unsigned type,
                         union pipe_query_result *result)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return false;

   switch (type) {
   case PIPE_QUERY_PRIMITIVES_GENERATED:
      result->u64 = xfb->query_generated;
      break;
   case PIPE_QUERY_PRIMITIVES_EMITTED:
      result->u64 = xfb->query_written;
      break;
   case PIPE_QUERY_SO_STATISTICS:
      result->so_statistics.num_primitives_written = xfb->query_written;
      result->so_statistics.primitives_storage_needed = xfb->query_generated;
      break;
   case PIPE_QUERY_SO_OVERFLOW_PREDICATE:
   case PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE:
      result->b = xfb->query_overflow;
      break;
   default:
      return false;
   }

   return true;
}

/* ---------------------------------------------------------------------- */
/* Context lifetime                                                       */
/* ---------------------------------------------------------------------- */

void
powervr_xfb_init(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_xfb_state *xfb = CALLOC_STRUCT(powervr_xfb_state);

   if (!xfb)
      return;

   ctx->xfb = xfb;

   pctx->create_stream_output_target = powervr_create_stream_output_target;
   pctx->stream_output_target_destroy = powervr_stream_output_target_destroy;
   pctx->set_stream_output_targets = powervr_set_stream_output_targets;
   pctx->stream_output_target_offset = powervr_stream_output_target_offset;
}

void
powervr_xfb_fini(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_xfb_state *xfb = ctx->xfb;

   if (!xfb)
      return;

   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++)
      pipe_so_target_reference(&xfb->targets[i], NULL);

   FREE(xfb);
   ctx->xfb = NULL;
}
