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

/* The STM address/limit fields carry a 40-bit GPU VA. */
#define POWERVR_XFB_ADDR_LIMIT ((UINT64_C(1) << 40) - 1)

struct powervr_xfb_target {
   struct pipe_stream_output_target base;

   /* Bytes already written into the bound range by completed segments,
    * committed across target bindings.
    */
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

   struct powervr_xfb_varying varyings[PVR_XFB_MAX_TOTAL_VARYINGS];
   uint32_t varying_count;
   uint32_t group_varyings[PVR_XFB_MAX_BUFFERS];
   uint32_t buffer_stride[PVR_XFB_MAX_BUFFERS];

   /* Bytes written by the draws recorded since the targets were bound.
    * Folded into the target at the next binding change (pause, end, rebind)
    * so the next segment starts where this one stopped.
    */
   uint64_t segment_bytes[PVR_XFB_MAX_BUFFERS];

   /* CPU-side primitive accounting for the active transform feedback
    * queries. The GPU counters stay authoritative for buffer offsets.
    */
   bool query_active;
   unsigned query_type;
   unsigned query_index;
   uint64_t query_generated;
   uint64_t query_written;
   bool query_overflow;
};

static struct powervr_xfb_state *
powervr_xfb(struct powervr_context *ctx)
{
   return ctx->xfb;
}

bool
powervr_xfb_active(struct powervr_context *ctx)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   /* Even before linking, bound targets can make a draw observable. */
   return xfb && xfb->num_targets > 0;
}

bool
powervr_xfb_query_active(struct powervr_context *ctx)
{
   return ctx->xfb && ctx->xfb->query_active;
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
   case MESA_PRIM_TRIANGLES:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return 3;
   default:
      return 0;
   }
}

/* Number of complete primitives assembled from count vertices. */
bool
powervr_xfb_primitive_count(enum mesa_prim mode, uint64_t count,
                           uint64_t *out)
{
   uint64_t prims;

   switch (mode) {
   case MESA_PRIM_POINTS:
      prims = count;
      break;
   case MESA_PRIM_LINES:
      prims = count / 2;
      break;
   case MESA_PRIM_LINE_STRIP:
      prims = count > 0 ? count - 1 : 0;
      break;
   case MESA_PRIM_LINE_LOOP:
      prims = count >= 2 ? count : 0;
      break;
   case MESA_PRIM_TRIANGLES:
      prims = count / 3;
      break;
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      prims = count > 2 ? count - 2 : 0;
      break;
   default:
      /* Unknown topologies are not triangles: reject them explicitly. */
      return false;
   }

   *out = prims;
   return true;
}

/* Count primitives over index runs split by primitive restart. */
bool
powervr_xfb_count_restart(enum mesa_prim mode, const void *indices,
                         uint64_t count, unsigned index_size, uint32_t cut,
                         uint64_t *out)
{
   const uint8_t *bytes = indices;
   uint64_t total = 0;
   uint64_t run = 0;

   if (!indices && count)
      return false;

   if (index_size != 1 && index_size != 2 && index_size != 4)
      return false;

   /* A restart value that the element width cannot represent never cuts. */
   const bool compare =
      index_size == 4 ? true
                      : cut < (index_size == 2 ? (1u << 16) : (1u << 8));

   for (uint64_t i = 0; i < count; i++) {
      uint32_t index;

      /* Unaligned element loads. */
      if (index_size == 1) {
         index = bytes[i];
      } else if (index_size == 2) {
         uint16_t v;
         memcpy(&v, bytes + i * 2, sizeof(v));
         index = v;
      } else {
         memcpy(&index, bytes + i * 4, sizeof(index));
      }

      if (compare && index == cut) {
         uint64_t prims;

         if (!powervr_xfb_primitive_count(mode, run, &prims))
            return false;
         total += prims;
         run = 0;
         continue;
      }

      run++;
   }

   uint64_t prims;

   if (!powervr_xfb_primitive_count(mode, run, &prims))
      return false;

   *out = total + prims;
   return true;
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

   if (t->written > UINT32_MAX - target->buffer_offset)
      return UINT32_MAX;

   return target->buffer_offset + (uint32_t)t->written;
}

/* Wait for all submitted stream-out work so the shared counters are final.
 * Returns false when completion cannot be proven; callers must then reject the
 * rebind instead of folding speculative bytes.
 */
static bool
powervr_xfb_sync(struct powervr_context *ctx)
{
   struct pipe_fence_handle *fence = NULL;

   if (!powervr_context_flush(ctx, &fence, 0))
      return false;

   if (fence) {
      const bool ok =
         ctx->base.screen->fence_finish(ctx->base.screen, NULL, fence,
                                       OS_TIMEOUT_INFINITE);

      ctx->base.screen->fence_reference(ctx->base.screen, &fence, NULL);

      if (!ok)
         return false;
   }

   return true;
}

/* Saturating byte addition: a counter never wraps. */
static uint64_t
powervr_xfb_saturate_add(uint64_t a, uint64_t b)
{
   return b > UINT64_MAX - a ? UINT64_MAX : a + b;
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

   /* Validate every binding before touching any state. NULL holes are
    * legal; explicit offsets must be dword aligned and inside the target.
    */
   if (num_targets > MIN2(PIPE_MAX_SO_BUFFERS, PVR_XFB_MAX_BUFFERS)) {
      mesa_loge("powervr: too many stream-out targets (%u)", num_targets);
      return;
   }

   for (unsigned i = 0; i < num_targets; i++) {
      struct pipe_stream_output_target *t = targets[i];

      if (!t)
         continue;

      if (!t->buffer ||
          t->buffer_size > t->buffer->width0 ||
          t->buffer_offset % 4 ||
          t->buffer_offset > t->buffer->width0 - t->buffer_size) {
         mesa_loge("powervr: invalid stream-out target %u", i);
         return;
      }

      if (offsets && offsets[i] != UINT_MAX) {
         if (offsets[i] % 4 || offsets[i] > t->buffer_size) {
            mesa_loge("powervr: invalid stream-out offset %u", offsets[i]);
            return;
         }
      }
   }

   /* The counters are written asynchronously by the end program; settle the
    * previous segment before reusing or rebinding them.
    */
   if (!powervr_xfb_sync(ctx)) {
      mesa_loge("powervr: stream-out rebind after a failed sync");
      powervr_context_mark_sync_failed(ctx);
      return;
   }

   /* Fold the bytes written by this segment into the target before
    * rebinding, so a resume with offset ~0 continues where it stopped.
    */
   for (unsigned i = 0; i < PIPE_MAX_SO_BUFFERS; i++) {
      struct powervr_xfb_target *old =
         (struct powervr_xfb_target *)xfb->targets[i];

      if (old) {
         old->written = MIN2(powervr_xfb_saturate_add(old->written,
                                                      xfb->segment_bytes[i]),
                             old->base.buffer_size);
      }

      xfb->segment_bytes[i] = 0;
   }

   for (unsigned i = 0; i < num_targets; i++) {
      struct powervr_xfb_target *t =
         (struct powervr_xfb_target *)targets[i];

      pipe_so_target_reference(&xfb->targets[i], targets[i]);

      if (!t)
         continue;

      if (offsets && offsets[i] != (unsigned)-1)
         t->written = offsets[i];

      /* The Gallium target offset is an unsigned 32-bit value: reject a
       * binding whose absolute offset would truncate.
       */
      if (t->written > UINT32_MAX - t->base.buffer_offset) {
         mesa_loge("powervr: stream-out target %u offset exceeds 32 bits", i);
         pipe_so_target_reference(&xfb->targets[i], NULL);
         return;
      }
   }

   for (unsigned i = num_targets; i < PIPE_MAX_SO_BUFFERS; i++)
      pipe_so_target_reference(&xfb->targets[i], NULL);

   xfb->num_targets = num_targets;
   xfb->output_prim = mode;

   powervr_dirty_mark(ctx, POWERVR_DIRTY_VS_DESC | POWERVR_DIRTY_PPP_MISC);
}

/* ---------------------------------------------------------------------- */
/* Capture planning                                                       */
/* ---------------------------------------------------------------------- */

/* Sort the stream-out outputs by buffer and offset, then merge runs that are
 * contiguous in both UVS registers and destination bytes. Mirrors
 * pvr_xfb_build_varyings().
 */
static bool
powervr_xfb_build_varyings(const pco_vs_data *vs,
                           struct powervr_xfb_varying *varyings,
                           uint32_t *count_out)
{
   const nir_xfb_info *info = vs->xfb_info;
   uint32_t indices[PVR_XFB_MAX_TOTAL_VARYINGS];
   uint32_t count = 0;

   if (!info || info->output_count > PVR_XFB_MAX_TOTAL_VARYINGS)
      return false;

   if (!info->output_count) {
      *count_out = 0;
      return true;
   }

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
          run.stride &&
          run.reg_count + reg_count <= run.stride / sizeof(uint32_t)) {
         run.reg_count += reg_count;
         continue;
      }

      if (count >= PVR_XFB_MAX_TOTAL_VARYINGS)
         return false;

      varyings[count++] = run;
      run = (struct powervr_xfb_varying){
         .reg_start = reg_start,
         .reg_count = reg_count,
         .buffer = out->buffer,
         .offset = out->offset,
         .stride = info->buffers[out->buffer].stride,
      };
   }

   if (count >= PVR_XFB_MAX_TOTAL_VARYINGS)
      return false;

   varyings[count++] = run;

   *count_out = count;
   return true;
}

bool
powervr_xfb_plan_draw(struct powervr_context *ctx,
                      const struct powervr_variant *variant,
                      uint64_t generated,
                      struct powervr_xfb_draw *plan)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);
   const pco_vs_data *vs = &variant->vs_data.vs;
   const uint32_t prim_vertices = powervr_xfb_prim_vertices(xfb
                                                               ? xfb->output_prim
                                                               : MESA_PRIM_TRIANGLES);

   memset(plan, 0, sizeof(*plan));
   plan->generated = generated;

   if (!xfb || !xfb->num_targets || !vs->xfb_info ||
       !vs->xfb_info->output_count)
      return true;

   if (!powervr_xfb_build_varyings(vs, xfb->varyings, &xfb->varying_count))
      return false;

   if (!xfb->varying_count)
      return true;

   memset(xfb->group_varyings, 0, sizeof(xfb->group_varyings));
   memset(xfb->buffer_stride, 0, sizeof(xfb->buffer_stride));

   for (unsigned i = 0; i < xfb->varying_count; i++) {
      const uint32_t buffer = xfb->varyings[i].buffer;

      if (buffer >= PVR_XFB_MAX_BUFFERS)
         return false;

      if (!xfb->buffer_stride[buffer])
         xfb->buffer_stride[buffer] = xfb->varyings[i].stride;
      else if (xfb->buffer_stride[buffer] != xfb->varyings[i].stride)
         return false;

      xfb->group_varyings[buffer]++;
   }

   uint64_t writable = generated;

   for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
      if (!xfb->group_varyings[g])
         continue;

      plan->mask |= BITFIELD_BIT(g);

      /* Every referenced buffer slot must be bound: never emit STM with a
       * zero or uninitialized address.
       */
      struct powervr_xfb_target *target =
         (struct powervr_xfb_target *)xfb->targets[g];

      if (!target || !xfb->buffer_stride[g] || !prim_vertices) {
         mesa_loge("powervr: stream-out buffer %u referenced but not bound",
                   g);
         plan->mask = 0;
         plan->writable = 0;
         return true;
      }

      const uint64_t bpp =
         (uint64_t)xfb->buffer_stride[g] * prim_vertices;
      const uint64_t start = powervr_xfb_saturate_add(target->written,
                                                      xfb->segment_bytes[g]);
      const uint64_t room = target->base.buffer_size > start
                               ? target->base.buffer_size - start
                               : 0;

      plan->start[g] = start;
      writable = MIN2(writable, room / bpp);
   }

   plan->writable = writable;

   for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++) {
      if (!xfb->group_varyings[g])
         continue;

      const uint64_t bpp =
         (uint64_t)xfb->buffer_stride[g] * prim_vertices;

      if (bpp && writable > UINT64_MAX / bpp)
         return false;

      plan->bytes[g] = writable * bpp;
   }

   return true;
}

void
powervr_xfb_commit_draw(struct powervr_context *ctx,
                        const struct powervr_xfb_draw *plan)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return;

   for (unsigned g = 0; g < PVR_XFB_MAX_BUFFERS; g++)
      xfb->segment_bytes[g] =
         powervr_xfb_saturate_add(xfb->segment_bytes[g], plan->bytes[g]);

   if (xfb->query_active) {
      xfb->query_generated =
         powervr_xfb_saturate_add(xfb->query_generated, plan->generated);
      xfb->query_written =
         powervr_xfb_saturate_add(xfb->query_written, plan->writable);
      xfb->query_overflow |= plan->writable != plan->generated;
   }

}

/* ---------------------------------------------------------------------- */
/* PDS record emission                                                    */
/* ---------------------------------------------------------------------- */

static bool
powervr_xfb_upload(struct powervr_batch *batch, pdsc_program *p,
                   struct powervr_ppp_stream_out *so)
{
   struct powervr_pds_upload upload;
   if (!powervr_batch_pds_upload(batch, p, 0, pdsc_program_data(p),
                                 pdsc_program_data_size(p), &upload))
      return false;

   /* Stream-out PPP state specifies only the data address. Code follows
    * the constants at the boundary programmed by PDS_DATA_SIZE.
    */
   *so = (struct powervr_ppp_stream_out){
      .program = true,
      .pds_data_size = PVR_DW_TO_BYTES(upload.data_size),
      .pds_temp_size = PVR_DW_TO_BYTES(pdsc_program_temps_used(p)),
      .pds_data_addr = upload.data_offset,
   };
   return true;
}

static bool
powervr_xfb_prepare_init(struct powervr_batch *batch,
                         const struct powervr_xfb_draw *plan,
                         pvr_dev_addr_t *packet_out)
{
   struct powervr_xfb_state *xfb = powervr_xfb(batch->ctx);
   const uint32_t prim_vertices = powervr_xfb_prim_vertices(xfb->output_prim);
   pdsc_program *p = pdsc_program_create(NULL, 0, "xfb_draw_init");
   struct powervr_ppp_stream_out so;
   struct powervr_pool_alloc packet;
   bool ok = false;

   if (!p)
      return false;

   u_foreach_bit (g, plan->mask) {
      struct pipe_stream_output_target *target = xfb->targets[g];
      struct powervr_resource *res = powervr_resource(target->buffer);
      const uint64_t offset = (uint64_t)target->buffer_offset + plan->start[g];
      const uint64_t addr = res->dev_addr.addr + offset;
      const uint64_t limit = addr + plan->bytes[g];
      const unsigned ptemp_start = g * PVR_XFB_PTEMP_ENTRIES_PER_VARYING * 2;
      struct powervr_pool_alloc alloc;
      char name[16];

      if (addr > POWERVR_XFB_ADDR_LIMIT || limit > POWERVR_XFB_ADDR_LIMIT ||
          addr % 4 || limit % 4)
         goto out;

      if (!powervr_batch_add_resource(batch, target->buffer) ||
          !powervr_batch_add_bo(batch, res->bo, true))
         goto out;
      batch->non_pbe_write = true;

      uint64_t *values = powervr_batch_upload(
         batch, &batch->ctx->screen->general_pool,
         PVR_XFB_PTEMP_ENTRIES_PER_VARYING * sizeof(*values), 16, &alloc);
      if (!values)
         goto out;

      snprintf(name, sizeof(name), "stm_src0_%u", g);
      pdsc_ref dest = pdsc_decl_ptemp64(p, name, ptemp_start, true);
      values[0] = pdsc_stm_src0_pack(p, &(const struct pdsc_stm_src0){
         .ptemp_prim_needed_written = pdsc_ref_ptemp64(ptemp_start + 2),
         .ptemp_address = dest,
         .address = addr,
      });
      values[1] = 0;
      values[2] = pdsc_stm_src3_pack(p, &(const struct pdsc_stm_src3){
         .primtype = (enum pdsc_primtype)prim_vertices,
         .vosize = xfb->buffer_stride[g] / sizeof(uint32_t),
         .limit = limit,
      });

      pdsc_ld(p, dest, PVR_XFB_INIT_REF_ID_PTEMPS_LD_DEST_0 + g,
              PVR_XFB_INIT_PATCH_ID_PTEMP_LD_SRC0_0 + g, true,
              .src0 = {
                 .slcmode = PDSC_SLC_MODE_LD_CACHED,
                 .ccslc = PDSC_CCSLC_LD_NORMAL,
                 .ccmcu = PDSC_CCMCU_LD_NORMAL,
                 .cmode = PDSC_CMODE_LD_CACHED,
                 .count8 = PVR_XFB_PTEMP_ENTRIES_PER_VARYING,
                 .srcadd = alloc.dev_addr.addr,
              });
   }

   pdsc_wdf(p);
   pdsc_stmc(p, PDSC_SOMASK_GLOBAL);
   pdsc_halt(p);
   pdsc_finalize_program(p);
   pdsc_validate_program(p);
   pdsc_encode_program(p);

   if (!powervr_xfb_upload(batch, p, &so))
      goto out;

   uint32_t *words = powervr_batch_upload(
      batch, &batch->ctx->screen->general_pool,
      POWERVR_PPP_XFB_INIT_WORDS * sizeof(*words), 4, &packet);
   if (!words)
      goto out;

   so.sync = true;
   powervr_ppp_pack_xfb_init(words, &so);
   *packet_out = packet.dev_addr;
   ok = true;

out:
   ralloc_free(p);
   return ok;
}

bool
powervr_xfb_prepare_draw(struct powervr_batch *batch,
                         const struct powervr_xfb_draw *plan,
                         pvr_dev_addr_t *init_packet,
                         struct powervr_ppp_stream_out *so)
{
   struct powervr_xfb_state *xfb = powervr_xfb(batch->ctx);
   struct pdsc_stm_src2 src2[PVR_XFB_MAX_TOTAL_VARYINGS];

   assert(plan->mask && plan->writable);

   /* The TA runs the STM program once per primitive. Load its persistent
    * address/counter registers in a separate, synchronized state program;
    * reloading inside the STM program resets the write cursor for every
    * primitive and can race the previous draw's use of the same registers.
    */
   if (!powervr_xfb_prepare_init(batch, plan, init_packet))
      return false;

   pdsc_program *p = pdsc_xfb_main_runtime_gen(NULL, 0,
                                               util_last_bit(plan->mask),
                                               xfb->group_varyings);

   for (unsigned i = 0; i < xfb->varying_count; i++) {
      src2[i] = (struct pdsc_stm_src2){
         .vioff = xfb->varyings[i].reg_start,
         .dmasize = xfb->varyings[i].reg_count,
         .vooff = xfb->varyings[i].offset / sizeof(uint32_t),
      };
   }
   pdsc_patch_xfb_main(p, NULL, xfb->varying_count, src2);
   const bool ok = powervr_xfb_upload(batch, p, so);
   ralloc_free(p);
   if (!ok)
      return false;

   so->mem_output = true;
   so->ta_output = batch->fb->nr_atts > 0;
   return true;
}

/* ---------------------------------------------------------------------- */
/* Transform feedback queries                                            */
/* ---------------------------------------------------------------------- */

bool
powervr_xfb_query_begin(struct powervr_context *ctx,
                        unsigned type,
                        unsigned index)
{
   struct powervr_xfb_state *xfb = powervr_xfb(ctx);

   if (!xfb)
      return false;

   if (!powervr_xfb_sync(ctx))
      return false;

   xfb->query_active = true;
   xfb->query_type = type;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_VS_DESC | POWERVR_DIRTY_PPP_MISC);
   xfb->query_index = index;
   xfb->query_generated = 0;
   xfb->query_written = 0;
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
   if (!powervr_xfb_sync(ctx))
      powervr_context_mark_sync_failed(ctx);

   xfb->query_active = false;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_VS_DESC | POWERVR_DIRTY_PPP_MISC);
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
