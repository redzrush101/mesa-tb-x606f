/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_query.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "pipe/p_context.h"
#include "pipe/p_defines.h"
#include "pipe/p_state.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_fence.h"
#include "powervr_screen.h"
#include "powervr_xfb.h"

#define POWERVR_VIS_BANK_SIZE (16 * 1024)
#define POWERVR_VIS_SLOT_SIZE 4

static uint32_t
powervr_vis_slot_alloc(struct powervr_context *ctx)
{
   struct powervr_query_state *qs = &ctx->query;
   const uint32_t words = (qs->vis_slots + 31) / 32;

   for (uint32_t w = 0; w < words; w++) {
      uint32_t free_bits = ~qs->vis_used[w];

      if (!free_bits)
         continue;

      const uint32_t bit = u_bit_scan(&free_bits);
      const uint32_t slot = w * 32 + bit;

      if (slot >= qs->vis_slots)
         break;

      qs->vis_used[w] |= BITFIELD_BIT(bit);
      qs->vis_map[slot] = 0;
      /* Make the zeroing visible before the GPU counter write. */
      (void)qs->vis_map[slot];
      return slot;
   }

   return UINT32_MAX;
}

static void
powervr_vis_slot_free(struct powervr_context *ctx, uint32_t slot)
{
   struct powervr_query_state *qs = &ctx->query;

   assert(slot < qs->vis_slots);
   qs->vis_used[slot / 32] &= ~BITFIELD_BIT(slot % 32);
}

static uint32_t
powervr_vis_slot_read(struct powervr_context *ctx, uint32_t slot)
{
   return ctx->query.vis_map[slot];
}

static bool
powervr_query_segments_done(struct powervr_query_generation *gen, bool wait)
{
   util_dynarray_foreach (&gen->segments, struct powervr_query_segment, seg) {
      if (!seg->fence)
         continue;

      struct powervr_screen *screen =
         ((struct powervr_fence *)seg->fence)->screen;

      if (!powervr_fence_wait(screen,
                              seg->fence,
                              wait ? OS_TIMEOUT_INFINITE : 0))
         return false;
   }

   return true;
}

static void
powervr_query_generation_release(struct powervr_context *ctx,
                                 struct powervr_query_generation *gen)
{
   util_dynarray_foreach (&gen->segments, struct powervr_query_segment, seg) {
      if (seg->slot != UINT32_MAX)
         powervr_vis_slot_free(ctx, seg->slot);
      if (seg->fence) {
         ctx->base.screen->fence_reference(ctx->base.screen,
                                          &seg->fence,
                                          NULL);
      }
   }

   util_dynarray_fini(&gen->segments);
}

static bool
powervr_query_generation_complete(struct powervr_context *ctx,
                                  struct powervr_query_generation *gen)
{
   if (gen->ready)
      return true;

   if (!powervr_query_segments_done(gen, false))
      return false;

   uint64_t value = 0;

   util_dynarray_foreach (&gen->segments, struct powervr_query_segment, seg) {
      if (seg->slot != UINT32_MAX)
         value += powervr_vis_slot_read(ctx, seg->slot);
   }

   gen->result = value;
   gen->ready = true;

   return true;
}

/* Release every completed generation of every query so their visibility
 * slots become reusable. Only called when the bank is full.
 */
static void
powervr_query_sweep(struct powervr_context *ctx)
{
   struct powervr_query_state *qs = &ctx->query;

   list_for_each_entry (struct powervr_query, q, &qs->queries, link) {
      if (q->active)
         continue;

      util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                            gen) {
         if (gen->ready)
            continue;

         if (powervr_query_generation_complete(ctx, gen))
            powervr_query_generation_release(ctx, gen);
      }
   }
}

static struct powervr_query_generation *
powervr_query_current_generation(struct powervr_query *q)
{
   if (!q->generations.size)
      return NULL;

   assert(q->current < q->generations.size / sizeof(*q->generations.data));

   return util_dynarray_element(&q->generations,
                               struct powervr_query_generation,
                               q->current);
}

static struct powervr_query_generation *
powervr_query_new_generation(struct powervr_query *q)
{
   struct powervr_query_generation gen = { 0 };

   util_dynarray_init(&gen.segments, NULL);
   util_dynarray_append(&q->generations, gen);

   q->current =
      q->generations.size / sizeof(struct powervr_query_generation) - 1;

   return powervr_query_current_generation(q);
}

static void
powervr_query_flush(struct powervr_context *ctx)
{
   powervr_context_flush(ctx, NULL, 0);
}

static inline bool
powervr_query_is_visibility(unsigned type)
{
   return type == PIPE_QUERY_OCCLUSION_COUNTER ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE ||
          type == PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE;
}

static inline bool
powervr_query_is_xfb(unsigned type)
{
   return type == PIPE_QUERY_PRIMITIVES_GENERATED ||
          type == PIPE_QUERY_PRIMITIVES_EMITTED ||
          type == PIPE_QUERY_SO_STATISTICS ||
          type == PIPE_QUERY_SO_OVERFLOW_PREDICATE ||
          type == PIPE_QUERY_SO_OVERFLOW_ANY_PREDICATE;
}

static struct pipe_query *
powervr_create_query(struct pipe_context *pctx, unsigned type, unsigned index)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query *q;

   if (!powervr_query_is_visibility(type) && !powervr_query_is_xfb(type))
      return NULL;

   if (powervr_query_is_visibility(type) && !ctx->query.vis_bo)
      return NULL;

   q = CALLOC_STRUCT(powervr_query);
   if (!q)
      return NULL;

   q->ctx = ctx;
   q->type = type;
   util_dynarray_init(&q->generations, NULL);
   list_addtail(&q->link, &ctx->query.queries);

   return &q->base;
}

static void
powervr_destroy_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query *q = (struct powervr_query *)pq;

   if (q->active)
      pctx->end_query(pctx, pq);

   /* Every segment must be final before its slot can be reused. */
   util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                         gen) {
      if (!gen->ready)
         powervr_query_segments_done(gen, true);
      powervr_query_generation_release(ctx, gen);
   }

   util_dynarray_fini(&q->generations);
   list_del(&q->link);
   FREE(q);
}

static bool
powervr_begin_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query *q = (struct powervr_query *)pq;

   if (q->active)
      return false;

   /* Begin is a segment boundary: earlier geometry must not see the new
    * visibility register.
    */
   powervr_query_flush(ctx);

   if (powervr_query_is_xfb(q->type)) {
      if (!powervr_xfb_query_begin(ctx, q->type, 0))
         return false;
   } else {
      powervr_query_new_generation(q);
      ctx->query.active = q;
   }

   q->active = true;

   return true;
}

static bool
powervr_end_query(struct pipe_context *pctx, struct pipe_query *pq)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query *q = (struct powervr_query *)pq;

   if (!q->active)
      return false;

   powervr_query_flush(ctx);

   if (powervr_query_is_xfb(q->type))
      powervr_xfb_query_end(ctx);
   else
      ctx->query.active = NULL;

   q->active = false;

   return true;
}

static bool
powervr_get_query_result(struct pipe_context *pctx,
                         struct pipe_query *pq,
                         bool wait,
                         union pipe_query_result *result)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query *q = (struct powervr_query *)pq;
   struct powervr_query_generation *gen;

   if (q->active)
      return false;

   if (powervr_query_is_xfb(q->type))
      return powervr_xfb_query_result(ctx, q->type, result);

   gen = powervr_query_current_generation(q);
   if (!gen)
      return false;

   if (!gen->ready) {
      if (wait) {
         if (!powervr_query_segments_done(gen, true))
            return false;
      } else if (!powervr_query_generation_complete(ctx, gen)) {
         /* Kick the work but never block or read a pending counter. */
         powervr_query_flush(ctx);
         return false;
      }

      if (!powervr_query_generation_complete(ctx, gen))
         return false;
   }

   switch (q->type) {
   case PIPE_QUERY_OCCLUSION_COUNTER:
      result->u64 = gen->result;
      break;

   case PIPE_QUERY_OCCLUSION_PREDICATE:
   case PIPE_QUERY_OCCLUSION_PREDICATE_CONSERVATIVE:
      result->b = gen->result != 0;
      break;

   default:
      return false;
   }

   return true;
}

static void
powervr_set_active_query_state(struct pipe_context *pctx, bool enable)
{
   struct powervr_context *ctx = powervr_context(pctx);

   powervr_query_set_active(ctx, enable);
   powervr_dirty_mark(ctx, POWERVR_DIRTY_QUERY);
}

static void
powervr_render_condition(struct pipe_context *pctx,
                         struct pipe_query *query,
                         bool condition,
                         enum pipe_render_cond_flag mode)
{
   struct powervr_context *ctx = powervr_context(pctx);

   ctx->query.render_cond_query = query;
   ctx->query.render_cond_condition = condition;
   ctx->query.render_cond_mode = mode;

   /* The condition applies from the next draw; geometry already recorded
    * must be submitted first.
    */
   powervr_query_flush(ctx);
   powervr_dirty_mark(ctx, POWERVR_DIRTY_QUERY);
}

void
powervr_query_set_active(struct powervr_context *ctx, bool enable)
{
   struct powervr_query_state *qs = &ctx->query;

   if (qs->paused == !enable)
      return;

   /* A suspended query must not keep counting the unqueried draws that
    * follow in the same batch.
    */
   powervr_query_flush(ctx);

   qs->paused = !enable;
}

bool
powervr_query_render_condition(struct powervr_context *ctx)
{
   struct powervr_query_state *qs = &ctx->query;
   union pipe_query_result result = { 0 };
   bool wait = qs->render_cond_mode != PIPE_RENDER_COND_NO_WAIT;

   if (!qs->render_cond_query)
      return true;

   if (!ctx->base.get_query_result(&ctx->base,
                                  qs->render_cond_query,
                                  wait,
                                  &result))
      return false;

   return result.b == qs->render_cond_condition;
}

uint32_t
powervr_query_prepare_batch(struct powervr_context *ctx,
                            struct powervr_batch *batch)
{
   struct powervr_query_state *qs = &ctx->query;
   struct powervr_query *q = qs->active;
   struct powervr_query_generation *gen;

   if (!q || qs->paused)
      return UINT32_MAX;

   if (batch->vis_slot != UINT32_MAX)
      return batch->vis_slot;

   gen = powervr_query_current_generation(q);
   if (!gen)
      return UINT32_MAX;

   uint32_t slot = powervr_vis_slot_alloc(ctx);
   if (slot == UINT32_MAX) {
      if (!powervr_context_wait_idle(ctx))
         return UINT32_MAX;

      powervr_query_sweep(ctx);
      slot = powervr_vis_slot_alloc(ctx);
      if (slot == UINT32_MAX)
         return UINT32_MAX;
   }

   /* The visibility bank is written by the fragment job, so it belongs to
    * this batch's BO list.
    */
   if (!powervr_batch_add_bo(batch, ctx->query.vis_bo, true)) {
      powervr_vis_slot_free(ctx, slot);
      return UINT32_MAX;
   }

   struct powervr_query_segment seg = {
      .slot = slot,
   };
   util_dynarray_append(&gen->segments, seg);

   batch->vis_slot = slot;
   batch->vis_query = q;

   return slot;
}

void
powervr_query_batch_submitted(struct powervr_context *ctx,
                             struct powervr_batch *batch)
{
   struct powervr_query *q = batch->vis_query;

   if (!q || batch->vis_slot == UINT32_MAX)
      return;

   util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                         gen) {
      util_dynarray_foreach (&gen->segments, struct powervr_query_segment, seg) {
         if (seg->slot != batch->vis_slot || seg->fence)
            continue;

         ctx->base.screen->fence_reference(ctx->base.screen,
                                           &seg->fence,
                                           batch->fence);
         return;
      }
   }
}

void
powervr_query_batch_aborted(struct powervr_context *ctx,
                           struct powervr_batch *batch)
{
   struct powervr_query *q = batch->vis_query;

   if (!q || batch->vis_slot == UINT32_MAX)
      return;

   util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                         gen) {
      util_dynarray_foreach (&gen->segments, struct powervr_query_segment, seg) {
         if (seg->slot != batch->vis_slot || seg->fence)
            continue;

         powervr_vis_slot_free(ctx, seg->slot);
         seg->slot = UINT32_MAX;
         return;
      }
   }
}

bool
powervr_query_batch_has_visibility(const struct powervr_batch *batch)
{
   return batch->vis_slot != UINT32_MAX;
}

pvr_dev_addr_t
powervr_query_vis_addr(struct powervr_context *ctx)
{
   return ctx->query.vis_addr;
}

void
powervr_query_init(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query_state *qs = &ctx->query;
   struct pvr_drm_heap *heap =
      pvr_drm_heap(ctx->screen->drm, DRM_PVR_HEAP_VIS_TEST);
   uint64_t page_size;
   int ret;

   list_inithead(&qs->queries);

   pctx->create_query = powervr_create_query;
   pctx->destroy_query = powervr_destroy_query;
   pctx->begin_query = powervr_begin_query;
   pctx->end_query = powervr_end_query;
   pctx->get_query_result = powervr_get_query_result;
   pctx->set_active_query_state = powervr_set_active_query_state;
   pctx->render_condition = powervr_render_condition;

   if (!heap)
      return;

   page_size = pvr_drm_heap_page_size(heap);

   ret = pvr_drm_bo_create(ctx->screen->drm,
                           POWERVR_VIS_BANK_SIZE,
                           page_size,
                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS,
                           &qs->vis_bo);
   if (ret)
      goto err;

   ret = pvr_drm_vma_alloc(heap,
                           POWERVR_VIS_BANK_SIZE,
                           page_size,
                           &qs->vis_vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(qs->vis_vma,
                         qs->vis_bo,
                         0,
                         POWERVR_VIS_BANK_SIZE,
                         &qs->vis_addr);
   if (ret)
      goto err_vma;

   ret = pvr_drm_bo_map(qs->vis_bo, NULL, (void **)&qs->vis_map);
   if (ret)
      goto err_vma_map;

   qs->vis_slots = POWERVR_VIS_BANK_SIZE / POWERVR_VIS_SLOT_SIZE;
   qs->vis_used = CALLOC((qs->vis_slots + 31) / 32, sizeof(uint32_t));
   if (!qs->vis_used)
      goto err_bo_map;

   memset(qs->vis_map, 0, POWERVR_VIS_BANK_SIZE);

   return;

err_bo_map:
   pvr_drm_bo_unmap(qs->vis_bo, false);
   qs->vis_map = NULL;

err_vma_map:
   pvr_drm_vma_unmap(qs->vis_vma);

err_vma:
   pvr_drm_vma_free(qs->vis_vma);
   qs->vis_vma = NULL;

err_bo:
   pvr_drm_bo_unref(qs->vis_bo);
   qs->vis_bo = NULL;

err:
   mesa_loge("powervr: failed to create the visibility query bank (%d)", ret);
}

void
powervr_query_fini(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_query_state *qs = &ctx->query;

   if (qs->vis_map)
      pvr_drm_bo_unmap(qs->vis_bo, false);

   if (qs->vis_vma) {
      pvr_drm_vma_unmap(qs->vis_vma);
      pvr_drm_vma_free(qs->vis_vma);
   }

   if (qs->vis_bo)
      pvr_drm_bo_unref(qs->vis_bo);

   free(qs->vis_used);
   qs->vis_used = NULL;
}
