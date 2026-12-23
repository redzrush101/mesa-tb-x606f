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

static struct powervr_query_generation *
powervr_query_current_generation(struct powervr_query *q);

static bool
powervr_query_fold_prefix(struct powervr_context *ctx,
                          struct powervr_query_generation *gen,
                          bool wait,
                          bool active)
{
   const unsigned seg_size = sizeof(struct powervr_query_segment);
   const unsigned count = gen->segments.size / seg_size;
   unsigned folded = 0;
   uint64_t value = gen->result;

   for (unsigned i = 0; i < count; i++) {
      struct powervr_query_segment *seg =
         util_dynarray_element(&gen->segments, struct powervr_query_segment, i);

      if (seg->slot == UINT32_MAX) {
         /* Explicit abort: no slot, no fence. */
         folded++;
         continue;
      }

      /* A live slot with no fence is still recording, not completed. */
      if (!seg->fence)
         break;

      if (!powervr_fence_wait(seg->fence, wait ? OS_TIMEOUT_INFINITE : 0,
                              POWERVR_WAIT_QUERY))
         break;

      value += powervr_vis_slot_read(ctx, seg->slot);
      powervr_vis_slot_free(ctx, seg->slot);
      ctx->base.screen->fence_reference(ctx->base.screen, &seg->fence, NULL);
      seg->slot = UINT32_MAX;
      folded++;
   }

   gen->result = value;

   /* One compaction per call instead of a second pass over the array. */
   if (folded) {
      memmove(gen->segments.data,
              (uint8_t *)gen->segments.data + (size_t)folded * seg_size,
              gen->segments.size - (size_t)folded * seg_size);
      gen->segments.size -= (size_t)folded * seg_size;
   }

   /* End/read finalize only after no segments are left; the active
    * generation can be folded but never becomes ready.
    */
   if (!gen->segments.size && !active)
      gen->ready = true;

   return gen->ready;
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
   gen->segments = (struct util_dynarray){ 0 };
}

/* Drop generations that already delivered their result, preserving the
 * current index. */
static void
powervr_query_compact(struct powervr_context *ctx, struct powervr_query *q)
{
   const unsigned gen_size = sizeof(struct powervr_query_generation);
   const unsigned count = q->generations.size / gen_size;
   unsigned dst = 0;

   for (unsigned i = 0; i < count; i++) {
      struct powervr_query_generation *gen =
         util_dynarray_element(&q->generations,
                               struct powervr_query_generation, i);

      if (i != q->current && gen->ready) {
         powervr_query_generation_release(ctx, gen);
         continue;
      }

      if (dst != i) {
         struct powervr_query_generation *out =
            util_dynarray_element(&q->generations,
                                  struct powervr_query_generation, dst);
         *out = *gen;

         if (q->current == i)
            q->current = dst;
      }

      dst++;
   }

   q->generations.size = (size_t)dst * gen_size;
}

static void
powervr_query_reap_orphans(struct powervr_context *ctx)
{
   struct powervr_query_state *qs = &ctx->query;

   list_for_each_entry_safe (struct powervr_query, q, &qs->orphaned_queries,
                             link) {
      bool done = true;

      util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                            gen) {
         if (!gen->ready && !powervr_query_fold_prefix(ctx, gen, false, false)) {
            done = false;
            break;
         }
      }

      if (!done)
         continue;

      util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                            gen)
         powervr_query_generation_release(ctx, gen);

      util_dynarray_fini(&q->generations);
      list_del(&q->link);
      FREE(q);
   }
}

/* Fold every completed prefix of every query so their visibility slots become
 * reusable. The active generation may be folded, but cannot become ready.
 */
static void
powervr_query_sweep(struct powervr_context *ctx)
{
   struct powervr_query_state *qs = &ctx->query;

   list_for_each_entry (struct powervr_query, q, &qs->queries, link) {
      struct powervr_query_generation *current =
         powervr_query_current_generation(q);

      util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                            gen) {
         if (gen->ready)
            continue;

         const bool active = q->active && gen == current;

         powervr_query_fold_prefix(ctx, gen, false, active);
      }

      powervr_query_compact(ctx, q);
   }

   powervr_query_reap_orphans(ctx);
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
   bool proven = true;

   if (q->active)
      pctx->end_query(pctx, pq);

   /* Geometry recorded so far must be submitted before completion can be
    * judged.
    */
   powervr_query_flush(ctx);

   /* Every segment must be final before its slot can be reused. A query
    * whose completion cannot be proved moves to the orphan list: its slots
    * stay owned until a later sweep proves them.
    */
   util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                         gen) {
      if (!gen->ready &&
          !powervr_query_fold_prefix(ctx, gen, true, false)) {
         proven = false;
         break;
      }
   }

   if (!proven) {
      mesa_loge("powervr: query completion unproven; retaining its slots");
      list_del(&q->link);
      list_addtail(&q->link, &ctx->query.orphaned_queries);
      return;
   }

   util_dynarray_foreach (&q->generations, struct powervr_query_generation,
                         gen)
      powervr_query_generation_release(ctx, gen);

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
      if (!powervr_xfb_query_begin(ctx))
         return false;
   } else {
      /* A new begin before the previous result was fetched keeps the old
       * generation alive; drop only generations that already delivered. */
      powervr_query_compact(ctx, q);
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

   q->active = false;
   if (powervr_query_is_xfb(q->type))
      return powervr_xfb_query_end(ctx, q->type, &q->xfb_result);

   ctx->query.active = NULL;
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

   if (powervr_query_is_xfb(q->type)) {
      *result = q->xfb_result;
      return true;
   }

   gen = powervr_query_current_generation(q);
   if (!gen)
      return false;

   if (!gen->ready) {
      if (wait) {
         if (!powervr_query_fold_prefix(ctx, gen, true, false))
            return false;
      } else if (!powervr_query_fold_prefix(ctx, gen, false, false)) {
         /* Kick the work but never block or read a pending counter. */
         powervr_query_flush(ctx);
         return false;
      }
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
   powervr_dirty_mark(ctx, POWERVR_DIRTY_PPP_MISC);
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
   powervr_dirty_mark(ctx, POWERVR_DIRTY_PPP_MISC);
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

bool
powervr_query_prepare_batch(struct powervr_context *ctx,
                            struct powervr_batch *batch,
                            uint32_t *slot_out)
{
   struct powervr_query_state *qs = &ctx->query;
   struct powervr_query *q = qs->active;
   struct powervr_query_generation *gen;

   *slot_out = UINT32_MAX;

   if (!q || qs->paused || ctx->internal_draw)
      return true;

   if (batch->vis_slot != UINT32_MAX) {
      *slot_out = batch->vis_slot;
      return true;
   }

   gen = powervr_query_current_generation(q);
   if (!gen)
      return false;

   uint32_t slot = powervr_vis_slot_alloc(ctx);

   if (slot == UINT32_MAX) {
      /* Poll-fold everything first; only then block on the oldest submitted
       * blocking prefix (or the whole context once) and retry once.
       */
      powervr_query_sweep(ctx);
      slot = powervr_vis_slot_alloc(ctx);

      if (slot == UINT32_MAX) {
         if (!powervr_context_wait_idle(ctx, POWERVR_WAIT_QUERY_PRESSURE))
            return false;

         powervr_query_sweep(ctx);
         slot = powervr_vis_slot_alloc(ctx);

         if (slot == UINT32_MAX)
            return false;
      }
   }

   /* The visibility bank is written by the fragment job, so it belongs to
    * this batch's BO list.
    */
   if (ctx->recording != batch ||
       !powervr_batch_add_bo(batch, ctx->query.vis_bo, true)) {
      powervr_vis_slot_free(ctx, slot);
      return false;
   }

   struct powervr_query_segment *seg =
      util_dynarray_grow(&gen->segments, struct powervr_query_segment, 1);
   if (!seg) {
      powervr_vis_slot_free(ctx, slot);
      return false;
   }
   *seg = (struct powervr_query_segment){ .slot = slot };

   batch->vis_slot = slot;
   batch->vis_query = q;

   *slot_out = slot;

   return true;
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
   list_inithead(&qs->orphaned_queries);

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

   /* Only drop the bank mapping and its owners once the render is confirmed
    * idle; otherwise retain them rather than unmap live memory.
    */
   const bool idle = powervr_context_wait_idle(ctx, POWERVR_WAIT_IDLE);

   /* A last chance to prove orphaned completions. */
   powervr_query_reap_orphans(ctx);

   if (!idle) {
      mesa_loge("powervr: query teardown could not prove the GPU is idle; "
                "retaining the visibility bank");
   } else {
      if (qs->vis_map)
         pvr_drm_bo_unmap(qs->vis_bo, false);

      if (qs->vis_vma) {
         pvr_drm_vma_unmap(qs->vis_vma);
         pvr_drm_vma_free(qs->vis_vma);
      }

      if (qs->vis_bo)
         pvr_drm_bo_unref(qs->vis_bo);
   }

   qs->vis_map = NULL;
   qs->vis_vma = NULL;
   qs->vis_bo = NULL;

   free(qs->vis_used);
   qs->vis_used = NULL;
}
