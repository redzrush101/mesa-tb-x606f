/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_pool.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include <string.h>

#include "pdsc/pdsc.h"
#include "util/macros.h"
#include "util/simple_mtx.h"
#include "util/u_math.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_screen.h"

bool
powervr_local_bo_create(struct powervr_screen *screen,
                        enum drm_pvr_heap_id heap_id,
                        uint64_t size,
                        uint64_t alignment,
                        uint64_t flags,
                        bool cpu_map,
                        struct powervr_local_bo *local)
{
   int ret;

   *local = (struct powervr_local_bo){ 0 };

   ret = pvr_drm_bo_create(screen->drm, size, alignment, flags, &local->bo);
   if (ret)
      return false;

   ret = pvr_drm_vma_alloc(pvr_drm_heap(screen->drm, heap_id), size,
                           alignment, &local->vma);
   if (ret)
      goto err;

   ret = pvr_drm_vma_map(local->vma, local->bo, 0, size, &local->addr);
   if (ret)
      goto err;

   if (cpu_map && pvr_drm_bo_map(local->bo, NULL, &local->map))
      goto err;

   return true;

err:
   powervr_local_bo_destroy(local);
   return false;
}

void
powervr_local_bo_destroy(struct powervr_local_bo *local)
{
   if (local->map) {
      pvr_drm_bo_unmap(local->bo, false);
      local->map = NULL;
   }

   if (local->vma) {
      /* A VMA whose map failed has no mapping to tear down; the winsys
       * rejects that unmap without touching state.
       */
      pvr_drm_vma_unmap(local->vma);
      pvr_drm_vma_free(local->vma);
      local->vma = NULL;
   }

   if (local->bo) {
      pvr_drm_bo_unref(local->bo);
      local->bo = NULL;
   }
}

static bool
powervr_pool_block_create(struct powervr_pool *pool,
                          struct powervr_pool_block *block,
                          uint64_t size)
{
   uint64_t alignment = MAX2(pool->alignment,
                             pvr_drm_heap_page_size(
                                pvr_drm_heap(pool->screen->drm,
                                             pool->heap_id)));

   memset(block, 0, sizeof(*block));
   block->pool = pool;
   block->size = size;

   if (!powervr_local_bo_create(pool->screen, pool->heap_id, size, alignment,
                                 DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, true,
                                 &block->mem))
      return false;

   list_addtail(&block->link, &pool->blocks);

   return true;
}

static void
powervr_pool_block_destroy(struct powervr_pool_block *block)
{
   list_del(&block->link);
   powervr_local_bo_destroy(&block->mem);
   free(block);
}

void powervr_pool_init(struct powervr_pool *pool,
                       struct powervr_screen *screen,
                       enum drm_pvr_heap_id heap_id,
                       uint64_t block_size,
                       uint64_t alignment)
{
   memset(pool, 0, sizeof(*pool));
   pool->screen = screen;
   pool->heap_id = heap_id;
   pool->block_size = block_size;
   pool->alignment = alignment;
   list_inithead(&pool->blocks);
   simple_mtx_init(&pool->lock, mtx_plain);
}

void powervr_pool_fini(struct powervr_pool *pool)
{
   list_for_each_entry_safe (struct powervr_pool_block, block,
                             &pool->blocks, link) {
      assert(block->refs == 0);
      powervr_pool_block_destroy(block);
   }

   simple_mtx_destroy(&pool->lock);
}

void powervr_pool_trim(struct powervr_pool *pool)
{
   struct list_head dead;

   list_inithead(&dead);

   simple_mtx_lock(&pool->lock);
   list_for_each_entry_safe (struct powervr_pool_block, block,
                             &pool->blocks, link) {
      if (block->refs)
         continue;

      list_del(&block->link);
      list_addtail(&block->link, &dead);
   }
   simple_mtx_unlock(&pool->lock);

   list_for_each_entry_safe (struct powervr_pool_block, block, &dead, link)
      powervr_pool_block_destroy(block);
}

bool powervr_pool_alloc(struct powervr_pool *pool,
                        uint64_t size,
                        uint64_t alignment,
                        struct powervr_pool_alloc *alloc_out)
{
   struct powervr_pool_block *block = NULL;
   uint64_t offset;
   bool ok = false;

   alignment = MAX2(alignment, pool->alignment);
   size = ALIGN_POT(size, pool->alignment);

   simple_mtx_lock(&pool->lock);

   list_for_each_entry (struct powervr_pool_block, it, &pool->blocks, link) {
      offset = ALIGN_POT(it->used, alignment);
      if (offset + size <= it->size) {
         block = it;
         break;
      }
   }

   if (!block) {
      uint64_t block_size = pool->block_size;

      block = calloc(1, sizeof(*block));
      if (!block)
         goto out;

      /* A request larger than the fixed block size gets its own page-rounded
       * block instead of an allocation that cannot fit in it.
       */
      if (size > block_size) {
         const uint64_t page_size =
            pvr_drm_heap_page_size(pvr_drm_heap(pool->screen->drm,
                                               pool->heap_id));

         block_size = ALIGN_POT(size, page_size);
      }

      if (!powervr_pool_block_create(pool, block, block_size)) {
         free(block);
         goto out;
      }

      offset = 0;
   }

   block->used = offset + size;
   block->refs++;

   *alloc_out = (struct powervr_pool_alloc){
      .block = block,
      .offset = offset,
      .size = size,
      .map = (uint8_t *)block->mem.map + offset,
      .dev_addr = PVR_DEV_ADDR_OFFSET(block->mem.addr, offset),
   };

   ok = true;

out:
   simple_mtx_unlock(&pool->lock);
   return ok;
}

void powervr_pool_alloc_unref(struct powervr_pool_alloc *alloc)
{
   struct powervr_pool_block *block = alloc->block;
   struct powervr_pool *pool = block->pool;

   simple_mtx_lock(&pool->lock);

   assert(block->refs > 0);
   if (--block->refs == 0)
      block->used = 0;

   simple_mtx_unlock(&pool->lock);
}

bool powervr_pool_upload_usc(struct powervr_pool *pool,
                             const void *code,
                             uint64_t size,
                             struct powervr_pool_alloc *alloc_out)
{
   const uint32_t prefetch_tail = 32;
   struct powervr_pool_alloc alloc;

   /* The USC prefetches the next instruction; leave a mapped tail. */
   if (!powervr_pool_alloc(pool, size + prefetch_tail, 64, &alloc))
      return false;

   memcpy(alloc.map, code, size);
   memset((uint8_t *)alloc.map + size, 0, prefetch_tail);

   *alloc_out = alloc;
   return true;
}

bool powervr_pds_upload_layout(uint32_t data_bytes,
                               uint32_t code_bytes,
                               uint32_t code_hint,
                               struct powervr_pds_layout *layout)
{
   const uint32_t alignment = 16;
   const uint64_t data_aligned = ALIGN_POT((uint64_t)data_bytes, alignment);
   const uint64_t code_aligned = ALIGN_POT((uint64_t)code_bytes, alignment);
   uint64_t code_start, total;

   /* The hardware fields are dword counts. */
   if (code_bytes % sizeof(uint32_t))
      return false;

   if (code_bytes) {
      /* The hint is a byte placement, so it must preserve section
       * alignment.
       */
      if (code_hint % alignment)
         return false;

      code_start = MAX2(data_aligned, (uint64_t)code_hint);
      total = code_start + code_aligned;
   } else {
      code_start = data_aligned;
      total = data_aligned;
   }

   if (!total || total > UINT32_MAX)
      return false;

   *layout = (struct powervr_pds_layout){
      .code_start = (uint32_t)code_start,
      .total_bytes = (uint32_t)total,
      .data_dwords = (uint32_t)(data_aligned / sizeof(uint32_t)),
      .code_dwords = code_bytes / sizeof(uint32_t),
   };

   return true;
}

void powervr_pds_upload_finish(const struct powervr_pool_alloc *alloc,
                                pvr_dev_addr_t heap_base,
                                const struct powervr_pds_layout *layout,
                                const void *data, uint32_t data_bytes,
                                const void *code, uint32_t code_bytes,
                                struct powervr_pds_upload *out)
{
   uint8_t *map = alloc->map;
   const uint32_t code_end = layout->code_start + code_bytes;
   const uint64_t offset = alloc->dev_addr.addr - heap_base.addr;

   /* A NULL source leaves the section reserved for the caller to fill.
    * Gaps and tails are initialized even on those raw reserve paths.
    */
   if (data_bytes < layout->code_start)
      memset(map + data_bytes, 0, layout->code_start - data_bytes);
   if (code_end < layout->total_bytes)
      memset(map + code_end, 0, layout->total_bytes - code_end);
   if (data && data_bytes)
      memcpy(map, data, data_bytes);
   if (code && code_bytes)
      memcpy(map + layout->code_start, code, code_bytes);

   *out = (struct powervr_pds_upload){
      .alloc = *alloc, .map = map,
      .data_offset = offset, .data_size = layout->data_dwords,
      .code_offset = code_bytes ? offset + layout->code_start : 0,
      .code_size = layout->code_dwords,
   };
}

bool powervr_pool_upload_pds(struct powervr_pool *pool,
                             pdsc_program *program,
                             uint32_t code_offset,
                             const void *data,
                             uint32_t data_size,
                             struct powervr_pds_upload *upload_out)
{
   const uint32_t code_size = program ? pdsc_program_code_size(program) : 0;
   struct powervr_pds_layout layout;
   struct powervr_pool_alloc alloc;
   if (!powervr_pds_upload_layout(data_size, code_size, code_offset, &layout) ||
       !powervr_pool_alloc(pool, layout.total_bytes, 64, &alloc))
      return false;

   const pvr_dev_addr_t heap_base = pvr_drm_heap_base_addr(
      pvr_drm_heap(pool->screen->drm, pool->heap_id));
   powervr_pds_upload_finish(&alloc, heap_base, &layout, data, data_size,
                             code_size ? pdsc_program_code(program) : NULL,
                             code_size, upload_out);
   return true;
}

/* ---------------------------------------------------------------------- */
/* Per-batch bump arenas                                                  */
/* ---------------------------------------------------------------------- */

bool powervr_arena_reserve(uint64_t cursor,
                           uint64_t capacity,
                           uint64_t bytes,
                           uint64_t alignment,
                           uint64_t *offset_out,
                           uint64_t *next_out)
{
   uint64_t offset;

   if (!bytes || !util_is_power_of_two_nonzero64(alignment))
      return false;

   /* align() would wrap: reject before forming the aligned cursor. */
   if (cursor > UINT64_MAX - (alignment - 1))
      return false;

   offset = ALIGN_POT(cursor, alignment);

   /* Subtraction form: offset <= capacity is checked before the extent. */
   if (offset > capacity || bytes > capacity - offset)
      return false;

   *offset_out = offset;
   *next_out = offset + bytes;

   return true;
}

static uint64_t
powervr_arena_fixed_size(enum powervr_arena_heap heap)
{
   switch (heap) {
   case POWERVR_ARENA_GENERAL:
      return POWERVR_ARENA_GENERAL_SIZE;
   case POWERVR_ARENA_PDS:
      return POWERVR_ARENA_PDS_SIZE;
   case POWERVR_ARENA_USC:
      return POWERVR_ARENA_USC_SIZE;
   case POWERVR_ARENA_COUNT:
      break;
   }

   return 0;
}

static enum drm_pvr_heap_id
powervr_arena_heap_id(enum powervr_arena_heap heap)
{
   switch (heap) {
   case POWERVR_ARENA_GENERAL:
      return DRM_PVR_HEAP_GENERAL;
   case POWERVR_ARENA_PDS:
      return DRM_PVR_HEAP_PDS_CODE_DATA;
   case POWERVR_ARENA_USC:
      return DRM_PVR_HEAP_USC_CODE;
   case POWERVR_ARENA_COUNT:
      break;
   }

   return DRM_PVR_HEAP_GENERAL;
}

bool powervr_arena_chunk_size(enum powervr_arena_heap heap,
                              uint64_t bytes,
                              uint64_t alignment,
                              uint64_t page_size,
                              uint64_t *size_out,
                              uint64_t *va_alignment_out,
                              bool *oversize_out)
{
   uint64_t fixed;

   if (heap >= POWERVR_ARENA_COUNT || !bytes ||
       !util_is_power_of_two_nonzero64(alignment) ||
       !util_is_power_of_two_nonzero64(page_size))
      return false;

   fixed = powervr_arena_fixed_size(heap);
   if (!fixed)
      return false;

   /* The payload is page rounded, never rounded to the VA alignment: a large
    * alignment must not inflate the GEM allocation.
    */
   if (bytes > UINT64_MAX - (page_size - 1))
      return false;

   if (bytes > fixed || alignment > page_size) {
      *size_out = ALIGN_POT(bytes, page_size);
      *oversize_out = true;
   } else {
      *size_out = fixed;
      *oversize_out = false;
   }

   *va_alignment_out = MAX2(alignment, page_size);

   return true;
}

static bool
powervr_arena_chunk_create(struct powervr_screen *screen,
                           enum powervr_arena_heap heap,
                           uint64_t size,
                           uint64_t va_alignment,
                           bool oversize,
                           struct powervr_arena_chunk **chunk_out)
{
   struct powervr_arena_chunk *chunk = calloc(1, sizeof(*chunk));

   if (!chunk)
      return false;

   chunk->size = size;
   chunk->va_alignment = va_alignment;
   chunk->oversize = oversize;
   chunk->heap = heap;

   if (!powervr_local_bo_create(screen, powervr_arena_heap_id(heap), size,
                                 va_alignment,
                                 DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, true,
                                 &chunk->mem)) {
      free(chunk);
      return false;
   }

   *chunk_out = chunk;
   return true;
}

static void
powervr_arena_chunk_destroy(struct powervr_screen *screen,
                            struct powervr_arena_chunk *chunk)
{
   powervr_local_bo_destroy(&chunk->mem);
   free(chunk);
}

void powervr_arena_cache_init(struct powervr_arena_cache *cache)
{
   memset(cache, 0, sizeof(*cache));
   simple_mtx_init(&cache->lock, mtx_plain);
}

void powervr_arena_cache_fini(struct powervr_screen *screen)
{
   struct powervr_arena_cache *cache = &screen->arena_cache;

   powervr_arena_trim(screen);
   simple_mtx_destroy(&cache->lock);
}

static struct powervr_arena_chunk *
powervr_arena_cache_take(struct powervr_screen *screen,
                         enum powervr_arena_heap heap,
                         uint64_t alignment)
{
   struct powervr_arena_cache *cache = &screen->arena_cache;
   struct powervr_arena_chunk *found = NULL;

   simple_mtx_lock(&cache->lock);

   struct powervr_arena_chunk **link = &cache->idle[heap];

   while (*link) {
      struct powervr_arena_chunk *chunk = *link;

      /* A fixed idle chunk is only reusable when its base alignment covers
       * the request.
       */
      if (!chunk->oversize && chunk->va_alignment >= alignment) {
         *link = chunk->next;
         chunk->next = NULL;
         cache->idle_count[heap]--;
         /* A completed chunk restarts its bump cursor when re-leased. */
         chunk->cursor = 0;
         found = chunk;
         break;
      }

      link = &chunk->next;
   }

   simple_mtx_unlock(&cache->lock);

   return found;
}

/* Return a chunk after its batch completed. Fixed chunks up to the per-heap
 * cap are kept for the next batch; everything else is really freed.
 */
static void
powervr_arena_cache_return(struct powervr_screen *screen,
                           struct powervr_arena_chunk *chunk)
{
   struct powervr_arena_cache *cache = &screen->arena_cache;
   bool keep = false;

   simple_mtx_lock(&cache->lock);

   if (!chunk->oversize &&
       cache->idle_count[chunk->heap] < POWERVR_ARENA_IDLE_MAX) {
      chunk->next = cache->idle[chunk->heap];
      cache->idle[chunk->heap] = chunk;
      cache->idle_count[chunk->heap]++;
      keep = true;
   }

   simple_mtx_unlock(&cache->lock);

   if (!keep)
      powervr_arena_chunk_destroy(screen, chunk);
}

void powervr_arena_trim(struct powervr_screen *screen)
{
   struct powervr_arena_cache *cache = &screen->arena_cache;
   struct powervr_arena_chunk *victims = NULL;

   simple_mtx_lock(&cache->lock);

   for (unsigned i = 0; i < POWERVR_ARENA_COUNT; i++) {
      while (cache->idle[i]) {
         struct powervr_arena_chunk *chunk = cache->idle[i];

         cache->idle[i] = chunk->next;
         cache->idle_count[i]--;
         chunk->next = victims;
         victims = chunk;
      }
   }

   simple_mtx_unlock(&cache->lock);

   while (victims) {
      struct powervr_arena_chunk *chunk = victims;

      victims = chunk->next;
      chunk->next = NULL;
      powervr_arena_chunk_destroy(screen, chunk);
   }
}

bool powervr_batch_arena_alloc(struct powervr_batch *batch,
                               enum powervr_arena_heap heap,
                               uint64_t bytes,
                               uint64_t alignment,
                               struct powervr_pool_alloc *out)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_arena_chunk *chunk;
   struct pvr_drm_heap *drm_heap;
   uint64_t offset = 0, next = 0;
   uint64_t page_size, size, va_alignment;
   bool oversize;

   if (!out || heap >= POWERVR_ARENA_COUNT || !bytes)
      return false;

   chunk = batch->arena.current[heap];

   /* Existing pool alignment for GENERAL/PDS/USC. */
   alignment = MAX2(alignment, (uint64_t)64);
   if (!util_is_power_of_two_nonzero64(alignment))
      return false;

   /* Fast path: bump the current fixed chunk without any lock, list walk or
    * BO reference.
    */
   if (chunk && !chunk->oversize && alignment <= chunk->va_alignment &&
       powervr_arena_reserve(chunk->cursor, chunk->size, bytes, alignment,
                             &offset, &next)) {
      chunk->cursor = next;
      goto done;
   }

   drm_heap = pvr_drm_heap(screen->drm, powervr_arena_heap_id(heap));
   page_size = pvr_drm_heap_page_size(drm_heap);

   if (!powervr_arena_chunk_size(heap, bytes, alignment, page_size, &size,
                                 &va_alignment, &oversize))
      return false;

   chunk = oversize ? NULL : powervr_arena_cache_take(screen, heap, alignment);

   if (!chunk) {
      bool recover_budget = false;

      /* Soft waterline: only proactive while the projected charge exceeds
       * it. Zero disables proactive pressure but not failure recovery.
       */
      if (powervr_resident_above(screen, size)) {
         powervr_resident_recover(batch->ctx, size, false);
         recover_budget = true;

         /* Recovery may have completed a batch and returned its chunk. */
         if (!oversize)
            chunk = powervr_arena_cache_take(screen, heap, alignment);
      }

      if (!chunk) {
         if (!powervr_arena_chunk_create(screen, heap, size, va_alignment,
                                         oversize, &chunk)) {
            /* One checked retry after pressure, but never a second recovery
             * for the same attempt.
             */
            if (recover_budget)
               return false;

            powervr_resident_recover(batch->ctx, size, true);

            if (!powervr_arena_chunk_create(screen, heap, size, va_alignment,
                                            oversize, &chunk))
               return false;
         }
      }
   }

   chunk->next = batch->arena.owned;
   batch->arena.owned = chunk;
   if (!oversize)
      batch->arena.current[heap] = chunk;

   if (!powervr_arena_reserve(chunk->cursor, chunk->size, bytes, alignment,
                              &offset, &next))
      return false;

   chunk->cursor = next;

done:
   *out = (struct powervr_pool_alloc){
      .block = NULL,
      .offset = offset,
      .size = bytes,
      .map = (uint8_t *)chunk->mem.map + offset,
      .dev_addr = PVR_DEV_ADDR_OFFSET(chunk->mem.addr, offset),
   };

   return true;
}

void powervr_batch_arena_release(struct powervr_batch *batch)
{
   struct powervr_screen *screen = batch->ctx->screen;
   struct powervr_arena_chunk *chunk = batch->arena.owned;

   batch->arena.owned = NULL;
   memset(batch->arena.current, 0, sizeof(batch->arena.current));

   while (chunk) {
      struct powervr_arena_chunk *next = chunk->next;

      chunk->next = NULL;
      powervr_arena_cache_return(screen, chunk);
      chunk = next;
   }
}
