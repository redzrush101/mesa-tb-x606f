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

#include "powervr_screen.h"

static bool
powervr_pool_block_create(struct powervr_pool *pool,
                          struct powervr_pool_block *block,
                          uint64_t size)
{
   struct pvr_drm *drm = pool->screen->drm;
   uint64_t alignment = MAX2(pool->alignment,
                             pvr_drm_heap_page_size(
                                pvr_drm_heap(drm, pool->heap_id)));
   int ret;

   memset(block, 0, sizeof(*block));
   block->pool = pool;
   block->size = size;

   ret = pvr_drm_bo_create(drm, block->size, alignment,
                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, &block->bo);
   if (ret)
      return false;

   ret = pvr_drm_vma_alloc(pvr_drm_heap(drm, pool->heap_id),
                           block->size, alignment, &block->vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(block->vma, block->bo, 0, block->size, NULL);
   if (ret)
      goto err_vma;

   ret = pvr_drm_bo_map(block->bo, NULL, &block->map);
   if (ret)
      goto err_unmap;

   list_addtail(&block->link, &pool->blocks);

   return true;

err_unmap:
   pvr_drm_vma_unmap(block->vma);

err_vma:
   pvr_drm_vma_free(block->vma);

err_bo:
   pvr_drm_bo_unref(block->bo);

   return false;
}

static void
powervr_pool_block_destroy(struct powervr_pool_block *block)
{
   list_del(&block->link);

   pvr_drm_bo_unmap(block->bo, false);
   pvr_drm_vma_unmap(block->vma);
   pvr_drm_vma_free(block->vma);
   pvr_drm_bo_unref(block->bo);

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
      .map = (uint8_t *)block->map + offset,
      .dev_addr = PVR_DEV_ADDR_OFFSET(pvr_drm_vma_addr(block->vma), offset),
   };

   ok = true;

out:
   simple_mtx_unlock(&pool->lock);
   return ok;
}

void powervr_pool_alloc_ref(struct powervr_pool_alloc *alloc)
{
   simple_mtx_lock(&alloc->block->pool->lock);
   alloc->block->refs++;
   simple_mtx_unlock(&alloc->block->pool->lock);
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

bool powervr_pool_upload_pds(struct powervr_pool *pool,
                             pdsc_program *program,
                             uint32_t code_offset,
                             const void *data,
                             uint32_t data_size,
                             struct powervr_pds_upload *upload_out)
{
   const uint32_t alignment = 16;
   uint32_t data_aligned = ALIGN_POT(data_size, alignment);
   /* code_offset is a placement hint, not a flag: zero means "right after
    * the data section".
    */
   uint32_t code_size = program ? pdsc_program_code_size(program) : 0;
   uint32_t code_off = code_size ? MAX2(code_offset, data_aligned) : 0;
   uint32_t total = code_size ? code_off + ALIGN_POT(code_size, alignment)
                              : data_aligned;
   pvr_dev_addr_t heap_base;
   struct powervr_pool_alloc alloc;
   uint8_t *map;

   if (!total)
      return false;

   if (!powervr_pool_alloc(pool, total, 64, &alloc))
      return false;

   map = alloc.map;
   if (data_size)
      memcpy(map, data, data_size);
   if (code_size)
      memcpy(map + code_off, pdsc_program_code(program), code_size);

   heap_base = pvr_drm_heap_base_addr(
      pvr_drm_heap(pool->screen->drm, pool->heap_id));

   *upload_out = (struct powervr_pds_upload){
      .alloc = alloc,
      .map = map,
      .data_offset = alloc.dev_addr.addr - heap_base.addr,
      .data_size = data_aligned / sizeof(uint32_t),
      .code_offset = code_size ? (alloc.dev_addr.addr + code_off) - heap_base.addr
                               : 0,
      .code_size = code_size / sizeof(uint32_t),
   };

   return true;
}
