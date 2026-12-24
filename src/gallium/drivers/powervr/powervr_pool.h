/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_POOL_H
#define POWERVR_POOL_H

#include <stdbool.h>
#include <stdint.h>

#include "util/list.h"
#include "util/simple_mtx.h"

#include "pvr_types.h"
#include "winsys/pvr_drm.h"

struct powervr_batch;
struct powervr_screen;

typedef struct _pdsc_program pdsc_program;

/* One owned BO/VMA pair with an optional CPU mapping. Create publishes only a
 * complete object; destroy is failure-safe and idempotent, releasing whatever
 * was published and clearing the fields.
 */
struct powervr_local_bo {
   struct pvr_drm_bo *bo;
   struct pvr_drm_vma *vma;
   void *map;
   pvr_dev_addr_t addr;
};

bool powervr_local_bo_create(struct powervr_screen *screen,
                             enum drm_pvr_heap_id heap_id,
                             uint64_t size,
                             uint64_t alignment,
                             uint64_t flags,
                             bool cpu_map,
                             struct powervr_local_bo *local);
void powervr_local_bo_destroy(struct powervr_local_bo *local);

/* A suballocation from a heap-backed pool block. The contents are immutable
 * once handed out and stay valid until the last reference is dropped.
 */
struct powervr_pool_alloc {
   struct powervr_pool_block *block;
   uint64_t offset;
   uint64_t size;
   void *map;
   pvr_dev_addr_t dev_addr;
};

struct powervr_pool_block {
   struct list_head link;
   struct powervr_pool *pool;

   struct powervr_local_bo mem;

   uint64_t size;
   uint64_t used;
   unsigned refs;
};

struct powervr_pool {
   struct powervr_screen *screen;
   enum drm_pvr_heap_id heap_id;
   uint64_t block_size;
   uint64_t alignment;

   struct list_head blocks;

   simple_mtx_t lock;
};

void powervr_pool_init(struct powervr_pool *pool,
                       struct powervr_screen *screen,
                       enum drm_pvr_heap_id heap_id,
                       uint64_t block_size,
                       uint64_t alignment);
void powervr_pool_fini(struct powervr_pool *pool);

bool powervr_pool_alloc(struct powervr_pool *pool,
                        uint64_t size,
                        uint64_t alignment,
                        struct powervr_pool_alloc *alloc_out);
void powervr_pool_alloc_unref(struct powervr_pool_alloc *alloc);

/* Destroy every block that currently has no reference. Used by bounded
 * resident-pressure recovery; blocks still in use are untouched.
 */
void powervr_pool_trim(struct powervr_pool *pool);

/* Copy code into a pool, leaving a mapped 32-byte USC prefetch tail. */
bool powervr_pool_upload_usc(struct powervr_pool *pool,
                             const void *code,
                             uint64_t size,
                             struct powervr_pool_alloc *alloc_out);

/* PDS image sections are 16-byte aligned; offsets and allocation sizes are
 * bytes, while the hardware data/code counts are dwords.
 */
struct powervr_pds_layout {
   uint32_t code_start, total_bytes;
   uint32_t data_dwords, code_dwords;
};

bool powervr_pds_upload_layout(uint32_t data_bytes, uint32_t code_bytes,
                               uint32_t code_hint, struct powervr_pds_layout *layout);

/* Both lifetime allocators publish the same image and heap-relative offsets. */
struct powervr_pds_upload {
   struct powervr_pool_alloc alloc;
   void *map;

   uint32_t data_offset;
   uint32_t data_size;
   uint32_t code_offset;
   uint32_t code_size;
};

void powervr_pds_upload_finish(const struct powervr_pool_alloc *alloc,
                                pvr_dev_addr_t heap_base,
                                const struct powervr_pds_layout *layout,
                                const void *data, uint32_t data_bytes,
                                const void *code, uint32_t code_bytes,
                                struct powervr_pds_upload *out);

bool powervr_pool_upload_pds(struct powervr_pool *pool,
                             pdsc_program *program,
                             uint32_t code_offset,
                             const void *data,
                             uint32_t data_size,
                             struct powervr_pds_upload *upload_out);

/* ---------------------------------------------------------------------- */
/* Per-batch bump arenas                                                  */
/* ---------------------------------------------------------------------- */

/* Three independent heaps: ordinary transient data, transient PDS
 * data/code, and batch-private generated USC code. Chunks are dedicated to
 * one batch while leased.
 */
enum powervr_arena_heap {
   POWERVR_ARENA_GENERAL,
   POWERVR_ARENA_PDS,
   POWERVR_ARENA_USC,
   POWERVR_ARENA_COUNT,
};

#define POWERVR_ARENA_GENERAL_SIZE (64 * 1024)
#define POWERVR_ARENA_PDS_SIZE (16 * 1024)
#define POWERVR_ARENA_USC_SIZE (16 * 1024)

/* Fixed chunks retained per heap between batches. A frame with many render
 * passes retires one chunk per pass and heap at once, so this covers a frame
 * of passes; it bounds the idle memory to 6 MiB.
 */
#define POWERVR_ARENA_IDLE_MAX 64

struct powervr_arena_chunk {
   struct powervr_arena_chunk *next;
   struct powervr_local_bo mem;
   uint64_t size;
   uint64_t cursor;
   uint64_t va_alignment;
   bool oversize;
   enum powervr_arena_heap heap;
};

/* Owned is a singly linked list: a batch can move between stack-based owners
 * (CDM retains its whole batch), so no live list head pointer is stored.
 */
struct powervr_batch_arena {
   struct powervr_arena_chunk *owned;
   struct powervr_arena_chunk *current[POWERVR_ARENA_COUNT];
};

struct powervr_arena_cache {
   simple_mtx_t lock;
   struct powervr_arena_chunk *idle[POWERVR_ARENA_COUNT];
   unsigned idle_count[POWERVR_ARENA_COUNT];
};

/* Pure bump reservation: align cursor, then check the payload fits. State is
 * only advanced by the caller on success, so a failed request changes
 * nothing.
 */
bool powervr_arena_reserve(uint64_t cursor,
                           uint64_t capacity,
                           uint64_t bytes,
                           uint64_t alignment,
                           uint64_t *offset_out,
                           uint64_t *next_out);

/* Chunk sizing policy, pure for the host tests: a request that fits a fixed
 * chunk uses it; anything larger, or an alignment beyond the heap page, gets
 * an exactly page-rounded dedicated chunk.
 */
bool powervr_arena_chunk_size(enum powervr_arena_heap heap,
                              uint64_t bytes,
                              uint64_t alignment,
                              uint64_t page_size,
                              uint64_t *size_out,
                              uint64_t *va_alignment_out,
                              bool *oversize_out);

/* Lease a span from the batch's bump arena. Returned allocations have
 * block == NULL: they are borrowed spans and must never reach the pool
 * reference helpers.
 */
bool powervr_batch_arena_alloc(struct powervr_batch *batch,
                               enum powervr_arena_heap heap,
                               uint64_t bytes,
                               uint64_t alignment,
                               struct powervr_pool_alloc *out);

/* Return every leased chunk: fixed chunks to the screen's idle cache (bounded)
 * and oversize chunks to the DRM heap.
 */
void powervr_batch_arena_release(struct powervr_batch *batch);

void powervr_arena_cache_init(struct powervr_arena_cache *cache);
void powervr_arena_cache_fini(struct powervr_screen *screen);

/* Drop every idle chunk. Used by resident-pressure recovery and teardown. */
void powervr_arena_trim(struct powervr_screen *screen);

#endif /* POWERVR_POOL_H */
