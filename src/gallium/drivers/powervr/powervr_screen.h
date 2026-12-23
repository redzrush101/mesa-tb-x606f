/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_SCREEN_H
#define POWERVR_SCREEN_H

#include <stdint.h>

#include "pipe/p_screen.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"

#include "pco/pco.h"

#include "powervr_pool.h"

struct hash_table;
struct powervr_batch;
struct powervr_context;
struct powervr_screen;
struct powervr_dataset;
struct pvr_drm;
struct pvr_drm_bo;
struct pvr_drm_fl;
struct pvr_drm_vma;
struct renderonly;

/* One accepted submission that wrote one or more canonical BOs. The record
 * owns a completion fence reference and one BO reference per distinct written
 * BO, so a publication cannot miss an accepted write that was exported later.
 */
struct powervr_writer_record {
   struct list_head link;
   struct pipe_fence_handle *fence;
   unsigned count;
   struct pvr_drm_bo *bo[];
};

/* Retired render target datasets kept for reuse. Datasets are pure GPU
 * metadata (mlist/region headers/vheap), independent of the attachments they
 * will be pointed at, so a dataset of identical dimensions is interchangeable.
 */

/* Canonical USC programs shared by batches: the background clear/load
 * programs and the end-of-tile (EOT) programs. Each family keeps its own key
 * space, but they share one clock, one LRU and one pin accounting, so the
 * policy lives in a single implementation.
 *
 * A BG clear key sets bit 63; a BG load key leaves it clear and encodes the
 * source format, multisample variant and output dwords. An EOT key is the
 * exact ordered pair of PBE state words for one emit. The space tag is
 * compared with the key, so equal numeric keys in different families never
 * alias.
 */
#define POWERVR_USC_CACHE_SLOTS 32

enum powervr_usc_cache_space {
   POWERVR_USC_CACHE_BG,
   POWERVR_USC_CACHE_EOT,
   POWERVR_USC_CACHE_SPACES,
};

struct powervr_usc_cache_entry {
   uint64_t key;
   enum powervr_usc_cache_space space;
   struct powervr_pool_alloc code;
   uint32_t temps;
   uint32_t shareds;
   uint32_t entry_offset;
   bool dual_phase;
   unsigned pins;
   uint64_t last_used;
   bool valid;
};

struct powervr_usc_cache {
   simple_mtx_t lock;
   /* The POWERVR_BG_CACHE / POWERVR_EOT_CACHE diagnostic switches. */
   bool enabled[POWERVR_USC_CACHE_SPACES];
   uint64_t clock;
   struct powervr_usc_cache_entry entries[POWERVR_USC_CACHE_SLOTS];
};

/* Immutable PDS templates. Each shape is compiled once and shared read-only:
 * a patch always targets a fresh per-batch upload, never the template. They
 * are published under the screen's program lock.
 */
enum powervr_pds_template_kind {
   POWERVR_PDS_TEMPLATE_KICK,
   POWERVR_PDS_TEMPLATE_PIXEL_EVENT_EOR,
   POWERVR_PDS_TEMPLATE_TEXTURE_UNIFORM,
   POWERVR_PDS_TEMPLATE_DESCRIPTOR,
   POWERVR_PDS_TEMPLATE_DISPATCH,
   POWERVR_PDS_TEMPLATE_TASK_FENCE,
   POWERVR_PDS_TEMPLATE_CLEAR_VS,
   POWERVR_PDS_TEMPLATE_COEFF, /* Last: one slot per coefficient count. */
   POWERVR_PDS_TEMPLATE_KINDS,
};

/* Coefficient programs are keyed by iteration count; the driver's array is
 * bounded by PVR_MAXIMUM_ITERATIONS (128).
 */
#define POWERVR_PDS_TEMPLATE_SHAPES 129

bool powervr_is_format_supported(struct pipe_screen *pscreen,
                                 enum pipe_format format,
                                 enum pipe_texture_target target,
                                 unsigned sample_count,
                                 unsigned storage_sample_count,
                                 unsigned bind);

bool powervr_screen_programs_init(struct powervr_screen *screen);
void powervr_screen_programs_fini(struct powervr_screen *screen);

struct powervr_screen {
   struct pipe_screen base;

   struct pvr_drm *drm;
   struct renderonly *ro;

   /* Borrowed DRM fd owned by the screen. This is also the key of the
    * pipe-loader screen cache, so it must stay valid until destroy.
    */
   int drm_fd;

   pco_ctx *pco;
   struct nir_shader_compiler_options nir_opts[MESA_SHADER_STAGES];

   /* Device-wide PM free list. Render target datasets chain a local free list
    * to it.
    */
   struct pvr_drm_fl *global_fl;
   struct pvr_drm_vma *global_fl_vma;
   uint32_t global_fl_max_pages;

   /* Upload pools for long-lived allocations (code cache, variants, static
    * context programs). Allocations are immutable until their last user
    * completes.
    */
   struct powervr_pool general_pool;
   struct powervr_pool pds_pool;
   struct powervr_pool usc_pool;

   /* Fixed-size bump chunks leased to batches and returned when they retire. */
   struct powervr_arena_cache arena_cache;

   /* Soft accounted-GEM waterline for proactive recovery. A debug setting,
    * not a measured hardware capacity; zero disables proactive pressure.
    */
   uint64_t resident_waterline_B;

   /* Set when teardown could not prove that GPU ownership ended. The
    * context and this screen are then retained instead of freeing storage the
    * GPU may still access. Accessed with p_atomic_*.
    */
   uint32_t retain_on_teardown;

   /* Compiled shader variant cache. */
   simple_mtx_t program_lock;
   struct hash_table *programs;
   struct powervr_disk *disk;

   /* Shared USC programs, pinned while a batch can still execute them. */
   struct powervr_usc_cache usc_cache;

   /* Immutable PDS program templates, shared read-only across batches and
    * published under program_lock.
    */
   pdsc_program *pds_templates[POWERVR_PDS_TEMPLATE_COEFF + POWERVR_PDS_TEMPLATE_SHAPES];
   uint32_t pixel_event_data_dwords;

   struct powervr_sync_file *sync_file;
   bool async_chain_enabled;
   bool geom_frag_overlap;
   bool wait_stats;

   /* Any uncertain submission makes writer publication unsafe on this
    * screen. Set under writer_lock and also read atomically without it.
    */
   uint32_t submit_unproven;

   /* Accepted writers, protected by writer_lock. */
   simple_mtx_t writer_lock;
   struct list_head writers;
};

bool powervr_global_fl_init(struct powervr_screen *screen);

/* Reserve before submission; success with no write entries yields NULL.
 * The record takes its own BO and fence references.
 */
bool powervr_writer_record_create(struct powervr_screen *screen,
                                  struct powervr_batch *batch,
                                  struct powervr_writer_record **out);
void powervr_writer_record_destroy(struct powervr_screen *screen,
                                   struct powervr_writer_record *record);
/* Insert under the caller-held writer_lock, after the submit is accepted. */
void powervr_writer_record_insert(struct powervr_screen *screen,
                                  struct powervr_writer_record *record);

/* Publish every accepted writer of bo to its dma-buf implicit fence. On
 * failure the records and owners stay pinned and false is returned.
 */
bool powervr_publish_bo_writers(struct powervr_screen *screen,
                                struct pvr_drm_bo *bo);

/* Drop records whose completion fence is already signalled. */
void powervr_writer_records_prune(struct powervr_screen *screen);

/* Checked teardown: wait for every record, keep unprovable ones pinned. */
void powervr_writer_records_fini(struct powervr_screen *screen);

/* Bounded resident-pressure recovery: reap completed owners without blocking,
 * trim idle storage, wait at most the oldest excess render (or one oldest
 * owner after a real allocation failure), then retry once. request_B is the
 * page-rounded allocation being attempted; alloc_failed distinguishes a
 * failed allocation from a proactive check above the waterline.
 */
bool powervr_resident_recover(struct powervr_context *ctx,
                              uint64_t request_B,
                              bool alloc_failed);

/* Whether request_B would push accounted GEM bytes past the soft waterline. */
bool powervr_resident_above(struct powervr_screen *screen, uint64_t request_B);

static inline struct powervr_screen *
powervr_screen(struct pipe_screen *pscreen)
{
   return (struct powervr_screen *)pscreen;
}

#endif /* POWERVR_SCREEN_H */
