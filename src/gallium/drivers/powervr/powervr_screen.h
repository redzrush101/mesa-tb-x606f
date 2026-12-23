/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_SCREEN_H
#define POWERVR_SCREEN_H

#include <stdint.h>

#include "pipe/p_screen.h"
#include "util/simple_mtx.h"

#include "pco/pco.h"

#include "powervr_pool.h"

struct hash_table;
struct powervr_dataset;
struct pvr_drm;
struct pvr_drm_fl;
struct pvr_drm_vma;
struct renderonly;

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
 * a patch always targets a fresh per-batch upload, never the template.
 */
enum powervr_pds_template_kind {
   POWERVR_PDS_TEMPLATE_KICK,
   POWERVR_PDS_TEMPLATE_PIXEL_EVENT,
   POWERVR_PDS_TEMPLATE_TEXTURE_UNIFORM,
   POWERVR_PDS_TEMPLATE_DESCRIPTOR,
   POWERVR_PDS_TEMPLATE_COEFF,
   POWERVR_PDS_TEMPLATE_KINDS,
};

/* Coefficient programs are keyed by iteration count; the driver's array is
 * bounded by PVR_MAXIMUM_ITERATIONS (128).
 */
#define POWERVR_PDS_TEMPLATE_SHAPES 129

struct powervr_pds_template_cache {
   simple_mtx_t lock;
   pdsc_program *
      programs[POWERVR_PDS_TEMPLATE_KINDS][POWERVR_PDS_TEMPLATE_SHAPES];
};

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

   /* Upload pools. Allocations are immutable until their last batch user
    * completes.
    */
   struct powervr_pool general_pool;
   struct powervr_pool pds_pool;
   struct powervr_pool usc_pool;

   /* Compiled shader variant cache. */
   simple_mtx_t program_lock;
   struct hash_table *programs;


   /* Shared USC programs, pinned while a batch can still execute them. */
   struct powervr_usc_cache usc_cache;

   /* Immutable PDS program templates, shared read-only across batches. */
   struct powervr_pds_template_cache pds_templates;

   /* Submission timeline. One sync object carries every render submit as a
    * monotonic point, so consecutive submissions chain on the GPU instead of
    * creating and destroying a binary sync object per batch. Points are never
    * reused, which lets a fence outlive the context that submitted it.
    */
   simple_mtx_t timeline_lock;
   uint32_t timeline_handle;
   uint64_t timeline_next;
   bool async_chain_enabled;

   uint32_t max_render_size;
};

bool powervr_global_fl_init(struct powervr_screen *screen);

static inline struct powervr_screen *
powervr_screen(struct pipe_screen *pscreen)
{
   return (struct powervr_screen *)pscreen;
}

#endif /* POWERVR_SCREEN_H */
