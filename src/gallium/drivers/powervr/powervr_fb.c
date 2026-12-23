/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_fb.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "drm-uapi/pvr_drm.h"

#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_debug.h"
#include "util/u_framebuffer.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "common/pvr_device_info.h"
#include "common/pvr_rogue_render.h"
#include "winsys/pvr_drm.h"

#include "powervr_context.h"
#include "powervr_screen.h"
#include "powervr_resource.h"

#define PVR_GLOBAL_FREE_LIST_INITIAL_SIZE (2ULL * 1024 * 1024)
#define PVR_GLOBAL_FREE_LIST_MAX_SIZE (256ULL * 1024 * 1024)
#define PVR_GLOBAL_FREE_LIST_GROW_SIZE (1ULL * 1024 * 1024)
#define PVR_GLOBAL_FREE_LIST_GROW_THRESHOLD 13

static bool
powervr_fl_create(struct powervr_screen *screen,
                  uint32_t initial_pages,
                  uint32_t max_pages,
                  uint32_t grow_pages,
                  uint32_t grow_threshold,
                  struct pvr_drm_fl *parent,
                  struct pvr_drm_fl **fl_out,
                  struct pvr_drm_vma **vma_out)
{
   struct pvr_drm_heap *heap =
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   uint64_t size = (uint64_t)MAX2(max_pages, 1) * sizeof(uint32_t);
   struct pvr_drm_bo *bo;
   struct pvr_drm_vma *vma;
   int ret;

   ret = pvr_drm_bo_create(screen->drm,
                           size,
                           64,
                           DRM_PVR_BO_BYPASS_DEVICE_CACHE |
                              DRM_PVR_BO_PM_FW_PROTECT,
                           &bo);
   if (ret)
      return false;

   ret = pvr_drm_vma_alloc(heap, size, 64, &vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(vma, bo, 0, size, NULL);
   if (ret)
      goto err_vma;

   ret = pvr_drm_fl_create(screen->drm,
                           &(struct pvr_drm_fl_desc){
                              .backing = vma,
                              .parent = parent,
                              .initial_pages = initial_pages,
                              .max_pages = max_pages,
                              .grow_pages = grow_pages,
                              .grow_threshold = grow_threshold,
                           },
                           fl_out);
   if (ret)
      goto err_unmap;

   /* The VMA mapping keeps the BO alive. */
   pvr_drm_bo_unref(bo);
   *vma_out = vma;

   return true;

err_unmap:
   pvr_drm_vma_unmap(vma);

err_vma:
   pvr_drm_vma_free(vma);

err_bo:
   pvr_drm_bo_unref(bo);

   return false;
}

bool powervr_global_fl_init(struct powervr_screen *screen)
{
   const struct pvr_device_runtime_info *runtime = pvr_drm_runtime(screen->drm);
   uint32_t page_size =
      pvr_drm_heap_page_size(pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL));
   uint64_t max_size = MIN2(PVR_GLOBAL_FREE_LIST_MAX_SIZE,
                            runtime->max_free_list_size);

   screen->global_fl_max_pages = max_size / page_size;

   return powervr_fl_create(screen,
                            PVR_GLOBAL_FREE_LIST_INITIAL_SIZE / page_size,
                            screen->global_fl_max_pages,
                            PVR_GLOBAL_FREE_LIST_GROW_SIZE / page_size,
                            PVR_GLOBAL_FREE_LIST_GROW_THRESHOLD,
                            NULL,
                            &screen->global_fl,
                            &screen->global_fl_vma);
}

static struct pvr_drm_vma *
powervr_bo_vma_alloc(struct powervr_context *ctx,
                     uint64_t size,
                     uint64_t alignment,
                     struct pvr_drm_bo **bo_out,
                     bool *recover_budget)
{
   struct powervr_screen *screen = ctx->screen;
   struct pvr_drm_heap *heap =
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   struct pvr_drm_vma *vma;
   int ret;

   if (!*recover_budget && powervr_resident_above(screen, size)) {
      powervr_resident_recover(ctx, size, false);
      *recover_budget = true;
   }

   ret = pvr_drm_bo_create(screen->drm, size, alignment,
                           DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS, bo_out);
   if (ret)
      return NULL;

   ret = pvr_drm_vma_alloc(heap, size, alignment, &vma);
   if (ret)
      goto err_bo;

   ret = pvr_drm_vma_map(vma, *bo_out, 0, size, NULL);
   if (ret)
      goto err_vma;

   return vma;

err_vma:
   pvr_drm_vma_free(vma);

err_bo:
   pvr_drm_bo_unref(*bo_out);
   *bo_out = NULL;

   return NULL;
}

/* Release one BO/VMA pair owned by a dataset. */
static void
powervr_dataset_vma_destroy(struct pvr_drm_vma *vma, struct pvr_drm_bo *bo)
{
   pvr_drm_vma_unmap(vma);
   pvr_drm_vma_free(vma);
   pvr_drm_bo_unref(bo);
}

static void powervr_dataset_destroy(struct powervr_dataset *rt);

struct powervr_dataset *
powervr_dataset_create(struct powervr_context *ctx,
                       uint32_t width,
                       uint32_t height,
                       uint32_t samples,
                       uint32_t layers,
                       bool *recover_budget)
{
   struct powervr_screen *screen = ctx->screen;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);
   const struct pvr_device_runtime_info *runtime = pvr_drm_runtime(screen->drm);
   struct pvr_drm_heap *general =
      pvr_drm_heap(screen->drm, DRM_PVR_HEAP_GENERAL);
   const uint32_t page_size = pvr_drm_heap_page_size(general);
   struct powervr_dataset *rt;
   struct pvr_rt_mtile_info mtile;
   struct pvr_rogue_rt_vheap_rtc_info vheap_rtc;
   struct pvr_drm_hwrt_desc hwrt_desc;
   uint64_t local_bytes, rgn_size;
   uint32_t local_pages;
   int ret;

   rt = CALLOC_STRUCT(powervr_dataset);
   if (!rt)
      return NULL;

   rt->screen = screen;
   rt->refcount = 1;
   rt->width = width;
   rt->height = height;
   rt->samples = MAX2(samples, 1);
   rt->layers = MAX2(layers, 1);

   pvr_rogue_rt_mtile_info_setup(dev_info, &mtile, width, height, rt->samples);

   /* The KMD reports the minimum local free list in bytes. Round the byte
    * count to 64 KiB before converting it to pages.
    */
   local_bytes = ALIGN_POT(MIN2(runtime->min_free_list_size,
                                runtime->max_free_list_size),
                           64 * 1024);
   local_pages = local_bytes / page_size;

   if (!powervr_fl_create(screen,
                          local_pages,
                          local_pages,
                          0,
                          0,
                          screen->global_fl,
                          &rt->local_fl,
                          &rt->local_fl_vma))
      goto err_free;

   /* Vheap and RTC share one allocation. RTC is zero for one layer. */
   pvr_rogue_rt_vheap_rtc_info_init(dev_info, rt->layers, &vheap_rtc);
   rt->vheap_vma = powervr_bo_vma_alloc(ctx,
                                       vheap_rtc.vheap_size + vheap_rtc.rtc_size,
                                       vheap_rtc.alignment,
                                       &rt->vheap_bo,
                                       recover_budget);
   if (!rt->vheap_vma)
      goto err_local_fl;

   rt->vheap_addr = pvr_drm_vma_addr(rt->vheap_vma);

   {
      uint64_t tpc_stride;

      pvr_rogue_rt_get_tail_ptr_stride_size(dev_info,
                                            &mtile,
                                            rt->layers,
                                            &tpc_stride,
                                            &rt->tpc_size);
      rt->tpc_stride = tpc_stride;
   }
   {
      /* tpc_stride is zero for a single layer; the tail pointer cache is
       * sized by tpc_size, so allocate that many bytes.
       */
      uint64_t tpc_alloc = ALIGN_POT(rt->tpc_size, 64);

      rt->tpc_vma = powervr_bo_vma_alloc(ctx, tpc_alloc, 64, &rt->tpc_bo,
                                         recover_budget);
      if (!rt->tpc_vma)
         goto err_vheap;

      rt->tpc_addr = pvr_drm_vma_addr(rt->tpc_vma);
   }

   rt->mlist_size =
      pvr_rogue_rt_get_mlist_size((uint64_t)screen->global_fl_max_pages *
                                     page_size,
                                  (uint64_t)local_pages * page_size);
   rt->mlist_vma = powervr_bo_vma_alloc(ctx,
                                       2 * rt->mlist_size,
                                       page_size,
                                       &rt->mlist_bo,
                                       recover_budget);
   if (!rt->mlist_vma)
      goto err_tpc;

   rt->mlist_addr[0] = pvr_drm_vma_addr(rt->mlist_vma);
   rt->mlist_addr[1] = PVR_DEV_ADDR_OFFSET(rt->mlist_addr[0], rt->mlist_size);

   pvr_rogue_rt_get_region_headers_stride_size(dev_info,
                                               &mtile,
                                               rt->layers,
                                               &rt->rgn_stride,
                                               &rgn_size);
   rt->rgn_vma = powervr_bo_vma_alloc(ctx,
                                     2 * rgn_size + page_size,
                                      page_size,
                                      &rt->rgn_bo,
                                     recover_budget);
   if (!rt->rgn_vma)
      goto err_mlist;

   rt->rgn_addr[0] = pvr_drm_vma_addr(rt->rgn_vma);
   rt->rgn_addr[1] = PVR_DEV_ADDR_OFFSET(rt->rgn_addr[0], rgn_size);

   hwrt_desc = (struct pvr_drm_hwrt_desc){
      .local = rt->local_fl,
      .global = screen->global_fl,

      .width = width,
      .height = height,
      .samples = rt->samples,
      .layers = rt->layers,

      /* GE8320 has no ISP merge fields (no ERN42307). */

      .tpc_stride = rt->tpc_stride,
      .tpc_size = rt->tpc_size,

      .vheap_table = rt->vheap_addr,
      .rtc = PVR_DEV_ADDR_INVALID,
      .tpc = rt->tpc_addr,

      .rt_data = {
         [0] = {
            .pm_mlist = rt->mlist_addr[0],
            .macrotile_array = PVR_DEV_ADDR_INVALID,
            .rgn_header = rt->rgn_addr[0],
         },
         [1] = {
            .pm_mlist = rt->mlist_addr[1],
            .macrotile_array = PVR_DEV_ADDR_INVALID,
            .rgn_header = rt->rgn_addr[1],
         },
      },

      .rgn_header_size = pvr_rogue_rt_get_isp_region_size(dev_info, &mtile),
   };

   ret = pvr_drm_hwrt_create(screen->drm, &hwrt_desc, &rt->hwrt);
   if (ret)
      goto err_rgn;

   return rt;

err_rgn:
   powervr_dataset_vma_destroy(rt->rgn_vma, rt->rgn_bo);

err_mlist:
   powervr_dataset_vma_destroy(rt->mlist_vma, rt->mlist_bo);

err_tpc:
   powervr_dataset_vma_destroy(rt->tpc_vma, rt->tpc_bo);

err_vheap:
   powervr_dataset_vma_destroy(rt->vheap_vma, rt->vheap_bo);

err_local_fl:
   pvr_drm_fl_destroy(rt->local_fl);
   pvr_drm_vma_unmap(rt->local_fl_vma);
   pvr_drm_vma_free(rt->local_fl_vma);

err_free:
   FREE(rt);
   return NULL;
}

void powervr_dataset_ref(struct powervr_dataset *rt)
{
   rt->refcount++;
}

void powervr_dataset_unref(struct powervr_dataset *rt)
{
   if (!rt || --rt->refcount)
      return;

   powervr_dataset_destroy(rt);
}

static void
powervr_dataset_destroy(struct powervr_dataset *rt)
{
   pvr_drm_hwrt_destroy(rt->hwrt);

   powervr_dataset_vma_destroy(rt->rgn_vma, rt->rgn_bo);
   powervr_dataset_vma_destroy(rt->mlist_vma, rt->mlist_bo);
   powervr_dataset_vma_destroy(rt->tpc_vma, rt->tpc_bo);
   powervr_dataset_vma_destroy(rt->vheap_vma, rt->vheap_bo);

   pvr_drm_fl_destroy(rt->local_fl);
   pvr_drm_vma_unmap(rt->local_fl_vma);
   pvr_drm_vma_free(rt->local_fl_vma);

   FREE(rt);
}

/* True if two framebuffer states describe the same render target binding. The
 * HWRT dataset and the attachment descriptors only depend on these fields, so
 * an equal state can keep its dataset and its recorded batch.
 */
static bool
powervr_framebuffer_matches(const struct pipe_framebuffer_state *a,
                            const struct pipe_framebuffer_state *b)
{
   if (a->width != b->width || a->height != b->height ||
       a->samples != b->samples || a->layers != b->layers ||
       a->nr_cbufs != b->nr_cbufs || a->viewmask != b->viewmask ||
       a->pls_enabled != b->pls_enabled || a->resolve != b->resolve)
      return false;

   for (unsigned i = 0; i < a->nr_cbufs; i++) {
      const struct pipe_surface *sa = &a->cbufs[i];
      const struct pipe_surface *sb = &b->cbufs[i];

      if (sa->texture != sb->texture || sa->format != sb->format ||
          sa->level != sb->level || sa->first_layer != sb->first_layer ||
          sa->last_layer != sb->last_layer)
         return false;
   }

   const struct pipe_surface *za = &a->zsbuf;
   const struct pipe_surface *zb = &b->zsbuf;

   return za->texture == zb->texture && za->format == zb->format &&
          za->level == zb->level && za->first_layer == zb->first_layer &&
          za->last_layer == zb->last_layer;
}

/* Cap on attachment bytes retained by the idle list. */
#define POWERVR_FB_IDLE_MAX_BYTES (64ULL * 1024 * 1024)

static uint64_t
powervr_framebuffer_bytes(const struct powervr_framebuffer_state *state)
{
   uint64_t bytes = 0;

   for (unsigned i = 0; i < state->nr_atts; i++) {
      if (state->base.cbufs[i].texture)
         bytes += powervr_resource(state->base.cbufs[i].texture)->size;
   }

   if (state->base.zsbuf.texture)
      bytes += powervr_resource(state->base.zsbuf.texture)->size;

   return bytes;
}

/* Least recently used non-empty idle entry, or ARRAY_SIZE when all are
 * empty.
 */
static unsigned
powervr_idle_fb_lru(struct powervr_context *ctx)
{
   unsigned lru = ARRAY_SIZE(ctx->idle_fb);
   uint64_t oldest = UINT64_MAX;

   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_fb); i++) {
      if (ctx->idle_fb[i].fb && ctx->idle_fb[i].last_used < oldest) {
         oldest = ctx->idle_fb[i].last_used;
         lru = i;
      }
   }

   return lru;
}

void
powervr_framebuffer_idle_insert(struct powervr_context *ctx,
                                struct powervr_framebuffer_state *state)
{
   const uint64_t bytes = powervr_framebuffer_bytes(state);
   unsigned slot = ARRAY_SIZE(ctx->idle_fb);

   if (bytes > POWERVR_FB_IDLE_MAX_BYTES) {
      powervr_framebuffer_state_unref(state);
      return;
   }

   /* Trim until the new entry fits both the byte cap and the slot count.
    * Only idle entries are evicted; a busy entry just loses our reference
    * and stays alive through its batches.
    */
   while (ctx->idle_fb_bytes + bytes > POWERVR_FB_IDLE_MAX_BYTES) {
      unsigned lru = powervr_idle_fb_lru(ctx);

      if (lru == ARRAY_SIZE(ctx->idle_fb))
         break;

      ctx->idle_fb_bytes -= ctx->idle_fb[lru].bytes;
      powervr_framebuffer_state_unref(ctx->idle_fb[lru].fb);
      memset(&ctx->idle_fb[lru], 0, sizeof(ctx->idle_fb[lru]));
   }

   /* An empty slot first, otherwise the least recently used entry. */
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_fb); i++) {
      if (!ctx->idle_fb[i].fb) {
         slot = i;
         break;
      }
   }

   if (slot == ARRAY_SIZE(ctx->idle_fb))
      slot = powervr_idle_fb_lru(ctx);

   if (ctx->idle_fb[slot].fb) {
      ctx->idle_fb_bytes -= ctx->idle_fb[slot].bytes;
      powervr_framebuffer_state_unref(ctx->idle_fb[slot].fb);
   }

   ctx->idle_fb[slot] = (struct powervr_idle_fb){
      .fb = state,
      .bytes = bytes,
      .last_used = ++ctx->idle_fb_clock,
   };
   ctx->idle_fb_bytes += bytes;
}

struct powervr_framebuffer_state *
powervr_framebuffer_idle_lookup(struct powervr_context *ctx,
                                const struct pipe_framebuffer_state *fb)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_fb); i++) {
      struct powervr_idle_fb *idle = &ctx->idle_fb[i];
      struct powervr_framebuffer_state *hit;

      if (!idle->fb || !powervr_framebuffer_matches(&idle->fb->base, fb))
         continue;

      /* Only an entry whose sole remaining reference is ours may be reused:
       * a batch still running on the dataset may write its rotating slots.
       */
      if (idle->fb->refcount != 1 ||
          (idle->fb->rt && idle->fb->rt->refcount != 1))
         continue;

      hit = idle->fb;
      ctx->idle_fb_bytes -= idle->bytes;
      memset(idle, 0, sizeof(*idle));
      return hit;
   }

   return NULL;
}

void
powervr_framebuffer_idle_fini(struct powervr_context *ctx)
{
   for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_fb); i++) {
      if (!ctx->idle_fb[i].fb)
         continue;

      powervr_framebuffer_state_unref(ctx->idle_fb[i].fb);
      memset(&ctx->idle_fb[i], 0, sizeof(ctx->idle_fb[i]));
   }

   ctx->idle_fb_bytes = 0;
}

static bool
powervr_attachment_init(struct powervr_attachment *att,
                        const struct pipe_surface *surf)
{
   struct powervr_resource *res = powervr_resource(surf->texture);
   const struct util_format_description *desc =
      util_format_description(surf->format);
   const uint64_t pitch = powervr_layout_pitch(&res->layout, surf->level);

   /* The PBE/TPU attachment pitch field is 32 bits. */
   if (pitch > UINT32_MAX)
      return false;

   memset(att, 0, sizeof(*att));
   att->format = surf->format;
   att->level = surf->level;
   att->first_layer = surf->first_layer;
   att->last_layer = surf->last_layer;
   att->pitch = pitch;
   att->width = MAX2(surf->texture->width0 >> surf->level, 1);
   att->height = MAX2(surf->texture->height0 >> surf->level, 1);
   /* The PBE addresses the whole allocated mip level, which can be larger
    * than the logical image (twiddled storage rounds the extent up to a
    * power of two). Clipping still uses the logical extent.
    */
   if (res->layout.twiddled) {
      att->phys_width = res->layout.level[surf->level].width;
      att->phys_height = res->layout.level[surf->level].height;
   } else {
      att->phys_width = att->width;
      att->phys_height = att->height;
   }
   /* dev_addr already includes any intra-page offset the kernel placed in
    * the VMA; the layout offset starts at zero within the BO, so add only
    * the level and layer offsets, never the imported handle offset again.
    */
   att->addr = PVR_DEV_ADDR_OFFSET(res->dev_addr,
                                   res->layout.level[surf->level].offset +
                                      (uint64_t)surf->first_layer *
                                         res->layout.layer_stride);
   att->is_x8 = util_format_has_alpha(surf->format) &&
                util_format_get_component_bits(surf->format,
                                              UTIL_FORMAT_COLORSPACE_RGB,
                                              3) == 0;
   att->bgra = util_format_get_component_bits(surf->format,
                                             UTIL_FORMAT_COLORSPACE_RGB,
                                             0) == 8 &&
               desc->swizzle[0] == PIPE_SWIZZLE_Z;
   att->twiddled = res->layout.twiddled;
   /* Byte size of one layer: the layout already accounts for the sample
    * planes and any ZLS/array padding.
    */
   att->layer_size = res->layout.layer_stride;

   return true;
}

struct powervr_framebuffer_state *
powervr_framebuffer_state_create(struct powervr_context *ctx,
                                 const struct pipe_framebuffer_state *fb)
{
   struct powervr_framebuffer_state *state;
   bool recover_budget = false;

   state = CALLOC_STRUCT(powervr_framebuffer_state);
   if (!state)
      return NULL;

   state->refcount = 1;
   util_copy_framebuffer_state(&state->base, fb);

   state->nr_atts = MIN2(fb->nr_cbufs, PIPE_MAX_COLOR_BUFS);
   for (unsigned i = 0; i < state->nr_atts; i++) {
      if (!fb->cbufs[i].texture)
         continue;

      if (!powervr_attachment_init(&state->att[i], &fb->cbufs[i]))
         goto err_free;

      state->att[i].present = true;
      state->att[i].emit_index = state->nr_present++;
   }

   if (fb->zsbuf.texture) {
      if (!powervr_attachment_init(&state->zs, &fb->zsbuf))
         goto err_free;

      state->has_zs = true;
   }

   /* An attachmentless framebuffer (nr_present == 0 && !has_zs) still needs
    * a HWRT dataset when its default width/height are non-zero: the fragment
    * job, PBE and EOT streams run against it even though no surface exists.
    * Its effective layer count comes from the framebuffer parameters, not
    * from an attachment's array storage.
    */
   if (state->nr_atts || state->has_zs ||
       (fb->width && fb->height)) {
      const unsigned layers =
         state->nr_present || state->has_zs ? 1 : MAX2(fb->layers, 1);

      state->rt = powervr_dataset_create(ctx,
                                         fb->width,
                                         fb->height,
                                         MAX2(fb->samples, 1),
                                         layers,
                                         &recover_budget);
      if (!state->rt && !recover_budget) {
         /* A real allocation failure gets one bounded recovery and one
          * retry. A proactive recovery already spent this attempt's budget.
          */
         powervr_resident_recover(ctx, 0, true);
         recover_budget = true;
         state->rt = powervr_dataset_create(ctx,
                                            fb->width,
                                            fb->height,
                                            MAX2(fb->samples, 1),
                                            layers,
                                            &recover_budget);
      }
      if (!state->rt) {
         util_unreference_framebuffer_state(&state->base);
         FREE(state);
         return NULL;
      }
   }

   return state;

err_free:
   util_unreference_framebuffer_state(&state->base);
   FREE(state);
   return NULL;
}

/* Drop idle framebuffer states whose only owner is the idle list. A state
 * still referenced by a batch or its dataset is busy and stays untouched.
 */
void powervr_framebuffer_trim_idle(struct powervr_context *ctx)
{
   bool removed;

   do {
      removed = false;

      for (unsigned i = 0; i < ARRAY_SIZE(ctx->idle_fb); i++) {
         struct powervr_idle_fb *idle = &ctx->idle_fb[i];
         struct powervr_framebuffer_state *fb = idle->fb;

         if (!fb)
            continue;

         if (fb->refcount != 1 || (fb->rt && fb->rt->refcount != 1))
            continue;

         ctx->idle_fb_bytes -= idle->bytes;
         memset(idle, 0, sizeof(*idle));
         powervr_framebuffer_state_unref(fb);
         removed = true;
      }
   } while (removed);
}

void powervr_framebuffer_state_ref(struct powervr_framebuffer_state *fb)
{
   fb->refcount++;
}

void powervr_framebuffer_state_unref(struct powervr_framebuffer_state *fb)
{
   if (!fb || --fb->refcount)
      return;

   powervr_dataset_unref(fb->rt);
   util_unreference_framebuffer_state(&fb->base);
   FREE(fb);
}

void powervr_framebuffer_state_set(struct pipe_context *pctx,
                                   const struct pipe_framebuffer_state *fb)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_framebuffer_state *state = NULL;

   /* Re-binding the same render target is the common per-frame case. Keep the
    * dataset (and the batch already recording into it) so no HWRT/free list/BO
    * is recreated and nothing is submitted just to rebind.
    */
   if (ctx->fb && powervr_framebuffer_matches(&ctx->fb->base, fb))
      return;

   /* A batch is bound to one render target for its whole lifetime. */
   powervr_context_flush(ctx, NULL, 0);

   if (fb->nr_cbufs || fb->zsbuf.texture || fb->width || fb->height) {
      /* Exact rebinds (A/B/A, multipass rotation) reuse the complete retired
       * state, including its dataset index, once no batch uses it. Reap
       * completed submissions first: their references are what make the
       * sole-owner check below miss.
       */
      powervr_context_reap_completed(ctx);
      state = powervr_framebuffer_idle_lookup(ctx, fb);
      if (!state)
         state = powervr_framebuffer_state_create(ctx, fb);
      if (!state)
         return;
   }

   if (ctx->fb) {
      powervr_framebuffer_idle_insert(ctx, ctx->fb);
      ctx->fb = NULL;
   }

   ctx->fb = state;
   /* Attachment formats are variant inputs; the batch itself was flushed
    * above, so every shadowed group needs a fresh draw.
    */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_FB | POWERVR_DIRTY_FS_KEY |
                            POWERVR_DIRTY_CACHE);
}
