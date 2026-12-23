/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

/* Exercise draw_vbo, the real PDS generators, packers and batch pins without
 * a DRM device. Give every upload a distinct address and count L1 probes.
 */
#include <stdio.h>
#include "common/pvr_device_info.h"
#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_draw.h"
#include "powervr_resource.h"
#include "powervr_shader.h"
#include "powervr_state.h"
#include "util/u_math.h"
#include "util/u_inlines.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); abort(); } } while (0)
#define WRAP(name) extern __typeof__(name) __wrap_##name

static struct pvr_device_info dev;
static struct powervr_variant shader;
static unsigned probes, uploads, cursor, fail_at, bo_refs;
static alignas(64) uint8_t arena[65536];

WRAP(pvr_drm_info);
const struct pvr_device_info *__wrap_pvr_drm_info(const struct pvr_drm *drm)
{
   return &dev;
}

WRAP(pvr_drm_heap);
struct pvr_drm_heap *__wrap_pvr_drm_heap(struct pvr_drm *drm, enum drm_pvr_heap_id id)
{
   return NULL;
}

WRAP(pvr_drm_heap_base_addr);
pvr_dev_addr_t __wrap_pvr_drm_heap_base_addr(const struct pvr_drm_heap *heap)
{
   return PVR_DEV_ADDR(0);
}

WRAP(pvr_drm_heap_size);
uint64_t __wrap_pvr_drm_heap_size(const struct pvr_drm_heap *heap)
{
   return 1 << 20;
}

WRAP(pvr_drm_bo_ref);
void __wrap_pvr_drm_bo_ref(struct pvr_drm_bo *bo) { bo_refs++; }
WRAP(pvr_drm_bo_unref);
void __wrap_pvr_drm_bo_unref(struct pvr_drm_bo *bo) { bo_refs--; }

WRAP(powervr_batch_arena_alloc);
bool __wrap_powervr_batch_arena_alloc(struct powervr_batch *batch,
                                     enum powervr_arena_heap heap,
                                     uint64_t bytes, uint64_t alignment,
                                     struct powervr_pool_alloc *out)
{
   if (++uploads == fail_at)
      return false;
   cursor = align64(cursor, alignment);
   CHECK(cursor + bytes <= sizeof(arena));
   *out = (struct powervr_pool_alloc){
      .dev_addr = PVR_DEV_ADDR(cursor), .map = arena + cursor, .size = bytes,
   };
   cursor += bytes;
   return true;
}

WRAP(powervr_variant_get);
struct powervr_variant *
__wrap_powervr_variant_get(struct powervr_context *ctx,
                           struct powervr_shader_state *vs,
                           struct powervr_shader_state *fs, bool halfz)
{
   probes++;
   powervr_variant_ref(&shader);
   return &shader;
}

int main(void)
{
   static struct powervr_screen screen;
   static struct powervr_context ctx;
   static nir_shader nir;
   struct powervr_shader_state state = { .nir = &nir };
   struct powervr_dataset rt = { 0 };
   struct powervr_framebuffer_state fb = {
      .rt = &rt, .base = { .width = 64, .height = 64 },
   };
   struct powervr_batch batch = { .ctx = &ctx, .fb = &fb, .vis_slot = UINT32_MAX };
   struct powervr_resource res = { .dev_addr = PVR_DEV_ADDR(0x12fffffff0ull) };
   res.bo = (void *)&res;
   pipe_reference_init(&res.base.reference, 1);
   struct pipe_vertex_buffer vb = { .buffer.resource = &res.base };
   struct powervr_vertex_elements_state elems = {
      .count = 1,
      .elements = { { .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT, .src_stride = 16 } },
   };
   struct pipe_draw_info info = { .mode = MESA_PRIM_TRIANGLES, .instance_count = 1 };
   struct pipe_draw_start_count_bias draws[100];
   for (unsigned i = 0; i < ARRAY_SIZE(draws); i++)
      draws[i] = (struct pipe_draw_start_count_bias){ .count = 3 };

   CHECK(!pvr_device_info_init(&dev, PVR_BVNC_PACK(22, 87, 104, 18)));
   simple_mtx_init(&screen.program_lock, mtx_plain);
   ctx.screen = &screen;
   ctx.recording = &batch;
   ctx.fb = &fb;
   ctx.vs = ctx.fs = &state;
   ctx.velems = &elems;
   ctx.viewport.scale[0] = ctx.viewport.scale[1] = 64;
   shader.key.perf_options = pco_get_perf_options();
   shader.refcount = 1;
   shader.vs_usc.dev_addr = PVR_DEV_ADDR(0x1000);
   shader.fs_usc.dev_addr = PVR_DEV_ADDR(0x2000);
   shader.vs_data.vs.attribs[VERT_ATTRIB_GENERIC0].count = 4;
   shader.vs_data.common.vtxins = 4;
   shader.vs_data.vs.vtxouts = 4;
   shader.fs_data.fs.uses.z = true;
   shader.fs_data.common.coeffs = 4;
   cursor = 64;
   powervr_draw_init(&ctx.base);
   powervr_state_init(&ctx.base);
   powervr_batch_refs_init(&batch);
   ctx.base.set_vertex_buffers(&ctx.base, 1, &vb);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   const unsigned packet = batch.vdm.size;
   const unsigned cold = uploads;
   const struct powervr_prepared_draw *p = &batch.prepared;
   CHECK(packet && p->valid == BITFIELD_MASK(6) && cold >= 5);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 100);
   CHECK(batch.vdm.size == packet * 101 && probes == 1 && uploads == cold);
   for (unsigned i = 1; i <= 100; i++)
      CHECK(!memcmp(batch.vdm.data, (uint8_t *)batch.vdm.data + i * packet, packet));

   const struct powervr_prepared_draw old = *p;
   vb.buffer_offset = 64;
   ctx.base.set_vertex_buffers(&ctx.base, 1, &vb);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(probes == 1 && uploads == cold + 1);
   CHECK(p->bases[0].addr == 0x1300000030ull && p->vs.data_offset != old.vs.data_offset);
   CHECK(!memcmp(&p->fs, &old.fs, sizeof(p->fs)) && p->ppp.addr == old.ppp.addr);
   CHECK(batch.vdm.size == packet * 102);

   /* A failed PPP allocation after appending a new row publishes nothing. */
   const unsigned rows = batch.scissor_rows.size;
   ctx.scissor_enabled = true;
   ctx.scissor.maxx = ctx.scissor.maxy = 16;
   powervr_dirty_mark(&ctx, POWERVR_DIRTY_PPP_MISC);
   fail_at = uploads + 1;
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size == packet * 102 && batch.scissor_rows.size == rows);
   CHECK(!p->valid && ctx.draw_dirty == POWERVR_DIRTY_ALL);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(probes == 2 && !ctx.draw_dirty && batch.scissor_rows.size == rows + 8);
   ctx.base.set_vertex_buffers(&ctx.base, 0, NULL);
   ctx.base.draw_vbo(&ctx.base, &info, 0, NULL, draws, 1);
   CHECK(batch.vdm.size == packet * 103 && !p->valid);
   powervr_batch_refs_fini(&batch);
   CHECK(!bo_refs && res.base.reference.count == 1 && shader.refcount == 2);
   powervr_variant_unref(&ctx, &shader);
   util_dynarray_fini(&batch.variants);
   util_dynarray_fini(&batch.vdm);
   util_dynarray_fini(&batch.scissor_rows);
   powervr_vs_pds_cache_fini(&ctx.vs_pds_cache);
   for (unsigned k = 0; k < POWERVR_PDS_TEMPLATE_KINDS; k++)
      for (unsigned i = 0; i < POWERVR_PDS_TEMPLATE_SHAPES; i++)
         ralloc_free(screen.pds_templates[k][i]);
   simple_mtx_destroy(&screen.program_lock);
   return 0;
}
