/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_blit.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "nir/nir_builder.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_math.h"
#include "util/u_memory.h"

#include "common/pvr_rogue_format.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_fb.h"
#include "powervr_format.h"
#include "powervr_resource.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_state.h"

/* Internal shader/state cache. The shader serials are stable for the context
 * lifetime, so the ordinary variant cache keeps one compiled variant per
 * destination format instead of recompiling on every blit.
 */
struct powervr_blit {
   struct pipe_context *pctx;

   /* Position-only and position+texcoord passthrough vertex shaders. */
   void *vs_pos;
   void *vs_tex;

   /* Linear texel fetch with a varying coordinate (framebuffer blits). */
   void *fs_blit[PIPE_MAX_TEXTURE_TYPES];
   void *fs_nearest_2d;
   /* Indexed by source target and 2x/4x. */
   void *fs_resolve[PIPE_MAX_TEXTURE_TYPES][2];
   /* Exact 2x2 box filter with texel fetch (mipmap generation). */
   void *fs_mipmap[PIPE_MAX_TEXTURE_TYPES];

   void *blend;
   void *dsa;
   void *rasterizer;
   void *velems;

   void *sampler_linear;
   void *sampler_nearest;
};

static inline struct powervr_blit *
powervr_blit(struct powervr_context *ctx)
{
   return ctx->blit;
}

/* ---------------------------------------------------------------------- */
/* Internal shaders                                                       */
/* ---------------------------------------------------------------------- */

/* Attribute 0 is the destination position in clip space, attribute 1 is
 * (u, v, layer, 1). Both are ordinary vertex elements, so the PDS vertex
 * program performs the same DMA setup as for application draws.
 */
static nir_shader *
powervr_blit_create_vs(bool with_tex)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                                 pco_nir_options(),
                                                 "blit_vs");
   nir_shader *nir = b.shader;
   nir_variable *pos_in, *tex_in = NULL, *pos_out, *tex_out = NULL;

   pos_in = nir_variable_create(nir, nir_var_shader_in, glsl_vec2_type(),
                                "pos");
   pos_in->data.location = VERT_ATTRIB_GENERIC0;

   if (with_tex) {
      tex_in = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(),
                                   "tex");
      tex_in->data.location = VERT_ATTRIB_GENERIC0 + 1;
   }

   pos_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                 "gl_Position");
   pos_out->data.location = VARYING_SLOT_POS;

   if (with_tex) {
      tex_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                    "tex_out");
      tex_out->data.location = VARYING_SLOT_VAR0;
      tex_out->data.interpolation = INTERP_MODE_SMOOTH;
   }

   b.cursor = nir_after_cf_list(&nir_shader_get_entrypoint(b.shader)->body);
   nir_def *pos = nir_load_var(&b, pos_in);

   nir_store_var(&b, pos_out,
                 nir_vec4(&b,
                          nir_channel(&b, pos, 0),
                          nir_channel(&b, pos, 1),
                          nir_imm_float(&b, 0.5f),
                          nir_imm_float(&b, 1.0f)),
                 0xf);

   if (with_tex)
      nir_store_var(&b, tex_out, nir_load_var(&b, tex_in), 0xf);

   nir_jump(&b, nir_jump_return);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static nir_shader *
powervr_blit_create_fs_blit(enum pipe_texture_target target, unsigned samples,
                            bool affine)
{
   const bool is_array = target == PIPE_TEXTURE_2D_ARRAY;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                 pco_nir_options(),
                                                 "blit_fs");
   nir_shader *nir = b.shader;
   nir_variable *tex_in, *color_out;

   tex_in = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(),
                                 "tex");
   tex_in->data.location = VARYING_SLOT_VAR0;
   tex_in->data.interpolation = affine ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH;

   color_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                    "color");
   color_out->data.location = FRAG_RESULT_DATA0;

   b.cursor = nir_after_cf_list(&nir_shader_get_entrypoint(b.shader)->body);
   nir_def *coord = nir_load_var(&b, tex_in);
   nir_def *uv = nir_channels(&b, coord, is_array ? 0x7 : 0x3);
   nir_def *tex;
   if (samples > 1) {
      /* XY is in texels, not normalized. Layer is constant across the quad. */
      nir_def *xy = nir_f2i32(&b, nir_channels(&b, uv, 0x3));
      if (is_array)
         xy = nir_vec3(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1),
                       nir_f2i32_rtne(&b, nir_channel(&b, uv, 2)));
      nir_def *sum = NULL;
      for (unsigned s = 0; s < samples; s++) {
         nir_def *tap = nir_txf_ms(&b, xy, nir_imm_int(&b, s),
                                   .dim = GLSL_SAMPLER_DIM_MS,
                                   .is_array = is_array,
                                   .dest_type = nir_type_float32,
                                   .texture_index = 0);
         sum = sum ? nir_fadd(&b, sum, tap) : tap;
      }
      tex = nir_fmul_imm(&b, sum, 1.0f / samples);
   } else if (affine) {
      /* Resolve texel-edge ties independently of the triangle and other axis. */
      nir_variable *pos = nir_variable_create(nir, nir_var_shader_in,
                                               glsl_vec4_type(), "pos");
      pos->data.location = VARYING_SLOT_POS;
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      nir_def *pixel = nir_channels(&b, nir_load_var(&b, pos), 0x3);
      nir_def *edge = nir_ffma(&b, pixel, uv, nir_channels(&b, coord, 0xc));
      nir_def *xy = nir_f2i32(&b, nir_ffloor(&b, edge));
      nir_def *size = nir_txs(&b, .dim = GLSL_SAMPLER_DIM_2D,
                              .texture_index = 0, .sampler_index = 0);
      xy = nir_imax(&b, xy, nir_imm_int(&b, 0));
      xy = nir_imin(&b, xy, nir_iadd_imm(&b, size, -1));
      tex = nir_txf(&b, xy, .dim = GLSL_SAMPLER_DIM_2D,
                    .dest_type = nir_type_float32,
                    .texture_index = 0, .sampler_index = 0);
   } else {
      tex = nir_tex(&b, uv, .dim = GLSL_SAMPLER_DIM_2D,
                    .is_array = is_array, .dest_type = nir_type_float32,
                    .texture_index = 0, .sampler_index = 0);
   }

   nir_store_var(&b, color_out, tex, 0xf);
   nir_jump(&b, nir_jump_return);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

/* Exact 2x2 box filter for mipmap generation. The GL box filter for
 * non-power-of-two levels clamps the odd trailing row/column, which a linear
 * sample at the destination centre does not reproduce; fetching the four
 * texels explicitly does. gl_FragCoord addresses the destination level and
 * the image size query gives the source level extent (baselevel aware).
 */
static nir_shader *
powervr_blit_create_fs_mipmap(enum pipe_texture_target target)
{
   const bool is_array = target == PIPE_TEXTURE_2D_ARRAY;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                 pco_nir_options(),
                                                 "mipmap_fs");
   nir_shader *nir = b.shader;
   nir_variable *pos_in, *layer_in = NULL, *color_out;
   nir_def *fc, *dst, *size, *maxc, *coord[4], *sum;

   pos_in = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(),
                                 "pos_in");
   pos_in->data.location = VARYING_SLOT_POS;
   pos_in->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

   if (is_array) {
      layer_in = nir_variable_create(nir, nir_var_shader_in,
                                      glsl_vec4_type(), "layer_in");
      layer_in->data.location = VARYING_SLOT_VAR0;
      layer_in->data.interpolation = INTERP_MODE_SMOOTH;
   }

   color_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(),
                                    "color");
   color_out->data.location = FRAG_RESULT_DATA0;

   b.cursor = nir_after_cf_list(&nir_shader_get_entrypoint(b.shader)->body);

   fc = nir_load_var(&b, pos_in);
   dst = nir_imul_imm(&b, nir_f2i32(&b, fc), 2);

   size = nir_txs(&b,
                  .dim = GLSL_SAMPLER_DIM_2D,
                  .is_array = is_array,
                  .texture_index = 0,
                  .sampler_index = 0);
   maxc = nir_iadd_imm(&b, nir_channels(&b, size, 0x3), -1);

   nir_def *lo = nir_imin(&b, nir_channels(&b, dst, 0x3), maxc);
   nir_def *hi = nir_imin(&b, nir_iadd_imm(&b, nir_channels(&b, dst, 0x3), 1),
                          maxc);

   for (unsigned i = 0; i < 4; i++) {
      nir_def *xy = nir_vec2(&b,
                            (i & 1) ? nir_channel(&b, hi, 0)
                                    : nir_channel(&b, lo, 0),
                            (i & 2) ? nir_channel(&b, hi, 1)
                                    : nir_channel(&b, lo, 1));

      if (is_array) {
         nir_def *layer = nir_f2i32(&b, nir_load_var(&b, layer_in));
         xy = nir_vec3(&b,
                       nir_channel(&b, xy, 0),
                       nir_channel(&b, xy, 1),
                       nir_channel(&b, layer, 2));
      }

      coord[i] = nir_txf(&b, xy,
                         .dim = GLSL_SAMPLER_DIM_2D,
                         .is_array = is_array,
                         .dest_type = nir_type_float32,
                         .texture_index = 0,
                         .sampler_index = 0);
   }

   sum = nir_fadd(&b,
                  nir_fadd(&b, coord[0], coord[1]),
                  nir_fadd(&b, coord[2], coord[3]));
   sum = nir_fmul_imm(&b, sum, 0.25f);

   nir_store_var(&b, color_out, sum, 0xf);
   nir_jump(&b, nir_jump_return);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static void *
powervr_blit_create_shader(struct pipe_context *pctx,
                           mesa_shader_stage stage,
                           nir_shader *nir)
{
   /* Private fixed-function programs never enter the linked disk cache. */
   struct pipe_shader_state templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = nir,
   };

   struct powervr_shader_state *shader = stage == MESA_SHADER_VERTEX
      ? pctx->create_vs_state(pctx, &templ) : pctx->create_fs_state(pctx, &templ);
   if (shader)
      shader->digest_valid = false;
   return shader;
}

/* ---------------------------------------------------------------------- */
/* Internal state                                                         */
/* ---------------------------------------------------------------------- */

static void
powervr_blit_state_init(struct powervr_blit *blit)
{
   struct pipe_context *pctx = blit->pctx;

   const struct pipe_blend_state blend = {
      .rt = {
         {
            .colormask = 0xf,
         },
      },
   };

   blit->blend = pctx->create_blend_state(pctx, &blend);

   const struct pipe_depth_stencil_alpha_state dsa = { 0 };

   blit->dsa = pctx->create_depth_stencil_alpha_state(pctx, &dsa);

   const struct pipe_rasterizer_state rast = {
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .cull_face = PIPE_FACE_NONE,
      .front_ccw = true,
      .clip_halfz = true,
      .flatshade_first = false,
   };

   blit->rasterizer = pctx->create_rasterizer_state(pctx, &rast);

   const struct pipe_vertex_element velems[2] = {
      {
         .src_offset = 0,
         .src_format = PIPE_FORMAT_R32G32_FLOAT,
         .src_stride = 24,
         .vertex_buffer_index = 0,
      },
      {
         .src_offset = 8,
         .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
         .src_stride = 24,
         .vertex_buffer_index = 0,
      },
   };

   blit->velems = pctx->create_vertex_elements_state(pctx, 2, velems);

   const struct pipe_sampler_state sampler = {
      .wrap_s = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_t = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .wrap_r = PIPE_TEX_WRAP_CLAMP_TO_EDGE,
      .min_img_filter = PIPE_TEX_FILTER_LINEAR,
      .mag_img_filter = PIPE_TEX_FILTER_LINEAR,
      .min_mip_filter = PIPE_TEX_MIPFILTER_NONE,
      .max_lod = 0.0f,
   };

   blit->sampler_linear = pctx->create_sampler_state(pctx, &sampler);

   struct pipe_sampler_state sampler_near = sampler;
   sampler_near.min_img_filter = PIPE_TEX_FILTER_NEAREST;
   sampler_near.mag_img_filter = PIPE_TEX_FILTER_NEAREST;
   blit->sampler_nearest = pctx->create_sampler_state(pctx, &sampler_near);
}

void
powervr_blit_init(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_blit *blit = CALLOC_STRUCT(powervr_blit);

   if (!blit)
      return;

   blit->pctx = pctx;

   powervr_blit_state_init(blit);

   blit->vs_pos = powervr_blit_create_shader(pctx, MESA_SHADER_VERTEX,
                                            powervr_blit_create_vs(false));
   blit->vs_tex = powervr_blit_create_shader(pctx, MESA_SHADER_VERTEX,
                                            powervr_blit_create_vs(true));

   blit->fs_blit[PIPE_TEXTURE_2D] =
      powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                                 powervr_blit_create_fs_blit(PIPE_TEXTURE_2D, 1, false));
   blit->fs_blit[PIPE_TEXTURE_2D_ARRAY] =
      powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                                 powervr_blit_create_fs_blit(PIPE_TEXTURE_2D_ARRAY, 1, false));
   blit->fs_nearest_2d =
      powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                                 powervr_blit_create_fs_blit(PIPE_TEXTURE_2D, 1, true));

   blit->fs_mipmap[PIPE_TEXTURE_2D] =
      powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                                 powervr_blit_create_fs_mipmap(PIPE_TEXTURE_2D));
   blit->fs_mipmap[PIPE_TEXTURE_2D_ARRAY] =
      powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                                 powervr_blit_create_fs_mipmap(PIPE_TEXTURE_2D_ARRAY));

   ctx->blit = blit;
}

void
powervr_blit_destroy(struct pipe_context *pctx)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_blit *blit = ctx->blit;

   if (!blit)
      return;

   if (blit->vs_pos)
      pctx->delete_vs_state(pctx, blit->vs_pos);
   if (blit->vs_tex)
      pctx->delete_vs_state(pctx, blit->vs_tex);
   if (blit->fs_nearest_2d)
      pctx->delete_fs_state(pctx, blit->fs_nearest_2d);

   for (unsigned i = 0; i < ARRAY_SIZE(blit->fs_blit); i++) {
      if (blit->fs_blit[i])
         pctx->delete_fs_state(pctx, blit->fs_blit[i]);
      if (blit->fs_mipmap[i])
         pctx->delete_fs_state(pctx, blit->fs_mipmap[i]);
      for (unsigned j = 0; j < 2; j++) {
         if (blit->fs_resolve[i][j])
            pctx->delete_fs_state(pctx, blit->fs_resolve[i][j]);
      }
   }

   if (blit->blend)
      pctx->delete_blend_state(pctx, blit->blend);
   if (blit->dsa)
      pctx->delete_depth_stencil_alpha_state(pctx, blit->dsa);
   if (blit->rasterizer)
      pctx->delete_rasterizer_state(pctx, blit->rasterizer);
   if (blit->velems)
      pctx->delete_vertex_elements_state(pctx, blit->velems);
   if (blit->sampler_linear)
      pctx->delete_sampler_state(pctx, blit->sampler_linear);
   if (blit->sampler_nearest)
      pctx->delete_sampler_state(pctx, blit->sampler_nearest);

   FREE(blit);
   ctx->blit = NULL;
}

/* ---------------------------------------------------------------------- */
/* Saved application state                                                */
/* ---------------------------------------------------------------------- */

struct powervr_blit_saved {
   struct powervr_framebuffer_state *fb;

   struct powervr_shader_state *vs, *fs;
   struct powervr_blend_state *blend;
   struct powervr_dsa_state *dsa;
   struct powervr_rasterizer_state *rasterizer;
   struct powervr_vertex_elements_state *velems;

   struct pipe_vertex_buffer vbufs[PIPE_MAX_ATTRIBS];
   unsigned num_vbufs;

   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor;
   bool scissor_enabled;

   struct pipe_sampler_view *view0;
   void *sampler0;

   struct pipe_constant_buffer vs_cb0, fs_cb0;
};

static void
powervr_blit_save_state(struct powervr_context *ctx,
                        struct powervr_blit_saved *saved)
{
   memset(saved, 0, sizeof(*saved));

   saved->fb = ctx->fb;
   if (saved->fb)
      powervr_framebuffer_state_ref(saved->fb);

   saved->vs = ctx->vs;
   saved->fs = ctx->fs;
   saved->blend = ctx->blend;
   saved->dsa = ctx->dsa;
   saved->rasterizer = ctx->rasterizer;
   saved->velems = ctx->velems;

   memcpy(saved->vbufs, ctx->vbufs, sizeof(saved->vbufs));
   saved->num_vbufs = ctx->num_vbufs;
   memset(ctx->vbufs, 0, sizeof(ctx->vbufs));
   ctx->num_vbufs = 0;

   saved->viewport = ctx->viewport;
   saved->scissor = ctx->scissor;
   saved->scissor_enabled = ctx->scissor_enabled;

   pipe_sampler_view_reference(&saved->view0,
                               ctx->sampler_views[MESA_SHADER_FRAGMENT][0]);
   saved->sampler0 = ctx->sampler_states[MESA_SHADER_FRAGMENT][0];

   saved->vs_cb0 = ctx->stage[MESA_SHADER_VERTEX].const_bufs[0];
   saved->fs_cb0 = ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[0];
   memset(&ctx->stage[MESA_SHADER_VERTEX].const_bufs[0], 0,
          sizeof(ctx->stage[MESA_SHADER_VERTEX].const_bufs[0]));
   memset(&ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[0], 0,
          sizeof(ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[0]));

   /* The internal blit writes context fields directly, bypassing the
    * setters: no shadow from before it may survive.
    */
   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

static void
powervr_blit_restore_state(struct powervr_context *ctx,
                           struct powervr_blit_saved *saved)
{
   struct pipe_context *pctx = &ctx->base;

   /* Close the internal batch so the restored framebuffer is not referenced
    * by recorded geometry. Submissions are asynchronous; no CPU wait here.
    */
   powervr_context_flush(ctx, NULL, 0);

   powervr_framebuffer_state_unref(ctx->fb);
   ctx->internal_draw = false;
   ctx->fb = saved->fb;

   ctx->vs = saved->vs;
   ctx->fs = saved->fs;
   ctx->blend = saved->blend;
   ctx->dsa = saved->dsa;
   ctx->rasterizer = saved->rasterizer;
   ctx->velems = saved->velems;

   pctx->set_vertex_buffers(pctx, 0, NULL);
   memcpy(ctx->vbufs, saved->vbufs, sizeof(ctx->vbufs));
   ctx->num_vbufs = saved->num_vbufs;

   ctx->viewport = saved->viewport;
   ctx->scissor = saved->scissor;
   ctx->scissor_enabled = saved->scissor_enabled;

   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0,
                          &saved->view0);
   pipe_sampler_view_reference(&saved->view0, NULL);
   ctx->sampler_states[MESA_SHADER_FRAGMENT][0] = saved->sampler0;

   ctx->stage[MESA_SHADER_VERTEX].const_bufs[0] = saved->vs_cb0;
   ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[0] = saved->fs_cb0;

   powervr_dirty_mark(ctx, POWERVR_DIRTY_ALL);
}

/* ---------------------------------------------------------------------- */
/* Textured quad                                                          */
/* ---------------------------------------------------------------------- */

static bool
powervr_blit_render(struct pipe_context *pctx,
                    struct pipe_resource *src,
                    unsigned src_level,
                    const struct pipe_box *src_box,
                    enum pipe_format src_format,
                    struct pipe_resource *dst,
                    unsigned dst_level,
                    const struct pipe_box *dst_box,
                    enum pipe_format dst_format,
                    unsigned filter,
                    unsigned mask,
                    bool scissor_enable,
                    const struct pipe_scissor_state *scissor,
                    bool alpha_blend,
                    bool swizzle_enable,
                    const uint8_t swizzle[4],
                    bool mipmap)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_blit *blit = powervr_blit(ctx);
   const struct pvr_format *src_fmt = powervr_rogue_format(src_format);
   const struct pvr_format *dst_fmt = powervr_rogue_format(dst_format);
   const bool is_array = src->target == PIPE_TEXTURE_2D_ARRAY;
   struct powervr_blit_saved saved;
   struct pipe_sampler_view *view;
   struct pipe_framebuffer_state fb = { 0 };
   struct pipe_blend_state blend;
   struct pipe_vertex_buffer vb = { 0 };
   struct pipe_resource *vbuf_res = NULL, *vbuf_release = NULL;
   struct pipe_viewport_state viewport;
   struct pipe_scissor_state scissor_state;
   struct pipe_draw_info info = { 0 };
   struct pipe_draw_start_count_bias draw = { 0 };
   void *blend_state;
   float *verts;
   void *vbuf_map;
   unsigned vbuf_offset;
   float u0, v0, u1, v1;
   unsigned sw, sh;
   bool ok = false;

   if (!blit)
      return false;

   if (!src_fmt || !(src_fmt->bind & PVR_BIND_SAMPLER_VIEW))
      return false;
   if (!dst_fmt || !(dst_fmt->bind & PVR_BIND_RENDER_TARGET))
      return false;

   const unsigned samples = MAX2(src->nr_samples, 1);
   void *resolve_fs = NULL;
   if (dst->nr_samples > 1)
      return false;

   if ((mask & (PIPE_MASK_Z | PIPE_MASK_S)) ||
       util_format_is_depth_or_stencil(src_format) ||
       util_format_is_depth_or_stencil(dst_format) ||
       util_format_is_pure_integer(src_format) ||
       util_format_is_pure_integer(dst_format))
      return false;

   if ((mask & PIPE_MASK_RGBA) == 0)
      return false;

   if (src->target != PIPE_TEXTURE_2D &&
       src->target != PIPE_TEXTURE_2D_ARRAY)
      return false;
   if (dst->target != PIPE_TEXTURE_2D)
      return false;
   if (src_box->depth > 1 || dst_box->depth > 1)
      return false;
   /* The state tracker flips the source box for Y-inverted readbacks by
    * negating its height: keep it, the texture coordinates below then run
    * backwards over the quad. A zero extent has nothing to copy.
    */
   if (src_box->width == 0 || src_box->height == 0 ||
       dst_box->width <= 0 || dst_box->height <= 0)
      return false;

   sw = MAX2(u_minify(src->width0, src_level), 1);
   sh = MAX2(u_minify(src->height0, src_level), 1);
   const bool affine = !mipmap && !is_array && samples == 1 &&
                       filter == PIPE_TEX_FILTER_NEAREST &&
                       ((src_box->width != dst_box->width &&
                         src_box->width != -dst_box->width) ||
                        (src_box->height != dst_box->height &&
                         src_box->height != -dst_box->height));

   if (samples > 1) {
      const int64_t y1 = (int64_t)src_box->y + src_box->height;
      if ((samples != 2 && samples != 4) || mipmap || src_level ||
          dst_level > dst->last_level || filter != PIPE_TEX_FILTER_NEAREST ||
          alpha_blend || swizzle_enable || ctx->query.active || powervr_xfb_active(ctx) ||
          powervr_resource(src)->bo == powervr_resource(dst)->bo ||
          src_box->depth != 1 || dst_box->depth != 1 || dst_box->z ||
          src_box->z < 0 || (unsigned)src_box->z >= src->array_size ||
          src_box->width != dst_box->width ||
          (src_box->height != dst_box->height && src_box->height != -dst_box->height) ||
          src_box->x < 0 || (int64_t)src_box->x + src_box->width > sw ||
          src_box->y < 0 || (unsigned)src_box->y > sh || y1 < 0 || y1 > sh ||
          dst_box->x < 0 || dst_box->y < 0 ||
          (int64_t)dst_box->x + dst_box->width > u_minify(dst->width0, dst_level) ||
          (int64_t)dst_box->y + dst_box->height > u_minify(dst->height0, dst_level))
         return false;

      void **slot = &blit->fs_resolve[src->target][samples == 4];
      if (!*slot)
         *slot = powervr_blit_create_shader(pctx, MESA_SHADER_FRAGMENT,
                    powervr_blit_create_fs_blit(src->target, samples, false));
      if (!*slot)
         return false;
      resolve_fs = *slot;
      u0 = src_box->x;
      v0 = src_box->y;
      u1 = src_box->x + src_box->width;
      v1 = y1;
   } else if (affine) {
      if (!blit->fs_nearest_2d)
         return false;
      u0 = (float)src_box->width / dst_box->width;
      v0 = (float)src_box->height / dst_box->height;
      u1 = src_box->x - dst_box->x * u0;
      v1 = src_box->y - dst_box->y * v0;
   } else {
      u0 = (float)src_box->x / (float)sw;
      v0 = (float)src_box->y / (float)sh;
      u1 = (float)(src_box->x + src_box->width) / (float)sw;
      v1 = (float)(src_box->y + src_box->height) / (float)sh;
   }

   const float layer = (float)CLAMP(src_box->z, 0,
                                   (int)MAX2(src->array_size, 1) - 1);

   ctx->internal_draw = true;
   powervr_blit_save_state(ctx, &saved);

   /* Vertex buffer: pos.xy + (u, v, layer, 1). */
   u_upload_alloc(pctx->stream_uploader, 0,
                  4 * 6 * sizeof(float), 4,
                  &vbuf_offset, &vbuf_res, &vbuf_release, &vbuf_map);
   if (!vbuf_res)
      goto done_no_vb;

   vb.buffer.resource = vbuf_res;
   vb.buffer_offset = vbuf_offset;

   verts = vbuf_map;
   /* Unit clip-space quad; the viewport below carries the destination box so
    * the geometry is never clipped away (clip space is [-w, w]).
    */
   const float quad[4][6] = {
      { -1.0f, -1.0f, u0, v0, layer, 1.0f },
      { -1.0f,  1.0f, u0, v1, layer, 1.0f },
      {  1.0f, -1.0f, u1, v0, layer, 1.0f },
      {  1.0f,  1.0f, u1, v1, layer, 1.0f },
   };

   memcpy(verts, quad, sizeof(quad));
   if (affine) {
      const float transform[4] = { u0, v0, u1, v1 };
      for (unsigned i = 0; i < ARRAY_SIZE(quad); i++)
         memcpy(verts + 6 * i + 2, transform, sizeof(transform));
   }

   /* Destination surface. */
   fb.width = MAX2(u_minify(dst->width0, dst_level), 1);
   fb.height = MAX2(u_minify(dst->height0, dst_level), 1);
   fb.nr_cbufs = 1;
   fb.cbufs[0] = (struct pipe_surface){
      .format = dst_format,
      .texture = dst,
      .level = dst_level,
      .first_layer = dst_box->z,
      .last_layer = dst_box->z,
   };

   pctx->set_framebuffer_state(pctx, &fb);
   if (resolve_fs && (ctx->sync_failed || !ctx->fb ||
                      ctx->fb->base.nr_cbufs != 1 ||
                      ctx->fb->base.cbufs[0].texture != dst ||
                      ctx->fb->base.cbufs[0].format != dst_format ||
                      ctx->fb->base.cbufs[0].level != dst_level))
      goto done;

   /* Source view restricted to the source level. */
   struct pipe_sampler_view templ = {
      .target = src->target,
      .format = src_format,
      .swizzle_r = swizzle_enable ? swizzle[0] : PIPE_SWIZZLE_X,
      .swizzle_g = swizzle_enable ? swizzle[1] : PIPE_SWIZZLE_Y,
      .swizzle_b = swizzle_enable ? swizzle[2] : PIPE_SWIZZLE_Z,
      .swizzle_a = swizzle_enable ? swizzle[3] : PIPE_SWIZZLE_W,
      .u.tex = {
         .first_level = src_level,
         .last_level = src_level,
         .first_layer = 0,
         .last_layer = MAX2(src->array_size, 1) - 1,
      },
   };

   view = pctx->create_sampler_view(pctx, src, &templ);
   if (!view)
      goto done;

   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
   pctx->bind_sampler_states(pctx, MESA_SHADER_FRAGMENT, 0, 1,
                            filter == PIPE_TEX_FILTER_LINEAR
                               ? &blit->sampler_linear
                               : &blit->sampler_nearest);

   memset(&blend, 0, sizeof(blend));
   blend.rt[0].colormask = mask & 0xf;
   if (alpha_blend) {
      blend.rt[0].blend_enable = true;
      blend.rt[0].rgb_func = PIPE_BLEND_ADD;
      blend.rt[0].rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA;
      blend.rt[0].rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA;
      blend.rt[0].alpha_func = PIPE_BLEND_ADD;
      blend.rt[0].alpha_src_factor = PIPE_BLENDFACTOR_ONE;
      blend.rt[0].alpha_dst_factor = PIPE_BLENDFACTOR_ZERO;
   }

   blend_state = pctx->create_blend_state(pctx, &blend);
   if (!blend_state)
      goto done_view;
   pctx->bind_blend_state(pctx, blend_state);

   pctx->bind_depth_stencil_alpha_state(pctx, blit->dsa);
   pctx->bind_rasterizer_state(pctx, blit->rasterizer);
   /* The internal rasterizer is unscissored; the blit's own scissor request
    * is applied below and restored with the saved application state.
    */
   ctx->scissor_enabled = scissor_enable && scissor != NULL;
   pctx->bind_vertex_elements_state(pctx, blit->velems);
   pctx->set_vertex_buffers(pctx, 1, &vb);

   if (mipmap) {
      pctx->bind_vs_state(pctx, is_array ? blit->vs_tex : blit->vs_pos);
      pctx->bind_fs_state(pctx, blit->fs_mipmap[src->target]);
   } else {
      pctx->bind_vs_state(pctx, blit->vs_tex);
      pctx->bind_fs_state(pctx, affine ? blit->fs_nearest_2d :
                          resolve_fs ? resolve_fs : blit->fs_blit[src->target]);
   }

   viewport = (struct pipe_viewport_state){
      .scale = { dst_box->width / 2.0f, dst_box->height / 2.0f, 0.5f },
      .translate = { dst_box->x + dst_box->width / 2.0f,
                     dst_box->y + dst_box->height / 2.0f, 0.5f },
   };
   pctx->set_viewport_states(pctx, 0, 1, &viewport);

   if (scissor_enable && scissor) {
      scissor_state = *scissor;
      pctx->set_scissor_states(pctx, 0, 1, &scissor_state);
   } else {
      pctx->set_scissor_states(pctx, 0, 0, NULL);
   }

   /* A full-level overwrite without blending or scissor does not need the
    * previous tile contents, so skip the background load.
    */
   if (dst_box->x == 0 && dst_box->y == 0 &&
       dst_box->width == (int)fb.width && dst_box->height == (int)fb.height &&
       !alpha_blend && !scissor_enable && (mask & 0xf) == 0xf &&
       powervr_batch_ensure(ctx))
      powervr_batch_note_color(ctx->recording, BITFIELD_BIT(0),
                               BITFIELD_BIT(0));

   info.mode = MESA_PRIM_TRIANGLE_STRIP;
   info.instance_count = 1;
   draw.count = 4;

   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   ok = true;

   pctx->delete_blend_state(pctx, blend_state);

done_view:
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, NULL);
   pipe_sampler_view_reference(&view, NULL);

done:
   /* vbuf_res is borrowed from the upload manager, which keeps it alive; the
    * batch only needs its own reference so the GPU address stays valid until
    * the internal draw completes. vbuf_release was handed to us by
    * u_upload_alloc() and needs an owner.
    */
   if (ctx->recording) {
      if (vbuf_release)
         powervr_batch_add_resource(ctx->recording, vbuf_release);
      if (vbuf_res)
         powervr_batch_add_resource(ctx->recording, vbuf_res);
   }

   powervr_blit_restore_state(ctx, &saved);

   pipe_resource_reference(&vbuf_release, NULL);
   return ok;

done_no_vb:
   powervr_blit_restore_state(ctx, &saved);
   return false;
}

/* ---------------------------------------------------------------------- */
/* Gallium entry points                                                   */
/* ---------------------------------------------------------------------- */

bool
powervr_blit_gpu(struct pipe_context *pctx, const struct pipe_blit_info *info)
{
   if (!info->src.resource || !info->dst.resource)
      return false;

   return powervr_blit_render(pctx,
                             info->src.resource,
                             info->src.level,
                             &info->src.box,
                             info->src.format,
                             info->dst.resource,
                             info->dst.level,
                             &info->dst.box,
                             info->dst.format,
                             info->filter,
                             info->mask,
                             info->scissor_enable,
                             &info->scissor,
                             info->alpha_blend,
                             info->swizzle_enable,
                             info->swizzle,
                             false);
}

bool
powervr_generate_mipmap_gpu(struct pipe_context *pctx,
                            struct pipe_resource *pres,
                            enum pipe_format format,
                            unsigned base_level,
                            unsigned last_level,
                            unsigned first_layer,
                            unsigned last_layer)
{
   const unsigned layers = MIN2(last_layer - first_layer + 1,
                                MAX2(pres->array_size, 1));

   if (pres->target != PIPE_TEXTURE_2D &&
       pres->target != PIPE_TEXTURE_2D_ARRAY)
      return false;

   if (base_level >= last_level)
      return true;

   for (unsigned level = base_level + 1; level <= last_level; level++) {
      const unsigned src_level = level - 1;
      const unsigned sw = MAX2(u_minify(pres->width0, src_level), 1);
      const unsigned sh = MAX2(u_minify(pres->height0, src_level), 1);
      const unsigned dw = MAX2(u_minify(pres->width0, level), 1);
      const unsigned dh = MAX2(u_minify(pres->height0, level), 1);

      for (unsigned l = 0; l < layers; l++) {
         const unsigned layer = first_layer + l;
         const struct pipe_box src_box = {
            .width = sw,
            .height = sh,
            .depth = 1,
            .z = layer,
         };
         const struct pipe_box dst_box = {
            .width = dw,
            .height = dh,
            .depth = 1,
            .z = layer,
         };

         if (!powervr_blit_render(pctx, pres, src_level, &src_box, format,
                                 pres, level, &dst_box, format,
                                 PIPE_TEX_FILTER_NEAREST, PIPE_MASK_RGBA,
                                 false, NULL, false, false, NULL, true))
            return false;
      }
   }

   return true;
}
