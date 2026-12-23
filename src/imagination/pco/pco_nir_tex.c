/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_tex.c
 *
 * \brief PCO NIR texture/image/sampler lowering passes.
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_common.h"
#include "pco_internal.h"
#include "pco_usclib.h"
#include "pvr_iface.h"
#include "pvr_limits.h"
#include "util/macros.h"

/* pco_internal.h already pulled in pvr_packet_helpers.h with pvr_dev_addr_t
 * as the address type via rogue_hw_utils.h; match it for texstate.h. */
#define __pvr_address_type pvr_dev_addr_t
#include "csbgen/rogue/texstate.h"
#undef __pvr_address_type

#include <assert.h>
#include <stdbool.h>
#include <stdio.h>

struct state {
   pco_data *data;
   pco_ctx *ctx;
   pco_skip_tex_fixup_cb skip_fixup;
   void *fixup_cb_data;
   bool native_nonatomic_io;
};

static struct pco_tex_ref
tex_ref(unsigned set, unsigned binding, nir_def *element)
{
   nir_src src = nir_src_for_ssa(element);
   return (struct pco_tex_ref){
      .set = set,
      .binding = binding,
      .element = nir_src_is_const(src) ? nir_src_as_uint(src) : UINT_MAX,
   };
}

static bool
pco_ge8320_texel_buffer(const struct pvr_device_info *dev_info,
                       enum glsl_sampler_dim dim)
{
   return dim == GLSL_SAMPLER_DIM_BUF &&
          PVR_HAS_FEATURE(dev_info, sampler_integer_texel_buffer);
}

static inline nir_def *get_src_def(nir_tex_instr *tex,
                                   nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   return src_idx >= 0 ? tex->src[src_idx].src.ssa : NULL;
}

/**
 * \brief Lowers a basic texture query (no sampling required).
 *
 * \param[in] b NIR builder.
 * \param[in] tex NIR texture instruction.
 * \param[in] tex_state Texture state words.
 * \return True if progress was made.
 */
static bool lower_tex_query_basic(nir_builder *b,
                                  nir_tex_instr *tex,
                                  nir_def *tex_state,
                                  nir_def *tex_meta,
                                  pco_data *data)
{
   nir_def *new_def;

   b->cursor = nir_before_instr(&tex->instr);

   switch (tex->op) {
   case nir_texop_query_levels:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_levels(b, tex_state);
      break;

   case nir_texop_texture_samples:
      data->common.uses.usclib = true;
      new_def = usclib_tex_state_samples(b, tex_state);
      break;

   case nir_texop_txs: {
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(tex->def.num_components == 1);
         assert(!tex->is_array);

         new_def = nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         break;
      }

      nir_def *num_comps = nir_imm_int(b, tex->def.num_components);
      nir_def *dim = nir_imm_int(b, tex->sampler_dim);
      nir_def *is_array = nir_imm_bool(b, tex->is_array);
      nir_def *is_image = nir_imm_bool(b, false);
      nir_def *lod = get_src_def(tex, nir_tex_src_lod);
      if (!lod)
         lod = nir_imm_int(b, 0);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      new_def = nir_trim_vector(b, size_comps, tex->def.num_components);
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_def_rewrite_uses(&tex->def, new_def);
   return true;
}

static inline enum pco_dim to_pco_dim(enum glsl_sampler_dim dim)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_BUF:
      return PCO_DIM_1D;

   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      return PCO_DIM_2D;

   case GLSL_SAMPLER_DIM_3D:
   case GLSL_SAMPLER_DIM_CUBE:
      return PCO_DIM_3D;

   /* case GLSL_SAMPLER_DIM_RECT: */
   default:
      break;
   }

   UNREACHABLE("");
}

static nir_def *lower_tex_query_lod(nir_builder *b,
                                    nir_def *coords,
                                    nir_def *smp_coeffs,
                                    pco_smp_params *params,
                                    pco_data *data,
                                    pco_ctx *ctx)
{
   nir_def *lod_dval_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_POST_CLAMP);
   nir_def *lod_dval_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_LOD_DVAL_PRE_CLAMP);
   nir_def *tfrac_post_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_POST_CLAMP);
   nir_def *tfrac_pre_clamp =
      nir_channel(b, smp_coeffs, ROGUE_SMP_COEFF_TFRAC_PRE_CLAMP);

   /* Unpack. */
   lod_dval_post_clamp = nir_fmul_imm(b, lod_dval_post_clamp, 255.0f);
   lod_dval_pre_clamp = nir_fmul_imm(b, lod_dval_pre_clamp, 255.0f);

   tfrac_post_clamp = nir_fmul_imm(b, tfrac_post_clamp, 255.0f);
   tfrac_pre_clamp = nir_fmul_imm(b, tfrac_pre_clamp, 255.0f);

   /* Scale. */
   tfrac_post_clamp = nir_fdiv_imm(b, tfrac_post_clamp, 256.0f);
   tfrac_pre_clamp = nir_fdiv_imm(b, tfrac_pre_clamp, 256.0f);

   if (PVR_HAS_QUIRK(ctx->dev_info, 74056)) {
      lod_dval_post_clamp =
         usclib_tex_lod_dval_post_clamp_resource_to_view_space(
            b,
            params->tex_state,
            params->smp_state,
            lod_dval_post_clamp);

      data->common.uses.usclib = true;
   }

   /* Calculate coord deltas. */
   nir_def *coord_deltas = nir_imm_int(b, 0);
   for (unsigned c = 0; c < coords->num_components; ++c) {
      nir_def *coord = nir_channel(b, coords, c);
      coord_deltas = nir_fadd(b,
                              coord_deltas,
                              nir_fadd(b,
                                       nir_fabs(b, nir_ddx(b, coord)),
                                       nir_fabs(b, nir_ddy(b, coord))));
   }

   nir_def *lod_comps[2] = {
      [0] = nir_fadd(b, lod_dval_post_clamp, tfrac_post_clamp),
      [1] = nir_fadd(
         b,
         nir_fadd_imm(b, tfrac_pre_clamp, -128.0f),
         nir_fcsel(b, coord_deltas, lod_dval_pre_clamp, nir_imm_float(b, 0.0f))),
   };

   return nir_vec(b, lod_comps, ARRAY_SIZE(lod_comps));
}

static inline unsigned process_coords(nir_builder *b,
                                      bool is_array,
                                      bool coords_are_float,
                                      nir_def *coords,
                                      nir_def **float_coords,
                                      nir_def **int_coords,
                                      nir_def **float_array_index,
                                      nir_def **int_array_index)
{
   unsigned num_comps = coords->num_components;

   *float_coords = coords_are_float ? coords : nir_i2f32(b, coords);
   *int_coords = !coords_are_float ? coords : nir_f2i32(b, coords);
   *float_array_index = NULL;
   *int_array_index = NULL;

   if (!is_array)
      return num_comps;

   *float_array_index = nir_channel(b, *float_coords, num_comps - 1);
   *int_array_index = coords_are_float
                         ? nir_f2i32_rtne(b, *float_array_index)
                         : nir_channel(b, *int_coords, num_comps - 1);

   *float_coords = nir_trim_vector(b, *float_coords, num_comps - 1);
   *int_coords = nir_trim_vector(b, *int_coords, num_comps - 1);

   return num_comps - 1;
}

static inline bool tex_src_is_float(nir_tex_instr *tex,
                                    nir_tex_src_type src_type)
{
   int src_idx = nir_tex_instr_src_index(tex, src_type);
   assert(src_idx >= 0);
   return nir_tex_instr_src_type(tex, src_idx) == nir_type_float;
}

nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params)
{
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   pco_smp_flags smp_flags = {
      .dim = to_pco_dim(params->sampler_dim),
      .fcnorm = nir_alu_type_get_base_type(params->dest_type) == nir_type_float,
      .nncoords = params->nncoords,
      .lod_mode = PCO_LOD_MODE_NORMAL,
      .integer = params->int_mode,
   };

   /* Emit coords (excluding array component if present). */
   for (unsigned c = 0; c < params->coords->num_components; ++c)
      comps[count++] = nir_channel(b, params->coords, c);

   /* Emit projector (if present). */
   if (params->proj) {
      comps[count++] = params->proj;
      smp_flags.proj = true;
   }

   /* Emit hardware array component (if present). */
   if (params->array_index) {
      comps[count++] = params->array_index;
      smp_flags.array = true;
   }

   /* Emit LOD (if present). */
   bool lod_present = false;
   assert(!!params->lod_ddx == !!params->lod_ddy);
   assert((!!params->lod_bias + !!params->lod_replace + !!params->lod_ddx) < 2);
   if (params->lod_bias) {
      lod_present = true;
      comps[count++] = params->lod_bias;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
   } else if (params->lod_replace) {
      lod_present = true;
      comps[count++] = params->lod_replace;

      smp_flags.pplod = true;
      smp_flags.lod_mode = PCO_LOD_MODE_REPLACE;
   } else if (params->lod_ddx) {
      lod_present = true;

      for (unsigned c = 0; c < params->lod_ddx->num_components; ++c) {
         comps[count++] = nir_channel(b, params->lod_ddx, c);
         comps[count++] = nir_channel(b, params->lod_ddy, c);
      }

      smp_flags.lod_mode = PCO_LOD_MODE_GRADIENTS;
   }

   /* Emit address override (if present). */
   assert(!!params->addr_lo == !!params->addr_hi);
   if (params->addr_lo) {
      /* Set a per-pixel lod bias of 0 if none has been set yet. */
      if (!lod_present) {
         comps[count++] = nir_imm_int(b, 0);
         smp_flags.pplod = true;
         smp_flags.lod_mode = PCO_LOD_MODE_BIAS;
         lod_present = true;
      }

      comps[count++] = params->addr_lo;
      comps[count++] = params->addr_hi;

      smp_flags.tao = true;
   }

   /* Emit lookup options (if present). */
   if (params->offset || params->ms_index) {
      nir_def *lookup = nir_imm_int(b, 0);

      if (params->offset) {
         const unsigned packed_offset_start[] = { ROGUE_SMP_LOOKUP_U_OFF_START,
                                                  ROGUE_SMP_LOOKUP_V_OFF_START,
                                                  ROGUE_SMP_LOOKUP_W_OFF_START };
         const unsigned packed_offset_size[] = { ROGUE_SMP_LOOKUP_U_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_V_OFF_BITS,
                                                 ROGUE_SMP_LOOKUP_W_OFF_BITS };

         for (unsigned c = 0; c < params->offset->num_components; ++c) {
            lookup = nir_bitfield_insert(b,
                                         lookup,
                                         nir_channel(b, params->offset, c),
                                         nir_imm_int(b, packed_offset_start[c]),
                                         nir_imm_int(b, packed_offset_size[c]));
         }

         smp_flags.soo = true;
      }

      if (params->ms_index) {
         lookup =
            nir_bitfield_insert(b,
                                lookup,
                                params->ms_index,
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_START),
                                nir_imm_int(b, ROGUE_SMP_LOOKUP_MS_NUM_BITS));

         smp_flags.sno = true;
      }

      comps[count++] = lookup;
   }

   /* Emit write data (if present). */
   if (params->write_data) {
      for (unsigned c = 0; c < params->write_data->num_components; ++c)
         comps[count++] = nir_channel(b, params->write_data, c);

      smp_flags.wrt = true;
   }

   /* Pad out the rest of the data words. */
   assert(count <= NIR_MAX_VEC_COMPONENTS);

   nir_def *undef = nir_undef(b, 1, 32);
   for (unsigned c = count; c < ARRAY_SIZE(comps); ++c)
      comps[c] = undef;

   nir_def *smp_data = nir_vec(b, comps, ARRAY_SIZE(comps));

   if (params->sample_coeffs) {
      assert(!params->sample_raw);
      assert(!params->sample_components);
      assert(!params->write_data);

      nir_def *def = nir_smp_coeffs_pco(b,
                                        smp_data,
                                        params->tex_state,
                                        params->smp_state,
                                        .smp_flags_pco = smp_flags._,
                                        .range = count);

      return nir_def_as_intrinsic(def);
   }

   if (params->sample_raw) {
      assert(!params->sample_coeffs);
      assert(params->sample_components >= 1 && params->sample_components <= 4);
      assert(!params->write_data);

      nir_def *def = nir_smp_raw_pco(b,
                                     smp_data,
                                     params->tex_state,
                                     params->smp_state,
                                     .smp_flags_pco = smp_flags._,
                                     .range = count,
                                     .enabled_channels = params->sample_components);

      return nir_def_as_intrinsic(def);
   }

   if (params->write_data) {
      assert(!params->sample_coeffs);
      assert(!params->sample_raw);
      assert(!params->sample_components);

      return nir_smp_write_pco(b,
                               smp_data,
                               params->tex_state,
                               params->smp_state,
                               .smp_flags_pco = smp_flags._,
                               .range = count);
   }

   assert(!params->sample_coeffs);
   assert(!params->sample_raw);
   assert(!params->write_data);

   if (!params->sample_components)
      params->sample_components = 4;

   nir_def *def = nir_smp_pco(b,
                              params->sample_components,
                              smp_data,
                              params->tex_state,
                              params->smp_state,
                              .smp_flags_pco = smp_flags._,
                              .range = count);

   return nir_def_as_intrinsic(def);
}

/* ROGUE_TEXSTATE_SAMPLER_WORD0 fields in the high dword of word 0. */
enum ge8320_smp_shift {
   GE8320_SMP_ANISOCTL = 33 - 32,
   GE8320_SMP_MAGFILTER = 36 - 32,
   GE8320_SMP_MINFILTER = 38 - 32,
   GE8320_SMP_MIPFILTER = 40 - 32,
   GE8320_SMP_ADDRMODE_U = 41 - 32,
   GE8320_SMP_ADDRMODE_V = 44 - 32,
   GE8320_SMP_NON_NORMALIZED = 49 - 32,
};

/* SAMPLER_WORD0 is the first pair of dwords in the sampler state, so every
 * hardware field below bit 32 is read from the high dword.
 */
static nir_def *
ge8320_smp_field(nir_builder *b, nir_def *smp_state, unsigned shift,
                 unsigned bits)
{
   return nir_ubitfield_extract_imm(b, nir_channel(b, smp_state, 1), shift,
                                    bits);
}

static nir_def *
ge8320_smp_hi_normalized(nir_builder *b, nir_def *smp_hi)
{
   return nir_ieq_imm(b, nir_ubitfield_extract_imm(
                            b, smp_hi, GE8320_SMP_NON_NORMALIZED, 1), 0);
}

static nir_def *
ge8320_smp_normalized(nir_builder *b, nir_def *smp_state)
{
   return ge8320_smp_hi_normalized(b, nir_channel(b, smp_state, 1));
}

/* ROGUE_TEXSTATE_IMAGE_WORD0.texformat is 7 bits spanning bits 27..33. */
static nir_def *
ge8320_tex_format(nir_builder *b, nir_def *tex_state)
{
   nir_def *word0 = nir_channel(b, tex_state, 0);
   nir_def *word1 = nir_channel(b, tex_state, 1);

   return nir_ior(b, nir_ushr_imm(b, word0, 27),
                  nir_ishl_imm(b, nir_iand_imm(b, word1, 0x3), 5));
}

static nir_def *
ge8320_mip_count(nir_builder *b, nir_def *tex_state)
{
   nir_def *word0 = nir_channel(b, tex_state, 0);
   nir_def *word2 = nir_channel(b, tex_state, 2);
   nir_def *word3 = nir_channel(b, tex_state, 3);
   nir_def *textype = nir_iand_imm(b, word0, 0x7);
   /* ROGUE_TEXSTATE_IMAGE_WORD1.num_mip_levels is at bits 0..3, while the
    * linear ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 field is at bits 60..63. */
   nir_def *mipcnt_twiddled = nir_iand_imm(b, word2, 0xf);
   nir_def *mipcnt_stride = nir_ubitfield_extract_imm(b, word3, 28, 4);

   return nir_bcsel(
      b, nir_ieq_imm(b, textype, ROGUE_TEXSTATE_TEXTYPE_STRIDE),
      mipcnt_stride, mipcnt_twiddled);
}

static nir_def *
ge8320_max_lod(nir_builder *b, nir_def *smp_state)
{
   nir_def *word0 = nir_channel(b, smp_state, 0);
   nir_def *word1 = nir_channel(b, smp_state, 1);

   /* ROGUE_TEXSTATE_SAMPLER_WORD0.maxlod spans bits 23..32 (4.6 fixed). */
   return nir_ior(b, nir_ushr_imm(b, word0, 23),
                  nir_ishl_imm(b, nir_iand_imm(b, word1, 0x1), 9));
}

/* The mirrored-repeat footprint order is reversed only on NPOT axes using
 * ROGUE_TEXSTATE_ADDRMODE_FLIP. */
static nir_def *
ge8320_npot_mirrored_axis(nir_builder *b, nir_def *addr_mode, nir_def *extent)
{
   nir_def *npot = nir_ine_imm(
      b, nir_iand(b, extent, nir_iadd_imm(b, extent, -1)), 0);
   nir_def *flip =
      nir_ieq_imm(b, addr_mode, ROGUE_TEXSTATE_ADDRMODE_FLIP);

   return nir_iand(b, flip, npot);
}

static nir_def *
ge8320_tex_size_2d(nir_builder *b, nir_def *tex_state, nir_def *lod)
{
   return usclib_tex_state_size(b, tex_state, nir_imm_int(b, 2),
                                nir_imm_int(b, GLSL_SAMPLER_DIM_2D),
                                nir_imm_bool(b, false),
                                nir_imm_bool(b, false), lod);
}

static const enum ge8320_smp_shift ge8320_addr_shift[2] = {
   GE8320_SMP_ADDRMODE_U, GE8320_SMP_ADDRMODE_V,
};

static nir_def *
ge8320_odd_norm_period(nir_builder *b, nir_def *coord)
{
   return nir_ine_imm(b, nir_iand_imm(b, nir_f2i32(b, nir_ffloor(b, coord)), 1), 0);
}

static void
adjust_ge8320_gather(nir_builder *b,
                     pco_smp_params *params,
                     pco_data *data,
                     nir_def *swap[2])
{
   /* SAMPLER_WORD0 high dword: U/V address mode and unnormalized flag.
    * The sampler encoding for MIRRORED_REPEAT is ADDRMODE_FLIP.
    */
   nir_def *sampler_hi = nir_channel(b, params->smp_state, 1);
   nir_def *normalized = ge8320_smp_hi_normalized(b, sampler_hi);
   nir_def *size = usclib_tex_state_size(b, params->tex_state,
                                        nir_imm_int(b, 2),
                                        nir_imm_int(b, params->sampler_dim),
                                        nir_imm_bool(b, false),
                                        nir_imm_bool(b, false),
                                        nir_imm_int(b, 0));
   data->common.uses.usclib = true;

   for (unsigned axis = 0; axis < 2; axis++) {
      nir_def *mode = nir_ubitfield_extract_imm(b, sampler_hi,
                                                ge8320_addr_shift[axis], 3);
      nir_def *extent = nir_channel(b, size, axis);
      nir_def *adjust = nir_iand(
         b, normalized, ge8320_npot_mirrored_axis(b, mode, extent));
      nir_def *coord = nir_channel(b, params->coords, axis);

      /* On affected axes the TPU applies lookup offsets after reflection.
       * Shift the coordinate before reflection and send zero for that offset.
       * Keep the original hardware offset on every other axis.
       */
      if (params->offset && axis < params->offset->num_components) {
         nir_def *offset = nir_channel(b, params->offset, axis);
         nir_def *delta = nir_fdiv(b, nir_i2f32(b, offset),
                                    nir_u2f32(b, extent));
         coord = nir_bcsel(b, adjust, nir_fadd(b, coord, delta), coord);
         params->coords = nir_vector_insert_imm(b, params->coords, coord, axis);
         offset = nir_bcsel(b, adjust, nir_imm_int(b, 0), offset);
         params->offset = nir_vector_insert_imm(b, params->offset, offset, axis);
      }

      /* The raw footprint is reversed along the affected axis in odd periods. */
      swap[axis] = nir_iand(b, adjust, ge8320_odd_norm_period(b, coord));
   }
}

static nir_def *
ge8320_swizzle_selector(nir_builder *b, nir_def *word0, unsigned component)
{
   const unsigned shifts[4] = { 14, 11, 8, 5 };
   return nir_ubitfield_extract_imm(b, word0, shifts[component], 3);
}

static nir_def *
ge8320_swizzle(nir_builder *b, nir_def *selector, nir_def *const *values,
               unsigned num_channels, nir_def *fallback)
{
   for (unsigned i = 0; i < num_channels; i++)
      fallback = nir_bcsel(b, nir_ieq_imm(b, selector, i), values[i], fallback);
   return fallback;
}

static nir_def *
ge8320_texel_coord(nir_builder *b, nir_def *coord, nir_def *extent,
                   nir_def *normalized)
{
   nir_def *scale = nir_bcsel(b, normalized, nir_u2f32(b, extent),
                              nir_imm_float(b, 1.0f));
   return nir_fmul(b, coord, scale);
}

static nir_def *
ge8320_half_texel_pos(nir_builder *b, nir_def *texel)
{
   return nir_fadd_imm(b, texel, -0.5f);
}

static nir_def *
ge8320_in_bounds(nir_builder *b, nir_def *i, nir_def *extent)
{
   return nir_iand(b, nir_ige_imm(b, i, 0), nir_ilt(b, i, extent));
}

static nir_def *
ge8320_outside_border(nir_builder *b, nir_def *is_border, nir_def *i, nir_def *extent)
{
   return nir_iand(b, is_border,
                  nir_ior(b, nir_ilt_imm(b, i, 0), nir_ige(b, i, extent)));
}

static void
ge8320_border_channels(nir_builder *b, nir_def *rgb, nir_def **channels)
{
   for (unsigned c = 0; c < 3; c++)
      channels[c] = nir_channel(b, rgb, c);
}

static nir_def *
ge8320_gather_border(nir_builder *b, nir_def *result, nir_tex_instr *tex,
                     nir_def *coords, nir_def *offset, nir_def *tex_state,
                     nir_def *smp_state, nir_def *flags, nir_def *rgb,
                     pco_data *data)
{
   nir_def *size = ge8320_tex_size_2d(b, tex_state, nir_imm_int(b, 0));
   nir_def *normalized = ge8320_smp_normalized(b, smp_state);
   nir_def *word0 = nir_channel(b, tex_state, 0);
   nir_def *format = ge8320_tex_format(b, tex_state);
   nir_def *alpha = nir_u2f32(b, nir_ubitfield_extract_imm(
      b, flags, PCO_SAMPLER_BORDER_ALPHA_SHIFT, 8));
   alpha = nir_fmul_imm(b, alpha, 1.0f / 255.0f);
   alpha = nir_bcsel(b, nir_ieq_imm(b, format,
      ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_PUNCHTHROUGHA),
      nir_bcsel(b, nir_fge_imm(b, alpha, 0.5f), nir_imm_float(b, 1.0f),
                nir_imm_float(b, 0.0f)), alpha);
   nir_def *values[4] = { [3] = alpha };
   ge8320_border_channels(b, rgb, values);
   nir_def *swiz = ge8320_swizzle_selector(b, word0, tex->component);
   nir_def *fallback = nir_bcsel(b,
      nir_ieq_imm(b, swiz, ROGUE_TEXSTATE_SWIZ_SRC_ONE),
      nir_imm_float(b, 1.0f), nir_imm_float(b, 0.0f));
   nir_def *border = ge8320_swizzle(b, swiz, values, ARRAY_SIZE(values), fallback);

   nir_def *base[2], *extent[2], *is_border[2];
   for (unsigned axis = 0; axis < 2; axis++) {
      extent[axis] = nir_channel(b, size, axis);
      nir_def *coord = ge8320_texel_coord(b, nir_channel(b, coords, axis),
                                          extent[axis], normalized);
      nir_def *pos = ge8320_half_texel_pos(b, coord);
      base[axis] = nir_f2i32(b, nir_ffloor(b, pos));
      if (offset && axis < offset->num_components)
         base[axis] = nir_iadd(b, base[axis], nir_channel(b, offset, axis));
      nir_def *mode = ge8320_smp_field(b, smp_state, ge8320_addr_shift[axis], 3);
      is_border[axis] = nir_ieq_imm(b, mode, ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER);
   }
   static const unsigned offsets[4][2] = { {0, 1}, {1, 1}, {1, 0}, {0, 0} };
   nir_def *lanes[4];
   for (unsigned i = 0; i < 4; i++) {
      nir_def *u = nir_iadd_imm(b, base[0], offsets[i][0]);
      nir_def *v = nir_iadd_imm(b, base[1], offsets[i][1]);
      nir_def *bad_u = ge8320_outside_border(b, is_border[0], u, extent[0]);
      nir_def *bad_v = ge8320_outside_border(b, is_border[1], v, extent[1]);
      lanes[i] = nir_bcsel(b, nir_ior(b, bad_u, bad_v), border,
                           nir_channel(b, result, i));
   }
   data->common.uses.usclib = true;
   return nir_vec(b, lanes, 4);
}

static nir_def *
lower_tex_gather(nir_builder *b,
                 nir_tex_instr *tex,
                 nir_def *raw_data,
                 nir_def *swap[2])
{
   assert(!nir_tex_instr_has_explicit_tg4_offsets(tex));

#define TG4_SEL(sample) (((sample) * (tex->component + 1)) + tex->component)
   unsigned swiz[] = { TG4_SEL(2), TG4_SEL(3), TG4_SEL(1), TG4_SEL(0) };
#undef TG4_SEL

   nir_def *result = nir_swizzle(b, raw_data, swiz, ARRAY_SIZE(swiz));
   if (swap[0]) {
      nir_def *flipped_u = nir_swizzle(b, result, (unsigned[]){ 1, 0, 3, 2 }, 4);
      result = nir_bcsel(b, swap[0], flipped_u, result);
      nir_def *flipped_v = nir_swizzle(b, result, (unsigned[]){ 3, 2, 1, 0 }, 4);
      result = nir_bcsel(b, swap[1], flipped_v, result);
   }
   return result;
}

static inline nir_def *
meta_has(nir_builder *b, nir_def *meta, unsigned bit)
{
   return nir_ine_imm(b, nir_iand_imm(b, meta, bit), 0);
}

static nir_def *
ge8320_any_workaround_cond(nir_builder *b, nir_def *img, nir_def *smp_meta)
{
   return meta_has(b, nir_iand(b, img, smp_meta), PCO_GE8320_TEX_FIXUP);
}

/* GE8320 SNORM filtered-lookup reconstruction: raw-tap mode returns exact
 * point-converted texels, so the scoped case below reconstructs the bilinear
 * result from four tap-major raw taps.  REPEAT/CLAMP_TO_EDGE wrap exactly;
 * MIRRORED_REPEAT exchanges the odd-period NPOT taps (see adjust_ge8320_gather).
 * CLAMP_TO_BORDER and MIRROR_CLAMP_TO_EDGE stay on the native path.  The native
 * lookup stays outside the divergent branch so implicit derivatives are safe.
 *
 * The format/filter/address/mip eligibility is precomputed in the image and
 * sampler metadata words so the common path only tests two cached flags.
 */
static nir_def *
ge8320_snorm_raw_cond(nir_builder *b, nir_def *img, nir_def *smp_meta)
{
   /* Normalized linear images have a different raw-tap footprint. */
   nir_def *textype_ok = nir_ior(
      b, meta_has(b, img, PCO_IMAGE_PCK_TEXTYPE_2D),
      nir_iand(b, meta_has(b, img, PCO_IMAGE_PCK_TEXTYPE_STRIDE),
                  nir_inot(b, meta_has(b, smp_meta, PCO_SAMPLER_NORMALIZED))));
   nir_def *cond = meta_has(b, img, PCO_IMAGE_PCK_SNORM_FORMAT);

   cond = nir_iand(b, cond, meta_has(b, img, PCO_IMAGE_PCK_SMPCNT_ZERO));
   cond = nir_iand(b, cond, meta_has(b, img, PCO_IMAGE_PCK_SINGLE_MIP));
   cond = nir_iand(b, cond, meta_has(b, img, PCO_IMAGE_PCK_NO_BORDER));
   cond = nir_iand(b, cond, textype_ok);
   cond = nir_iand(b, cond, meta_has(b, smp_meta, PCO_SAMPLER_SNORM_RAW_FILTER));

   return cond;
}

/* The mirrored-repeat footprint order is reversed in odd mirrored periods on
 * NPOT sizes only.  The TPU works in normalized coordinates, so the period
 * parity is the integer part of the normalized coordinate. */
static nir_def *
ge8320_mirror_swap(nir_builder *b, nir_def *coord, nir_def *extent,
                   nir_def *smp_state, enum ge8320_smp_shift addr_shift)
{
   nir_def *mirrored = ge8320_npot_mirrored_axis(
      b, ge8320_smp_field(b, smp_state, addr_shift, 3), extent);
   return nir_iand(b, mirrored, ge8320_odd_norm_period(b, coord));
}

static nir_def *
ge8320_fraction(nir_builder *b, nir_def *coord, nir_def *extent,
                nir_def *normalized)
{
   return nir_ffract(b, ge8320_half_texel_pos(b,
      ge8320_texel_coord(b, coord, extent, normalized)));
}

static nir_def *
ge8320_mix(nir_builder *b, nir_def *a, nir_def *c, nir_def *fraction)
{
   return nir_fadd(b, a, nir_fmul(b, nir_fsub(b, c, a), fraction));
}

static void
ge8320_swap(nir_builder *b, nir_def *swap, nir_def **a, nir_def **c)
{
   nir_def *new_a = nir_bcsel(b, swap, *c, *a);

   *c = nir_bcsel(b, swap, *a, *c);
   *a = new_a;
}

static nir_def *
ge8320_lower_snorm_raw(nir_builder *b, pco_smp_params *params, nir_def *coords,
                       pco_data *data, nir_def *tex_state, nir_def *smp_state,
                       enum gl_access_qualifier access)
{
   nir_def *size = ge8320_tex_size_2d(b, tex_state, nir_imm_int(b, 0));
   nir_def *normalized = ge8320_smp_normalized(b, smp_state);
   nir_def *frac[2], *swap[2], *comps[4];
   for (unsigned a = 0; a < 2; a++)
      frac[a] = ge8320_fraction(b, nir_channel(b, coords, a),
                                nir_channel(b, size, a), normalized);
   for (unsigned a = 0; a < 2; a++)
      swap[a] = ge8320_mirror_swap(b, nir_channel(b, coords, a),
                                  nir_channel(b, size, a), smp_state,
                                  ge8320_addr_shift[a]);

   data->common.uses.usclib = true;

   pco_smp_params raw_params = *params;
   raw_params.sample_raw = true;
   raw_params.sample_coeffs = false;
   raw_params.sample_components = 4;
   raw_params.write_data = false;
   raw_params.lod_bias = NULL;
   raw_params.lod_ddx = NULL;
   raw_params.lod_ddy = NULL;
   raw_params.lod_replace = nir_imm_int(b, 0);
   raw_params.coords = coords;
   raw_params.sampler_dim = GLSL_SAMPLER_DIM_2D;

   nir_intrinsic_instr *raw = pco_emit_nir_smp(b, &raw_params);
   nir_intrinsic_set_access(raw, access);

   for (unsigned c = 0; c < 4; c++) {
      nir_def *t00 = nir_channel(b, &raw->def, 0 + c);
      nir_def *t10 = nir_channel(b, &raw->def, 4 + c);
      nir_def *t01 = nir_channel(b, &raw->def, 8 + c);
      nir_def *t11 = nir_channel(b, &raw->def, 12 + c);

      ge8320_swap(b, swap[0], &t00, &t10);
      ge8320_swap(b, swap[0], &t01, &t11);
      nir_def *top = ge8320_mix(b, t00, t10, frac[0]);
      nir_def *bottom = ge8320_mix(b, t01, t11, frac[0]);

      ge8320_swap(b, swap[1], &top, &bottom);
      comps[c] = ge8320_mix(b, top, bottom, frac[1]);
   }

   return nir_vec(b, comps, ARRAY_SIZE(comps));
}

/* GE8320 ETC2 RGB8A1 punchthrough custom border: the driver passes clamped
 * linear RGB bits in PCO_SAMPLER_META_BORDER_R/G/B; estimate the out-of-bounds
 * tap weight and add the missing swizzled RGB contribution after the sample.
 */
static nir_def *
ge8320_punchthrough_border_cond(nir_builder *b, nir_def *img,
                                nir_def *smp_meta, bool has_explicit_lod)
{
   nir_def *single_mip = meta_has(b, img, PCO_IMAGE_PCK_SINGLE_MIP);
   nir_def *cond = nir_iand(b,
      meta_has(b, img, PCO_IMAGE_PCK_ETC2_RGB8A1),
      meta_has(b, smp_meta, PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK));

   cond = nir_iand(b, cond,
      nir_ior(b, meta_has(b, smp_meta, PCO_SAMPLER_MIPFILTER_POINT), single_mip));
   if (!has_explicit_lod)
      cond = nir_iand(b, cond,
         nir_ior(b, single_mip,
                 meta_has(b, smp_meta, PCO_SAMPLER_MAXLOD_LT_HALF)));

   return cond;
}

static nir_def *
ge8320_border_axis_weight(nir_builder *b, nir_def *coord, nir_def *extent,
                          nir_def *normalized, nir_def *addr_mode,
                          nir_def *filter_linear)
{
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *s = ge8320_texel_coord(b, coord, extent, normalized);
   nir_def *is_border =
      nir_ieq_imm(b, addr_mode, ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER);

   /* Nearest: tap index floor(s), in bounds when 0 <= i < extent. */
   nir_def *ni = nir_f2i32(b, nir_ffloor(b, s));
   nir_def *ni_in = ge8320_in_bounds(b, ni, extent);
   nir_def *w_nearest =
      nir_bcsel(b, is_border, nir_bcsel(b, ni_in, one, zero), one);

   /* Linear: x = s - 0.5, taps floor(x) and floor(x) + 1. */
   nir_def *x = ge8320_half_texel_pos(b, s);
   nir_def *xfloor = nir_ffloor(b, x);
   nir_def *frac = nir_ffract(b, x);
   nir_def *i0 = nir_f2i32(b, xfloor);
   nir_def *i1 = nir_iadd_imm(b, i0, 1);
   nir_def *w0 = nir_fsub(b, one, frac);
   nir_def *i0_in = ge8320_in_bounds(b, i0, extent);
   nir_def *i1_in = ge8320_in_bounds(b, i1, extent);
   nir_def *w_linear = nir_fadd(b, nir_bcsel(b, i0_in, w0, zero),
                                  nir_bcsel(b, i1_in, frac, zero));
   w_linear = nir_bcsel(b, is_border, w_linear, one);

   return nir_bcsel(b, filter_linear, w_linear, w_nearest);
}

static nir_def *
ge8320_lower_punchthrough_border(nir_builder *b, nir_def *result,
                                 const pco_smp_params *params,
                                 nir_def *coords,
                                 nir_def *tex_state, nir_def *smp_state,
                                 nir_def *meta, pco_data *data)
{
   nir_def *word0 = nir_channel(b, tex_state, 0);
   nir_def *smp_word0 = nir_channel(b, smp_state, 0);
   nir_def *one = nir_imm_float(b, 1.0f);
   nir_def *zero = nir_imm_float(b, 0.0f);
   nir_def *normalized = ge8320_smp_normalized(b, smp_state);
   nir_def *mode[2];
   for (unsigned a = 0; a < 2; a++)
      mode[a] = ge8320_smp_field(b, smp_state, ge8320_addr_shift[a], 3);
   nir_def *magfilter =
      ge8320_smp_field(b, smp_state, GE8320_SMP_MAGFILTER, 2);
   nir_def *filter_linear =
      nir_ieq_imm(b, magfilter, ROGUE_TEXSTATE_FILTER_LINEAR);
   nir_def *lod_int;

   if (params->lod_replace) {
      /* ROGUE_TEXSTATE_SAMPLER_WORD0.minlod spans bits 13..22. */
      nir_def *minlod_i = nir_ubitfield_extract_imm(b, smp_word0, 13, 10);
      nir_def *maxlod_i = ge8320_max_lod(b, smp_state);
      nir_def *minlod_f = nir_fmul_imm(b, nir_u2f32(b, minlod_i),
                                       1.0f / 64.0f);
      nir_def *maxlod_f = nir_fmul_imm(b, nir_u2f32(b, maxlod_i),
                                       1.0f / 64.0f);
      nir_def *lod = nir_fmax(b, params->lod_replace, zero);
      nir_def *mipcnt = ge8320_mip_count(b, tex_state);
      nir_def *max_mip = nir_imax(b, nir_iadd_imm(b, mipcnt, -1),
                                  nir_imm_int(b, 0));

      lod = nir_fmin(b, nir_fmax(b, lod, minlod_f), maxlod_f);
      lod_int = nir_f2i32(b, nir_ffloor(b, nir_fmax(b, lod, zero)));
      lod_int = nir_iclamp(b, lod_int, nir_imm_int(b, 0), max_mip);
   } else {
      lod_int = nir_imm_int(b, 0);
   }

   nir_def *size = ge8320_tex_size_2d(b, tex_state, lod_int);
   nir_def *extent[2] = { nir_channel(b, size, 0), nir_channel(b, size, 1) };
   nir_def *w[2];
   data->common.uses.usclib = true;
   for (unsigned a = 0; a < 2; a++)
      w[a] = ge8320_border_axis_weight(b, nir_channel(b, coords, a), extent[a],
                                       normalized, mode[a], filter_linear);
   nir_def *w_oob = nir_fsub(b, one, nir_fmul(b, w[0], w[1]));

   /* Apply IMAGE_WORD0.swiz0..3 to the custom border RGB.  The swizzle input
    * alpha is the hardware-decoded transparent border alpha (0).  A constant
    * SRC_ONE output is already 1 in the native sample and therefore needs no
    * additive correction, so only SRCCHAN_0..2 contribute a delta. */
   nir_def *meta_comps[3];
   ge8320_border_channels(b, meta, meta_comps);
   nir_def *border_comps[4];

   for (unsigned c = 0; c < 4; c++) {
      nir_def *sel = ge8320_swizzle_selector(b, word0, c);
      border_comps[c] = ge8320_swizzle(b, sel, meta_comps,
                                       ARRAY_SIZE(meta_comps), zero);
   }

   unsigned num_comps = result->num_components;
   nir_def *result_comps[4];

   assert(num_comps >= 1 && num_comps <= 4);
   for (unsigned c = 0; c < num_comps; c++) {
      nir_def *orig = nir_channel(b, result, c);
      nir_def *add = nir_fmul(b, w_oob, border_comps[c]);

      result_comps[c] = nir_fadd(b, orig, add);
   }

   if (num_comps == 1)
      return result_comps[0];

   return nir_vec(b, result_comps, num_comps);
}

/* ROGUE_TEXSTATE_SAMPLER_WORD1.cemedge_dontfilter, i.e. bit 63 of the sampler
 * descriptor (bit 31 of the high dword of word 1). */
static nir_def *
ge8320_smp_nonseamless_cube(nir_builder *b, nir_def *smp_state)
{
   return nir_ine_imm(
      b, nir_ubitfield_extract_imm(b, nir_channel(b, smp_state, 3), 31, 1), 0);
}

struct ge8320_cube_axes {
   nir_def *sc, *tc, *ma;
};

struct ge8320_cube_projection {
   nir_def *face;
   struct ge8320_cube_axes axes;
   nir_def *s, *t;
};

static nir_def *
ge8320_face_value(nir_builder *b, nir_def *face, nir_def *const values[6])
{
   nir_def *result = values[5];

   for (int u = 4; u >= 0; u--)
      result = nir_bcsel(b, nir_ieq_imm(b, face, u), values[u], result);

   return result;
}

/* Project a coordinate or derivative onto a chosen face using the shared
 * face-axis table (+X, -X, +Y, -Y, +Z, -Z). */
static struct ge8320_cube_axes
ge8320_cube_axes(nir_builder *b, nir_def *face, nir_def *coords)
{
   nir_def *x = nir_channel(b, coords, 0), *y = nir_channel(b, coords, 1);
   nir_def *z = nir_channel(b, coords, 2);
   nir_def *nx = nir_fneg(b, x), *ny = nir_fneg(b, y), *nz = nir_fneg(b, z);
   nir_def *const sc[] = { nz, z, x, x, x, nx };
   nir_def *const tc[] = { ny, ny, z, nz, ny, ny };
   nir_def *const ma[] = { x, nx, y, ny, z, nz };

   return (struct ge8320_cube_axes){
      .sc = ge8320_face_value(b, face, sc),
      .tc = ge8320_face_value(b, face, tc),
      .ma = ge8320_face_value(b, face, ma),
   };
}

/* Vulkan layer order: +X, -X, +Y, -Y, +Z, -Z. */
static nir_def *
ge8320_axis_face(nir_builder *b, nir_def *coord, unsigned axis)
{
   return nir_bcsel(b, nir_fge(b, coord, nir_imm_float(b, 0.0f)),
                    nir_imm_int(b, 2 * axis), nir_imm_int(b, 2 * axis + 1));
}

static nir_def *
ge8320_cube_uv(nir_builder *b, nir_def *c, nir_def *ma)
{
   return nir_fmul_imm(b, nir_fadd_imm(b, nir_fdiv(b, c, ma), 1.0f), 0.5f);
}

/* Select strict majors first. At tied maxima pick X for X/Y, Z for X/Z,
 * Y for Y/Z, and X for a three-way tie. Retain the ordered comparisons and
 * explicit tie tests, including their behavior on NaNs and signed zeros.
 */
static struct ge8320_cube_projection
ge8320_cube_project(nir_builder *b, nir_def *coords)
{
   nir_def *x = nir_channel(b, coords, 0);
   nir_def *y = nir_channel(b, coords, 1);
   nir_def *z = nir_channel(b, coords, 2);
   nir_def *ax = nir_fabs(b, x);
   nir_def *ay = nir_fabs(b, y);
   nir_def *az = nir_fabs(b, z);
   nir_def *face_x = ge8320_axis_face(b, x, 0);
   nir_def *face_y = ge8320_axis_face(b, y, 1);
   nir_def *face_z = ge8320_axis_face(b, z, 2);
   nir_def *x_major = nir_iand(b, nir_flt(b, ay, ax), nir_flt(b, az, ax));
   nir_def *y_major = nir_iand(b, nir_flt(b, ax, ay), nir_flt(b, az, ay));
   nir_def *z_major = nir_iand(b, nir_flt(b, ax, az), nir_flt(b, ay, az));
   nir_def *xy_tie = nir_feq(b, ax, ay);
   nir_def *xz_tie = nir_feq(b, ax, az);
   nir_def *yz_tie = nir_feq(b, ay, az);
   nir_def *tie = nir_bcsel(
      b, xy_tie,
      nir_bcsel(b, nir_flt(b, ax, az), face_z, face_x),
      nir_bcsel(b, xz_tie,
                nir_bcsel(b, nir_flt(b, az, ay), face_y, face_z),
                nir_bcsel(b, yz_tie,
                          nir_bcsel(b, nir_flt(b, ay, ax), face_x, face_y),
                          face_x)));
   nir_def *face = nir_bcsel(b, x_major, face_x,
                             nir_bcsel(b, y_major, face_y,
                                       nir_bcsel(b, z_major, face_z, tie)));
   const struct ge8320_cube_axes axes = ge8320_cube_axes(b, face, coords);
   return (struct ge8320_cube_projection){
      .face = face,
      .axes = axes,
      .s = ge8320_cube_uv(b, axes.sc, axes.ma),
      .t = ge8320_cube_uv(b, axes.tc, axes.ma),
   };
}

static nir_def *
ge8320_cube_gradient(nir_builder *b, nir_def *c, nir_def *dc,
                      nir_def *ma, nir_def *dma, nir_def *inv_ma2, nir_def *scale)
{
   return nir_fmul(b, scale, nir_fmul(b, inv_ma2,
      nir_fsub(b, nir_fmul(b, dc, ma), nir_fmul(b, c, dma))));
}

static nir_def *
ge8320_cube_scale_lod(nir_builder *b, const struct ge8320_cube_projection *proj,
                       nir_def *coords, nir_def *size)
{
   const struct ge8320_cube_axes a = proj->axes;
   const struct ge8320_cube_axes grad[] = {
      ge8320_cube_axes(b, proj->face, nir_ddx(b, coords)),
      ge8320_cube_axes(b, proj->face, nir_ddy(b, coords)),
   };
   nir_def *inv_ma2 = nir_frcp(b, nir_fmul(b, a.ma, a.ma));
   nir_def *sx = nir_fmul_imm(b, nir_u2f32(b, nir_channel(b, size, 0)), 0.5f);
   nir_def *sy = nir_fmul_imm(b, nir_u2f32(b, nir_channel(b, size, 1)), 0.5f);
   nir_def *u[2], *v[2], *length2[2];
   for (unsigned i = 0; i < 2; i++) {
      u[i] = ge8320_cube_gradient(b, a.sc, grad[i].sc, a.ma, grad[i].ma, inv_ma2, sx);
      v[i] = ge8320_cube_gradient(b, a.tc, grad[i].tc, a.ma, grad[i].ma, inv_ma2, sy);
   }
   for (unsigned i = 0; i < 2; i++)
      length2[i] = nir_fadd(b, nir_fmul(b, u[i], u[i]), nir_fmul(b, v[i], v[i]));

   return nir_flog2(b, nir_fsqrt(b, nir_fmax(b, length2[0], length2[1])));
}

/* GE8320 ignores TEXSTATE_SAMPLER_WORD1.cemedge_dontfilter; emulate
 * VK_EXT_non_seamless_cube_map by projecting the face and sampling it as a 2D
 * image through the per-lookup address override. */
static nir_def *
ge8320_lower_nonseamless_cube(nir_builder *b, pco_smp_params *params,
                              nir_def *tex_elem, unsigned tex_desc_set,
                              unsigned tex_binding, nir_def *smp_elem,
                              unsigned smp_desc_set, unsigned smp_binding,
                              pco_data *data,
                              pco_ctx *ctx UNUSED)
{
   const struct ge8320_cube_projection proj = ge8320_cube_project(b, params->coords);
   nir_def *tex_meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, tex_elem,
                                            .desc_set = tex_desc_set,
                                            .binding = tex_binding);
   nir_def *layer_size = nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);
   nir_def *base_addr = params->addr_lo
                           ? nir_vec2(b, params->addr_lo, params->addr_hi)
                           : usclib_tex_state_address(b, params->tex_state);
   nir_def *addr = nir_uadd64_32(b, nir_channel(b, base_addr, 0),
                                 nir_channel(b, base_addr, 1),
                                 nir_imul(b, proj.face, layer_size));

   pco_smp_params face_params = *params;
   face_params.tex_state =
      nir_load_tex_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             tex_elem,
                             .desc_set = tex_desc_set,
                             .binding = tex_binding,
                             .flags = 1 /* 2D face state */);
   face_params.coords = nir_vec2(b, proj.s, proj.t);
   face_params.sampler_dim = GLSL_SAMPLER_DIM_2D;
   face_params.proj = NULL;
   face_params.array_index = NULL;
   face_params.offset = NULL;
   face_params.lod_ddx = NULL;
   face_params.lod_ddy = NULL;
   face_params.addr_lo = nir_channel(b, addr, 0);
   face_params.addr_hi = nir_channel(b, addr, 1);

   /* The TPU derives implicit LOD from interpolated varyings only.  Combine
    * the face-local scale factor (magnification/minification choice) with the
    * hardware coefficient query (clamped mip level); explicit LOD is used
    * unchanged. */
   if (!params->lod_replace) {
      nir_def *size = ge8320_tex_size_2d(b, params->tex_state, nir_imm_int(b, 0));
      nir_def *scale_lod = ge8320_cube_scale_lod(b, &proj, params->coords, size);
      pco_smp_params lod_params = *params;

      lod_params.sample_coeffs = true;
      lod_params.sample_components = 0;
      lod_params.sample_raw = false;
      lod_params.write_data = NULL;

      nir_def *level_lod = lower_tex_query_lod(
         b, params->coords, &pco_emit_nir_smp(b, &lod_params)->def,
         &lod_params, data, ctx);

      if (params->lod_bias) {
         scale_lod = nir_fadd(b, scale_lod, params->lod_bias);
         face_params.lod_bias = NULL;
      }

      /* Keep the hardware level (integer and fractional parts) for
       * minification, and force magnification when the face scale factor is
       * negative so the magnification filter is selected. */
      nir_def *level_value = nir_channel(b, level_lod, 0);
      nir_def *magnified =
         nir_flt(b, scale_lod, nir_imm_float(b, 0.0f));

      /* Samplers without mip levels always sample the base level, so the LOD
       * only selects the filter; the hardware picks the magnification filter
       * when the replaced LOD rounds to zero, so hold it outside that range.
       */
      nir_def *maxlod = ge8320_max_lod(b, params->smp_state);
      nir_def *base_only = nir_ile_imm(b, maxlod, 16 /* 0.25 in 4.6 */);
      nir_def *base_lod =
         nir_bcsel(b, magnified, nir_imm_float(b, -1.0f),
                   nir_imm_float(b, 1.0f));

      face_params.lod_replace =
         nir_bcsel(b, base_only, base_lod,
                   nir_bcsel(b, magnified,
                             nir_fadd_imm(b, level_value, -1.0f),
                             level_value));
      /* With a base-level clamp the TPU selects magnification regardless of
       * the replacement LOD. Use a sampler whose two filters are the original
       * minification filter when the face derivatives require it. */
      nir_if *min_if = nir_push_if(b, nir_iand(b, base_only,
                                               nir_inot(b, magnified)));
      face_params.smp_state = nir_load_smp_state_pco(
         b, ROGUE_NUM_TEXSTATE_DWORDS, smp_elem, .desc_set = smp_desc_set,
         .binding = smp_binding, .flags = 2);
      nir_def *min_result = &pco_emit_nir_smp(b, &face_params)->def;
      nir_push_else(b, min_if);
      face_params.smp_state = params->smp_state;
      nir_def *normal_result = &pco_emit_nir_smp(b, &face_params)->def;
      nir_pop_if(b, min_if);
      data->common.uses.usclib = true;
      return nir_if_phi(b, min_result, normal_result);
   }

   data->common.uses.usclib = true;
   return &pco_emit_nir_smp(b, &face_params)->def;
}

static nir_def *lower_tex_shadow(nir_builder *b,
                                 nir_def *data,
                                 nir_def *comparator,
                                 nir_def *compare_op)
{
   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];

   for (unsigned u = 0; u < data->num_components; ++u) {
      result_comps[u] =
         nir_alphatst_pco(b, nir_channel(b, data, u), comparator, compare_op);
   }

   return nir_vec(b, result_comps, data->num_components);
}

unsigned pco_tex_possible_fixups(const nir_tex_instr *tex,
                                 const struct pvr_device_info *dev_info)
{
   bool is_float = nir_alu_type_get_base_type(tex->dest_type) == nir_type_float;
   if (tex->op == nir_texop_tg4 && tex->sampler_dim == GLSL_SAMPLER_DIM_2D) {
      unsigned fixups = 0;
      if (PVR_HAS_FEATURE(dev_info, sampler_mirrored_gather_fix))
         fixups |= PCO_TEX_FIXUP_GATHER_MIRRORED;
      if (is_float && !tex->is_shadow &&
          PVR_HAS_FEATURE(dev_info, sampler_etc2_border_meta))
         fixups |= PCO_TEX_FIXUP_GATHER_BORDER;
      return fixups;
   }

   if (!is_float ||
       (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
        tex->op != nir_texop_txd && tex->op != nir_texop_txl))
      return 0;

   unsigned fixups = 0;
   if (tex->is_shadow &&
       pvr_get_packed_bvnc(dev_info) == PVR_BVNC_PACK(22, 87, 104, 18))
      fixups |= PCO_TEX_FIXUP_SHADOW_DREF;

   if ((tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
        tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL) && !tex->is_shadow &&
       (PVR_HAS_FEATURE(dev_info, sampler_snorm_raw_filter) ||
        PVR_HAS_FEATURE(dev_info, sampler_etc2_border_meta)))
      fixups |= PCO_TEX_FIXUP_FILTERED;

   /* The pre-clone scan may see cube txd before nir_lower_tex turns it
    * into txl. The lowering checks the actual opcode below. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
       (!tex->is_array || tex->is_shadow) &&
       PVR_HAS_FEATURE(dev_info, sampler_nonseamless_cube_emu))
      fixups |= PCO_TEX_FIXUP_NONSEAMLESS_CUBE;

   return fixups;
}

unsigned pco_tex_shadow_dref_proof(uint32_t image_pck_info)
{
   if (!(image_pck_info & PCO_IMAGE_PCK_DEPTH_VIEW) ||
       (image_pck_info & (PCO_IMAGE_PCK_SNORM_FORMAT | PCO_IMAGE_PCK_ETC2_RGB8A1)))
      return 0;

   return image_pck_info & PVR_PCK_INFO_UNORM_BIT
      ? PCO_TEX_FIXUP_SHADOW_UNORM : PCO_TEX_FIXUP_SHADOW_FLOAT;
}

static bool skip_tex_fixup(const struct state *state, unsigned fixups,
                           unsigned tex_set, unsigned tex_binding,
                           nir_def *tex_elem, unsigned smp_set,
                           unsigned smp_binding, nir_def *smp_elem)
{
   return state->skip_fixup &&
          state->skip_fixup(state->fixup_cb_data,
                            tex_ref(tex_set, tex_binding, tex_elem),
                            tex_ref(smp_set, smp_binding, smp_elem), fixups);
}

static bool lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   /* Gallium external images use normalized 2D views. Emulated YUV is
    * already lowered to ordinary 2D plane samples by the state tracker;
    * remaining external samples use the same path and format workarounds. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_EXTERNAL)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;

   const unsigned possible_fixups = pco_tex_possible_fixups(tex, dev_info);

   unsigned tex_desc_set;
   unsigned tex_binding;
   pco_unpack_desc(tex->texture_index, &tex_desc_set, &tex_binding);

   unsigned smp_desc_set;
   unsigned smp_binding;
   pco_unpack_desc(tex->sampler_index, &smp_desc_set, &smp_binding);

   bool hw_array_support = false;
   const bool ge8320_buffer = pco_ge8320_texel_buffer(dev_info, tex->sampler_dim);
   bool hw_int_support =
      ge8320_buffer ||
      (PCO_DEBUG(INT_SMP) &&
       PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup));

   b->cursor = nir_before_instr(&tex->instr);

   /* Process tex sources, build up the smp flags and data words. */
   BITSET_DECLARE(tex_src_set, nir_num_tex_src_types) = { 0 };
   nir_def *tex_srcs[nir_num_tex_src_types];
   pco_smp_params params = {
      .dest_type = tex->dest_type,
      .sampler_dim = tex->sampler_dim,
   };

   for (unsigned s = 0; s < nir_num_tex_src_types; ++s)
      if ((tex_srcs[s] = get_src_def(tex, s)) != NULL)
         BITSET_SET(tex_src_set, s);

   nir_def *tex_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend1)) {
      tex_elem = tex_srcs[nir_tex_src_backend1];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend1);
   }

   nir_def *smp_elem = nir_imm_int(b, 0);
   if (BITSET_TEST(tex_src_set, nir_tex_src_backend2)) {
      smp_elem = tex_srcs[nir_tex_src_backend2];
      BITSET_CLEAR(tex_src_set, nir_tex_src_backend2);
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               tex_elem,
                                               .desc_set = tex_desc_set,
                                               .binding = tex_binding);

   if (nir_tex_instr_is_query(tex) && tex->op != nir_texop_lod) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);
      return lower_tex_query_basic(b, tex, tex_state, tex_meta, data);
   }

   nir_def *smp_state =
      nir_load_smp_state_pco(b,
                             ROGUE_NUM_TEXSTATE_DWORDS,
                             smp_elem,
                             .desc_set = smp_desc_set,
                             .binding = smp_binding,
                             .flags = tex->op == nir_texop_tg4);
   params.tex_state = tex_state;
   params.smp_state = smp_state;

   bool is_cube_array = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE &&
                        tex->is_array;
   bool is_2d_view_of_3d = false;

   /* Keep the untouched 2D float coordinate for the GE8320 SNORM raw-tap
    * reconstruction: the image_2d_view_of_3d path below rewrites a 2D lookup
    * into a 3D one, but the raw path is only valid for a true 2D image and
    * therefore samples with the original coordinate. */
   const bool ge8320_2d_border_dim =
      tex->sampler_dim == GLSL_SAMPLER_DIM_2D;
   const bool ge8320_2d_sample = tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                                 !tex->is_array;
   nir_def *ge8320_2d_coords =
      ge8320_2d_sample && BITSET_TEST(tex_src_set, nir_tex_src_coord) &&
            tex_src_is_float(tex, nir_tex_src_coord)
         ? tex_srcs[nir_tex_src_coord]
         : NULL;

   /* Special case, override buffers to be 2D. */
   if ((tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms) &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      assert(!tex_src_is_float(tex, nir_tex_src_coord));

      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      params.sampler_dim = tex->sampler_dim;
      tex_srcs[nir_tex_src_coord] = nir_vec2(
         b,
         nir_umod_imm(b, tex_srcs[nir_tex_src_coord], PVR_BUFFER_VIEW_WIDTH),
         nir_udiv_imm(b, tex_srcs[nir_tex_src_coord], PVR_BUFFER_VIEW_WIDTH));
   } else if (data->common.sampler_2d_view_of_3d && tex->op != nir_texop_lod &&
              tex->sampler_dim == GLSL_SAMPLER_DIM_2D && !tex->is_array) {
      tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
      params.sampler_dim = tex->sampler_dim;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                tex_elem,
                                                .desc_set = tex_desc_set,
                                                .binding = tex_binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      if (tex_src_is_float(tex, nir_tex_src_coord))
         z_slice = nir_i2f32(b, z_slice);

      tex_srcs[nir_tex_src_coord] =
         nir_pad_vector(b, tex_srcs[nir_tex_src_coord], 3);
      tex_srcs[nir_tex_src_coord] =
         nir_vector_insert_imm(b, tex_srcs[nir_tex_src_coord], z_slice, 2);

      is_2d_view_of_3d = true;
   }

   assert((BITSET_TEST(tex_src_set, nir_tex_src_bias) +
           BITSET_TEST(tex_src_set, nir_tex_src_lod) +
           BITSET_TEST(tex_src_set, nir_tex_src_ddx)) < 2);

   bool lod_set = false;
   if (BITSET_TEST(tex_src_set, nir_tex_src_bias)) {
      params.lod_bias = tex_src_is_float(tex, nir_tex_src_bias)
                           ? tex_srcs[nir_tex_src_bias]
                           : nir_i2f32(b, tex_srcs[nir_tex_src_bias]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_bias);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_lod)) {
      params.lod_replace = tex_src_is_float(tex, nir_tex_src_lod)
                              ? tex_srcs[nir_tex_src_lod]
                              : nir_i2f32(b, tex_srcs[nir_tex_src_lod]);

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_lod);
   } else if (BITSET_TEST(tex_src_set, nir_tex_src_ddx)) {
      assert(BITSET_TEST(tex_src_set, nir_tex_src_ddy));
      assert(tex_src_is_float(tex, nir_tex_src_ddx) &&
             tex_src_is_float(tex, nir_tex_src_ddy));

      params.lod_ddx = tex_srcs[nir_tex_src_ddx];
      params.lod_ddy = tex_srcs[nir_tex_src_ddy];

      if (is_2d_view_of_3d) {
         params.lod_ddx = nir_pad_vector(b, params.lod_ddx, 3);
         params.lod_ddx =
            nir_vector_insert_imm(b, params.lod_ddx, nir_imm_int(b, 0), 2);

         params.lod_ddy = nir_pad_vector(b, params.lod_ddy, 3);
         params.lod_ddy =
            nir_vector_insert_imm(b, params.lod_ddy, nir_imm_int(b, 0), 2);
      }

      lod_set = true;
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddx);
      BITSET_CLEAR(tex_src_set, nir_tex_src_ddy);
   }

   /* Disable integer coordinate support if LOD is present due to lack of
    * clamping in this scenario. GE8320 buffer views require integer lookup
    * even with an implicit LOD because they have no mip levels.
    */
   if (lod_set && !ge8320_buffer)
      hw_int_support = false;

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   process_coords(b,
                  tex->is_array && tex->op != nir_texop_lod,
                  tex_src_is_float(tex, nir_tex_src_coord),
                  tex_srcs[nir_tex_src_coord],
                  &float_coords,
                  &int_coords,
                  &float_array_index,
                  &int_array_index);

   bool use_int_coords = !tex_src_is_float(tex, nir_tex_src_coord) &&
                         hw_int_support;

   params.int_mode = use_int_coords,

   assert(BITSET_TEST(tex_src_set, nir_tex_src_coord));
   if (BITSET_TEST(tex_src_set, nir_tex_src_coord)) {
      params.coords = use_int_coords ? int_coords : float_coords;
      BITSET_CLEAR(tex_src_set, nir_tex_src_coord);
   }

   nir_def *proj = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_projector)) {
      assert(tex_src_is_float(tex, nir_tex_src_projector));
      proj = tex_srcs[nir_tex_src_projector];
      params.proj = use_int_coords ? nir_f2i32(b, proj) : proj;
      BITSET_CLEAR(tex_src_set, nir_tex_src_projector);
   }

   if (tex->op == nir_texop_tg4) {
      assert(!lod_set);
      params.lod_replace = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (!lod_set && is_2d_view_of_3d) {
      params.lod_bias = nir_imm_int(b, 0);
      lod_set = true;
   }

   if (tex->is_array && tex->op != nir_texop_lod) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);
         if (is_cube_array)
            array_index = nir_imul_imm(b, array_index, 6);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   tex_elem,
                                                   .desc_set = tex_desc_set,
                                                   .binding = tex_binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_offset)) {
      params.offset = tex_srcs[nir_tex_src_offset];
      BITSET_CLEAR(tex_src_set, nir_tex_src_offset);
   }

   if (BITSET_TEST(tex_src_set, nir_tex_src_ms_index)) {
      params.ms_index = tex_srcs[nir_tex_src_ms_index];
      BITSET_CLEAR(tex_src_set, nir_tex_src_ms_index);
   }

   /* Shadow comparator. */
   nir_def *comparator = NULL;
   if (BITSET_TEST(tex_src_set, nir_tex_src_comparator)) {
      comparator = tex_srcs[nir_tex_src_comparator];

      if (proj)
         comparator = nir_fdiv(b, comparator, proj);

      BITSET_CLEAR(tex_src_set, nir_tex_src_comparator);
   }

   assert(BITSET_IS_EMPTY(tex_src_set));

   /* Compile-time eligibility for the GE8320 SNORM raw-tap reconstruction.
    * The format/filter/address/mip half of the condition is evaluated at
    * runtime from the precomputed image/sampler metadata bits. */
   bool ge8320_snorm_raw =
      (possible_fixups & PCO_TEX_FIXUP_FILTERED) &&
      PVR_HAS_FEATURE(dev_info, sampler_snorm_raw_filter) &&
      ge8320_2d_coords && ge8320_2d_coords->num_components == 2 &&
      !params.proj && !params.offset && !params.ms_index;

   nir_def *result;
   nir_intrinsic_instr *smp;
   switch (tex->op) {
   case nir_texop_lod:
      params.sample_coeffs = true;
      smp = pco_emit_nir_smp(b, &params);
      result =
         lower_tex_query_lod(b, float_coords, &smp->def, &params, data, ctx);
      break;

   case nir_texop_txf:
   case nir_texop_txf_ms:
      params.nncoords = !use_int_coords;
      FALLTHROUGH;

   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txl:
      params.sample_components = tex->def.num_components;
      smp = pco_emit_nir_smp(b, &params);
      result = &smp->def;
      break;

   case nir_texop_tg4: {
      nir_def *swap[2] = { NULL, NULL };
      nir_def *original_coords = params.coords;
      nir_def *original_offset = params.offset;
      bool mirrored = (possible_fixups & PCO_TEX_FIXUP_GATHER_MIRRORED) &&
         !skip_tex_fixup(state, PCO_TEX_FIXUP_GATHER_MIRRORED,
                         tex_desc_set, tex_binding, tex_elem,
                         smp_desc_set, smp_binding, smp_elem);
      if (mirrored)
         adjust_ge8320_gather(b, &params, data, swap);

      params.sample_raw = true;
      params.sample_components = tex->component + 1;
      smp = pco_emit_nir_smp(b, &params);
      result = lower_tex_gather(b, tex, &smp->def, swap);
      if ((possible_fixups & PCO_TEX_FIXUP_GATHER_BORDER) &&
          !use_int_coords && !params.proj &&
          !skip_tex_fixup(state, PCO_TEX_FIXUP_GATHER_BORDER,
                          tex_desc_set, tex_binding, tex_elem,
                          smp_desc_set, smp_binding, smp_elem)) {
         nir_def *flags = nir_load_smp_meta_pco(
            b, 1, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
            .component = PCO_SAMPLER_META_COMPARE_OP);
         nir_def *enabled = nir_ine_imm(
            b, nir_iand_imm(b, flags, PCO_SAMPLER_BORDER_GATHER), 0);

         /* Keep the native gather unconditional for implicit derivatives. */
         nir_if *nif = nir_push_if(b, enabled);
         nir_def *rgb = nir_load_smp_meta_pco(
            b, 3, smp_elem, .desc_set = smp_desc_set, .binding = smp_binding,
            .component = PCO_SAMPLER_META_BORDER_R);
         nir_def *corrected = ge8320_gather_border(b, result, tex,
                                                 original_coords, original_offset,
                                                 tex_state, smp_state, flags,
                                                 rgb, data);
         nir_pop_if(b, nif);
         result = nir_if_phi(b, corrected, result);
      }
      break;
   }

   default:
      UNREACHABLE("");
   }

   nir_intrinsic_set_access(smp, (enum gl_access_qualifier)tex->backend_flags);

   /* GE8320 (Series 8XE) ignores the per-sampler cube edge filter
    * (TEXSTATE_SAMPLER_WORD1.cemedge_dontfilter), so
    * VK_EXT_non_seamless_cube_map is emulated: when the sampler descriptor
    * asks for non-seamless cube sampling, the face and the face-local 2D
    * coordinates are computed in the shader and that face is sampled as a 2D
    * image.  The native cube lookup above stays outside the branch, so
    * implicit derivatives are unaffected and its result remains the seamless
    * fallback. */
   bool ge8320_nonseamless_cube =
      (possible_fixups & PCO_TEX_FIXUP_NONSEAMLESS_CUBE) &&
      tex->op != nir_texop_txd &&
      !params.proj && !params.offset && !params.ms_index &&
      params.coords->num_components == 3 &&
      !skip_tex_fixup(state, PCO_TEX_FIXUP_NONSEAMLESS_CUBE,
                      tex_desc_set, tex_binding, tex_elem,
                      smp_desc_set, smp_binding, smp_elem);

   if (ge8320_nonseamless_cube) {
      nir_if *nif = nir_push_if(b, ge8320_smp_nonseamless_cube(b, smp_state));
      nir_def *face_result =
         ge8320_lower_nonseamless_cube(b, &params, tex_elem, tex_desc_set,
                                       tex_binding, smp_elem, smp_desc_set,
                                       smp_binding, data, ctx);

      face_result =
         nir_trim_vector(b, face_result, tex->def.num_components);
      nir_pop_if(b, nif);
      result = nir_if_phi(b, face_result, result);
   }

   /* GE8320 without tpu_border_colour_enhanced cannot encode a transparent
    * non-black custom border colour for ETC2 RGB8A1.  The native sample stays
    * outside the branch (implicit derivatives are unchanged) and only the
    * matching RGB8A1 / CLAMP_TO_BORDER samplers run the correction.
    *
    * sampler2DViewOf3D rewrites plain 2D lookups to 3D before this point, so
    * keep the original 2D coordinate vector for the footprint calculation. */
   nir_def *ge8320_border_coords = NULL;
   if (ge8320_2d_border_dim) {
      if (ge8320_2d_sample) {
         ge8320_border_coords = ge8320_2d_coords;
      } else if (params.coords && params.coords->num_components == 2) {
         ge8320_border_coords = params.coords;
      }
   }

   bool ge8320_punchthrough_border =
      (possible_fixups & PCO_TEX_FIXUP_FILTERED) &&
      PVR_HAS_FEATURE(dev_info, sampler_etc2_border_meta) &&
      ge8320_border_coords != NULL && !use_int_coords &&
      !params.proj && !params.offset && !params.ms_index;

   if ((ge8320_snorm_raw || ge8320_punchthrough_border) &&
       !skip_tex_fixup(state, PCO_TEX_FIXUP_FILTERED,
                       tex_desc_set, tex_binding, tex_elem,
                       smp_desc_set, smp_binding, smp_elem)) {
      nir_def *img = nir_load_tex_meta_pco(
         b, 1, tex_elem,
         .desc_set = tex_desc_set,
         .binding = tex_binding,
         .component = PCO_IMAGE_META_PCK_INFO);
      nir_def *smp_meta = nir_load_smp_meta_pco(
         b, 1, smp_elem,
         .desc_set = smp_desc_set,
         .binding = smp_binding,
         .component = PCO_SAMPLER_META_COMPARE_OP);
      nir_if *fixup_if = nir_push_if(
         b, ge8320_any_workaround_cond(b, img, smp_meta));
      nir_def *fixup_result = result;

      if (ge8320_snorm_raw) {
         nir_def *cond = ge8320_snorm_raw_cond(b, img, smp_meta);
         nir_if *nif = nir_push_if(b, cond);
         nir_def *raw =
            ge8320_lower_snorm_raw(b, &params, ge8320_2d_coords, data,
                                   tex_state, smp_state,
                                   (enum gl_access_qualifier)tex->backend_flags);

         raw = nir_trim_vector(b, raw, tex->def.num_components);
         nir_pop_if(b, nif);
         fixup_result = nir_if_phi(b, raw, fixup_result);
      }

      if (ge8320_punchthrough_border) {
         nir_def *cond = ge8320_punchthrough_border_cond(
            b, img, smp_meta, params.lod_replace != NULL);
         nir_if *pif = nir_push_if(b, cond);
         nir_def *meta =
            nir_load_smp_meta_pco(b, 3, smp_elem,
                                  .desc_set = smp_desc_set,
                                  .binding = smp_binding,
                                  .component = PCO_SAMPLER_META_BORDER_R);
         nir_def *corrected = ge8320_lower_punchthrough_border(
            b, fixup_result, &params, ge8320_border_coords, tex_state,
            smp_state, meta, data);

         nir_pop_if(b, pif);
         fixup_result = nir_if_phi(b, corrected, fixup_result);
      }

      nir_pop_if(b, fixup_if);
      result = nir_if_phi(b, fixup_result, result);
   }

   if (tex->is_shadow) {
      nir_def *compare_op =
         nir_load_smp_meta_pco(b,
                               1,
                               smp_elem,
                               .desc_set = smp_desc_set,
                               .binding = smp_binding,
                               .component = PCO_SAMPLER_META_COMPARE_OP);
      compare_op = nir_iand_imm(b, compare_op, PCO_SAMPLER_COMPARE_MASK);

      /*
       * From the Vulkan 1.4.339 spec, 17.2.4. Depth Compare Operation:
       *
       * "If the image being sampled has an unsigned normalized fixed-point
       * format, then Dref is clamped to [0,1] before the compare operation."
       *
       * -> Clamp the comparator to the range 0.0 - 1.0 for unorm formats.
       */

      bool static_unorm = (possible_fixups & PCO_TEX_FIXUP_SHADOW_DREF) &&
         skip_tex_fixup(state, PCO_TEX_FIXUP_SHADOW_UNORM,
                         tex_desc_set, tex_binding, tex_elem,
                         smp_desc_set, smp_binding, smp_elem);
      bool static_float = !static_unorm &&
         (possible_fixups & PCO_TEX_FIXUP_SHADOW_DREF) &&
         skip_tex_fixup(state, PCO_TEX_FIXUP_SHADOW_FLOAT,
                         tex_desc_set, tex_binding, tex_elem,
                         smp_desc_set, smp_binding, smp_elem);

      if (static_unorm) {
         comparator = nir_fsat(b, comparator);
      } else if (!static_float) {
         nir_def *tex_meta = nir_load_tex_meta_pco(
            b, PCO_IMAGE_META_COUNT, tex_elem,
            .desc_set = tex_desc_set, .binding = tex_binding);
         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *is_unorm = nir_ubitfield_extract_imm(
            b, pck_info, PVR_PCK_INFO_UNORM_OFFSET, 1);
         is_unorm = nir_ine_imm(b, is_unorm, 0);
         comparator = nir_bcsel(b, is_unorm, nir_fsat(b, comparator), comparator);
      }

      result = lower_tex_shadow(b, result, comparator, compare_op);
   }
   nir_def_rewrite_uses(&tex->def, result);
   return true;
}

/**
 * \brief Texture lowering pass.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] data Shader data.
 * \param[in] ctx PCO compiler context.
 * \return True if the pass made progress.
 */
bool pco_nir_lower_tex(nir_shader *shader, pco_data *data, pco_ctx *ctx,
                       pco_skip_tex_fixup_cb skip_fixup, void *cb_data)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
      .skip_fixup = skip_fixup,
      .fixup_cb_data = cb_data,
   };

   return nir_shader_tex_pass(shader,
                              lower_tex,
                              nir_metadata_none,
                              &state);
}

static enum util_format_type nir_type_to_util_type(nir_alu_type nir_type)
{
   switch (nir_alu_type_get_base_type(nir_type)) {
   case nir_type_int:
      return UTIL_FORMAT_TYPE_SIGNED;

   case nir_type_uint:
      return UTIL_FORMAT_TYPE_UNSIGNED;

   case nir_type_float:
      return UTIL_FORMAT_TYPE_FLOAT;

   default:
      break;
   }

   UNREACHABLE("Unsupported nir_alu_type.");
}

static enum pipe_format nir_type_to_pipe_format(nir_alu_type nir_type,
                                                unsigned num_components)
{
   enum util_format_type format_type = nir_type_to_util_type(nir_type);
   unsigned bits = nir_alu_type_get_type_size(nir_type);
   bool pure_integer = format_type != UTIL_FORMAT_TYPE_FLOAT;

   return util_format_get_array(format_type,
                                bits,
                                num_components,
                                false,
                                pure_integer);
}

struct nonatomic_ctx {
   unsigned desc_set;
   unsigned binding;
   bool has_nonatomic_io;
};

static bool check_nonatomic_io(nir_builder *b,
                               nir_intrinsic_instr *intr,
                               void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
      break;

   default:
      return false;
   }

   struct nonatomic_ctx *ctx = cb_data;

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);
   if (desc_set != ctx->desc_set)
      return false;

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);
   if (binding != ctx->binding)
      return false;

   ctx->has_nonatomic_io = true;

   return false;
}

static bool
image_desc_has_nonatomic_io(nir_shader *shader, unsigned desc_set, unsigned binding)
{
   struct nonatomic_ctx ctx = {
      .desc_set = desc_set,
      .binding = binding,
      .has_nonatomic_io = false,
   };

   nir_shader_intrinsics_pass(shader,
                              check_nonatomic_io,
                              nir_metadata_none,
                              &ctx);

   return ctx.has_nonatomic_io;
}

static bool
needs_image_flush(struct state *state, nir_shader *nir, unsigned set, unsigned binding)
{
   if (state->data->common.native_image_slots)
      return state->native_nonatomic_io;
   return image_desc_has_nonatomic_io(nir, set, binding);
}

static nir_def *
finish_image_access(nir_builder *b, nir_if *guard, nir_def *result)
{
   if (!guard)
      return result;
   if (!result) {
      nir_pop_if(b, guard);
      return NULL;
   }
   nir_push_else(b, guard);
   nir_def *zero = nir_imm_zero(b, result->num_components, result->bit_size);
   nir_pop_if(b, guard);
   return nir_if_phi(b, result, zero);
}

static nir_def *
native_image_extent(nir_builder *b, nir_def *packed, unsigned axis)
{
   nir_def *log2_size = nir_ubitfield_extract_imm(b, packed, 11 + 5 * axis, 5);
   return nir_ishl(b, nir_imm_int(b, 1), log2_size);
}

static bool
lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct state *state = cb_data;
   pco_data *data = state->data;
   pco_ctx *ctx = state->ctx;
   const struct pvr_device_info *dev_info = ctx->dev_info;

   b->cursor = nir_before_instr(&intr->instr);

   bool ia = false;
   nir_def *lod = NULL;
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
      lod = intr->src[3].ssa;
      break;

   case nir_intrinsic_image_deref_store:
      lod = intr->src[4].ssa;
      break;

   case nir_intrinsic_image_deref_size:
      lod = intr->src[1].ssa;
      break;

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      lod = nir_imm_int(b, 0);
      break;

   case nir_intrinsic_image_deref_input_attachment_load:
   case nir_intrinsic_image_deref_depth_input_attachment_load:
   case nir_intrinsic_image_deref_stencil_input_attachment_load:
      ia = true;
      lod = nir_imm_int(b, 0);
      break;

   default:
      return false;
   }

   enum glsl_sampler_dim image_dim = nir_intrinsic_image_dim(intr);
   bool is_array = nir_intrinsic_image_array(intr);
   enum pipe_format format = nir_intrinsic_format(intr);

   nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
   unsigned desc_set = nir_scalar_as_uint(scalar);

   scalar = nir_scalar_resolved(intr->src[0].ssa, 1);
   unsigned binding = nir_scalar_as_uint(scalar);

   nir_def *elem = nir_channel(b, intr->src[0].ssa, 2);
   const bool native = data->common.native_image_slots && !ia &&
                       image_dim != GLSL_SAMPLER_DIM_BUF;
   nir_def *valid = NULL;
   if (native) {
      /* Constant valid slots have a sufficient prefix; dynamic/invalid
       * indices reserve the entire bank. Never read an out-of-bank record. */
      valid = nir_ult(b, elem, nir_imm_int(b, data->common.native_image_slots));
      elem = nir_bcsel(b, valid, elem, nir_imm_int(b, 0));
      nir_def *stride = nir_load_tex_meta_pco(b, 1, elem,
                                              .desc_set = desc_set,
                                              .binding = binding,
                                              .component = PCO_IMAGE_META_LAYER_SIZE);
      valid = nir_iand(b, valid, nir_ine_imm(b, stride, 0));
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         assert(intr->def.num_components == 1);
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);
         nir_def *buf_elems =
            nir_channel(b, tex_meta, PCO_IMAGE_META_BUFFER_ELEMS);
         nir_def_rewrite_uses(&intr->def, buf_elems);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *tex_state = nir_load_tex_state_pco(b,
                                                  ROGUE_NUM_TEXSTATE_DWORDS,
                                                  elem,
                                                  .desc_set = desc_set,
                                                  .binding = binding);

      nir_def *num_comps = nir_imm_int(b, intr->def.num_components);
      nir_def *dim = nir_imm_int(b, image_dim);
      nir_def *is_array_ = nir_imm_bool(b, is_array);
      nir_def *is_image = nir_imm_bool(b, true);
      nir_def *size_comps = usclib_tex_state_size(b,
                                                  tex_state,
                                                  num_comps,
                                                  dim,
                                                  is_array_,
                                                  is_image,
                                                  lod);

      data->common.uses.usclib = true;

      nir_def *image_size =
         nir_trim_vector(b, size_comps, intr->def.num_components);

      if (data->common.image_sliced_view_of_3d &&
          image_dim == GLSL_SAMPLER_DIM_3D) {
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *z_slice_pck =
            nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *z_count =
            nir_ubitfield_extract_imm(b,
                                      z_slice_pck,
                                      PVR_SLICED_VIEW_COUNT_OFFSET,
                                      PVR_SLICED_VIEW_COUNT_LENGTH);
         image_size = nir_vector_insert_imm(b, image_size, z_count, 2);
      }

      if (native)
         image_size = nir_bcsel(b, valid, image_size,
                                nir_imm_zero(b, intr->def.num_components, 32));
      nir_def_rewrite_uses(&intr->def, image_size);
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_load = intr->intrinsic == nir_intrinsic_image_deref_load ||
      intr->intrinsic == nir_intrinsic_image_deref_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_depth_input_attachment_load ||
      intr->intrinsic == nir_intrinsic_image_deref_stencil_input_attachment_load;
   nir_alu_type type = nir_type_invalid;
   if (is_load)
      type = nir_intrinsic_dest_type(intr);
   else if (intr->intrinsic == nir_intrinsic_image_deref_store)
      type = nir_intrinsic_src_type(intr);

   bool msaa = image_dim == GLSL_SAMPLER_DIM_MS ||
               image_dim == GLSL_SAMPLER_DIM_SUBPASS_MS;

   nir_def *coords = intr->src[1].ssa;
   nir_def *sample_index = msaa ? intr->src[2].ssa : NULL;

   nir_def *write_data = intr->intrinsic == nir_intrinsic_image_deref_store
                            ? intr->src[3].ssa
                            : NULL;

   bool hw_array_support = false;
   bool hw_int_support =
      pco_ge8320_texel_buffer(dev_info, image_dim) ||
      (PCO_DEBUG(INT_SMP) &&
       PVR_HAS_FEATURE(dev_info, tpu_extended_integer_lookup));

    if (data->common.image_sliced_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_3D) {
      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice_pck = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);
      nir_def *z_offset =
         nir_ubitfield_extract_imm(b,
               z_slice_pck,
               PVR_SLICED_VIEW_OFFSET_OFFSET,
               PVR_SLICED_VIEW_OFFSET_LENGTH);

      nir_def *z = nir_channel(b, coords, 2);
      z = nir_iadd(b, z, z_offset);
      coords = nir_vector_insert_imm(b, coords, z, 2);
   }

   if (write_data) {
      assert(intr->num_components == 4);
      assert(write_data->num_components == 4);

      if (format != PIPE_FORMAT_NONE) {
         const struct util_format_description *desc =
            util_format_description(format);

         enum pipe_format data_format =
            nir_type_to_pipe_format(type, desc->nr_channels);

         if (format != data_format) {
            bool scale = false;
            bool roundzero = false;
            bool split = false;
            enum pco_pck_format pck_format =
               pco_pipe_to_pck_format(format, &scale, &roundzero, &split);

            if (pck_format != ~0) {
               if (split) {
                  nir_def *lower =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b0011),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);
                  nir_def *upper =
                     nir_pck_prog_pco(b,
                                      nir_channels(b, write_data, 0b1100),
                                      nir_imm_int(b, pck_format),
                                      .scale = scale,
                                      .roundzero = roundzero);

                  write_data = nir_vec4(b,
                                        nir_channel(b, lower, 0),
                                        nir_channel(b, lower, 1),
                                        nir_channel(b, upper, 0),
                                        nir_channel(b, upper, 1));
               } else {
                  write_data = nir_pck_prog_pco(b,
                                                write_data,
                                                nir_imm_int(b, pck_format),
                                                .scale = scale,
                                                .roundzero = roundzero);
               }
            }
         }
      } else {
         /* Formatless write. */
         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *pck_info = nir_channel(b, tex_meta, PCO_IMAGE_META_PCK_INFO);
         nir_def *pck_format =
            nir_ubitfield_extract_imm(b,
                                      pck_info,
                                      PVR_PCK_INFO_FORMAT_OFFSET,
                                      PVR_PCK_INFO_FORMAT_LENGTH);
         nir_def *pck_skip = nir_ieq_imm(b, pck_format, PVR_PCK_FORMAT_INVALID);
         nir_def *pck_split =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SPLIT_OFFSET, 1);
         pck_split = nir_ine_imm(b, pck_split, 0);
         nir_def *pck_scale =
            nir_ubitfield_extract_imm(b, pck_info, PVR_PCK_INFO_SCALE_OFFSET, 1);
         pck_scale = nir_ine_imm(b, pck_scale, 0);
         /* nir_def *pck_roundzero = nir_ubitfield_extract_imm(b, pck_info,
          * PVR_PCK_INFO_ROUNDZERO_OFFSET,
          * 1); */
         /* pck_roundzero = nir_ine_imm(b, pck_roundzero, 0); */

         /* TODO: ideally would like for only 4 regs to be used, since only one
          * of these code paths is going to be taken... look into conditional
          * execution instead
          */
         /* TODO: probably nicest to do this in uscgen? */

         nir_def *write_data_scale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = true);
         nir_def *write_data_noscale =
            nir_pck_prog_pco(b, write_data, pck_format, .scale = false);

         nir_def *split_lower_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = true);
         nir_def *split_upper_scale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = true);
         nir_def *write_data_split_scale =
            nir_vec4(b,
                     nir_channel(b, split_lower_scale, 0),
                     nir_channel(b, split_lower_scale, 1),
                     nir_channel(b, split_upper_scale, 0),
                     nir_channel(b, split_upper_scale, 1));

         nir_def *split_lower_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b0011),
                             pck_format,
                             .scale = false);
         nir_def *split_upper_noscale =
            nir_pck_prog_pco(b,
                             nir_channels(b, write_data, 0b1100),
                             pck_format,
                             .scale = false);
         nir_def *write_data_split_noscale =
            nir_vec4(b,
                     nir_channel(b, split_lower_noscale, 0),
                     nir_channel(b, split_lower_noscale, 1),
                     nir_channel(b, split_upper_noscale, 0),
                     nir_channel(b, split_upper_noscale, 1));

         nir_def *write_data_split = nir_bcsel(b,
                                               pck_scale,
                                               write_data_split_scale,
                                               write_data_split_noscale);

         nir_def *write_data_unsplit =
            nir_bcsel(b, pck_scale, write_data_scale, write_data_noscale);

         write_data = nir_bcsel(
            b,
            pck_skip,
            write_data,
            nir_bcsel(b, pck_split, write_data_split, write_data_unsplit));
      }
   }

   if (ia) {
      assert(!is_array);

      bool onchip = intr->src[0].ssa->num_components == 4;

      if (onchip) {
         unsigned ia_idx = nir_src_comp_as_uint(intr->src[0], 3);
         nir_def *loaded_ia = nir_load_output(b,
                                              intr->def.num_components,
                                              intr->def.bit_size,
                                              nir_imm_int(b, 0),
                                              .base = ia_idx,
                                              .component = 0,
                                              .dest_type = nir_intrinsic_dest_type(intr),
                                              .io_semantics.location = FRAG_RESULT_COLOR,
                                              .io_semantics.num_slots = 1/*,
                                              .io_semantics.fb_fetch_output = true*/);
         nir_def_rewrite_uses(&intr->def, loaded_ia);
         nir_instr_remove(&intr->instr);
         return true;
      }
   }

   nir_def *tex_state = nir_load_tex_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               elem,
                                               .desc_set = desc_set,
                                               .binding = binding);

   unsigned num_coord_comps = nir_image_intrinsic_coord_components(intr);
   if (coords)
      coords = nir_trim_vector(b, coords, num_coord_comps);

   nir_if *guard = NULL;
   if (native) {
      /* Cube image coordinates count faces, not cubes. A 2D view of 3D
       * is checked in XY only; its Z was validated while packing. */
      bool faces = image_dim == GLSL_SAMPLER_DIM_CUBE;
      nir_def *size = usclib_tex_state_size(
         b, tex_state, nir_imm_int(b, num_coord_comps),
         nir_imm_int(b, faces ? GLSL_SAMPLER_DIM_2D : image_dim),
         nir_imm_bool(b, faces || is_array), nir_imm_bool(b, true), lod);
      data->common.uses.usclib = true;
      for (unsigned c = 0; c < num_coord_comps; c++)
         valid = nir_iand(b, valid, nir_ult(b, nir_channel(b, coords, c),
                                            nir_channel(b, size, c)));
      guard = nir_push_if(b, valid);
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_atomic_op atomic_op = nir_intrinsic_atomic_op(intr);

      assert(util_format_is_plain(format));

      /* xchg doesn't care about format/type. */
      assert(util_format_is_pure_integer(format) ||
             atomic_op == nir_atomic_op_xchg);

      assert(util_format_get_nr_components(format) == 1);
      assert(util_format_get_blockwidth(format) == 1);
      assert(util_format_get_blockheight(format) == 1);
      assert(util_format_get_blockdepth(format) == 1);
      assert(util_format_get_blocksize(format) == sizeof(uint32_t));

      if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
         image_dim = GLSL_SAMPLER_DIM_2D;
         is_array = true;
      } else if (image_dim == GLSL_SAMPLER_DIM_BUF) {
         image_dim = GLSL_SAMPLER_DIM_1D;
      }

      nir_def *twiddled_offset = NULL;
      nir_def *array_index = NULL;
      if (native) {
         nir_def *meta = nir_load_tex_meta_pco(b, PCO_IMAGE_META_COUNT, elem,
                                               .desc_set = desc_set, .binding = binding);
         nir_def *packed = nir_channel(b, meta, PCO_IMAGE_META_Z_SLICE);
         nir_def *extent = nir_vec3(b, native_image_extent(b, packed, 0),
                                    native_image_extent(b, packed, 1),
                                    native_image_extent(b, packed, 2));
         nir_def *kind = nir_iand_imm(b, nir_channel(b, tex_state, 0), 7);
         nir_def *index;
         if (image_dim == GLSL_SAMPLER_DIM_3D) {
            index = usclib_twiddle3d(b, coords, extent);
         } else {
            nir_def *xy = nir_channels(b, coords, 3);
            index = usclib_twiddle2d(b, xy, nir_channels(b, extent, 3));
            if (is_array) {
               array_index = nir_channel(b, coords, 2);
            } else {
               nir_def *pitch = nir_iadd_imm(b,
                  nir_iand_imm(b, nir_channel(b, tex_state, 2), 0x7fff), 1);
               nir_def *linear = nir_iadd(b, nir_channel(b, xy, 0),
                  nir_imul(b, nir_channel(b, xy, 1), pitch));
               index = nir_bcsel(b, nir_ieq_imm(b, kind, ROGUE_TEXSTATE_TEXTYPE_STRIDE),
                                  linear, index);
               nir_if *volume = nir_push_if(b, nir_ieq_imm(b, kind, ROGUE_TEXSTATE_TEXTYPE_3D));
               nir_def *xyz = nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                                       nir_iand_imm(b, packed, 0x7ff));
               nir_def *slice = usclib_twiddle3d(b, xyz, extent);
               nir_pop_if(b, volume);
               index = nir_if_phi(b, slice, index);
            }
         }
         twiddled_offset = nir_iadd(b, nir_ishl_imm(b, index, 2),
                                    nir_channel(b, meta, PCO_IMAGE_META_BUFFER_ELEMS));
      } else switch (image_dim) {
      /* Other frontends keep their original descriptor layout. */

      case GLSL_SAMPLER_DIM_1D: {
         twiddled_offset = nir_channel(b, coords, 0);
         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));
         if (is_array)
            array_index = nir_channel(b, coords, 1);
         break;
      }

      case GLSL_SAMPLER_DIM_2D: {
         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 2);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle2d(b,
                                            nir_channels(b, coords, 0b11),
                                            nir_channels(b, size_comps, 0b11));
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         if (is_array)
            array_index = nir_channel(b, coords, 2);

         break;
      }

      case GLSL_SAMPLER_DIM_3D: {
         assert(!is_array);

         /* Calculate untwiddled offset. */
         nir_def *num_comps = nir_imm_int(b, 3);
         nir_def *dim = nir_imm_int(b, image_dim);
         nir_def *_is_array = nir_imm_bool(b, is_array);
         nir_def *is_image = nir_imm_bool(b, true);
         nir_def *size_comps = usclib_tex_state_size(b,
                                                     tex_state,
                                                     num_comps,
                                                     dim,
                                                     _is_array,
                                                     is_image,
                                                     lod);

         twiddled_offset = usclib_twiddle3d(b, coords, size_comps);
         data->common.uses.usclib = true;

         twiddled_offset =
            nir_imul_imm(b, twiddled_offset, util_format_get_blocksize(format));

         break;
      }

      default:
         UNREACHABLE("");
      }

      assert(twiddled_offset);

      if (is_array) {
         assert(array_index);
         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);
         twiddled_offset = nir_iadd(b, twiddled_offset, array_offset);
      }

      /* Offset the address by the co-ordinates. */
      nir_def *base_addr = usclib_tex_state_address(b, tex_state);
      nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
      nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

      nir_def *addr =
         nir_uadd64_32(b, base_addr_lo, base_addr_hi, twiddled_offset);

      nir_def *addr_lo = nir_channel(b, addr, 0);
      nir_def *addr_hi = nir_channel(b, addr, 1);

      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
         nir_def *compare = intr->src[3].ssa;
         nir_def *dma_data = intr->src[4].ssa;

         nir_def *addr_data = nir_vec4(b, addr_lo, addr_hi, compare, dma_data);

         nir_def *atomic_swap = nir_global_atomic_swap_pco(
            b,
            intr->num_components,
            addr_data,
            .access = nir_intrinsic_access(intr),
            .atomic_op = atomic_op);
         if (needs_image_flush(state, b->shader, desc_set, binding))
            nir_dma_flush_pco(b, addr);
         atomic_swap = finish_image_access(b, guard, atomic_swap);
         nir_def_rewrite_uses(&intr->def, atomic_swap);
         nir_instr_remove(&intr->instr);
         return true;
      }

      nir_def *dma_data = intr->src[3].ssa;

      nir_def *addr_data = nir_vec3(b, addr_lo, addr_hi, dma_data);

      data->common.uses.usclib = true;

      nir_def *atomic =
         nir_global_atomic_pco(b,
                               intr->num_components,
                               addr_data,
                               .access = nir_intrinsic_access(intr),
                               .atomic_op = atomic_op);
      if (needs_image_flush(state, b->shader, desc_set, binding))
         nir_dma_flush_pco(b, addr);
      atomic = finish_image_access(b, guard, atomic);
      nir_def_rewrite_uses(&intr->def, atomic);
      nir_instr_remove(&intr->instr);
      return true;
   }

   unsigned smp_desc = ia ? PCO_IA_SAMPLER : PCO_POINT_SAMPLER;
   nir_def *smp_state = nir_load_smp_state_pco(b,
                                               ROGUE_NUM_TEXSTATE_DWORDS,
                                               nir_imm_int(b, 0),
                                               .desc_set = smp_desc,
                                               .binding = smp_desc);

   /* Special case, override buffers to be 2D. */
   if (image_dim == GLSL_SAMPLER_DIM_BUF) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      coords = nir_vec2(b,
                        nir_umod_imm(b, coords, PVR_BUFFER_VIEW_WIDTH),
                        nir_udiv_imm(b, coords, PVR_BUFFER_VIEW_WIDTH));
   }
   /* Special case; lower image cube to arrayed 2d textures. */
   else if (image_dim == GLSL_SAMPLER_DIM_CUBE) {
      image_dim = GLSL_SAMPLER_DIM_2D;
      is_array = true;
   } else if (ia) {
      nir_variable *pos = nir_get_variable_with_location(b->shader,
                                                         nir_var_shader_in,
                                                         VARYING_SLOT_POS,
                                                         glsl_vec4_type());
      pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;

      nir_def *frag_coords = nir_load_input(b,
                                            2,
                                            32,
                                            nir_imm_int(b, 0),
                                            .dest_type = nir_type_float32,
                                            .io_semantics = (nir_io_semantics){
                                               .location = VARYING_SLOT_POS,
                                               .num_slots = 1,
                                            });

      frag_coords = nir_f2i32(b, frag_coords);
      coords = nir_iadd(b, frag_coords, coords);

      nir_def *layer = nir_load_layer_id(b);

      /* Use the view index instead if we're in multiview. */
      if (data->common.multiview) {
         assert(data->fs.view_index_slot >= VARYING_SLOT_VAR0 &&
                data->fs.view_index_slot < VARYING_SLOT_MAX);
         layer = nir_load_input(b,
                                1,
                                32,
                                nir_imm_int(b, 0),
                                .dest_type = nir_type_uint32,
                                .io_semantics = (nir_io_semantics){
                                   .location = data->fs.view_index_slot,
                                   .num_slots = 1,
                                });

         nir_variable *view_index_var =
            nir_get_variable_with_location(b->shader,
                                           nir_var_shader_in,
                                           data->fs.view_index_slot,
                                           glsl_uint_type());

         view_index_var->data.interpolation = INTERP_MODE_FLAT;
      }

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, layer, 2);
      is_array = true;
   } else if (!native && data->common.image_2d_view_of_3d &&
              image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      image_dim = GLSL_SAMPLER_DIM_3D;

      nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                PCO_IMAGE_META_COUNT,
                                                elem,
                                                .desc_set = desc_set,
                                                .binding = binding);

      nir_def *z_slice = nir_channel(b, tex_meta, PCO_IMAGE_META_Z_SLICE);

      coords = nir_pad_vector(b, coords, 3);
      coords = nir_vector_insert_imm(b, coords, z_slice, 2);
   }

   nir_def *float_coords;
   nir_def *int_coords;
   nir_def *float_array_index;
   nir_def *int_array_index;
   num_coord_comps = process_coords(b,
                                    is_array,
                                    false,
                                    coords,
                                    &float_coords,
                                    &int_coords,
                                    &float_array_index,
                                    &int_array_index);

   pco_smp_params params = {
      .tex_state = tex_state,
      .smp_state = smp_state,

      .dest_type = type,

      .sampler_dim = image_dim,

      .nncoords = !hw_int_support,
      .coords = hw_int_support ? int_coords : float_coords,

      .ms_index = sample_index,

      .write_data = write_data,

      .lod_replace = lod,

      .sample_components = is_load ? intr->def.num_components : 0,
      .int_mode = hw_int_support,
   };

   if (is_array) {
      if (hw_array_support) {
         params.array_index = int_array_index;
         UNREACHABLE("Hardware support for array indexing not implemented");
      } else {
         nir_def *array_index = int_array_index;
         assert(array_index);

         nir_def *array_max = usclib_tex_state_array_max(b, tex_state);
         array_index = nir_iclamp(b, array_index, nir_imm_int(b, 0), array_max);

         nir_def *tex_meta = nir_load_tex_meta_pco(b,
                                                   PCO_IMAGE_META_COUNT,
                                                   elem,
                                                   .desc_set = desc_set,
                                                   .binding = binding);

         nir_def *array_stride =
            nir_channel(b, tex_meta, PCO_IMAGE_META_LAYER_SIZE);

         nir_def *array_offset = nir_imul(b, array_index, array_stride);

         nir_def *base_addr = usclib_tex_state_address(b, tex_state);
         nir_def *base_addr_lo = nir_channel(b, base_addr, 0);
         nir_def *base_addr_hi = nir_channel(b, base_addr, 1);

         nir_def *addr =
            nir_uadd64_32(b, base_addr_lo, base_addr_hi, array_offset);

         params.addr_lo = nir_channel(b, addr, 0);
         params.addr_hi = nir_channel(b, addr, 1);

         data->common.uses.usclib = true;
      }
   }

   /* The GL image2D unit may be rebound between a real 2D image and a
    * single slice of a volume without changing the shader. Keep the 2D
    * SMP encoding for ordinary 2D descriptors (including STRIDE).
    */
   nir_if *slice_view = NULL;
   nir_def *slice_result = NULL;
   if (native && image_dim == GLSL_SAMPLER_DIM_2D && !is_array) {
      nir_def *kind = nir_iand_imm(b, nir_channel(b, tex_state, 0), 7);
      slice_view = nir_push_if(b, nir_ieq_imm(b, kind, ROGUE_TEXSTATE_TEXTYPE_3D));
      nir_def *packed = nir_load_tex_meta_pco(b, 1, elem,
                                              .desc_set = desc_set,
                                              .binding = binding,
                                              .component = PCO_IMAGE_META_Z_SLICE);
      nir_def *z = nir_iand_imm(b, packed, 0x7ff);
      pco_smp_params slice = params;
      slice.sampler_dim = GLSL_SAMPLER_DIM_3D;
      slice.coords = nir_vec3(b, nir_channel(b, params.coords, 0),
                              nir_channel(b, params.coords, 1),
                              hw_int_support ? z : nir_u2f32(b, z));
      nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &slice);
      nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));
      if (is_load)
         slice_result = &smp->def;
      nir_push_else(b, slice_view);
   }

   nir_intrinsic_instr *smp = pco_emit_nir_smp(b, &params);
   nir_intrinsic_set_access(smp, nir_intrinsic_access(intr));
   nir_def *result = is_load ? &smp->def : NULL;
   if (slice_view) {
      nir_pop_if(b, slice_view);
      if (is_load)
         result = nir_if_phi(b, slice_result, result);
   }

   result = finish_image_access(b, guard, result);
   if (is_load)
      nir_def_rewrite_uses(&intr->def, result);

   nir_instr_remove(&intr->instr);
   return true;
}

bool pco_nir_lower_images(nir_shader *shader, pco_data *data, pco_ctx *ctx)
{
   struct state state = {
      .data = data,
      .ctx = ctx,
   };

   /* Native storage images all share set 3 binding 0. Scan before mutation. */
   if (data->common.native_image_slots)
      state.native_nonatomic_io = image_desc_has_nonatomic_io(shader, 3, 0);

   return nir_shader_intrinsics_pass(shader,
                                     lower_image,
                                     nir_metadata_none,
                                     &state);
}
