/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_sampler.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/bitset.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_inlines.h"
#include "util/u_math.h"

#include "common/pvr_border.h"
#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "common/pvr_rogue_format.h"
#include "pco/pco.h"
#include "pco/pco_common.h"
#include "pco/pco_data.h"

#include "powervr_context.h"
#include "powervr_format.h"
#include "powervr_job.h"
#include "powervr_resource.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#include "powervr_state.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/texstate.h"

/* ---------------------------------------------------------------------- */
/* Sampler state                                                           */
/* ---------------------------------------------------------------------- */

static uint32_t
powervr_hw_wrap(enum pipe_tex_wrap wrap)
{
   switch (wrap) {
   case PIPE_TEX_WRAP_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_REPEAT;
   case PIPE_TEX_WRAP_CLAMP:
      return ROGUE_TEXSTATE_ADDRMODE_OGL_CLAMP;
   case PIPE_TEX_WRAP_CLAMP_TO_EDGE:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   case PIPE_TEX_WRAP_CLAMP_TO_BORDER:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   case PIPE_TEX_WRAP_MIRROR_REPEAT:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP;
   case PIPE_TEX_WRAP_MIRROR_CLAMP:
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_EDGE:
   case PIPE_TEX_WRAP_MIRROR_CLAMP_TO_BORDER:
      return ROGUE_TEXSTATE_ADDRMODE_FLIP_ONCE_THEN_CLAMP;
   default:
      return ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   }
}

static uint32_t
powervr_hw_filter(enum pipe_tex_filter filter)
{
   return filter == PIPE_TEX_FILTER_LINEAR ? ROGUE_TEXSTATE_FILTER_LINEAR
                                          : ROGUE_TEXSTATE_FILTER_POINT;
}

static uint32_t
powervr_hw_aniso(float max_anisotropy)
{
   if (max_anisotropy >= 16.0f)
      return ROGUE_TEXSTATE_ANISOCTL_X16;
   if (max_anisotropy >= 8.0f)
      return ROGUE_TEXSTATE_ANISOCTL_X8;
   if (max_anisotropy >= 4.0f)
      return ROGUE_TEXSTATE_ANISOCTL_X4;
   if (max_anisotropy >= 2.0f)
      return ROGUE_TEXSTATE_ANISOCTL_X2;

   return ROGUE_TEXSTATE_ANISOCTL_DISABLED;
}

static uint32_t
powervr_hw_lod_clamp(float lod)
{
   const float lod_clamp_max = (float)ROGUE_TEXSTATE_CLAMP_MAX /
                               (1 << ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);

   return util_unsigned_fixed(CLAMP(lod, 0.0f, lod_clamp_max),
                              ROGUE_TEXSTATE_CLAMP_FRACTIONAL_BITS);
}

/* The internal point sampler used for texelFetch and image load/store. The
 * TPU still applies its address modes to integer coordinates, so clamp to
 * border with a zero LOD bias and point filtering. Generate the words instead
 * of copying a raw literal so a field rename cannot silently drift.
 */
void
powervr_pack_point_sampler(uint32_t *dst)
{
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0 = { 0 };
   struct ROGUE_TEXSTATE_SAMPLER_WORD1 word1 = { 0 };

   word0.addrmode_u = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   word0.addrmode_v = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   word0.addrmode_w = ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER;
   word0.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT;
   word0.maxlod = ROGUE_TEXSTATE_CLAMP_MAX;

   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&dst[0], &word0);
   ROGUE_TEXSTATE_SAMPLER_WORD1_pack(&dst[2], &word1);
}

void
powervr_pack_sampler(struct powervr_sampler_state *sampler,
                     const struct pipe_sampler_state *state)
{
   const float max_dadjust =
      ((float)(ROGUE_TEXSTATE_DADJUST_MAX_UINT -
               ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
      (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);
   const float min_dadjust =
      ((float)(ROGUE_TEXSTATE_DADJUST_MIN_UINT -
               ROGUE_TEXSTATE_DADJUST_ZERO_UINT)) /
      (1 << ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);
   struct ROGUE_TEXSTATE_SAMPLER_WORD0 word0 = { 0 };

   word0.magfilter = powervr_hw_filter(state->mag_img_filter);
   word0.minfilter = powervr_hw_filter(state->min_img_filter);
   word0.mipfilter = state->min_mip_filter == PIPE_TEX_MIPFILTER_LINEAR;
   word0.addrmode_u = powervr_hw_wrap(state->wrap_s);
   word0.addrmode_v = powervr_hw_wrap(state->wrap_t);
   word0.addrmode_w = powervr_hw_wrap(state->wrap_r);
   word0.dadjust = ROGUE_TEXSTATE_DADJUST_ZERO_UINT +
                   util_signed_fixed(CLAMP(state->lod_bias,
                                           min_dadjust, max_dadjust),
                                     ROGUE_TEXSTATE_DADJUST_FRACTIONAL_BITS);
   word0.anisoctl = powervr_hw_aniso(state->max_anisotropy);
   if (state->min_mip_filter == PIPE_TEX_MIPFILTER_NONE) {
      /* Keep positive LOD for minification, but point mip selection
       * must still round to level zero.
       */
      word0.minlod = powervr_hw_lod_clamp(MIN2(state->min_lod, 0.25f));
      word0.maxlod = powervr_hw_lod_clamp(MIN2(state->max_lod, 0.25f));
   } else {
      word0.minlod = powervr_hw_lod_clamp(state->min_lod);
      word0.maxlod = powervr_hw_lod_clamp(state->max_lod);
   }
   word0.bordercolor_index = sampler->border_index;

   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->words[0], &word0);
   sampler->words[1] = 0;

   /* Gather copy: both filters linear, mip point. */
   word0.mipfilter = false;
   word0.minfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   word0.magfilter = ROGUE_TEXSTATE_FILTER_LINEAR;
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->gather_words[0], &word0);
   sampler->gather_words[1] = 0;

   /* Minification copy: both filters are the original min filter. */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->words[0], &word0);
   word0.minfilter = powervr_hw_filter(state->min_img_filter);
   word0.magfilter = powervr_hw_filter(state->min_img_filter);
   ROGUE_TEXSTATE_SAMPLER_WORD0_pack(&sampler->min_words[0], &word0);
   sampler->min_words[1] = 0;

   /* Metadata: compare op and the GE8320 workaround predicates. */
   ROGUE_TEXSTATE_SAMPLER_WORD0_unpack(&sampler->words[0], &word0);

   uint32_t meta = 0;
   if (state->compare_mode != PIPE_TEX_COMPARE_NONE)
      meta = state->compare_func & PCO_SAMPLER_COMPARE_MASK;

   const bool addr_u_ok = word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_REPEAT ||
                          word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_FLIP ||
                          word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;
   const bool addr_v_ok = word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_REPEAT ||
                          word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_FLIP ||
                          word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_EDGE;

   meta |= PCO_SAMPLER_NORMALIZED;
   if (word0.anisoctl == ROGUE_TEXSTATE_ANISOCTL_DISABLED &&
       word0.magfilter == ROGUE_TEXSTATE_FILTER_LINEAR &&
       word0.minfilter == ROGUE_TEXSTATE_FILTER_LINEAR && addr_u_ok && addr_v_ok)
      meta |= PCO_SAMPLER_SNORM_RAW_FILTER;

   if ((word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER ||
        word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER) &&
       word0.anisoctl == ROGUE_TEXSTATE_ANISOCTL_DISABLED &&
       word0.magfilter == word0.minfilter)
      meta |= PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK;

   if (!word0.mipfilter)
      meta |= PCO_SAMPLER_MIPFILTER_POINT;
   if (word0.maxlod < 32)
      meta |= PCO_SAMPLER_MAXLOD_LT_HALF;

   if (meta & (PCO_SAMPLER_SNORM_RAW_FILTER |
               PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK))
      meta |= PCO_GE8320_TEX_FIXUP;

   sampler->meta[PCO_SAMPLER_META_COMPARE_OP] = meta;

   if (word0.addrmode_u == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER ||
       word0.addrmode_v == ROGUE_TEXSTATE_ADDRMODE_CLAMP_TO_BORDER) {
      sampler->meta[PCO_SAMPLER_META_BORDER_R] =
         fui(CLAMP(state->border_color.f[0], 0.0f, 1.0f));
      sampler->meta[PCO_SAMPLER_META_BORDER_G] =
         fui(CLAMP(state->border_color.f[1], 0.0f, 1.0f));
      sampler->meta[PCO_SAMPLER_META_BORDER_B] =
         fui(CLAMP(state->border_color.f[2], 0.0f, 1.0f));
   }
}

/* ---------------------------------------------------------------------- */
/* Border colour palette                                                   */
/* ---------------------------------------------------------------------- */

static const union pipe_color_union *
powervr_border_builtin_color(unsigned index)
{
   static const union pipe_color_union colors[6] = {
      { .f = { 0.0f, 0.0f, 0.0f, 0.0f } },
      { .ui = { 0, 0, 0, 0 } },
      { .f = { 0.0f, 0.0f, 0.0f, 1.0f } },
      { .ui = { 0, 0, 0, 1 } },
      { .f = { 1.0f, 1.0f, 1.0f, 1.0f } },
      { .ui = { 1, 1, 1, 1 } },
   };

   return &colors[index];
}

void
powervr_border_table_init(struct powervr_job_ctx *job,
                          const struct pvr_device_info *dev_info)
{
   memset(job->border.map, 0, POWERVR_BORDER_TABLE_SIZE);

   for (unsigned i = 0; i < PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES; i++) {
      pvr_border_pack_entry((uint8_t *)job->border.map +
                               i * PVR_BORDER_COLOR_TABLE_ENTRY_SIZE,
                            PIPE_FORMAT_R8G8B8A8_UNORM,
                            powervr_border_builtin_color(i),
                            i & 1, false, true, dev_info);
   }
}

uint32_t
powervr_border_table_get(struct powervr_job_ctx *job,
                         const union pipe_color_union *color,
                         bool is_int,
                         bool srgb,
                         enum pipe_format color_format)
{
   /* Built-in entries cover the standard transparent black, opaque black and
    * opaque white colors.
    */
   for (unsigned i = 0; i < PVR_BORDER_COLOR_TABLE_NR_BUILTIN_ENTRIES; i++) {
      const union pipe_color_union *builtin =
         powervr_border_builtin_color(i);

      if ((i & 1) != is_int)
         continue;

      if (is_int) {
         if (!memcmp(builtin->ui, color->ui, sizeof(color->ui)))
            return i;
      } else {
         if (!memcmp(builtin->f, color->f, sizeof(color->f)))
            return i;
      }
   }

   /* M2A reserves no custom entries beyond the built-ins; transparent black
    * is the defined fallback.
    */
   return 0;
}

/* ---------------------------------------------------------------------- */
/* Sampler views                                                           */
/* ---------------------------------------------------------------------- */

static enum ROGUE_TEXSTATE_SWIZ
powervr_hw_swizzle(unsigned char swz, bool is_alpha)
{
   switch (swz) {
   case PIPE_SWIZZLE_0:
      return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   case PIPE_SWIZZLE_1:
      return ROGUE_TEXSTATE_SWIZ_SRC_ONE;
   case PIPE_SWIZZLE_X:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_0;
   case PIPE_SWIZZLE_Y:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_1;
   case PIPE_SWIZZLE_Z:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_2;
   case PIPE_SWIZZLE_W:
      return ROGUE_TEXSTATE_SWIZ_SRCCHAN_3;
   case PIPE_SWIZZLE_NONE:
      return is_alpha ? ROGUE_TEXSTATE_SWIZ_SRC_ONE
                      : ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   default:
      return ROGUE_TEXSTATE_SWIZ_SRC_ZERO;
   }
}

static bool
powervr_format_alpha_msb(enum pipe_format format)
{
   const struct util_format_description *desc = util_format_description(format);

   /* sRGB formats have the same storage order as their linear RGB
    * counterpart: the colorspace only selects the transfer function, so
    * accept both when deciding whether alpha sits in the most significant
    * channel (the TPU gamma fixup depends on it).
    */
   if (desc->colorspace != UTIL_FORMAT_COLORSPACE_RGB &&
       desc->colorspace != UTIL_FORMAT_COLORSPACE_SRGB)
      return false;

#if UTIL_ARCH_BIG_ENDIAN
   return desc->swizzle[3] == PIPE_SWIZZLE_X;
#else
   return desc->swizzle[3] == PIPE_SWIZZLE_W;
#endif
}

static uint32_t
powervr_pck_info(enum pipe_format format)
{
   bool scale = false, roundzero = false, split = false;
   enum pco_pck_format pck_format =
      pco_pipe_to_pck_format(format, &scale, &roundzero, &split);
   uint32_t pck_info = pck_format == ~0 ? PVR_PCK_FORMAT_INVALID
                                        : (uint32_t)pck_format;

   if (split)
      pck_info |= PVR_PCK_INFO_SPLIT_BIT;
   if (scale)
      pck_info |= PVR_PCK_INFO_SCALE_BIT;
   if (roundzero)
      pck_info |= PVR_PCK_INFO_ROUNDZERO_BIT;
   if (util_format_is_unorm(format))
      pck_info |= PVR_PCK_INFO_UNORM_BIT;

   return pck_info;
}

static uint32_t
powervr_ge8320_tex_meta(const struct pvr_device_info *dev_info,
                       const uint64_t words[2],
                       uint32_t meta_in)
{
   struct ROGUE_TEXSTATE_IMAGE_WORD0 word0;
   struct ROGUE_TEXSTATE_IMAGE_WORD1 word1 = { 0 };
   struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 stride_word1 = { 0 };
   uint32_t meta = meta_in;
   uint32_t word0_dw[2], word1_dw[2];

   if (!PVR_HAS_FEATURE(dev_info, sampler_snorm_raw_filter) &&
       !PVR_HAS_FEATURE(dev_info, sampler_etc2_border_meta))
      return meta;

   memcpy(word0_dw, words, sizeof(word0_dw));
   memcpy(word1_dw, &words[1], sizeof(word1_dw));
   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(word0_dw, &word0);
   if (word0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE)
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(word1_dw, &stride_word1);
   else
      ROGUE_TEXSTATE_IMAGE_WORD1_unpack(word1_dw, &word1);

   /* The shader condition has always read the border bit from descriptor bit
    * 58, including for STRIDE images where it is reserved and zero.
    */
   const bool border = (words[1] >> 58) & 1;
   const bool snorm_format =
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S8 ||
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S8S8 ||
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S8S8S8S8 ||
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S16 ||
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S16S16 ||
      word0.texformat == ROGUE_TEXSTATE_FORMAT_S16S16S16S16;

   if (snorm_format)
      meta |= PCO_IMAGE_PCK_SNORM_FORMAT;
   if (word0.textype == ROGUE_TEXSTATE_TEXTYPE_2D)
      meta |= PCO_IMAGE_PCK_TEXTYPE_2D;
   if (word0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE)
      meta |= PCO_IMAGE_PCK_TEXTYPE_STRIDE;
   if (word0.smpcnt == 0)
      meta |= PCO_IMAGE_PCK_SMPCNT_ZERO;
   if ((word0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE
           ? stride_word1.num_mip_levels
           : word1.num_mip_levels) == 1)
      meta |= PCO_IMAGE_PCK_SINGLE_MIP;
   if (!border)
      meta |= PCO_IMAGE_PCK_NO_BORDER;
   if ((uint32_t)word0.texformat ==
       (uint32_t)ROGUE_TEXSTATE_FORMAT_COMPRESSED_ETC2_PUNCHTHROUGHA)
      meta |= PCO_IMAGE_PCK_ETC2_RGB8A1;
   if ((meta & (PCO_IMAGE_PCK_SNORM_FORMAT | PCO_IMAGE_PCK_ETC2_RGB8A1)) != 0)
      meta |= PCO_GE8320_TEX_FIXUP;

   return meta;
}

static bool
powervr_tex_format_tex_type(enum pipe_texture_target target,
                            bool twiddled,
                            enum ROGUE_TEXSTATE_TEXTYPE *textype)
{
   switch (target) {
   case PIPE_TEXTURE_1D:
      *textype = ROGUE_TEXSTATE_TEXTYPE_1D;
      return true;
   case PIPE_TEXTURE_2D:
   case PIPE_TEXTURE_RECT:
   case PIPE_TEXTURE_2D_ARRAY:
      *textype = twiddled ? ROGUE_TEXSTATE_TEXTYPE_2D
                          : ROGUE_TEXSTATE_TEXTYPE_STRIDE;
      return true;
   case PIPE_TEXTURE_CUBE:
   case PIPE_TEXTURE_CUBE_ARRAY:
      *textype = twiddled ? ROGUE_TEXSTATE_TEXTYPE_CUBE
                          : ROGUE_TEXSTATE_TEXTYPE_2D;
      return true;
   case PIPE_TEXTURE_3D:
      *textype = ROGUE_TEXSTATE_TEXTYPE_3D;
      return true;
   default:
      return false;
   }
}

/* A stencil-aspect sampler view aliases a packed depth/stencil resource.
 * Only the matching packed depth format is valid: the TPU format extracts the
 * stencil byte, and the address pitch comes from the resource layout.
 */
static bool
powervr_is_stencil_view(enum pipe_format view_format,
                        enum pipe_format resource_format)
{
   switch (view_format) {
   case PIPE_FORMAT_X24S8_UINT:
      return resource_format == PIPE_FORMAT_Z24_UNORM_S8_UINT;
   case PIPE_FORMAT_X32_S8X24_UINT:
      return resource_format == PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   case PIPE_FORMAT_S8_UINT:
      return resource_format == PIPE_FORMAT_S8_UINT;
   default:
      return false;
   }
}

bool
powervr_pack_image_view(struct powervr_sampler_view *view,
                        struct pipe_resource *texture,
                        const struct pipe_sampler_view *templ,
                        const struct pvr_device_info *dev_info)
{
   struct powervr_resource *res = powervr_resource(texture);
   const struct powervr_layout *layout = &res->layout;
   const enum pipe_format format = templ->format;
   const struct util_format_description *desc =
      util_format_description(format);
   const bool twiddled = layout->twiddled;
   const bool is_array = texture->target == PIPE_TEXTURE_2D_ARRAY;
   const bool is_cube = texture->target == PIPE_TEXTURE_CUBE ||
                        texture->target == PIPE_TEXTURE_CUBE_ARRAY;
   const bool is_stencil =
      powervr_is_stencil_view(format, texture->format);
   enum ROGUE_TEXSTATE_TEXTYPE textype;
   uint64_t layer_offset = 0;
   unsigned view_layers = texture->array_size;

   if (is_array) {
      const unsigned first = templ->u.tex.first_layer;
      const unsigned last = templ->u.tex.last_layer;
      if (!twiddled || texture->array_size > PVR_MAX_ARRAY_LAYERS ||
          first > last || last >= texture->array_size ||
          layout->array_size != texture->array_size ||
          !powervr_layout_array_offsets_fit(layout))
         return false;

      layer_offset = (uint64_t)first * layout->layer_stride;
      view_layers = last - first + 1;
   }

   if ((format == PIPE_FORMAT_X24S8_UINT ||
        format == PIPE_FORMAT_X32_S8X24_UINT ||
        format == PIPE_FORMAT_S8_UINT) &&
       !is_stencil)
      return false;

   /* This initializes textype and must run in every build: with NDEBUG an
    * assert() would leave the descriptor field indeterminate.
    */
   if (!powervr_tex_format_tex_type(texture->target, twiddled, &textype))
      return false;

   struct ROGUE_TEXSTATE_IMAGE_WORD0 word0 = { 0 };
   const unsigned base_level = templ->u.tex.first_level;
   if (base_level > templ->u.tex.last_level ||
       templ->u.tex.last_level > texture->last_level ||
       templ->u.tex.last_level >= layout->levels)
      return false;
   const unsigned num_mip_levels = templ->u.tex.last_level - base_level + 1;
   const struct powervr_mip_level *base_mip = &layout->level[base_level];

   word0.textype = textype;
   word0.texformat = (enum ROGUE_TEXSTATE_FORMAT)
      powervr_rogue_format_tex_format(format);
   /* The TPU selects the sample plane with the log2 of the sample count;
    * zero is single-sample. Multisample fetches must not resolve.
    */
   word0.smpcnt = util_logbase2(MAX2(texture->nr_samples, 1));
   /* Twiddled sampling keeps the resource extent and the base of mip 0;
    * the view level is expressed by baselevel/mip count. A STRIDE
    * descriptor has no baselevel field, so it must be rebased on the
    * selected level with that level's extent.
    */
   if (twiddled) {
      word0.width = texture->width0 - 1;
      word0.height = texture->height0 - 1;
   } else {
      word0.width = MAX2(texture->width0 >> base_level, 1) - 1;
      word0.height = MAX2(texture->height0 >> base_level, 1) - 1;
   }

   /* Compose the view swizzle with the format's storage swizzle. */
   {
      const unsigned char view_swz[4] = {
         templ->swizzle_r, templ->swizzle_g, templ->swizzle_b,
         templ->swizzle_a,
      };

      for (unsigned i = 0; i < 4; i++) {
         const unsigned char swz = view_swz[i];
         unsigned char composed;

         if (is_stencil) {
            /* The TPU presents the stencil byte as the logical texel
             * (s,0,0,1). Apply the GL swizzle to that logical result once;
             * composing it with the packed format's byte swizzle again
             * would turn a requested zero into the stencil channel.
             */
            switch (swz) {
            case PIPE_SWIZZLE_X:
               composed = PIPE_SWIZZLE_X;
               break;
            case PIPE_SWIZZLE_1:
               composed = PIPE_SWIZZLE_1;
               break;
            case PIPE_SWIZZLE_W:
               composed = PIPE_SWIZZLE_1;
               break;
            default:
               composed = PIPE_SWIZZLE_0;
               break;
            }
         } else {
            composed = swz <= PIPE_SWIZZLE_W ? desc->swizzle[swz] : swz;
         }

         switch (i) {
         case 0:
            word0.swiz0 = powervr_hw_swizzle(composed, false);
            break;
         case 1:
            word0.swiz1 = powervr_hw_swizzle(composed, false);
            break;
         case 2:
            word0.swiz2 = powervr_hw_swizzle(composed, false);
            break;
         default:
            word0.swiz3 = powervr_hw_swizzle(composed, true);
            break;
         }
      }
   }

   if (util_format_is_srgb(format)) {
      if (util_format_get_nr_components(format) == 2) {
         if (util_format_has_alpha(format))
            word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_R;
         else
            word0.twocomp_gamma = ROGUE_TEXSTATE_TWOCOMP_GAMMA_RG;
      } else {
         word0.gamma = ROGUE_TEXSTATE_GAMMA_ON;
      }
   }

   {
      uint32_t word0_dw[2];

      ROGUE_TEXSTATE_IMAGE_WORD0_pack(word0_dw, &word0);
      memcpy(&view->words[0], word0_dw, sizeof(word0_dw));
   }

   const unsigned array_layers =
      is_cube && texture->target == PIPE_TEXTURE_CUBE_ARRAY
         ? texture->array_size / 6
         : view_layers;

   uint32_t word1_dw[2];

   if (!twiddled) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1 = { 0 };

      word1.texaddr = PVR_DEV_ADDR_OFFSET(res->dev_addr, base_mip->offset);
      word1.stride = base_mip->pitch > 0
                        ? base_mip->pitch / layout->block_bytes - 1
                        : 0;
      word1.num_mip_levels = 1;
      word1.mipmaps_present = false;
      word1.alpha_msb = powervr_format_alpha_msb(format);
      if (util_format_is_compressed(format))
         word1.tpu_image_state_v2_compression_mode =
            ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;

      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(word1_dw, &word1);
   } else {
      struct ROGUE_TEXSTATE_IMAGE_WORD1 word1 = { 0 };

      /* Rebase the layer, not the mip: BASELEVEL selects the mip within
       * the selected layer's original chain.
       */
      word1.texaddr = PVR_DEV_ADDR_OFFSET(res->dev_addr,
                                        layer_offset + layout->level[0].offset);
      word1.baselevel = base_level;
      word1.num_mip_levels = num_mip_levels;
      /* The chain footprint follows the resource, not the view window: a
       * single-level view of a mipmapped resource still addresses the full
       * stored chain from mip 0.
       */
      word1.mipmaps_present = texture->last_level > 0;
      word1.alpha_msb = powervr_format_alpha_msb(format);

      if (texture->target == PIPE_TEXTURE_3D) {
         if (texture->depth0 > 0)
            word1.depth = texture->depth0 - 1;
      } else if (array_layers > 0) {
         word1.depth = array_layers - 1;
      }

      if (util_format_is_compressed(format))
         word1.tpu_image_state_v2_compression_mode =
            ROGUE_TEXSTATE_COMPRESSION_MODE_TPU;

      ROGUE_TEXSTATE_IMAGE_WORD1_pack(word1_dw, &word1);
   }

   memcpy(&view->words[1], word1_dw, sizeof(word1_dw));

   view->meta[PCO_IMAGE_META_LAYER_SIZE] = layout->layer_stride;
   view->meta[PCO_IMAGE_META_BUFFER_ELEMS] = 0;
   view->meta[PCO_IMAGE_META_Z_SLICE] = 0;
   view->meta[PCO_IMAGE_META_PCK_INFO] =
      powervr_pck_info(format) |
      powervr_ge8320_tex_meta(dev_info, view->words, 0);

   /* A cube sampling view also carries the 2D state of one face. Faces are
    * stored layer-major, so the shader selects the face with the layer stride.
    */
   if (is_cube) {
      struct ROGUE_TEXSTATE_IMAGE_WORD0 face_word0 = word0;
      struct ROGUE_TEXSTATE_IMAGE_WORD1 face_word1;

      ROGUE_TEXSTATE_IMAGE_WORD1_unpack(word1_dw, &face_word1);
      face_word0.textype = ROGUE_TEXSTATE_TEXTYPE_2D;
      face_word1.depth = 0;

      {
         uint32_t face_dw[2];

         ROGUE_TEXSTATE_IMAGE_WORD0_pack(face_dw, &face_word0);
         memcpy(&view->face_words[0], face_dw, sizeof(face_dw));
         ROGUE_TEXSTATE_IMAGE_WORD1_pack(face_dw, &face_word1);
         memcpy(&view->face_words[1], face_dw, sizeof(face_dw));
      }
   }

   return true;
}

/* ---------------------------------------------------------------------- */
/* Gallium callbacks                                                       */
/* ---------------------------------------------------------------------- */

void
powervr_fill_image_record(uint32_t *dst, const struct powervr_sampler_view *view)
{
   memcpy(&dst[0], &view->words[0], sizeof(uint64_t));
   memcpy(&dst[2], &view->words[1], sizeof(uint64_t));
   memcpy(&dst[4], view->meta, sizeof(view->meta));
   memcpy(&dst[8], &view->face_words[0], sizeof(uint64_t));
   memcpy(&dst[10], &view->face_words[1], sizeof(uint64_t));
}

void
powervr_fill_sampler_record(uint32_t *dst,
                           const struct powervr_sampler_state *sampler)
{
   memcpy(&dst[0], &sampler->words[0], sizeof(uint64_t));
   memcpy(&dst[2], &sampler->words[1], sizeof(uint64_t));
   memcpy(&dst[4], sampler->meta, sizeof(sampler->meta));
   memcpy(&dst[8], &sampler->gather_words[0], sizeof(uint64_t));
   memcpy(&dst[10], &sampler->gather_words[1], sizeof(uint64_t));
   memcpy(&dst[12], &sampler->min_words[0], sizeof(uint64_t));
   memcpy(&dst[14], &sampler->min_words[1], sizeof(uint64_t));
}

/* Rebase a packed view on the first layer of a layered image binding. The
 * TPU addresses layers from the descriptor base, so a non-zero base layer is
 * folded into the texel address and the layer count into the depth field.
 */
static void
powervr_image_view_rebase(struct powervr_sampler_view *view,
                          unsigned first_layer,
                          unsigned layers)
{
   const uint32_t layer_stride = view->meta[PCO_IMAGE_META_LAYER_SIZE];
   uint32_t word0_dw[2], word1_dw[2];
   struct ROGUE_TEXSTATE_IMAGE_WORD0 word0;
   uint64_t texaddr;

   memcpy(word0_dw, view->words, sizeof(word0_dw));
   memcpy(word1_dw, &view->words[1], sizeof(word1_dw));
   ROGUE_TEXSTATE_IMAGE_WORD0_unpack(word0_dw, &word0);

   if (word0.textype == ROGUE_TEXSTATE_TEXTYPE_STRIDE) {
      struct ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1 word1;

      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_unpack(word1_dw, &word1);
      texaddr = word1.texaddr.addr;
      texaddr += (uint64_t)first_layer * layer_stride;
      word1.texaddr = PVR_DEV_ADDR(texaddr);
      ROGUE_TEXSTATE_STRIDE_IMAGE_WORD1_pack(word1_dw, &word1);
   } else {
      struct ROGUE_TEXSTATE_IMAGE_WORD1 word1;

      ROGUE_TEXSTATE_IMAGE_WORD1_unpack(word1_dw, &word1);
      texaddr = word1.texaddr.addr;
      texaddr += (uint64_t)first_layer * layer_stride;
      word1.texaddr = PVR_DEV_ADDR(texaddr);
      word1.depth = layers - 1;
      ROGUE_TEXSTATE_IMAGE_WORD1_pack(word1_dw, &word1);
   }

   memcpy(&view->words[1], word1_dw, sizeof(word1_dw));
}

bool
powervr_pack_image_record(uint32_t *dst,
                          const struct pipe_image_view *iv,
                          const struct pvr_device_info *dev_info)
{
   struct powervr_sampler_view view = { 0 };
   struct pipe_sampler_view templ = {
      .format = iv->format,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };

   memset(dst, 0, 12 * sizeof(uint32_t));

   if (!iv->resource || iv->resource->target == PIPE_BUFFER)
      return false;

   struct pipe_resource *tex = iv->resource;
   const struct powervr_layout *layout = &powervr_resource(tex)->layout;
   const unsigned level = iv->u.tex.level;
   const unsigned first = iv->u.tex.first_layer;
   const unsigned last = iv->u.tex.last_layer;
   const bool volume = tex->target == PIPE_TEXTURE_3D;
   const bool array = tex->target == PIPE_TEXTURE_2D_ARRAY;
   const bool cube = tex->target == PIPE_TEXTURE_CUBE ||
                     tex->target == PIPE_TEXTURE_CUBE_ARRAY;
   const bool slice = iv->u.tex.is_2d_view_of_3d;
   const struct pvr_format *fmt = powervr_rogue_format(iv->format);
   if (!fmt || !(fmt->bind & PVR_BIND_STORAGE_IMAGE) ||
       tex->nr_samples > 1 || level > tex->last_level || level >= layout->levels ||
       (!array && (layout->total_size > UINT32_MAX || !layout->layer_stride)) ||
       util_format_get_blocksize(iv->format) != layout->block_bytes ||
       layout->block_w != 1 || layout->block_h != 1 ||
       tex->width0 > 16384 || tex->height0 > 16384 || tex->depth0 > 2048 ||
       tex->array_size > 2048 || first > last ||
       (iv->u.tex.single_layer_view && first != last) ||
       (slice && (!volume || first != last)))
      return false;

   const unsigned limit = volume ? u_minify(tex->depth0, level) : tex->array_size;
   if (last >= limit || (volume && !slice && (first || last + 1 != limit)))
      return false;

   const struct powervr_mip_level *mip = &layout->level[level];
   if (!layout->twiddled &&
       (tex->target != PIPE_TEXTURE_2D || !mip->pitch ||
        mip->pitch % layout->block_bytes || mip->pitch / layout->block_bytes > 32768))
      return false;

   templ.u.tex.first_level = iv->u.tex.level;
   templ.u.tex.last_level = iv->u.tex.level;
   if (array) {
      templ.u.tex.first_layer = first;
      templ.u.tex.last_layer = last;
   }

   if (!powervr_pack_image_view(&view, iv->resource, &templ, dev_info))
      return false;

   if (cube)
      memcpy(view.words, view.face_words, sizeof(view.words));
   if (!volume && !array)
      powervr_image_view_rebase(&view, first, last - first + 1);

   /* Set 3 only. Physical dimensions are POT(base) >> level, which can
    * differ from POT(base >> level). Keep logical bounds in the TPU state.
    */
   view.meta[PCO_IMAGE_META_BUFFER_ELEMS] = layout->twiddled
      ? mip->offset - layout->level[0].offset : 0;
   view.meta[PCO_IMAGE_META_Z_SLICE] = slice ? first : 0;
   if (layout->twiddled) {
      view.meta[PCO_IMAGE_META_Z_SLICE] |=
         (util_logbase2(mip->width) << 11) |
         (util_logbase2(mip->height) << 16) |
         (util_logbase2(mip->depth) << 21);
   }

   powervr_fill_image_record(dst, &view);
   return true;
}

static void *
powervr_create_sampler_state(struct pipe_context *pctx,
                             const struct pipe_sampler_state *state)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_sampler_state *sampler = CALLOC_STRUCT(powervr_sampler_state);

   if (!sampler)
      return NULL;

   sampler->base = *state;

   if (state->border_color.f[3] < 0.5f ||
       state->wrap_s == PIPE_TEX_WRAP_CLAMP_TO_BORDER ||
       state->wrap_t == PIPE_TEX_WRAP_CLAMP_TO_BORDER ||
       state->wrap_r == PIPE_TEX_WRAP_CLAMP_TO_BORDER) {
      sampler->border_index =
         powervr_border_table_get(&ctx->job, &state->border_color, false,
                                  false, PIPE_FORMAT_R8G8B8A8_UNORM);
   }

   powervr_pack_sampler(sampler, state);
   return sampler;
}

static void
powervr_sampler_binding_dirty(struct powervr_context *ctx, mesa_shader_stage stage)
{
   powervr_dirty_descriptor(ctx, stage);
   const struct powervr_shader_state *shader = stage == MESA_SHADER_VERTEX ? ctx->vs :
                                               stage == MESA_SHADER_FRAGMENT ? ctx->fs : NULL;
   if (shader && shader->filtered_units)
      powervr_dirty_mark(ctx, POWERVR_DIRTY_KEY);
}

static void
powervr_bind_sampler_states(struct pipe_context *pctx,
                            mesa_shader_stage shader,
                            unsigned start_slot,
                            unsigned num_samplers,
                            void **samplers)
{
   struct powervr_context *ctx = powervr_context(pctx);

   for (unsigned i = 0; i < num_samplers; i++)
      ctx->sampler_states[shader][start_slot + i] = samplers ? samplers[i] : NULL;

   powervr_sampler_binding_dirty(ctx, shader);
}

static void
powervr_delete_sampler_state(struct pipe_context *pctx, void *state)
{
   FREE(state);
}

static struct pipe_sampler_view *
powervr_create_sampler_view(struct pipe_context *pctx,
                            struct pipe_resource *texture,
                            const struct pipe_sampler_view *templ)
{
   struct powervr_context *ctx = powervr_context(pctx);
   struct powervr_sampler_view *view = CALLOC_STRUCT(powervr_sampler_view);

   if (!view)
      return NULL;

   view->base = *templ;
   view->base.reference.count = 1;
   view->base.texture = NULL;
   pipe_resource_reference(&view->base.texture, texture);
   view->base.context = pctx;

   if (!powervr_pack_image_view(view, texture, templ,
                                pvr_drm_info(ctx->screen->drm))) {
      pipe_resource_reference(&view->base.texture, NULL);
      FREE(view);
      return NULL;
   }

   return &view->base;
}

static void
powervr_sampler_view_destroy(struct pipe_context *pctx,
                             struct pipe_sampler_view *view)
{
   pipe_resource_reference(&view->texture, NULL);
   FREE(view);
}

static void
powervr_set_sampler_views(struct pipe_context *pctx,
                          mesa_shader_stage shader,
                          unsigned start_slot,
                          unsigned num_views,
                          unsigned unbind_num_trailing_slots,
                          struct pipe_sampler_view **views)
{
   struct powervr_context *ctx = powervr_context(pctx);

   for (unsigned i = 0; i < num_views; i++) {
      pipe_sampler_view_reference(&ctx->sampler_views[shader][start_slot + i],
                                  views ? views[i] : NULL);
   }

   for (unsigned i = 0; i < unbind_num_trailing_slots; i++) {
      pipe_sampler_view_reference(&ctx->sampler_views[shader]
                                                   [start_slot + num_views + i],
                                  NULL);
   }

   powervr_sampler_binding_dirty(ctx, shader);
}

void powervr_sampler_init(struct pipe_context *pctx)
{
   pctx->create_sampler_state = powervr_create_sampler_state;
   pctx->bind_sampler_states = powervr_bind_sampler_states;
   pctx->delete_sampler_state = powervr_delete_sampler_state;
   pctx->create_sampler_view = powervr_create_sampler_view;
   pctx->sampler_view_destroy = powervr_sampler_view_destroy;
   pctx->set_sampler_views = powervr_set_sampler_views;
}
