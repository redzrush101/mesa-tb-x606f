/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_format.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "common/pvr_rogue_format.h"
#include "util/format/u_format.h"
#include "pvr_types.h"

#include "util/macros.h"

/* The generated CSB headers expect the address type hooks from pvr_csb.h. */
#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/pbestate.h"
#include "csbgen/rogue/texstate.h"

/* Native ASTC 2D LDR is exposed by the Gallium powervr driver only. Keeping
 * the entries here leaves the shared Rogue table (and with it the Vulkan pvr
 * driver's advertised format list) untouched. The TEXFORMAT codes are the
 * FORMAT_COMPRESSED values 0..13, one per 2D footprint.
 */
#define ASTC_FORMAT(tex_fmt)                                   \
   {                                                           \
      .tex_format = ROGUE_TEXSTATE_FORMAT_COMPRESSED_##tex_fmt, \
      .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,        \
      .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,      \
      .bind = PVR_BIND_SAMPLER_VIEW,                            \
   }

static const struct pvr_format powervr_astc_ldr_formats[] = {
   [0] = ASTC_FORMAT(ASTC_4X4),
   [1] = ASTC_FORMAT(ASTC_5X4),
   [2] = ASTC_FORMAT(ASTC_5X5),
   [3] = ASTC_FORMAT(ASTC_6X5),
   [4] = ASTC_FORMAT(ASTC_6X6),
   [5] = ASTC_FORMAT(ASTC_8X5),
   [6] = ASTC_FORMAT(ASTC_8X6),
   [7] = ASTC_FORMAT(ASTC_8X8),
   [8] = ASTC_FORMAT(ASTC_10X5),
   [9] = ASTC_FORMAT(ASTC_10X6),
   [10] = ASTC_FORMAT(ASTC_10X8),
   [11] = ASTC_FORMAT(ASTC_10X10),
   [12] = ASTC_FORMAT(ASTC_12X10),
   [13] = ASTC_FORMAT(ASTC_12X12),
};

#undef ASTC_FORMAT

static const struct pvr_format *
powervr_astc_ldr_format(enum pipe_format format)
{
   unsigned footprint;

   switch (format) {
   case PIPE_FORMAT_ASTC_4x4:
   case PIPE_FORMAT_ASTC_4x4_SRGB:
      footprint = 0;
      break;
   case PIPE_FORMAT_ASTC_5x4:
   case PIPE_FORMAT_ASTC_5x4_SRGB:
      footprint = 1;
      break;
   case PIPE_FORMAT_ASTC_5x5:
   case PIPE_FORMAT_ASTC_5x5_SRGB:
      footprint = 2;
      break;
   case PIPE_FORMAT_ASTC_6x5:
   case PIPE_FORMAT_ASTC_6x5_SRGB:
      footprint = 3;
      break;
   case PIPE_FORMAT_ASTC_6x6:
   case PIPE_FORMAT_ASTC_6x6_SRGB:
      footprint = 4;
      break;
   case PIPE_FORMAT_ASTC_8x5:
   case PIPE_FORMAT_ASTC_8x5_SRGB:
      footprint = 5;
      break;
   case PIPE_FORMAT_ASTC_8x6:
   case PIPE_FORMAT_ASTC_8x6_SRGB:
      footprint = 6;
      break;
   case PIPE_FORMAT_ASTC_8x8:
   case PIPE_FORMAT_ASTC_8x8_SRGB:
      footprint = 7;
      break;
   case PIPE_FORMAT_ASTC_10x5:
   case PIPE_FORMAT_ASTC_10x5_SRGB:
      footprint = 8;
      break;
   case PIPE_FORMAT_ASTC_10x6:
   case PIPE_FORMAT_ASTC_10x6_SRGB:
      footprint = 9;
      break;
   case PIPE_FORMAT_ASTC_10x8:
   case PIPE_FORMAT_ASTC_10x8_SRGB:
      footprint = 10;
      break;
   case PIPE_FORMAT_ASTC_10x10:
   case PIPE_FORMAT_ASTC_10x10_SRGB:
      footprint = 11;
      break;
   case PIPE_FORMAT_ASTC_12x10:
   case PIPE_FORMAT_ASTC_12x10_SRGB:
      footprint = 12;
      break;
   case PIPE_FORMAT_ASTC_12x12:
   case PIPE_FORMAT_ASTC_12x12_SRGB:
      footprint = 13;
      break;
   default:
      return NULL;
   }

   return &powervr_astc_ldr_formats[footprint];
}

/* X8 RGBX/BGRX/XRGB/XBGR scanout formats. The shared Rogue table has no X8
 * entries because the Vulkan driver does not expose them, but wlroots and
 * phoc allocate DRM_FORMAT_XRGB8888 and expect it to be renderable,
 * sampleable and exportable. The TPU format only encodes component sizes;
 * the channel order comes from the view swizzle, and the format
 * description's alpha swizzle is ONE so the unused X byte never becomes
 * alpha. The PBE path maps these to the matching A8 format through
 * powervr_fs_output_format().
 */
#define X8_FORMAT(tex_fmt)                                    \
   {                                                          \
      .tex_format = ROGUE_TEXSTATE_FORMAT_##tex_fmt,          \
      .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,      \
      .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,    \
      .bind = PVR_BIND_VERTEX_BUFFER | PVR_BIND_SAMPLER_VIEW | \
              PVR_BIND_RENDER_TARGET,                         \
   }

static const struct pvr_format powervr_x8_formats[] = {
   [PIPE_FORMAT_B8G8R8X8_UNORM] = X8_FORMAT(U8U8U8U8),
   [PIPE_FORMAT_R8G8B8X8_UNORM] = X8_FORMAT(U8U8U8U8),
   [PIPE_FORMAT_X8R8G8B8_UNORM] = X8_FORMAT(U8U8U8U8),
   [PIPE_FORMAT_X8B8G8R8_UNORM] = X8_FORMAT(U8U8U8U8),
};

#undef X8_FORMAT

/* DRM_FORMAT_BGRA8888 maps to A8R8G8B8_UNORM in the DRI image table. The
 * shared Rogue table covers its byte-reversed sibling A8B8G8R8 but not this
 * one, so phoc's BGRA scanout buffers failed format enumeration before the
 * render allowlist was consulted. The TPU format only encodes component
 * sizes; the channel order comes from the format swizzle, and the PBE
 * derives its packing from the same uniform 8-bit layout.
 */
static const struct pvr_format powervr_a8r8g8b8_unorm_format = {
   .tex_format = ROGUE_TEXSTATE_FORMAT_U8U8U8U8,
   .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
   .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
   .bind = PVR_BIND_SAMPLER_VIEW | PVR_BIND_RENDER_TARGET,
};

/* Sampling-only A8_UNORM for util_pstipple_create_stipple_texture(): the
 * desktop GL state tracker always creates a 32x32 A8 stipple texture when
 * polygon stipple is emulated, and st_update_polygon_stipple() passes a NULL
 * texture into create_sampler_view() when allocation fails (causing SIGSEGV
 * at NULL+0x4e in glxgears, glxheads, eglgears_x11, supertux2 and Xwayland).
 */
static const struct pvr_format powervr_a8_unorm_format = {
   .tex_format = ROGUE_TEXSTATE_FORMAT_U8,
   .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
   .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
   .bind = PVR_BIND_SAMPLER_VIEW,
};

/* Stencil-aspect sampler views of a packed depth/stencil resource. These are
 * sampling-only aliases: ST asks for them when GL_DEPTH_STENCIL_TEXTURE_MODE
 * selects the stencil aspect, and the TPU needs the stencil-only format
 * instead of the combined one. The matching depth formats are validated in
 * powervr_pack_image_view().
 */
static const struct pvr_format powervr_stencil_formats[] = {
   [PIPE_FORMAT_X24S8_UINT] = {
      .tex_format = ROGUE_TEXSTATE_FORMAT_U8X24,
      .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
      .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
      .bind = PVR_BIND_SAMPLER_VIEW,
   },
   [PIPE_FORMAT_X32_S8X24_UINT] = {
      .tex_format = ROGUE_TEXSTATE_FORMAT_X24G8X32,
      .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
      .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,
      .bind = PVR_BIND_SAMPLER_VIEW,
   },
};

const struct pvr_format *
powervr_rogue_format(enum pipe_format format)
{
   const struct pvr_format *astc = powervr_astc_ldr_format(format);

   if (astc)
      return astc;

   if (format < ARRAY_SIZE(powervr_x8_formats) &&
       powervr_x8_formats[format].bind)
      return &powervr_x8_formats[format];

   if (format == PIPE_FORMAT_A8R8G8B8_UNORM)
      return &powervr_a8r8g8b8_unorm_format;

   if (format == PIPE_FORMAT_A8_UNORM)
      return &powervr_a8_unorm_format;

   if (format < ARRAY_SIZE(powervr_stencil_formats) &&
       powervr_stencil_formats[format].bind)
      return &powervr_stencil_formats[format];

   return pvr_rogue_format(format);
}

enum pipe_format
powervr_fs_output_format(enum pipe_format format)
{
   switch (format) {
   case PIPE_FORMAT_R8G8B8X8_UNORM:
      return PIPE_FORMAT_R8G8B8A8_UNORM;
   case PIPE_FORMAT_B8G8R8X8_UNORM:
      return PIPE_FORMAT_B8G8R8A8_UNORM;
   case PIPE_FORMAT_X8R8G8B8_UNORM:
      return PIPE_FORMAT_A8R8G8B8_UNORM;
   case PIPE_FORMAT_X8B8G8R8_UNORM:
      return PIPE_FORMAT_A8B8G8R8_UNORM;
   default:
      return format;
   }
}

/* Channel type and width of a plain format. Returns false for formats that
 * have no uniform per-channel layout.
 */
static bool
powervr_format_channel_info(enum pipe_format format,
                            unsigned *bits_out,
                            unsigned *nr_out)
{
   const struct util_format_description *desc = util_format_description(format);
   unsigned bits = 0, nr = 0;

   if (!util_format_is_plain(format) || util_format_is_compressed(format))
      return false;

   for (unsigned i = 0; i < 4; i++) {
      if (!desc->channel[i].size)
         continue;
      if (bits && bits != desc->channel[i].size)
         return false;
      bits = desc->channel[i].size;
      nr++;
   }

   if (!nr)
      return false;

   *bits_out = bits;
   *nr_out = nr;
   return true;
}

/* The shared table covers the validated formats. For the remaining plain
 * formats, derive the PBE packing from the channel layout so that auxiliary
 * targets (for example an RGB8 mipmap destination) still render.
 */
uint32_t
powervr_format_pbe_packmode(enum pipe_format format)
{
   const enum ROGUE_PBESTATE_PACKMODE mode =
      pvr_rogue_format_pbe_packmode(format);
   unsigned bits, nr;

   if (mode != ROGUE_PBESTATE_PACKMODE_INVALID)
      return mode;

   if (!powervr_format_channel_info(format, &bits, &nr))
      return ROGUE_PBESTATE_PACKMODE_INVALID;

   switch (bits) {
   case 8:
      return util_format_is_pure_sint(format)
                ? ROGUE_PBESTATE_PACKMODE_S8S8S8S8
                : ROGUE_PBESTATE_PACKMODE_U8U8U8U8;
   case 16:
      if (util_format_is_float(format))
         return ROGUE_PBESTATE_PACKMODE_F16F16F16F16;
      if (util_format_is_pure_sint(format))
         return ROGUE_PBESTATE_PACKMODE_S16S16S16S16;
      if (util_format_is_pure_uint(format))
         return ROGUE_PBESTATE_PACKMODE_U16U16U16U16;
      return util_format_is_snorm(format)
                ? ROGUE_PBESTATE_PACKMODE_S16S16S16S16
                : ROGUE_PBESTATE_PACKMODE_U16U16U16U16;
   case 32:
      if (util_format_is_float(format))
         return ROGUE_PBESTATE_PACKMODE_F32F32F32F32;
      if (util_format_is_pure_sint(format))
         return ROGUE_PBESTATE_PACKMODE_S32S32S32S32;
      return ROGUE_PBESTATE_PACKMODE_U32U32U32U32;
   default:
      return ROGUE_PBESTATE_PACKMODE_INVALID;
   }
}

uint32_t
powervr_format_pbe_accum_format(enum pipe_format format)
{
   const enum pvr_pbe_accum_format accum =
      pvr_rogue_format_pbe_accum_format(format);
   unsigned bits, nr;

   if (accum != PVR_PBE_ACCUM_FORMAT_INVALID)
      return accum;

   if (!powervr_format_channel_info(format, &bits, &nr))
      return PVR_PBE_ACCUM_FORMAT_INVALID;

   switch (bits) {
   case 8:
      if (util_format_is_pure_uint(format))
         return PVR_PBE_ACCUM_FORMAT_UINT8;
      if (util_format_is_pure_sint(format))
         return PVR_PBE_ACCUM_FORMAT_SINT8;
      return util_format_is_snorm(format) ? PVR_PBE_ACCUM_FORMAT_S8
                                          : PVR_PBE_ACCUM_FORMAT_U8;
   case 16:
      if (util_format_is_float(format))
         return PVR_PBE_ACCUM_FORMAT_F16;
      if (util_format_is_pure_uint(format))
         return PVR_PBE_ACCUM_FORMAT_UINT16;
      if (util_format_is_pure_sint(format))
         return PVR_PBE_ACCUM_FORMAT_SINT16;
      return util_format_is_snorm(format) ? PVR_PBE_ACCUM_FORMAT_S16
                                          : PVR_PBE_ACCUM_FORMAT_U16;
   case 32:
      if (util_format_is_float(format))
         return PVR_PBE_ACCUM_FORMAT_F32;
      if (util_format_is_pure_sint(format))
         return PVR_PBE_ACCUM_FORMAT_SINT32;
      return PVR_PBE_ACCUM_FORMAT_UINT32;
   default:
      return PVR_PBE_ACCUM_FORMAT_INVALID;
   }
}

bool
powervr_format_is_renderable(enum pipe_format format)
{
   format = powervr_fs_output_format(format);

   /* Verified render targets: the ES 2.0 8-bit set plus the ES 3.0 formats
    * the PBE path was validated against. Formats outside this list stay
    * sampling-only; advertising them would also change the state tracker's
    * internal format selection for ordinary textures.
    */
   switch (format) {
   case PIPE_FORMAT_R8G8B8A8_UNORM:
   case PIPE_FORMAT_B8G8R8A8_UNORM:
   case PIPE_FORMAT_A8R8G8B8_UNORM:
   case PIPE_FORMAT_A8B8G8R8_UNORM:
   case PIPE_FORMAT_R8G8B8A8_SRGB:
   case PIPE_FORMAT_B8G8R8A8_SRGB:
   case PIPE_FORMAT_A8R8G8B8_SRGB:
   case PIPE_FORMAT_A8B8G8R8_SRGB:
   case PIPE_FORMAT_R8_UNORM:
   case PIPE_FORMAT_R8G8_UNORM:
   case PIPE_FORMAT_B5G6R5_UNORM:
   case PIPE_FORMAT_B5G5R5A1_UNORM:
   case PIPE_FORMAT_R11G11B10_FLOAT:
   case PIPE_FORMAT_R10G10B10A2_UNORM:
   case PIPE_FORMAT_B10G10R10A2_UNORM:
   case PIPE_FORMAT_R10G10B10A2_UINT:
   case PIPE_FORMAT_R16_FLOAT:
   case PIPE_FORMAT_R16G16_FLOAT:
   case PIPE_FORMAT_R16G16B16A16_FLOAT:
   case PIPE_FORMAT_R32_FLOAT:
   case PIPE_FORMAT_R32G32_FLOAT:
   case PIPE_FORMAT_R32G32B32A32_FLOAT:
   /* These integer formats have native TPU encodings and matching PBE
    * packing/accumulator entries in the shared Rogue table.
    */
   case PIPE_FORMAT_R8_UINT:
   case PIPE_FORMAT_R8_SINT:
   case PIPE_FORMAT_R8G8_UINT:
   case PIPE_FORMAT_R8G8_SINT:
   case PIPE_FORMAT_R8G8B8A8_UINT:
   case PIPE_FORMAT_R8G8B8A8_SINT:
   case PIPE_FORMAT_R16_UINT:
   case PIPE_FORMAT_R16_SINT:
   case PIPE_FORMAT_R16G16_UINT:
   case PIPE_FORMAT_R16G16_SINT:
   case PIPE_FORMAT_R16G16B16A16_UINT:
   case PIPE_FORMAT_R16G16B16A16_SINT:
   /* Integer 32-bit targets: the PBE accumulator has UINT32/SINT32
    * elements and the EOT source format follows the RT format, so these
    * are ordinary renderable formats (ES 3.0 requires at least R32UI).
    */
   case PIPE_FORMAT_R32_UINT:
   case PIPE_FORMAT_R32_SINT:
   case PIPE_FORMAT_R32G32_UINT:
   case PIPE_FORMAT_R32G32_SINT:
   case PIPE_FORMAT_R32G32B32A32_UINT:
   case PIPE_FORMAT_R32G32B32A32_SINT:
      return true;
   default:
      return false;
   }
}

uint32_t
powervr_rogue_format_tex_format(enum pipe_format format)
{
   const struct pvr_format *pvr_format = powervr_rogue_format(format);

   return pvr_format ? pvr_format->tex_format : ROGUE_TEXSTATE_FORMAT_INVALID;
}

/* Port of the shared PBE accumulator sizing: the accumulator stores one
 * element per format component in a common component type.
 */
uint32_t
powervr_pbe_accum_format_size(enum pipe_format format)
{
   const enum pvr_pbe_accum_format accum =
      powervr_format_pbe_accum_format(format);
   const uint32_t nr_components = util_format_get_nr_components(format);

   switch (accum) {
   case PVR_PBE_ACCUM_FORMAT_U8:
   case PVR_PBE_ACCUM_FORMAT_S8:
   case PVR_PBE_ACCUM_FORMAT_UINT8:
   case PVR_PBE_ACCUM_FORMAT_SINT8:
      return nr_components;
   case PVR_PBE_ACCUM_FORMAT_U16:
   case PVR_PBE_ACCUM_FORMAT_S16:
   case PVR_PBE_ACCUM_FORMAT_F16:
   case PVR_PBE_ACCUM_FORMAT_UINT16:
   case PVR_PBE_ACCUM_FORMAT_SINT16:
      return nr_components * 2;
   case PVR_PBE_ACCUM_FORMAT_F32:
   case PVR_PBE_ACCUM_FORMAT_UINT32:
   case PVR_PBE_ACCUM_FORMAT_SINT32:
   case PVR_PBE_ACCUM_FORMAT_UINT32_MEDP:
   case PVR_PBE_ACCUM_FORMAT_SINT32_MEDP:
   case PVR_PBE_ACCUM_FORMAT_U24:
      return nr_components * 4;
   case PVR_PBE_ACCUM_FORMAT_U1010102:
      return nr_components == 4 ? 4 : nr_components * 4;
   default:
      return 0;
   }
}
