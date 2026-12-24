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

#define TEX_FORMAT(hw, binds)                              \
   {                                                       \
      .tex_format = ROGUE_TEXSTATE_FORMAT_##hw,             \
      .depth_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,    \
      .stencil_tex_format = ROGUE_TEXSTATE_FORMAT_INVALID,  \
      .bind = (binds),                                     \
   }

#define ASTC_FORMAT(pipe, hw)                                  \
   [PIPE_FORMAT_ASTC_##pipe] =                                 \
      TEX_FORMAT(COMPRESSED_ASTC_##hw, PVR_BIND_SAMPLER_VIEW),  \
   [PIPE_FORMAT_ASTC_##pipe##_SRGB] =                          \
      TEX_FORMAT(COMPRESSED_ASTC_##hw, PVR_BIND_SAMPLER_VIEW)

#define X8_FORMAT                                                    \
   TEX_FORMAT(U8U8U8U8, PVR_BIND_VERTEX_BUFFER | PVR_BIND_SAMPLER_VIEW | \
                         PVR_BIND_RENDER_TARGET)

/* Keep these additions local to Gallium so Vulkan's advertised formats do
 * not change.
 */
static const struct pvr_format powervr_formats[] = {
   ASTC_FORMAT(4x4, 4X4),
   ASTC_FORMAT(5x4, 5X4),
   ASTC_FORMAT(5x5, 5X5),
   ASTC_FORMAT(6x5, 6X5),
   ASTC_FORMAT(6x6, 6X6),
   ASTC_FORMAT(8x5, 8X5),
   ASTC_FORMAT(8x6, 8X6),
   ASTC_FORMAT(8x8, 8X8),
   ASTC_FORMAT(10x5, 10X5),
   ASTC_FORMAT(10x6, 10X6),
   ASTC_FORMAT(10x8, 10X8),
   ASTC_FORMAT(10x10, 10X10),
   ASTC_FORMAT(12x10, 12X10),
   ASTC_FORMAT(12x12, 12X12),

   /* The format swizzle supplies alpha=1 for the unused X byte. */
   [PIPE_FORMAT_B8G8R8X8_UNORM] = X8_FORMAT,
   [PIPE_FORMAT_R8G8B8X8_UNORM] = X8_FORMAT,
   [PIPE_FORMAT_X8R8G8B8_UNORM] = X8_FORMAT,
   [PIPE_FORMAT_X8B8G8R8_UNORM] = X8_FORMAT,
   [PIPE_FORMAT_A8R8G8B8_UNORM] =
      TEX_FORMAT(U8U8U8U8, PVR_BIND_SAMPLER_VIEW | PVR_BIND_RENDER_TARGET),

   /* The desktop GL state tracker uses A8 for polygon stipple emulation. */
   [PIPE_FORMAT_A8_UNORM] = TEX_FORMAT(U8, PVR_BIND_SAMPLER_VIEW),

   /* Stencil-only aliases; image view packing checks the resource format. */
   [PIPE_FORMAT_X24S8_UINT] = TEX_FORMAT(U8X24, PVR_BIND_SAMPLER_VIEW),
   [PIPE_FORMAT_X32_S8X24_UINT] = TEX_FORMAT(X24G8X32, PVR_BIND_SAMPLER_VIEW),
};

#undef X8_FORMAT
#undef ASTC_FORMAT
#undef TEX_FORMAT

const struct pvr_format *
powervr_rogue_format(enum pipe_format format)
{
   if (format < ARRAY_SIZE(powervr_formats) && powervr_formats[format].bind)
      return &powervr_formats[format];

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
