/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_layout.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/macros.h"
#include "util/u_math.h"

#define POWERVR_LAYOUT_ROW_ALIGN 64

/* Checked unsigned 64-bit arithmetic: a layout span is a GPU address range,
 * so an overflow must reject the layout instead of wrapping.
 */
static bool
powervr_mul64(uint64_t a, uint64_t b, uint64_t *out)
{
   if (a && b > UINT64_MAX / a)
      return false;

   *out = a * b;
   return true;
}

static bool
powervr_add64(uint64_t a, uint64_t b, uint64_t *out)
{
   if (b > UINT64_MAX - a)
      return false;

   *out = a + b;
   return true;
}

/* Morton order of a 2D grid: Y is the low bit of each pair. The high parts of
 * the coordinates are simply concatenated above the common interleaved bits,
 * which works because the smaller axis is exhausted at that point.
 */
/* 8-bit Morton spread table: maps bit b to bit 2*b. Precomputed once so
 * 2D twiddle uploads/downloads avoid per-pixel power-of-two, log2 and bit
 * interleaving loops (which dominated single-core CPU time in STK 1.5).
 */
static const uint16_t powervr_morton8[256] = {
   0x0000, 0x0001, 0x0004, 0x0005, 0x0010, 0x0011, 0x0014, 0x0015,
   0x0040, 0x0041, 0x0044, 0x0045, 0x0050, 0x0051, 0x0054, 0x0055,
   0x0100, 0x0101, 0x0104, 0x0105, 0x0110, 0x0111, 0x0114, 0x0115,
   0x0140, 0x0141, 0x0144, 0x0145, 0x0150, 0x0151, 0x0154, 0x0155,
   0x0400, 0x0401, 0x0404, 0x0405, 0x0410, 0x0411, 0x0414, 0x0415,
   0x0440, 0x0441, 0x0444, 0x0445, 0x0450, 0x0451, 0x0454, 0x0455,
   0x0500, 0x0501, 0x0504, 0x0505, 0x0510, 0x0511, 0x0514, 0x0515,
   0x0540, 0x0541, 0x0544, 0x0545, 0x0550, 0x0551, 0x0554, 0x0555,
   0x1000, 0x1001, 0x1004, 0x1005, 0x1010, 0x1011, 0x1014, 0x1015,
   0x1040, 0x1041, 0x1044, 0x1045, 0x1050, 0x1051, 0x1054, 0x1055,
   0x1100, 0x1101, 0x1104, 0x1105, 0x1110, 0x1111, 0x1114, 0x1115,
   0x1140, 0x1141, 0x1144, 0x1145, 0x1150, 0x1151, 0x1154, 0x1155,
   0x1400, 0x1401, 0x1404, 0x1405, 0x1410, 0x1411, 0x1414, 0x1415,
   0x1440, 0x1441, 0x1444, 0x1445, 0x1450, 0x1451, 0x1454, 0x1455,
   0x1500, 0x1501, 0x1504, 0x1505, 0x1510, 0x1511, 0x1514, 0x1515,
   0x1540, 0x1541, 0x1544, 0x1545, 0x1550, 0x1551, 0x1554, 0x1555,
   0x4000, 0x4001, 0x4004, 0x4005, 0x4010, 0x4011, 0x4014, 0x4015,
   0x4040, 0x4041, 0x4044, 0x4045, 0x4050, 0x4051, 0x4054, 0x4055,
   0x4100, 0x4101, 0x4104, 0x4105, 0x4110, 0x4111, 0x4114, 0x4115,
   0x4140, 0x4141, 0x4144, 0x4145, 0x4150, 0x4151, 0x4154, 0x4155,
   0x4400, 0x4401, 0x4404, 0x4405, 0x4410, 0x4411, 0x4414, 0x4415,
   0x4440, 0x4441, 0x4444, 0x4445, 0x4450, 0x4451, 0x4454, 0x4455,
   0x4500, 0x4501, 0x4504, 0x4505, 0x4510, 0x4511, 0x4514, 0x4515,
   0x4540, 0x4541, 0x4544, 0x4545, 0x4550, 0x4551, 0x4554, 0x4555,
   0x5000, 0x5001, 0x5004, 0x5005, 0x5010, 0x5011, 0x5014, 0x5015,
   0x5040, 0x5041, 0x5044, 0x5045, 0x5050, 0x5051, 0x5054, 0x5055,
   0x5100, 0x5101, 0x5104, 0x5105, 0x5110, 0x5111, 0x5114, 0x5115,
   0x5140, 0x5141, 0x5144, 0x5145, 0x5150, 0x5151, 0x5154, 0x5155,
   0x5400, 0x5401, 0x5404, 0x5405, 0x5410, 0x5411, 0x5414, 0x5415,
   0x5440, 0x5441, 0x5444, 0x5445, 0x5450, 0x5451, 0x5454, 0x5455,
   0x5500, 0x5501, 0x5504, 0x5505, 0x5510, 0x5511, 0x5514, 0x5515,
   0x5540, 0x5541, 0x5544, 0x5545, 0x5550, 0x5551, 0x5554, 0x5555,
};

static inline uint32_t
powervr_morton_spread16(uint32_t v)
{
   return (uint32_t)powervr_morton8[v & 0xffu] |
          ((uint32_t)powervr_morton8[(v >> 8) & 0xffu] << 16);
}

struct powervr_twiddle2d_ctx {
   uint64_t base;
   unsigned common;
   uint32_t mask;
   bool use_lut;
};

static inline void
powervr_twiddle2d_init(struct powervr_twiddle2d_ctx *tc,
                       uint64_t base,
                       uint32_t size_x,
                       uint32_t size_y)
{
   const uint32_t pw = util_next_power_of_two(MAX2(size_x, 1));
   const uint32_t ph = util_next_power_of_two(MAX2(size_y, 1));
   const unsigned common = util_logbase2(MIN2(pw, ph));

   tc->base = base;
   tc->common = common;
   tc->use_lut = common <= 16;
   tc->mask = common < 16 ? ((1u << common) - 1u) : 0xffffu;
}

static inline uint64_t
powervr_twiddle2d_index(const struct powervr_twiddle2d_ctx *tc,
                        uint32_t x, uint32_t y)
{
   if (likely(tc->use_lut)) {
      const uint32_t lo_x = x & tc->mask;
      const uint32_t lo_y = y & tc->mask;
      const uint64_t hi =
         ((uint64_t)((x >> tc->common) | (y >> tc->common)))
         << (2u * tc->common);
      return (uint64_t)powervr_morton_spread16(lo_y) |
             ((uint64_t)powervr_morton_spread16(lo_x) << 1) | hi;
   }

   uint64_t index = 0;

   for (unsigned i = 0; i < tc->common; i++) {
      index |= ((uint64_t)((y >> i) & 1u)) << (2 * i);
      index |= ((uint64_t)((x >> i) & 1u)) << (2 * i + 1);
   }

   return index | (((uint64_t)((x >> tc->common) | (y >> tc->common)))
                   << (2 * tc->common));
}

static uint64_t
powervr_twiddle2d(uint32_t x, uint32_t y, uint32_t size_x, uint32_t size_y)
{
   struct powervr_twiddle2d_ctx tc;

   powervr_twiddle2d_init(&tc, 0, size_x, size_y);
   return powervr_twiddle2d_index(&tc, x, y);
}

static inline void
powervr_copy_elem(uint8_t *dst, const uint8_t *src, unsigned bb)
{
   switch (bb) {
   case 4:
      memcpy(dst, src, 4);
      break;
   case 8:
      memcpy(dst, src, 8);
      break;
   case 16:
      memcpy(dst, src, 16);
      break;
   case 2:
      memcpy(dst, src, 2);
      break;
   case 1:
      *dst = *src;
      break;
   default:
      memcpy(dst, src, bb);
      break;
   }
}

/* 3D Morton order with a 4x4x4 inner tile: tile bits are emitted in Y, X, Z
 * order per bit position, skipping axes that are already exhausted.
 */
static uint64_t
powervr_twiddle3d(uint32_t x,
                  uint32_t y,
                  uint32_t z,
                  uint32_t size_x,
                  uint32_t size_y,
                  uint32_t size_z)
{
   uint32_t width = util_next_power_of_two(MAX2(size_x, 4)) / 4;
   uint32_t height = util_next_power_of_two(MAX2(size_y, 4)) / 4;
   uint32_t depth = util_next_power_of_two(MAX2(size_z, 4)) / 4;
   uint32_t cx = x / 4, cy = y / 4, cz = z / 4;
   uint32_t shift = 0;
   uint64_t tile = 0;
   uint32_t i = 0;

   while (width > 1 || height > 1 || depth > 1) {
      if (height > 1) {
         tile |= ((uint64_t)((cy >> i) & 1u)) << shift++;
         height >>= 1;
      }

      if (width > 1) {
         tile |= ((uint64_t)((cx >> i) & 1u)) << shift++;
         width >>= 1;
      }

      if (depth > 1) {
         tile |= ((uint64_t)((cz >> i) & 1u)) << shift++;
         depth >>= 1;
      }

      i++;
   }

   return 64 * tile + 16 * (z % 4) +
          ((y & 1) | ((x & 1) << 1) | (((y & 2) >> 1) << 2) |
           (((x & 2) >> 1) << 3));
}

bool
powervr_layout_init(struct powervr_layout *layout,
                    enum pipe_format format,
                    unsigned width,
                    unsigned height,
                    unsigned depth,
                    unsigned array_size,
                    unsigned last_level,
                    bool twiddled,
                    unsigned layer_alignment,
                    unsigned samples)
{
   return powervr_layout_init_target(layout, format, width, height, depth,
                                     array_size, last_level, twiddled,
                                     layer_alignment, samples, depth > 1);
}

bool
powervr_layout_init_target(struct powervr_layout *layout, enum pipe_format format,
                           unsigned width, unsigned height, unsigned depth,
                           unsigned array_size, unsigned last_level,
                           bool twiddled, unsigned layer_alignment,
                           unsigned samples, bool volume)
{
   if (!volume && depth > 1)
      return false;

   const struct util_format_description *desc = util_format_description(format);
   const unsigned block_w = MAX2(desc->block.width, 1);
   const unsigned block_h = MAX2(desc->block.height, 1);
   const unsigned block_bits = desc->block.bits;
   const unsigned block_bytes = block_bits / 8;

   if (!width || !height || !depth)
      return false;

   /* Only byte-addressable blocks can be laid out and copied. */
   if (!block_bytes || block_bits % 8)
      return false;

   if (last_level >= PIPE_MAX_TEXTURE_LEVELS ||
       last_level >= ARRAY_SIZE(layout->level))
      return false;

   /* align() requires a power of two; arrays need a nonzero alignment. */
   if (layer_alignment &&
       !util_is_power_of_two_nonzero(layer_alignment))
      return false;
   if (array_size > 1 && !layer_alignment)
      return false;

   const unsigned base_w = util_format_get_nblocksx(format, width);
   const unsigned base_h = util_format_get_nblocksy(format, height);
   const unsigned base_d = depth;

   /* util_next_power_of_two() cannot represent the first bit above bit 31. */
   if (base_w > (1u << 31) || base_h > (1u << 31) || base_d > (1u << 31))
      return false;

   memset(layout, 0, sizeof(*layout));
   layout->format = format;
   layout->twiddled = twiddled;
   layout->volume = volume;
   layout->samples = MAX2(samples, 1);
   layout->block_w = block_w;
   layout->block_h = block_h;
   layout->block_bytes = block_bytes;
   layout->array_size = MAX2(array_size, 1);

   uint64_t offset = 0;

   if (twiddled) {
      const unsigned pot_w = util_next_power_of_two(base_w);
      const unsigned pot_h = util_next_power_of_two(base_h);
      const unsigned pot_d = util_next_power_of_two(base_d);
      /* 3D textures tile in 4x4x4 elements; everything else is packed. */
      const unsigned a = volume ? 4 : 1;
      const bool compact_2d = !volume && layout->samples == 1 &&
                              block_w == 1 && block_h == 1;

      unsigned level = 0;
      unsigned ew = pot_w, eh = pot_h, ed = pot_d;

      /* Explicit levels, then the tail of the chain the hardware expects
       * whenever mipmapping is enabled. The tail stops before 1x1x1 unless
       * that level was explicitly allocated.
       */
      do {
         const uint64_t row_bytes = (uint64_t)block_bytes * align(ew, a);
         const uint64_t pitch = align(eh, a);
         const uint64_t slice = align(ed, a);
         uint64_t level_bytes;

         if (level >= ARRAY_SIZE(layout->level))
            return false;

         if (!powervr_mul64(row_bytes, pitch, &level_bytes) ||
             !powervr_mul64(level_bytes, slice, &level_bytes) ||
             !powervr_mul64(level_bytes, layout->samples, &level_bytes) ||
             !powervr_add64(offset, level_bytes, &offset))
            return false;

         /* Keep the padded chain and layer stride, but do not interleave an
          * unused Morton bit when a 2D mip's logical axis has shrunk to one
          * texel. The same addressing applies within each array layer.
          */
         layout->level[level] = (struct powervr_mip_level){
            .offset = offset - level_bytes,
            .width = compact_2d && (width >> level) <= 1 ? 1 : ew,
            .height = compact_2d && (height >> level) <= 1 ? 1 : eh,
            .depth = ed,
         };

         ew = MAX2(ew >> 1, 1);
         eh = MAX2(eh >> 1, 1);
         ed = MAX2(ed >> 1, 1);

         if (level < last_level) {
            level++;
         } else if (last_level > 0 && (ew > 1 || eh > 1 || ed > 1)) {
            level++;
         } else {
            break;
         }
      } while (level < ARRAY_SIZE(layout->level));

      layout->levels = level + 1;
   } else {
      for (unsigned level = 0; level <= last_level; level++) {
         const unsigned level_w = MAX2(width >> level, 1);
         const unsigned level_h = MAX2(height >> level, 1);
         const unsigned level_d = MAX2(depth >> level, 1);
         const uint64_t row_bytes =
            (uint64_t)util_format_get_nblocksx(format, level_w) * block_bytes;
         uint64_t pitch, level_bytes;

         if (row_bytes > UINT32_MAX - (POWERVR_LAYOUT_ROW_ALIGN - 1))
            return false;

         pitch = align(row_bytes, POWERVR_LAYOUT_ROW_ALIGN);

         if (!powervr_mul64(pitch,
                            util_format_get_nblocksy(format, level_h),
                            &level_bytes) ||
             !powervr_mul64(level_bytes, level_d, &level_bytes) ||
             !powervr_mul64(level_bytes, layout->samples, &level_bytes) ||
             !powervr_add64(offset, level_bytes, &offset))
            return false;

         layout->level[level] = (struct powervr_mip_level){
            .offset = offset - level_bytes,
            .width = util_format_get_nblocksx(format, level_w),
            .height = util_format_get_nblocksy(format, level_h),
            .depth = level_d,
            .pitch = pitch,
         };
      }

      layout->levels = last_level + 1;
   }

   if (layout->array_size > 1) {
      if (offset > UINT64_MAX - (layer_alignment - 1))
         return false;
      layout->layer_stride = align64(offset, layer_alignment);
      if (!powervr_mul64(layout->layer_stride, layout->array_size,
                        &layout->total_size))
         return false;
   } else {
      layout->layer_stride = offset;
      layout->total_size = offset;
   }

   return true;
}

uint64_t
powervr_layout_pitch(const struct powervr_layout *layout, unsigned level)
{
   const struct powervr_mip_level *mip;

   if (level >= layout->levels)
      level = layout->levels - 1;

   mip = &layout->level[level];

   if (mip->pitch)
      return mip->pitch;

   return (uint64_t)mip->width * layout->block_bytes;
}

bool
powervr_layout_set_linear_2d_pitch(struct powervr_layout *layout,
                                  uint32_t pitch,
                                  uint32_t storage_rows)
{
   uint64_t span;

   if (layout->twiddled || layout->levels != 1 || layout->array_size != 1 ||
       layout->level[0].depth != 1 || !pitch || !storage_rows)
      return false;

   /* The caller supplies the real row pitch of external storage; it may be
    * larger than the tightly packed width but never smaller.
    */
   if (pitch < (uint64_t)layout->level[0].width * layout->block_bytes)
      return false;

   if (!powervr_mul64(pitch, storage_rows, &span) ||
       !powervr_mul64(span, layout->samples, &span))
      return false;

   layout->level[0].pitch = pitch;
   layout->level[0].height = storage_rows;
   layout->layer_stride = span;
   layout->total_size = span;

   return true;
}

uint64_t
powervr_layout_element_offset(const struct powervr_layout *layout,
                              unsigned level,
                              unsigned layer,
                              unsigned z,
                              unsigned x,
                              unsigned y)
{
   const struct powervr_mip_level *lvl;

   if (level >= layout->levels)
      level = layout->levels - 1;

   lvl = &layout->level[level];

   const uint64_t base = lvl->offset + (uint64_t)layer * layout->layer_stride;

   if (!layout->twiddled) {
      return base + ((uint64_t)z * lvl->height + y) * lvl->pitch +
             (uint64_t)x * layout->block_bytes;
   }

   uint64_t index;

   if (layout->volume)
      index = powervr_twiddle3d(x, y, z, lvl->width, lvl->height, lvl->depth);
   else
      index = powervr_twiddle2d(x, y, lvl->width, lvl->height);

   return base + index * layout->block_bytes;
}

void
powervr_layout_copy_in(const struct powervr_layout *layout,
                       void *map,
                       unsigned level,
                       unsigned layer,
                       unsigned x,
                       unsigned y,
                       unsigned z,
                       unsigned width,
                       unsigned height,
                       unsigned depth,
                       const void *src,
                       uint64_t src_stride,
                       uint64_t src_layer_stride)
{
   const uint8_t *src_bytes = src;
   const unsigned bb = layout->block_bytes;
   const unsigned lvl_index = layout->levels ? MIN2(level, layout->levels - 1)
                                             : 0;
   const bool is_3d = layout->volume;
   const bool scalar_only =
      is_3d || util_format_is_compressed(layout->format);

   if (!width || !height || !depth)
      return;

   for (unsigned dz = 0; dz < depth; dz++) {
      /* For arrays the box depth walks layers; for volumes it walks slices.
       * A singleton array passes layer zero and uses the volume axis.
       */
      const unsigned elem_layer =
         layout->array_size > 1 ? layer + dz : layer;
      const unsigned elem_z = layout->array_size > 1 ? z : z + dz;
      const uint8_t *layer_src =
         src_bytes + (uint64_t)dz * src_layer_stride;

      if (!layout->twiddled) {
         /* Linear: each row is contiguous, so one copy per row/layer. */
         for (unsigned dy = 0; dy < height; dy++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer, elem_z,
                                             x, y + dy);

            memcpy((uint8_t *)map + offset,
                   layer_src + (uint64_t)dy * src_stride,
                   (uint64_t)width * bb);
         }
         continue;
      }

      const struct powervr_mip_level *lvl = &layout->level[lvl_index];
      const uint64_t base =
         lvl->offset + (uint64_t)elem_layer * layout->layer_stride;
      struct powervr_twiddle2d_ctx tc;

      powervr_twiddle2d_init(&tc, base, lvl->width, lvl->height);

      if (scalar_only) {
         if (!is_3d) {
            for (unsigned dy = 0; dy < height; dy++) {
               const uint32_t py = y + dy;
               const uint64_t y_hi = tc.use_lut
                  ? ((uint64_t)(py >> tc.common) << (2u * tc.common))
                  : 0;
               const uint64_t y_lo = tc.use_lut
                  ? (uint64_t)powervr_morton_spread16(py & tc.mask)
                  : 0;
               const uint8_t *row = layer_src + (uint64_t)dy * src_stride;

               for (unsigned dx = 0; dx < width; dx++) {
                  const uint32_t px = x + dx;
                  const uint64_t index = tc.use_lut
                     ? (y_lo | ((uint64_t)powervr_morton_spread16(px & tc.mask) << 1) |
                        y_hi | ((uint64_t)(px >> tc.common) << (2u * tc.common)))
                     : powervr_twiddle2d_index(&tc, px, py);

                  powervr_copy_elem((uint8_t *)map + tc.base + index * bb,
                                    row + (uint64_t)dx * bb, bb);
               }
            }
            continue;
         }

         for (unsigned dy = 0; dy < height; dy++) {
            for (unsigned dx = 0; dx < width; dx++) {
               const uint64_t offset =
                  powervr_layout_element_offset(layout, level, elem_layer,
                                                elem_z, x + dx, y + dy);
               const uint8_t *src_elem =
                  layer_src + (uint64_t)dy * src_stride + (uint64_t)dx * bb;

               powervr_copy_elem((uint8_t *)map + offset, src_elem, bb);
            }
         }
         continue;
      }

      /* 2D twiddled: aligned 2x2 blocks are four consecutive Morton elements
       * in [s00, s01, s10, s11] order. Peel fringes until the origin and both
       * extents are even; never assume a horizontal span is contiguous.
       * Source indices are tracked separately from the absolute ones.
       */
      unsigned px = x, py = y;
      unsigned sx = 0, sy = 0;
      unsigned w = width, h = height;

      /* Leading odd row, then leading odd column. */
      if ((py & 1) && h) {
         for (unsigned dx = 0; dx < w; dx++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer,
                                             elem_z, px + dx, py);

            memcpy((uint8_t *)map + offset,
                   layer_src + (uint64_t)sy * src_stride +
                      (uint64_t)(sx + dx) * bb,
                   bb);
         }
         py++;
         sy++;
         h--;
      }

      if ((px & 1) && w) {
         for (unsigned dy = 0; dy < h; dy++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer,
                                             elem_z, px, py + dy);

            memcpy((uint8_t *)map + offset,
                   layer_src + (uint64_t)(sy + dy) * src_stride +
                      (uint64_t)sx * bb,
                   bb);
         }
         px++;
         sx++;
         w--;
      }

      /* Trailing odd row, then trailing odd column. */
      if (h & 1) {
         for (unsigned dx = 0; dx < w; dx++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer,
                                             elem_z, px + dx, py + h - 1);

            memcpy((uint8_t *)map + offset,
                   layer_src + (uint64_t)(sy + h - 1) * src_stride +
                      (uint64_t)(sx + dx) * bb,
                   bb);
         }
         h--;
      }

      if (w & 1) {
         for (unsigned dy = 0; dy < h; dy++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer,
                                             elem_z, px + w - 1, py + dy);

            memcpy((uint8_t *)map + offset,
                   layer_src + (uint64_t)(sy + dy) * src_stride +
                      (uint64_t)(sx + w - 1) * bb,
                   bb);
         }
         w--;
      }

      for (unsigned dy = 0; dy < h; dy += 2) {
         const uint32_t ty = py + dy;
         const uint64_t y_part = tc.use_lut
            ? ((uint64_t)powervr_morton_spread16(ty & tc.mask) |
               ((uint64_t)(ty >> tc.common) << (2u * tc.common)))
            : 0;
         const uint8_t *row0 = layer_src + (uint64_t)(sy + dy) * src_stride;
         const uint8_t *row1 = row0 + src_stride;

         for (unsigned dx = 0; dx < w; dx += 2) {
            const uint32_t tx = px + dx;
            const uint64_t index = tc.use_lut
               ? (y_part | ((uint64_t)powervr_morton_spread16(tx & tc.mask) << 1) |
                  ((uint64_t)(tx >> tc.common) << (2u * tc.common)))
               : powervr_twiddle2d_index(&tc, tx, ty);
            uint8_t *dst = (uint8_t *)map + tc.base + index * bb;
            const uint8_t *s00 = row0 + (uint64_t)(sx + dx) * bb;
            const uint8_t *s01 = row1 + (uint64_t)(sx + dx) * bb;

            /* Y-low Morton order: (x,y), (x,y+1), (x+1,y), (x+1,y+1). */
            powervr_copy_elem(dst + 0 * bb, s00, bb);
            powervr_copy_elem(dst + 1 * bb, s01, bb);
            powervr_copy_elem(dst + 2 * bb, s00 + bb, bb);
            powervr_copy_elem(dst + 3 * bb, s01 + bb, bb);
         }
      }
   }
}

void
powervr_layout_copy_out(const struct powervr_layout *layout,
                        const void *map,
                        unsigned level,
                        unsigned layer,
                        unsigned x,
                        unsigned y,
                        unsigned z,
                        unsigned width,
                        unsigned height,
                        unsigned depth,
                        void *dst,
                        uint64_t dst_stride,
                        uint64_t dst_layer_stride)
{
   uint8_t *dst_bytes = dst;
   const unsigned bb = layout->block_bytes;

   if (!width || !height || !depth)
      return;

   for (unsigned dz = 0; dz < depth; dz++) {
      const unsigned elem_layer =
         layout->array_size > 1 ? layer + dz : layer;
      const unsigned elem_z = layout->array_size > 1 ? z : z + dz;
      uint8_t *layer_dst = dst_bytes + (uint64_t)dz * dst_layer_stride;

      if (!layout->twiddled) {
         /* Linear source rows are contiguous. */
         for (unsigned dy = 0; dy < height; dy++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer, elem_z,
                                             x, y + dy);

            memcpy(layer_dst + (uint64_t)dy * dst_stride,
                   (const uint8_t *)map + offset, (uint64_t)width * bb);
         }
         continue;
      }

      const unsigned lvl_index = layout->levels ? MIN2(level, layout->levels - 1)
                                                : 0;
      const struct powervr_mip_level *lvl = &layout->level[lvl_index];

      if (!layout->volume) {
         const uint64_t base =
            lvl->offset + (uint64_t)elem_layer * layout->layer_stride;
         struct powervr_twiddle2d_ctx tc;

         powervr_twiddle2d_init(&tc, base, lvl->width, lvl->height);
         for (unsigned dy = 0; dy < height; dy++) {
            const uint32_t py = y + dy;
            const uint64_t y_part = tc.use_lut
               ? ((uint64_t)powervr_morton_spread16(py & tc.mask) |
                  ((uint64_t)(py >> tc.common) << (2u * tc.common)))
               : 0;
            uint8_t *row = layer_dst + (uint64_t)dy * dst_stride;

            for (unsigned dx = 0; dx < width; dx++) {
               const uint32_t px = x + dx;
               const uint64_t index = tc.use_lut
                  ? (y_part | ((uint64_t)powervr_morton_spread16(px & tc.mask) << 1) |
                     ((uint64_t)(px >> tc.common) << (2u * tc.common)))
                  : powervr_twiddle2d_index(&tc, px, py);

               powervr_copy_elem(row + (uint64_t)dx * bb,
                                 (const uint8_t *)map + tc.base + index * bb,
                                 bb);
            }
         }
         continue;
      }

      for (unsigned dy = 0; dy < height; dy++) {
         for (unsigned dx = 0; dx < width; dx++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer, elem_z,
                                             x + dx, y + dy);
            uint8_t *dst_elem =
               layer_dst + (uint64_t)dy * dst_stride + (uint64_t)dx * bb;

            powervr_copy_elem(dst_elem, (const uint8_t *)map + offset, bb);
         }
      }
   }
}
