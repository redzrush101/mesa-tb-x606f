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
static uint64_t
powervr_twiddle2d(uint32_t x, uint32_t y, uint32_t size_x, uint32_t size_y)
{
   uint32_t pw = util_next_power_of_two(MAX2(size_x, 1));
   uint32_t ph = util_next_power_of_two(MAX2(size_y, 1));
   unsigned common = util_logbase2(MIN2(pw, ph));
   uint64_t index = 0;

   for (unsigned i = 0; i < common; i++) {
      index |= ((uint64_t)((y >> i) & 1u)) << (2 * i);
      index |= ((uint64_t)((x >> i) & 1u)) << (2 * i + 1);
   }

   return index | (((uint64_t)((x >> common) | (y >> common)))
                   << (2 * common));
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
      const unsigned a = depth > 1 ? 4 : 1;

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

         layout->level[level] = (struct powervr_mip_level){
            .offset = offset - level_bytes,
            .width = MAX2(pot_w >> level, 1),
            .height = MAX2(pot_h >> level, 1),
            .depth = MAX2(pot_d >> level, 1),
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
      layout->layer_stride = align(offset, layer_alignment);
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

   if (lvl->depth > 1)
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
   const bool is_3d = layout->level[lvl_index].depth > 1;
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

      if (scalar_only) {
         for (unsigned dy = 0; dy < height; dy++) {
            for (unsigned dx = 0; dx < width; dx++) {
               const uint64_t offset =
                  powervr_layout_element_offset(layout, level, elem_layer,
                                                elem_z, x + dx, y + dy);
               const uint8_t *src_elem =
                  layer_src + (uint64_t)dy * src_stride + (uint64_t)dx * bb;

               memcpy((uint8_t *)map + offset, src_elem, bb);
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
         const uint8_t *row0 = layer_src + (uint64_t)(sy + dy) * src_stride;
         const uint8_t *row1 = row0 + src_stride;

         for (unsigned dx = 0; dx < w; dx += 2) {
            const uint64_t tile =
               powervr_layout_element_offset(layout, level, elem_layer,
                                             elem_z, px + dx, py + dy);
            const uint8_t *s00 = row0 + (uint64_t)(sx + dx) * bb;
            const uint8_t *s01 = row1 + (uint64_t)(sx + dx) * bb;
            const uint8_t *s10 = s00 + bb;
            const uint8_t *s11 = s01 + bb;

            /* Y-low Morton order: (x,y), (x,y+1), (x+1,y), (x+1,y+1). */
            memcpy((uint8_t *)map + tile + 0 * bb, s00, bb);
            memcpy((uint8_t *)map + tile + 1 * bb, s01, bb);
            memcpy((uint8_t *)map + tile + 2 * bb, s10, bb);
            memcpy((uint8_t *)map + tile + 3 * bb, s11, bb);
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

      for (unsigned dy = 0; dy < height; dy++) {
         for (unsigned dx = 0; dx < width; dx++) {
            const uint64_t offset =
               powervr_layout_element_offset(layout, level, elem_layer, elem_z,
                                             x + dx, y + dy);
            uint8_t *dst_elem =
               layer_dst + (uint64_t)dy * dst_stride + (uint64_t)dx * bb;

            memcpy(dst_elem, (const uint8_t *)map + offset, bb);
         }
      }
   }
}
