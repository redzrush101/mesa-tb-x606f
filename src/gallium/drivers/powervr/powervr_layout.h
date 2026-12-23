/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_LAYOUT_H
#define POWERVR_LAYOUT_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"
#include "pipe/p_state.h"

#include "util/format/u_format.h"

/* One mip level of a resource. Extents are in format elements: texels for
 * uncompressed formats and 4x4 blocks for block-compressed ones.
 */
struct powervr_mip_level {
   uint64_t offset;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   /* Row pitch in bytes. Linear layouts only. */
   uint32_t pitch;
};

/* Byte layout of a texture resource.
 *
 * Twiddled layouts round the base extent up to a power of two and place each
 * mip level after the previous one. Linear layouts keep the logical extent
 * with a 64-byte aligned row pitch. Layers (array elements and cube faces) are
 * laid out consecutively; each layer holds a full mip chain.
 */
struct powervr_layout {
   enum pipe_format format;
   bool twiddled;
   bool volume;
   unsigned samples;

   unsigned block_w;
   unsigned block_h;
   unsigned block_bytes;

   /* Number of levels described in level[], including any tail levels that
    * are only reserved for the hardware mip chain.
    */
   unsigned levels;
   unsigned array_size;

   uint64_t layer_stride;
   uint64_t total_size;

   struct powervr_mip_level level[PIPE_MAX_TEXTURE_LEVELS];
};

/* Descriptor stride and shader byte offsets are 32-bit. total_size is
 * exclusive, so a four-GiB span still has a representable last byte.
 */
static inline bool
powervr_layout_array_offsets_fit(const struct powervr_layout *layout)
{
   return layout->layer_stride && layout->layer_stride <= UINT32_MAX &&
          layout->total_size && layout->total_size - 1 <= UINT32_MAX;
}

/* Validate and build the layout. Returns false for an unsupported mip count,
 * format or extent, an invalid layer alignment or an overflowing span; never
 * clamps an invalid level to the last one.
 */
bool powervr_layout_init(struct powervr_layout *layout,
                         enum pipe_format format,
                         unsigned width,
                         unsigned height,
                         unsigned depth,
                         unsigned array_size,
                         unsigned last_level,
                         bool twiddled,
                         unsigned layer_alignment,
                         unsigned samples);

/* An actual 3D resource remains tiled in 4x4x4 blocks at depth one. */
bool powervr_layout_init_target(struct powervr_layout *layout,
                                enum pipe_format format,
                                unsigned width, unsigned height, unsigned depth,
                                unsigned array_size, unsigned last_level,
                                bool twiddled, unsigned layer_alignment,
                                unsigned samples, bool volume);

/* Row pitch in bytes of a level for reporting. Twiddled layouts have no CPU
 * stride; the returned value is the packed row width, not an address step.
 */
uint64_t powervr_layout_pitch(const struct powervr_layout *layout,
                             unsigned level);

/* Replace the geometry of a single-level, single-layer, non-twiddled 2D
 * layout with an externally supplied pitch and storage row count. Used for
 * external backing and ZLS padding.
 */
bool powervr_layout_set_linear_2d_pitch(struct powervr_layout *layout,
                                       uint32_t pitch,
                                       uint32_t storage_rows);

/* Byte offset of one element (texel or compressed block) inside a level and
 * layer. */
uint64_t powervr_layout_element_offset(const struct powervr_layout *layout,
                                       unsigned level,
                                       unsigned layer,
                                       unsigned z,
                                       unsigned x,
                                       unsigned y);

/* Copy a rectangular box between linear source/destination memory and the
 * resource layout. Extents are in format elements. Source/destination row
 * strides and layer strides are in bytes and are 64-bit: a logical stride can
 * exceed 32 bits even when the copied extent is small.
 */
void powervr_layout_copy_in(const struct powervr_layout *layout,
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
                            uint64_t src_layer_stride);

void powervr_layout_copy_out(const struct powervr_layout *layout,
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
                             uint64_t dst_layer_stride);

#endif /* POWERVR_LAYOUT_H */
