/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_SAMPLER_H
#define POWERVR_SAMPLER_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

#include "pvr_types.h"

struct pvr_device_info;
struct powervr_job_ctx;

/* Number of image and sampler bindings per stage in descriptor set 2. */
#define POWERVR_MAX_TEXTURE_UNITS 16

struct powervr_sampler_state {
   struct pipe_sampler_state base;

   uint64_t words[2];
   uint64_t gather_words[2];
   uint64_t min_words[2];
   uint32_t meta[4];

   uint32_t border_index;
};

struct powervr_sampler_view {
   struct pipe_sampler_view base;

   uint64_t words[2];
   uint64_t face_words[2];
   uint32_t meta[4];
};

/* Pack an image descriptor for a texture view. Shared with the internal
 * background load program, which samples the current render target. Returns
 * false for a target the hardware descriptor cannot represent; the caller
 * must not emit the record then.
 */
bool powervr_pack_image_view(struct powervr_sampler_view *view,
                             struct pipe_resource *texture,
                             const struct pipe_sampler_view *templ,
                             const struct pvr_device_info *dev_info);

/* Copy the 12-dword descriptor record of a packed image view.
 */
void powervr_fill_image_record(uint32_t *dst,
                               const struct powervr_sampler_view *view);

/* Copy the 16-dword descriptor record of a packed sampler state.
 */
void powervr_fill_sampler_record(uint32_t *dst,
                                const struct powervr_sampler_state *sampler);

/* Pack the 12-dword storage-image descriptor record of a Gallium image view.
 * Returns false when the view has no representable texture target.
 */
bool powervr_pack_image_record(uint32_t *dst,
                               const struct pipe_image_view *iv,
                               const struct pvr_device_info *dev_info);

/* Pack the fixed-function sampler words for a sampler state. */
void powervr_pack_sampler(struct powervr_sampler_state *sampler,
                          const struct pipe_sampler_state *state);

/* Pack the internal point sampler used for texelFetch and image load/store
 * into four dwords (SAMPLER_WORD0 followed by SAMPLER_WORD1).
 */
void powervr_pack_point_sampler(uint32_t *dst);

/* Set up the TPU border colour palette for a render context. */
void powervr_border_table_init(struct powervr_job_ctx *job,
                               const struct pvr_device_info *dev_info,
                               pvr_dev_addr_t addr);

/* Reserve and fill a palette entry for a border colour. */
uint32_t powervr_border_table_get(struct powervr_job_ctx *job,
                                 const union pipe_color_union *color,
                                 bool is_int,
                                 bool srgb,
                                 enum pipe_format color_format);

void powervr_sampler_init(struct pipe_context *pctx);

#endif /* POWERVR_SAMPLER_H */
