/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_PIPELINE_CACHE_KEY_H
#define PVR_PIPELINE_CACHE_KEY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#include "util/macros.h"
#include "util/mesa-blake3.h"

struct pvr_device;
struct vk_graphics_pipeline_state;
struct vk_pipeline_layout;

/* Incremental writer for the compiled-pipeline cache key.  Integer fields are
 * always appended little-endian and one field at a time; the buffer only
 * batches byte writes, it is never interpreted as a native integer array.
 */
struct pvr_pipeline_key {
   struct mesa_blake3 hash;
   uint8_t run[256];
   size_t size;
};

void pvr_key_u32(struct pvr_pipeline_key *key, uint32_t word);
void pvr_key_u64(struct pvr_pipeline_key *key, uint64_t value);
void pvr_key_bytes(struct pvr_pipeline_key *key, const void *data, size_t size);
void pvr_key_finish(struct pvr_pipeline_key *key, blake3_hash *out);

/* Appends the canonical descriptor-layout substream.  Returns false when the
 * layout uses state the key schema cannot represent; the key is then discarded
 * and the pipeline is not cached.
 */
bool pvr_pipeline_layout_key(struct pvr_pipeline_key *key,
                             const struct pvr_device *device,
                             const struct vk_pipeline_layout *layout);

bool pvr_compute_pipeline_cache_key(
   struct pvr_device *device,
   const VkComputePipelineCreateInfo *info,
   VkPipelineCreateFlags2KHR pipeline_flags,
   const struct vk_pipeline_layout *layout,
   blake3_hash *key_out);

bool pvr_graphics_pipeline_cache_key(
   struct pvr_device *device,
   const VkGraphicsPipelineCreateInfo *info,
   VkPipelineCreateFlags2KHR pipeline_flags,
   const struct vk_graphics_pipeline_state *state,
   bool tex_fastpath,
   const struct vk_pipeline_layout *layout,
   blake3_hash *key_out);

#endif /* PVR_PIPELINE_CACHE_KEY_H */
