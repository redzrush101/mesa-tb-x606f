/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_PIPELINE_CACHE_H
#define PVR_PIPELINE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "pco/pco_data.h"
#include "hwdef/rogue_hw_defs.h"
/* pvr_pipeline.h embeds a csbgen enum in the fragment state. */
#include "pvr_varying.h"
#include "vk_pipeline_cache.h"
#include "util/blob.h"
#include "util/mesa-blake3.h"
#include "util/shader_stats.h"


struct pvr_device;
struct vk_pipeline_cache;
struct vk_pipeline_cache_object;
struct vk_pipeline_layout;

enum pvr_cache_domain {
   PVR_CACHE_CS,
   PVR_CACHE_GFX,
};

enum pvr_cache_slot {
   PVR_CACHE_CS_SLOT = 0,
   PVR_CACHE_VS_SLOT = 0,
   PVR_CACHE_FS_SLOT = 1,
   PVR_CACHE_NATIVE_SLOT = 2,
   PVR_CACHE_GFX_SLOTS = PVR_CACHE_NATIVE_SLOT + PVR_NATIVE_FS_COUNT,
};

struct pvr_native_fs_info {
   struct pvr_varying_state varyings;
   struct pvr_tex_fastpath_checks checks;
};

struct pvr_cache_fs_info {
   struct pvr_varying_state varyings;
   bool is_passthrough;
   struct pvr_native_fs_info native[];
};

/* A stage as handed from the compiler or the cache to the installer. */
struct pvr_stage_view {
   const pco_data *data;
   const void *binary;
   size_t binary_size;
   const struct pvr_stats *stats;
};

struct pvr_stage_payload {
   pco_data data;
   const void *binary;
   size_t binary_size;
   struct pvr_stats stats;
   bool stats_present;
};

struct pvr_pipeline_cache_entry {
   struct vk_pipeline_cache_object base;
   uint8_t key[BLAKE3_KEY_LEN + 1];
   enum pvr_cache_domain domain;
   unsigned mask;
   struct pvr_cache_fs_info *fs;
   struct pvr_stage_payload stages[];
};

struct pvr_stage_view
pvr_pipeline_cache_stage(const struct pvr_pipeline_cache_entry *entry,
                         unsigned slot);

struct pvr_pipeline_cache_entry *
pvr_pipeline_cache_lookup(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const blake3_hash *key,
                          enum pvr_cache_domain domain,
                          const struct vk_pipeline_layout *layout,
                          bool capture_stats,
                          bool *portable_blocked);

void
pvr_pipeline_cache_insert(struct pvr_device *device,
                          struct vk_pipeline_cache *cache,
                          const blake3_hash *key,
                          enum pvr_cache_domain domain,
                          const struct pvr_stage_view *stages,
                          const struct pvr_cache_fs_info *fs,
                          const struct pvr_native_fs_info *native,
                          bool portable_blocked);

/* Private hooks used by the wire unit test; not part of the driver ABI. */
bool
pvr_pipeline_cache_object_serialize(struct vk_pipeline_cache_object *object,
                                    struct blob *blob);

struct vk_pipeline_cache_object *
pvr_pipeline_cache_object_deserialize(struct vk_pipeline_cache *cache,
                                      const void *key_data,
                                      size_t key_size,
                                      struct blob_reader *blob);

#endif /* PVR_PIPELINE_CACHE_H */
