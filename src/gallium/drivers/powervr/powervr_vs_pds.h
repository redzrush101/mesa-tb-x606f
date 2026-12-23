/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_VS_PDS_H
#define POWERVR_VS_PDS_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"

#include "pvr_types.h"

/* Bounded per-context cache of generated vertex-primary PDS recipes. The
 * generator is expensive (it walks every attribute twice per draw), while the
 * code it produces only depends on the variant's vertex metadata, the vertex
 * element layout and the device. Dynamic values are patched per draw.
 */
#define POWERVR_VS_PDS_CACHE_ENTRIES 8

/* Inline recipe capacity. A recipe whose entry list would not fit is simply
 * not cached; the draw still uses the freshly generated program.
 */
#define POWERVR_VS_PDS_MAX_RECIPE_ENTRIES 256

/* Recipe size limits, also used to reject absurd generator output before an
 * upload or allocation.
 */
#define POWERVR_VS_PDS_MAX_DATA_DWORDS 4096
#define POWERVR_VS_PDS_MAX_CODE_DWORDS 16384

/* One vertex DMA in the key. Mirrors the fields of pvr_pds_vertex_dma that
 * affect the generated code and constant map, without depending on the PDS
 * header from the Gallium driver.
 */
struct powervr_vs_pds_dma {
   uint16_t offset;
   uint16_t stride;
   uint8_t flags;
   uint8_t size_in_dwords;
   uint8_t attrib_size_in_bytes;
   uint8_t destination;
   uint8_t binding_index;
   uint32_t divisor;
};

/* Every generator input that is baked into the code or the constant-map
 * layout. Values patched per draw (vertex buffer addresses, base
 * vertex/instance, USC entry address) are deliberately absent. Keys must be
 * zero-initialized before their fields are filled so equality can be a plain
 * byte comparison.
 */
struct powervr_vs_pds_key {
   uint64_t vs_serial;
   /* Device-info identity: the cache is per-context, hence per-screen. */
   uint64_t dev_info;
   /* Packed DOUTU control word (includes the USC temp count). */
   uint64_t usc_task_control;

   uint32_t flags;
   uint32_t temps;
   uint32_t shareds;
   uint32_t vtxins;
   uint32_t vtxouts;
   uint32_t dma_count;

   uint16_t vertex_id_register;
   uint16_t instance_id_register;
   uint16_t base_instance_register;
   uint16_t base_vertex_register;

   struct powervr_vs_pds_dma dma[PIPE_MAX_ATTRIBS];
};

enum powervr_vs_pds_entry_kind {
   POWERVR_VS_PDS_ENTRY_LITERAL32 = 1,
   POWERVR_VS_PDS_ENTRY_DOUTU_ADDRESS,
   POWERVR_VS_PDS_ENTRY_BASE_INSTANCE,
   POWERVR_VS_PDS_ENTRY_BASE_VERTEX,
   POWERVR_VS_PDS_ENTRY_ATTRIB_ADDRESS,
   POWERVR_VS_PDS_ENTRY_ATTRIB_STRIDE,
};

/* A constant-map entry, reduced to what the per-draw patch needs. */
struct powervr_vs_pds_recipe_entry {
   uint8_t kind;
   uint8_t const_offset;
   union {
      uint32_t literal;
      uint64_t doutu_control;
      struct {
         uint16_t offset;
         uint8_t binding_index;
      } attrib;
      uint32_t stride;
   } u;
};

struct powervr_vs_pds_recipe {
   bool valid;
   struct powervr_vs_pds_key key;
   uint64_t last_use;

   uint32_t data_dwords;
   uint32_t code_dwords;
   uint32_t temps;
   uint32_t entry_count;

   /* Owned copies: an upload can be retired while the recipe stays cached. */
   uint32_t *code;
   uint32_t *data;

   struct powervr_vs_pds_recipe_entry
      entries[POWERVR_VS_PDS_MAX_RECIPE_ENTRIES];
};

struct powervr_vs_pds_cache {
   uint64_t clock;
   struct powervr_vs_pds_recipe recipe[POWERVR_VS_PDS_CACHE_ENTRIES];
};

bool powervr_vs_pds_key_equal(const struct powervr_vs_pds_key *a,
                              const struct powervr_vs_pds_key *b);

struct powervr_vs_pds_recipe *
powervr_vs_pds_cache_find(struct powervr_vs_pds_cache *cache,
                          const struct powervr_vs_pds_key *key);

/* Copy a generated recipe into the cache, evicting the least recently used
 * entry. Returns the stored recipe, or NULL when the recipe does not fit or
 * the allocation fails (the caller then simply keeps using its generated
 * program).
 */
struct powervr_vs_pds_recipe *
powervr_vs_pds_cache_insert(struct powervr_vs_pds_cache *cache,
                            const struct powervr_vs_pds_key *key,
                            uint32_t data_dwords,
                            uint32_t code_dwords,
                            uint32_t temps,
                            const uint32_t *code,
                            const uint32_t *data,
                            const struct powervr_vs_pds_recipe_entry *entries,
                            uint32_t entry_count);

/* Write every dynamic value of a recipe into an uploaded data section.
 * All offsets and binding indices are validated at run time, including in
 * release builds; a bad recipe returns false instead of writing out of
 * bounds.
 */
bool powervr_vs_pds_patch(uint32_t *data_map,
                          uint32_t data_dwords,
                          const struct powervr_vs_pds_recipe_entry *entries,
                          uint32_t entry_count,
                          const pvr_dev_addr_t *vb_addrs,
                          unsigned vb_count,
                          uint32_t base_instance,
                          uint32_t base_vertex,
                          uint64_t usc_addr);

void powervr_vs_pds_cache_fini(struct powervr_vs_pds_cache *cache);

#endif /* POWERVR_VS_PDS_H */
