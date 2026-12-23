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

struct pvr_vs_template;

/* Bounded per-context cache of immutable vertex-primary PDS templates. The
 * generator is expensive, while the code and the static data words only
 * depend on the variant's vertex metadata, the vertex element layout and the
 * device. Dynamic values are patched per draw by the shared PDS helper.
 */
#define POWERVR_VS_PDS_CACHE_ENTRIES 8

/* One vertex DMA in the key. Mirrors the fields of pvr_pds_vertex_dma that
 * affect the generated code and constant layout, without depending on the
 * PDS header from the Gallium driver.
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

/* Every generator input baked into the template. Values patched per draw
 * (vertex buffer addresses, base vertex/instance, USC entry address) are
 * deliberately absent. Keys are zero-initialized before their fields are
 * filled so equality is a plain byte comparison over logical fields.
 */
struct powervr_vs_pds_key {
   /* Full 64-bit DOUTU control word (includes the USC temp count). */
   uint64_t doutu_control;

   uint32_t flags;
   uint32_t dma_count;

   uint16_t vertex_id_register;
   uint16_t instance_id_register;
   uint16_t base_instance_register;
   uint16_t base_vertex_register;
   uint16_t draw_index_register;
   uint16_t view_index_register;

   struct powervr_vs_pds_dma dma[PIPE_MAX_ATTRIBS];
};

struct powervr_vs_pds_entry {
   bool valid;
   struct powervr_vs_pds_key key;
   uint64_t last_use;

   /* Owned: an upload may be retired while the template stays cached. */
   struct pvr_vs_template *t;
   uint32_t *code;
};

struct powervr_vs_pds_cache {
   uint64_t clock;
   struct powervr_vs_pds_entry entry[POWERVR_VS_PDS_CACHE_ENTRIES];
};

bool powervr_vs_pds_key_equal(const struct powervr_vs_pds_key *a,
                              const struct powervr_vs_pds_key *b);

struct powervr_vs_pds_entry *
powervr_vs_pds_cache_find(struct powervr_vs_pds_cache *cache,
                          const struct powervr_vs_pds_key *key);

/* Take ownership of a template and its code, evicting the least recently used
 * entry. Returns the stored entry, or NULL when the allocation fails; on
 * failure the caller keeps ownership.
 */
struct powervr_vs_pds_entry *
powervr_vs_pds_cache_insert(struct powervr_vs_pds_cache *cache,
                            const struct powervr_vs_pds_key *key,
                            struct pvr_vs_template *t,
                            uint32_t *code);

void powervr_vs_pds_cache_fini(struct powervr_vs_pds_cache *cache);

#endif /* POWERVR_VS_PDS_H */
