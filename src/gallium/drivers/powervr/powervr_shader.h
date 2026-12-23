/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_SHADER_H
#define POWERVR_SHADER_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

#include "compiler/shader_enums.h"
#include "nir/nir.h"
#include "pco/pco.h"
#include "pco/pco_data.h"

#include "powervr_pool.h"

struct powervr_context;
struct powervr_screen;

/* Keep small default-uniform blocks in shared registers. */
#define POWERVR_UBO_INLINE_MAX_BYTES 256
/* Minimum shared-register bank for inline UBO0: indexed/late-folded accesses
 * can reach past the declared block size.
 */
#define POWERVR_UBO_INLINE_MIN_DWORDS 64

/* Set-0 descriptor layout: binding 0 = ordinary default-uniform UBO,
 * binding 1 = 12 explicit UBO address records (GL constant buffer slots
 * 1..12) at a 4-dword stride.
 */
#define POWERVR_UBO_BINDING_COUNT 2
#define POWERVR_EXPLICIT_UBO_COUNT 12

/* Set-1/3 descriptor layout: one binding each, holding 4-dword buffer
 * records (SSBO and atomic counters share the bank) and 12-dword image
 * records. The counts match the per-stage Gallium shader caps.
 */
#define POWERVR_SSBO_BINDING_COUNT 1
#define POWERVR_IMAGE_BINDING_COUNT 1
#define POWERVR_MAX_SHADER_BUFFERS 8
#define POWERVR_MAX_SHADER_IMAGES 8

struct powervr_shader_state {
   struct pipe_shader_state base;

   mesa_shader_stage stage;
   nir_shader *nir;
   uint64_t serial;
};

struct powervr_blend_rt_key {
   uint8_t blend_enable;
   uint8_t colormask;
   uint16_t rgb_func;
   uint16_t alpha_func;
   uint16_t rgb_src;
   uint16_t rgb_dst;
   uint16_t alpha_src;
   uint16_t alpha_dst;
};

struct powervr_variant_key {
   uint64_t vs_serial;
   uint64_t fs_serial;
   uint64_t cs_serial;

   uint16_t attrib_format[VERT_ATTRIB_MAX];
   uint32_t attrib_location_mask;

   uint16_t fs_output_format[PIPE_MAX_COLOR_BUFS];

   uint8_t clip_halfz;
   uint8_t vs_has_ubo;
   uint8_t fs_has_ubo;
   uint8_t cs_has_ubo;
   uint8_t vs_ubo_inline;
   uint8_t fs_ubo_inline;
   uint8_t cs_ubo_inline;
   uint8_t fs_meta;
   uint8_t logicop_enable;
   uint8_t logicop_func;

   /* Per-render-target blend state, indexed by Gallium color buffer slot.
    * The blend constants are dynamic and uploaded per draw, so they are not
    * part of the key.
    */
   struct powervr_blend_rt_key blend_rt[PIPE_MAX_COLOR_BUFS];

   uint32_t vs_ubo_size;
   uint32_t fs_ubo_size;
   uint32_t cs_ubo_size;

   uint32_t perf_options;
};

struct powervr_variant {
   struct powervr_variant_key key;
   /* Atomic: see the reference protocol in powervr_shader.c. */
   uint32_t refcount;

   pco_data vs_data;
   pco_data fs_data;
   pco_data cs_data;

   /* Gallium color buffer slots the FS writes to. */
   uint32_t fs_rt_mask;

   /* Final linked fragment input interpolation modes, indexed by varying. */
   uint8_t fs_interp[VARYING_SLOT_MAX];

   struct powervr_pool_alloc vs_usc;
   struct powervr_pool_alloc fs_usc;
   struct powervr_pool_alloc cs_usc;

   uint32_t vs_entry;
   uint32_t fs_entry;
   uint32_t cs_entry;
};

bool powervr_cb0_key_changed(const struct pipe_constant_buffer *a,
                             const struct pipe_constant_buffer *b);

void powervr_shader_context_init(struct pipe_context *pctx);

struct powervr_variant *
powervr_variant_get(struct powervr_context *ctx,
                    struct powervr_shader_state *vs,
                    struct powervr_shader_state *fs,
                    bool clip_halfz);

struct powervr_variant *
powervr_compute_variant_get(struct powervr_context *ctx,
                            struct powervr_shader_state *cs);

void powervr_variant_ref(struct powervr_variant *variant);

void powervr_variant_unref(struct powervr_context *ctx,
                           struct powervr_variant *variant);

struct powervr_variant *
powervr_program_compile(struct powervr_context *ctx,
                        struct powervr_shader_state *vs,
                        struct powervr_shader_state *fs,
                        struct powervr_shader_state *cs,
                        struct powervr_variant_key *key);
void powervr_program_destroy(struct powervr_variant *variant);

#endif /* POWERVR_SHADER_H */
