/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_H
#define PCO_H

/**
 * \file pco.h
 *
 * \brief Main compiler interface header.
 */

#include "compiler/nir/nir.h"

/* Defines. */
#define PCO_REG_UNUSED (~0U)

/* Driver-specific forward-declarations. */
struct pvr_device_info;
struct pvr_device_runtime_info;

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;
typedef struct _pco_ctx pco_ctx;
typedef struct _pco_data pco_data;

pco_ctx *pco_ctx_create(const struct pvr_device_info *dev_info,
                        const struct pvr_device_runtime_info *dev_runtime_info,
                        void *mem_ctx);
void pco_ctx_setup_usclib(pco_ctx *ctx, const void *data, unsigned size);
void pco_ctx_update_dev_info(pco_ctx *ctx,
                             const struct pvr_device_info *dev_info);
const struct spirv_to_nir_options *pco_spirv_options(void);
const nir_shader_compiler_options *pco_nir_options(void);

void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data);
void pco_rev_link_nir(pco_ctx *ctx, nir_shader *producer, nir_shader *consumer);
struct pco_tex_ref {
   unsigned set, binding;
   unsigned element; /* UINT_MAX if not statically known. */
};

enum pco_tex_fixup {
   PCO_TEX_FIXUP_FILTERED = 1u << 0, /* SNORM raw taps or ETC2 punch-through */
   PCO_TEX_FIXUP_GATHER_MIRRORED = 1u << 1,
   PCO_TEX_FIXUP_GATHER_BORDER = 1u << 2,
   PCO_TEX_FIXUP_NONSEAMLESS_CUBE = 1u << 3,
   /* Alternative proofs for replacing the dynamic Dref clamp. */
   PCO_TEX_FIXUP_SHADOW_UNORM = 1u << 4,
   PCO_TEX_FIXUP_SHADOW_FLOAT = 1u << 5,
   PCO_TEX_FIXUP_SHADOW_DREF = PCO_TEX_FIXUP_SHADOW_UNORM |
                              PCO_TEX_FIXUP_SHADOW_FLOAT,
};

/* Return true only if the descriptor pair proves the requested specialization.
 * For Dref, exactly one depth class may be proven for a descriptor pair. */
typedef bool (*pco_skip_tex_fixup_cb)(void *data, struct pco_tex_ref image,
                                    struct pco_tex_ref sampler,
                                    unsigned fixups);

/* Frontend resource ABI lowering callback. It rewrites the frontend's
 * resource intrinsics/derefs into the PCO ABI. Return true on success. */
typedef bool (*pco_lower_resources_cb)(nir_shader *nir,
                                       pco_data *data,
                                       void *cb_data);

struct pco_lower_nir_opts {
   /* Whether the input NIR follows Vulkan semantics for nir_opt_access. */
   bool is_vulkan;
   /* The Gallium variant is keyed for 1x rasterization and A2C disabled. */
   bool fs_1x_no_a2c;
   /* Resource ABI lowerer. When NULL, the Vulkan lowerer is used if
    * is_vulkan is set, otherwise resources are left to the caller. */
   pco_lower_resources_cb lower_resources;
   void *resource_data;
   pco_skip_tex_fixup_cb skip_fixup;
   void *fixup_data;
};

/* Conservative prefilter, usable before descriptor and texture lowering. */
unsigned pco_tex_possible_fixups(const nir_tex_instr *tex,
                                 const struct pvr_device_info *dev_info);
unsigned pco_tex_shadow_dref_proof(uint32_t image_pck_info);

void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);
void pco_lower_nir_with_tex_fixup_cb(pco_ctx *ctx, nir_shader *nir,
                                    pco_data *data,
                                    pco_skip_tex_fixup_cb skip_fixup,
                                    void *cb_data);
/* Lowers NIR with an explicit frontend ABI. Returns the result of the resource
 * lowering callback, or true when no callback is used. */
bool pco_lower_nir_with_abi(pco_ctx *ctx, nir_shader *nir, pco_data *data,
                            const struct pco_lower_nir_opts *opts);
/* Returns false if allocating linked transform-feedback metadata failed. */
bool pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data);

pco_shader *
pco_trans_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data, void *mem_ctx);
/* Returns false when register allocation cannot finish. Do not encode on failure.
 * If nonzero, spill_shared_limit allows RA to append the spill ABI to the
 * existing shared register layout, up to that limit (in dwords).
 */
bool pco_process_ir_checked(pco_ctx *ctx, pco_shader *shader,
                            unsigned spill_shared_limit);
void pco_process_ir(pco_ctx *ctx, pco_shader *shader);
void pco_encode_ir(pco_ctx *ctx, pco_shader *shader);

/* Effective shader performance flags, packed for pipeline cache keys.
 * Persistent-cache users freeze the flags once, before compiling shaders. */
uint32_t pco_get_perf_options(void);
void pco_freeze_perf_options(pco_ctx *ctx);
uint32_t pco_ctx_perf_options(const pco_ctx *ctx);
bool pco_disk_cache_allowed(void);

pco_data *pco_shader_data(pco_shader *shader);

unsigned pco_shader_binary_size(pco_shader *shader);
const void *pco_shader_binary_data(pco_shader *shader);

void pco_validate_shader(pco_shader *shader, const char *when);

void pco_print_shader_stats(pco_shader *shader, FILE *fp);
void pco_print_shader(pco_shader *shader, FILE *fp, const char *when);
void pco_print_binary(pco_shader *shader, FILE *fp, const char *when);

#include "compiler/nir/nir_builder.h"

typedef struct _pco_smp_params {
   nir_def *tex_state;
   nir_def *smp_state;

   nir_alu_type dest_type;

   enum glsl_sampler_dim sampler_dim;

   bool nncoords;
   nir_def *coords;
   nir_def *array_index;

   nir_def *proj;

   nir_def *lod_bias;
   nir_def *lod_replace;
   nir_def *lod_ddx;
   nir_def *lod_ddy;

   nir_def *addr_lo;
   nir_def *addr_hi;

   nir_def *offset;
   nir_def *ms_index;

   nir_def *write_data;

   bool sample_coeffs;
   bool sample_raw;
   unsigned sample_components;

   bool int_mode;
} pco_smp_params;
nir_intrinsic_instr *pco_emit_nir_smp(nir_builder *b, pco_smp_params *params);

enum pco_pck_format pco_pipe_to_pck_format(enum pipe_format format,
                                           bool *scale,
                                           bool *roundzero,
                                           bool *split);
#endif /* PCO_H */
