/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PCO_DATA_H
#define PCO_DATA_H

/**
 * \file pco_data.h
 *
 * \brief PCO shader-specific data/compiler-driver interface.
 */

#include "common/pvr_limits.h"
#include "compiler/shader_enums.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "util/format/u_format.h"

#include <stdbool.h>

#define PCO_POINT_SAMPLER 0xffff
#define PCO_IA_SAMPLER 0xfffe

/* Compiler-specific forward-declarations. */
typedef struct _pco_shader pco_shader;

/** Generic range struct. */
typedef struct _pco_range {
   unsigned start;
   unsigned count;
   union {
      unsigned stride;
      unsigned offset;
   };
} pco_range;

/** PCO vertex shader-specific data. */
typedef struct _pco_vs_data {
   /** Attributes/input mappings. */
   pco_range attribs[VERT_ATTRIB_MAX];

   enum pipe_format attrib_formats[VERT_ATTRIB_MAX];

   /** Varyings/output mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   unsigned clip_count;
   unsigned cull_count;

   nir_xfb_info *xfb_info;

   unsigned f32_smooth; /** Number of F32 linear varyings. */
   unsigned f32_flat; /** Number of F32 flat varyings. */
   unsigned f32_npc; /** Number of F32 NPC varyings. */

   unsigned f16_smooth; /** Number of F16 linear varyings. */
   unsigned f16_flat; /** Number of F16 flat varyings. */
   unsigned f16_npc; /** Number of F16 NPC varyings. */

   unsigned vtxouts; /** How many vertex outputs are written to. */
} pco_vs_data;

enum pco_front_face_op {
   PCO_FRONT_FACE_OP_NOP,
   PCO_FRONT_FACE_OP_SWAP,
   PCO_FRONT_FACE_OP_TRUE,
};

/** PCO fragment shader-specific data. */
typedef struct _pco_fs_data {
   /** Varyings/input mappings. */
   pco_range varyings[VARYING_SLOT_MAX];

   /** Results/output mappings. */
   pco_range outputs[FRAG_RESULT_MAX];

   /** If outputs are to be placed in tile buffers. */
   uint8_t output_tile_buffers;

   /** Fragment output formats. */
   enum pipe_format output_formats[FRAG_RESULT_MAX];

   /** On-chip input attachment mappings. */
   pco_range ias_onchip[8];

   /** On-chip input attachment formats. */
   enum pipe_format ia_formats[8];

   uint8_t ia_tile_buffers;
   uint8_t ia_has_stencil;

   unsigned num_tile_buffers;

   pco_range meta;

   gl_frag_result z_replicate;

   /* Blend options. */
   nir_lower_blend_options blend_opts;
   pco_range blend_consts;
   uint8_t blend_consts_needed;

   uint16_t rasterization_samples;

   pco_range tile_buffers;

   pco_range sample_locations;

   gl_varying_slot view_index_slot;

   pco_range depth_clamp;

   struct {
      bool w; /** Whether the shader uses pos.w. */
      bool z; /** Whether the shader uses pos.z */
      bool pntc; /** Whether the shader uses point coord. */
      bool phase_change; /** Whether the shader does a phase change. */
      bool fbfetch; /** Whether the shader fetches from the framebuffer. */
      bool depth_feedback;
      bool depth_clamp;
      bool discard;
      bool sample_shading;
      bool sample_locations;
      bool alpha_to_coverage;
      bool olchk_skip;
   } uses;

   struct {
      bool color_write_enable;
   } meta_present;
} pco_fs_data;

/** PCO compute shader-specific data. */
typedef struct _pco_cs_data {
   unsigned workgroup_size[3]; /** Workgroup size. */

   pco_range shmem;
   bool zero_shmem;
   bool global_shmem;
} pco_cs_data;

/** PCO image descriptor metadata. */
enum pco_image_meta {
   PCO_IMAGE_META_LAYER_SIZE,
   PCO_IMAGE_META_BUFFER_ELEMS,
   PCO_IMAGE_META_Z_SLICE,
   PCO_IMAGE_META_PCK_INFO,

   PCO_IMAGE_META_COUNT,
};

/** PCO sampler descriptor metadata. */
enum pco_sampler_meta {
   PCO_SAMPLER_META_COMPARE_OP,
   PCO_SAMPLER_META_BORDER_R,
   PCO_SAMPLER_META_BORDER_G,
   PCO_SAMPLER_META_BORDER_B,

   PCO_SAMPLER_META_COUNT,
};

/* Compare op in bits 0..2, gather and filtered punchthrough flags in bits
 * 3 and 4, and quantized border alpha in bits 8..15.
 *
 * The remaining sampler and image metadata bits cache the GE8320
 * workaround eligibility predicates so shaders can test one bit instead of
 * decoding the full texture/sampler descriptor state per fragment.
 */
#define PCO_SAMPLER_COMPARE_MASK 0x7u
#define PCO_SAMPLER_BORDER_GATHER (1u << 3)
#define PCO_SAMPLER_BORDER_PUNCHTHROUGH (1u << 4)
#define PCO_SAMPLER_BORDER_ALPHA_SHIFT 8

#define PCO_SAMPLER_SNORM_RAW_FILTER (1u << 16)
#define PCO_SAMPLER_NORMALIZED (1u << 17)
#define PCO_SAMPLER_PUNCHTHROUGH_BORDER_OK (1u << 18)
#define PCO_SAMPLER_MIPFILTER_POINT (1u << 19)
#define PCO_SAMPLER_MAXLOD_LT_HALF (1u << 20)

/* Image metadata PCK_INFO bits 9..15. */
#define PCO_IMAGE_PCK_SNORM_FORMAT (1u << 9)
#define PCO_IMAGE_PCK_TEXTYPE_2D (1u << 10)
#define PCO_IMAGE_PCK_TEXTYPE_STRIDE (1u << 11)
#define PCO_IMAGE_PCK_SMPCNT_ZERO (1u << 12)
#define PCO_IMAGE_PCK_SINGLE_MIP (1u << 13)
#define PCO_IMAGE_PCK_NO_BORDER (1u << 14)
#define PCO_IMAGE_PCK_ETC2_RGB8A1 (1u << 15)

/* Shared by the sampler compare and image packing words so the shader can
 * test both descriptors with one AND. */
#define PCO_GE8320_TEX_FIXUP (1u << 21)

/* The sample descriptor names a UNORM or float depth-only view. */
#define PCO_IMAGE_PCK_DEPTH_VIEW (1u << 22)

/** PCO descriptor binding data. */
typedef struct _pco_binding_data {
   pco_range range; /** Descriptor location range. */
   bool used; /** Whether the descriptor binding is used by the shader. */

   /** Whether the descriptor binding is a combined image sampler. */
   bool is_img_smp;

   /** Whether the descriptor binding is an inline uniform block. */
   bool is_inline_ubo;

   /** Whether UBO loads must stay at their checked lane width (Gallium
    * address-mode CB0, whose descriptor range is not a hardware guard).
    */
   bool no_ubo_vectorize;

   /* Codegen-only fact: every address record already has its dynamic
    * byte offset folded into the base VA. */
   bool ubo_dynamic_offset_is_zero;
} pco_binding_data;

/** PCO descriptor set data. */
typedef struct _pco_descriptor_set_data {
   pco_range range; /** Descriptor location range. */
   pco_range dynamic_range; /** Dynamic descriptor location range. */

   unsigned binding_count; /** Number of bindings. */
   pco_binding_data *bindings; /** Descriptor set bindings. */

   bool used; /** Whether the descriptor set is used by the shader. */
} pco_descriptor_set_data;

/** PCO push constant data. */
typedef struct _pco_push_const_data {
   pco_range range; /** Push constant range. */

   unsigned used;
} pco_push_const_data;

/** PCO common data. */
typedef struct _pco_common_data {
   /** System value mappings. */
   pco_range sys_vals[SYSTEM_VALUE_MAX];

   /** Descriptor set data. */
   pco_descriptor_set_data desc_sets[PVR_MAX_DESCRIPTOR_SETS];

   /** Push constant data. */
   pco_push_const_data push_consts;

   pco_range point_sampler;
   pco_range ia_sampler;

   unsigned temps; /** Number of allocated temp registers. */
   unsigned vtxins; /** Number of allocated vertex input registers. */
   unsigned interns; /** Number of allocated internal registers. */
   unsigned preamble_temps; /** Number of allocated temps for preamble func. */

   unsigned spilled_temps;
   pco_range spill_info; /* addr_lo, addr_hi, block_size */

   unsigned scratch;
   pco_range scratch_info; /* addr_lo, addr_hi, block_size */

   unsigned coeffs; /** Number of allocated coefficient registers. */
   unsigned shareds; /** Number of allocated shared registers. */

   unsigned entry_offset; /** Offset of the shader entrypoint. */
   unsigned preamble_offset; /** Offset of the shader preamble. */

   pco_range preamble; /** Preamble shared register info. */

   struct {
      bool atomics; /** Whether the shader uses atomics. */
      bool barriers; /** Whether the shader uses barriers. */
      bool side_effects; /** Whether the shader has side effects. */
      bool empty; /** Whether the shader is empty. */
      bool point_sampler; /** Whether the shader uses a point sampler. */
      bool ia_sampler; /** Does the shader use an input attachment sampler? */
      bool usclib; /** Does the shader use usclib functions? */
      bool preamble; /** Does the shader have a preamble shader? */
   } uses;

   bool robust_buffer_access;
   bool null_descriptor;
   bool image_2d_view_of_3d;
   bool sampler_2d_view_of_3d;
   bool image_sliced_view_of_3d;
   /* Native set 3: byte mip delta in BUFFER_ELEMS; Z_SLICE is 11 bits
    * followed by three 5-bit log2 physical extents. Zero for Vulkan. */
   unsigned native_image_slots;
   uint32_t native_image_mask;
   bool multiview;
} pco_common_data;

/** PCO shader data. */
typedef struct _pco_data {
   union {
      pco_vs_data vs;
      pco_fs_data fs;
      pco_cs_data cs;
   };

   pco_common_data common;
} pco_data;

/** PCO precompiled shader data. */
typedef struct PACKED _pco_precomp_data {
   uint8_t temps;
   uint8_t vtxins;

   uint16_t coeffs : 12;
   uint16_t shareds : 12;

   uint16_t size_dwords;

   uint8_t pad[1];

   uint32_t binary[];
} pco_precomp_data;
static_assert(sizeof(pco_precomp_data) == 8, "sizeof(pco_precomp_data) != 8");

pco_precomp_data pco_get_precomp_data(pco_shader *shader);

struct pvr_stats pco_get_pvr_stats(pco_shader *shader);
#endif /* PCO_DATA_H */
