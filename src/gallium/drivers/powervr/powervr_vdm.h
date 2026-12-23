/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_VDM_H
#define POWERVR_VDM_H

#include <stdbool.h>
#include <stdint.h>

#include "compiler/shader_enums.h"
#include "pipe/p_state.h"
#include "util/u_dynarray.h"

#include "pvr_types.h"

struct pvr_device_info;

struct powervr_vdm_index {
   bool indexed;
   bool index_u32;
   bool index_u8;
   uint32_t index_count;
   uint32_t instance_count;
   int32_t index_bias;
   uint32_t first_index;
   uint32_t start;
   pvr_dev_addr_t index_addr;

   /* Primitive restart (indexed draws only). The hardware compares the cut
    * index before the signed base-vertex bias is applied.
    */
   bool restart;
   uint32_t cut_index;

   /* ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_* for this draw. */
   uint32_t topology;
};

/* Map a Gallium primitive to the hardware index-list topology. Returns
 * UINT32_MAX when the primitive is not one of the basic GL topologies.
 */
uint32_t powervr_vdm_primitive_topology(enum mesa_prim prim);

struct powervr_vdm_vs {
   uint32_t cam_size;
   uint32_t max_instances;
   uint32_t vtxins;
   uint32_t vtxouts;
   uint32_t pds_temps;
   uint32_t pds_data_dwords;
   uint32_t vs_data_addr;
   uint32_t vs_code_addr;
   /* ROGUE_VDMCTRL_FLATSHADE_CONTROL_* */
   uint32_t flatshade_control;

   /* Optional primitive restart cut index, emitted directly after VDM_STATE0
    * so the value precedes the VS address/state words.
    */
   bool cut_index_enable;
   uint32_t cut_index;
};

/* VDM control stream emitters. All addresses are GPU virtual addresses unless
 * documented otherwise.
 */
void powervr_vdm_emit_ppp(struct util_dynarray *vdm,
                          pvr_dev_addr_t ppp_addr,
                          uint32_t word_count);
void powervr_vdm_emit_pds(struct util_dynarray *vdm,
                          uint32_t state0,
                          uint32_t state1,
                          uint32_t state2);
void powervr_vdm_emit_vs(struct util_dynarray *vdm,
                         const struct powervr_vdm_vs *vs);
void powervr_vdm_emit_index(struct util_dynarray *vdm,
                            const struct powervr_vdm_index *index);
void powervr_vdm_emit_terminate(struct util_dynarray *vdm);

#define POWERVR_FRAG_STREAM_SIZE 384

/* Depth/stencil load/store state for the fragment job. */
struct powervr_zls {
   bool present;

   bool has_depth;
   bool has_stencil;

   /* ISP tile extents minus one, in 16-pixel units. */
   uint32_t x_extent;
   uint32_t y_extent;

   /* ROGUE_CR_ZLS_FORMAT_TYPE values. */
   uint32_t zload_format;
   uint32_t zstore_format;

   bool load_twiddled;
   bool store_twiddled;

   bool zload;
   bool zstore;
   bool sload;
   bool sstore;

   pvr_dev_addr_t zload_addr;
   pvr_dev_addr_t sload_addr;

   /* Byte layer size for each aspect. */
   uint32_t zls_stride;
   uint32_t sls_stride;
};

struct powervr_frag_params {
   pvr_dev_addr_t scissor_addr;
   pvr_dev_addr_t depth_bias_addr;
   pvr_dev_addr_t border_table_addr;
   /* Visibility counter bank for occlusion queries, or
    * PVR_DEV_ADDR_INVALID when the batch has no visibility work.
    */
   pvr_dev_addr_t oclqry_addr;

   uint64_t pbe_reg_words[8][3];

   uint64_t bgnd_words[3];
   uint64_t pr_bgnd_words[3];

   uint32_t pixel_ctl;
   uint32_t isp_ctl_bits;
   uint8_t samples;
   bool depth_bias_is_int;

   uint32_t eot_pds_data_offset;

   struct powervr_zls zls;

   uint64_t bgobj_depth;
   uint32_t bgobj_stencil;
   bool bgobj_depth_present;
   bool bgobj_stencil_present;

   bool enable_bg_tag;
   bool process_empty_tiles;
   /* No color writes at all in this fragment job (depth/stencil-only clear). */
   bool z_only_render;
};

/* Pack the two ISP scissor words. Maxima are exclusive pixel coordinates. */
void powervr_vdm_pack_scissor(uint32_t words[2], uint32_t width, uint32_t height);
void powervr_vdm_pack_scissor_box(uint32_t words[2],
                                 const struct pipe_scissor_state *box);

/* Pack the 384-byte GE8320 fragment job stream. Returns the byte length. */
uint32_t powervr_vdm_pack_frag_stream(uint8_t *dst,
                                      const struct powervr_frag_params *params,
                                      const struct pvr_device_info *dev_info);

#endif /* POWERVR_VDM_H */
