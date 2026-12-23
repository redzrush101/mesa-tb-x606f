/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_PPP_H
#define POWERVR_PPP_H

#include <stdbool.h>
#include <stdint.h>

#include "compiler/shader_enums.h"

/* TA state buffer words are appended here in the exact hardware wire order.
 * The returned count excludes the VDMCTRL_PPP_STATE0/1 wrapper.
 */
struct powervr_ppp_stream_out {
   bool program;
   bool mem_output;
   bool ta_output;
   bool sync;
   /* Bytes. */
   uint32_t pds_data_size;
   /* Bytes. */
   uint32_t pds_temp_size;
   /* Heap-relative PDS data address. */
   uint32_t pds_data_addr;
};

/* One stencil face as programmed through ISPA (reference) and ISPB
 * (compare mask, write mask and operations).
 */
struct powervr_ppp_face {
   uint32_t sref;
   uint32_t scmpmode;
   uint32_t sop1;
   uint32_t sop2;
   uint32_t sop3;
   uint32_t swmask;
   uint32_t scmpmask;
};

struct powervr_ppp_params {
   uint32_t tx;
   uint32_t ty;

   /* ROGUE_TA_OBJTYPE_* for this draw. */
   uint32_t objtype;

   uint32_t viewport[6];

   /* Fragment shader PDS addresses, heap relative. */
   uint32_t pds_shader_base;
   uint32_t pds_texunicode_base;
   uint32_t pds_varying_base;
   uint32_t pds_uniform_base;
   uint32_t pds_sizeinfo1;
   uint32_t pds_sizeinfo2;

   uint32_t vtxsize;
   uint32_t varying_f32_linear;
   uint32_t varying_f32_flat;
   uint32_t varying_f32_npc;
   uint32_t cullmode;
   uint32_t fs_passtype;

   /* Depth/stencil test state. */
   bool dbenable;
   uint32_t dbindex;
   uint32_t dcmpmode;
   uint32_t dwritedisable;
   uint32_t sref;

   uint32_t scmpmode;
   uint32_t sop1;
   uint32_t sop2;
   uint32_t sop3;
   uint32_t swmask;
   uint32_t scmpmask;

   /* Two-sided stencil state of the draw record: face[0] is FA/FB, face[1]
    * is BA/BB. pres_ispctl_* select which of the four words are present and
    * two_sided/bpres mirror the ISPCTL bits.
    */
   struct powervr_ppp_face face[2];
   bool pres_ispctl_fb;
   bool pres_ispctl_ba;
   bool pres_ispctl_bb;
   bool two_sided;
   bool bpres;

   /* Region clip bounds, inclusive 16x16 tiles derived from the draw's
    * scissor rectangle, and the row index into the ISP scissor table.
    */
   uint32_t region_left;
   uint32_t region_right;
   uint32_t region_top;
   uint32_t region_bottom;
   uint32_t scindex;

   /* Occlusion query visibility test for this draw. visreg is the
    * TA_STATE_ISPCTL counter index into the visibility bank.
    */
   bool vistest;
   uint32_t visreg;

   /* Transform feedback stream-out state. When program is set, the record
    * carries TA_STATE_STREAM_OUT1/2 for the stream-out PDS program; the
    * one-shot init/end records set sync and disable both outputs.
    */
   struct powervr_ppp_stream_out so;

   bool fs_uses_z;
   bool fs_uses_w;
   bool has_psiz;
   uint32_t flatshade_vtx;

   /* Explicit clear draw: no PDS state, pretransformed screen-space vertices
    * and no color output when tagwrite_disable is set.
    */
   bool tagwrite_disable;
   /* The clear draw has a fragment program (masked color clear). */
   bool has_fs;
   uint32_t clear_pds_shader_base;
   uint32_t clear_pds_texunicode_base;
   uint32_t clear_pds_varying_base;
   uint32_t clear_pds_uniform_base;
   uint32_t clear_pds_sizeinfo1;
   uint32_t clear_pds_sizeinfo2;
};

uint32_t powervr_ppp_pack_draw(uint32_t *dst,
                               const struct powervr_ppp_params *params);

#define POWERVR_PPP_XFB_INIT_WORDS 4
void powervr_ppp_pack_xfb_init(uint32_t *dst,
                               const struct powervr_ppp_stream_out *so);

/* Pack the ISP state of an explicit clear draw: pretransformed vertices
 * with a fragment program only for color clears. Depth and stencil use
 * dcmpmode, dwritedisable, sref, scmpmode, the stencil ops and masks.
 */
uint32_t powervr_ppp_pack_clear(uint32_t *dst,
                               const struct powervr_ppp_params *params);

/* Map a Gallium primitive to the ISP object type. */
uint32_t powervr_ppp_primitive_objtype(enum mesa_prim prim);

/* Match the ISP pass type to the fragment shader's feedback protocol. */
struct _pco_fs_data;
uint32_t powervr_ppp_fs_passtype(const struct _pco_fs_data *fs);

/* Three-word PPP terminate record: header + terminate0 + terminate1. */
uint32_t powervr_ppp_pack_terminate(uint32_t *dst, uint32_t left,
                                    uint32_t top, uint32_t right, uint32_t bottom);
uint32_t powervr_ppp_pack_terminate_pixels(uint32_t *dst, uint32_t minx,
                                           uint32_t miny, uint32_t maxx,
                                           uint32_t maxy);

#endif /* POWERVR_PPP_H */
