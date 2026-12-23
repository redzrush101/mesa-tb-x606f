/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_vdm.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include "util/macros.h"
#include "util/format/format_utils.h"
#include "util/u_math.h"

#include "common/pvr_device_info.h"
#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/cr.h"
#include "csbgen/rogue/ipf.h"
#include "csbgen/rogue/kmd_stream.h"
#include "csbgen/rogue/vdm.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_precomp_programs.h"

#define POWERVR_PACK(dst, cmd, name)                                  \
   for (struct ROGUE_##cmd name = { ROGUE_##cmd##_header },           \
                           *_loop_terminate = &name;                  \
        __builtin_expect(_loop_terminate != NULL, 1);                 \
        ({                                                           \
           ROGUE_##cmd##_pack((dst), &name);                          \
           _loop_terminate = NULL;                                   \
        }))

void powervr_vdm_emit_ppp(struct util_dynarray *vdm,
                          pvr_dev_addr_t ppp_addr,
                          uint32_t word_count)
{
   struct ROGUE_VDMCTRL_PPP_STATE0 state0 = {
      ROGUE_VDMCTRL_PPP_STATE0_header
   };
   struct ROGUE_VDMCTRL_PPP_STATE1 state1 = {
      ROGUE_VDMCTRL_PPP_STATE1_header
   };
   uint32_t w0, w1;

   state0.word_count = word_count;
   state0.addrmsb = ppp_addr;
   state1.addrlsb = ppp_addr;

   ROGUE_VDMCTRL_PPP_STATE0_pack(&w0, &state0);
   ROGUE_VDMCTRL_PPP_STATE1_pack(&w1, &state1);

   util_dynarray_append(vdm, w0);
   util_dynarray_append(vdm, w1);
}

void powervr_vdm_emit_pds(struct util_dynarray *vdm,
                          uint32_t state0,
                          uint32_t state1,
                          uint32_t state2)
{
   util_dynarray_append(vdm, state0);
   util_dynarray_append(vdm, state1);
   util_dynarray_append(vdm, state2);
}

void powervr_vdm_emit_vs(struct util_dynarray *vdm,
                         const struct powervr_vdm_vs *vs)
{
   struct ROGUE_VDMCTRL_VDM_STATE0 state0 = {
      ROGUE_VDMCTRL_VDM_STATE0_header
   };
   uint32_t packed;

   state0.cam_size = vs->cam_size;
   state0.cut_index_present = vs->cut_index_enable;
   state0.cut_index_enable = vs->cut_index_enable;
   state0.vs_data_addr_present = true;
   state0.vs_other_present = true;
   state0.uvs_scratch_size_select = ROGUE_VDMCTRL_UVS_SCRATCH_SIZE_SELECT_FIVE;
   state0.flatshade_control =
      (enum ROGUE_VDMCTRL_FLATSHADE_CONTROL)vs->flatshade_control;

   ROGUE_VDMCTRL_VDM_STATE0_pack(&packed, &state0);
   util_dynarray_append(vdm, packed);

   /* The cut index must precede the VS address/state words. */
   if (vs->cut_index_enable) {
      struct ROGUE_VDMCTRL_VDM_STATE1 state1 = {
         ROGUE_VDMCTRL_VDM_STATE1_header
      };

      state1.cut_index = vs->cut_index;
      ROGUE_VDMCTRL_VDM_STATE1_pack(&packed, &state1);
      util_dynarray_append(vdm, packed);
   }

   {
      struct ROGUE_VDMCTRL_VDM_STATE2 state2 = {
         ROGUE_VDMCTRL_VDM_STATE2_header
      };
      state2.vs_pds_data_base_addr = PVR_DEV_ADDR(vs->vs_data_addr);
      ROGUE_VDMCTRL_VDM_STATE2_pack(&packed, &state2);
      util_dynarray_append(vdm, packed);
   }

   {
      struct ROGUE_VDMCTRL_VDM_STATE3 state3 = {
         ROGUE_VDMCTRL_VDM_STATE3_header
      };
      state3.vs_pds_code_base_addr = PVR_DEV_ADDR(vs->vs_code_addr);
      ROGUE_VDMCTRL_VDM_STATE3_pack(&packed, &state3);
      util_dynarray_append(vdm, packed);
   }

   {
      struct ROGUE_VDMCTRL_VDM_STATE4 state4 = {
         ROGUE_VDMCTRL_VDM_STATE4_header
      };
      state4.vs_output_size = vs->vtxouts;
      ROGUE_VDMCTRL_VDM_STATE4_pack(&packed, &state4);
      util_dynarray_append(vdm, packed);
   }

   {
      struct ROGUE_VDMCTRL_VDM_STATE5 state5 = {
         ROGUE_VDMCTRL_VDM_STATE5_header
      };
      state5.vs_max_instances = vs->max_instances;
      state5.vs_usc_common_size = 0;
      state5.vs_usc_unified_size =
         DIV_ROUND_UP(vs->vtxins * 4,
                      ROGUE_VDMCTRL_VDM_STATE5_VS_USC_UNIFIED_SIZE_UNIT_SIZE);
      state5.vs_pds_temp_size =
         DIV_ROUND_UP(vs->pds_temps * 4,
                      ROGUE_VDMCTRL_VDM_STATE5_VS_PDS_TEMP_SIZE_UNIT_SIZE);
      state5.vs_pds_data_size =
         DIV_ROUND_UP(vs->pds_data_dwords * 4,
                      ROGUE_VDMCTRL_VDM_STATE5_VS_PDS_DATA_SIZE_UNIT_SIZE);
      ROGUE_VDMCTRL_VDM_STATE5_pack(&packed, &state5);
      util_dynarray_append(vdm, packed);
   }
}

uint32_t powervr_vdm_primitive_topology(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_POINT_LIST;
   case MESA_PRIM_LINES:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case MESA_PRIM_LINE_LOOP:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_LOOP;
   case MESA_PRIM_LINE_STRIP:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_LIST;
   case MESA_PRIM_TRIANGLE_STRIP:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return ROGUE_VDMCTRL_PRIMITIVE_TOPOLOGY_TRI_FAN;
   default:
      return UINT32_MAX;
   }
}

void powervr_vdm_emit_index(struct util_dynarray *vdm,
                            const struct powervr_vdm_index *index)
{
   struct ROGUE_VDMCTRL_INDEX_LIST0 list0 = {
      ROGUE_VDMCTRL_INDEX_LIST0_header
   };
   uint32_t packed;

   list0.primitive_topology = index->topology;
   list0.index_count_present = true;

   if (index->instance_count > 1)
      list0.index_instance_count_present = true;

   if (index->indexed) {
      list0.index_addr_present = true;
      list0.index_size = index->index_u32
                            ? ROGUE_VDMCTRL_INDEX_SIZE_B32
                            : index->index_u8
                                 ? ROGUE_VDMCTRL_INDEX_SIZE_B8
                                 : ROGUE_VDMCTRL_INDEX_SIZE_B16;
      list0.index_base_addrmsb = index->index_addr;

      if (index->index_bias)
         list0.index_offset_present = true;
   } else if (index->start) {
      list0.index_offset_present = true;
   }

   ROGUE_VDMCTRL_INDEX_LIST0_pack(&packed, &list0);
   util_dynarray_append(vdm, packed);

   if (list0.index_addr_present) {
      struct ROGUE_VDMCTRL_INDEX_LIST1 list1 = {
         ROGUE_VDMCTRL_INDEX_LIST1_header
      };
      list1.index_base_addrlsb = index->index_addr;
      ROGUE_VDMCTRL_INDEX_LIST1_pack(&packed, &list1);
      util_dynarray_append(vdm, packed);
   }

   {
      struct ROGUE_VDMCTRL_INDEX_LIST2 list2 = {
         ROGUE_VDMCTRL_INDEX_LIST2_header
      };
      list2.index_count = index->index_count;
      ROGUE_VDMCTRL_INDEX_LIST2_pack(&packed, &list2);
      util_dynarray_append(vdm, packed);
   }

   if (list0.index_instance_count_present) {
      struct ROGUE_VDMCTRL_INDEX_LIST3 list3 = {
         ROGUE_VDMCTRL_INDEX_LIST3_header
      };
      list3.instance_count = index->instance_count - 1;
      ROGUE_VDMCTRL_INDEX_LIST3_pack(&packed, &list3);
      util_dynarray_append(vdm, packed);
   }

   if (list0.index_offset_present) {
      struct ROGUE_VDMCTRL_INDEX_LIST4 list4 = {
         ROGUE_VDMCTRL_INDEX_LIST4_header
      };
      list4.index_offset = index->indexed ? (uint32_t)index->index_bias
                                          : index->start;
      ROGUE_VDMCTRL_INDEX_LIST4_pack(&packed, &list4);
      util_dynarray_append(vdm, packed);
   }
}

void powervr_vdm_emit_terminate(struct util_dynarray *vdm)
{
   struct ROGUE_VDMCTRL_STREAM_TERMINATE term = {
      ROGUE_VDMCTRL_STREAM_TERMINATE_header
   };
   uint32_t packed;

   term.context = 0;
   ROGUE_VDMCTRL_STREAM_TERMINATE_pack(&packed, &term);
   util_dynarray_append(vdm, packed);
}

void powervr_vdm_pack_scissor(uint32_t words[2], uint32_t width, uint32_t height)
{
   struct ROGUE_IPF_SCISSOR_WORD_0 word0 = {
      ROGUE_IPF_SCISSOR_WORD_0_header
   };
   struct ROGUE_IPF_SCISSOR_WORD_1 word1 = {
      ROGUE_IPF_SCISSOR_WORD_1_header
   };

   word0.scw0_xmin = 0;
   word0.scw0_xmax = width;
   word1.scw1_ymin = 0;
   word1.scw1_ymax = height;

   ROGUE_IPF_SCISSOR_WORD_0_pack(&words[0], &word0);
   ROGUE_IPF_SCISSOR_WORD_1_pack(&words[1], &word1);
}

void powervr_vdm_pack_scissor_box(uint32_t words[2],
                                 const struct pipe_scissor_state *box)
{
   struct ROGUE_IPF_SCISSOR_WORD_0 word0 = {
      ROGUE_IPF_SCISSOR_WORD_0_header
   };
   struct ROGUE_IPF_SCISSOR_WORD_1 word1 = {
      ROGUE_IPF_SCISSOR_WORD_1_header
   };

   word0.scw0_xmin = box->minx;
   word0.scw0_xmax = box->maxx;
   word1.scw1_ymin = box->miny;
   word1.scw1_ymax = box->maxy;

   ROGUE_IPF_SCISSOR_WORD_0_pack(&words[0], &word0);
   ROGUE_IPF_SCISSOR_WORD_1_pack(&words[1], &word1);
}

uint32_t powervr_vdm_pack_frag_stream(uint8_t *dst,
                                      const struct powervr_frag_params *params,
                                      const struct pvr_device_info *dev_info)
{
   uint32_t *stream_ptr = (uint32_t *)dst;
   uint32_t *stream_len_ptr = stream_ptr;

   /* Leave space for stream header. */
   stream_ptr += ROGUE_KMD_STREAM_HDR_length;

   POWERVR_PACK (stream_ptr, CR_ISP_SCISSOR_BASE, value) {
      value.addr = params->scissor_addr;
   }
   stream_ptr += ROGUE_CR_ISP_SCISSOR_BASE_length;

   POWERVR_PACK (stream_ptr, CR_ISP_DBIAS_BASE, value) {
      value.addr = params->depth_bias_addr;
   }
   stream_ptr += ROGUE_CR_ISP_DBIAS_BASE_length;

   POWERVR_PACK (stream_ptr, CR_ISP_OCLQRY_BASE, value) {
      value.addr = params->oclqry_addr;
   }
   stream_ptr += ROGUE_CR_ISP_OCLQRY_BASE_length;

   POWERVR_PACK (stream_ptr, CR_ISP_ZLSCTL, value) {
      const struct powervr_zls *zls = &params->zls;

      value.zonlyrender = params->z_only_render;
      value.forcezload = zls->zload || zls->sload;
      value.forcezstore = zls->zstore || zls->sstore;
      value.zloaden = zls->zload;
      value.sloaden = zls->sload;
      value.zstoreen = zls->zstore;
      value.sstoreen = zls->sstore;
      value.loadtwiddled = zls->load_twiddled;
      value.storetwiddled = zls->store_twiddled;
      value.zloadformat = (enum ROGUE_CR_ZLS_FORMAT_TYPE)zls->zload_format;
      value.zstoreformat = (enum ROGUE_CR_ZLS_FORMAT_TYPE)zls->zstore_format;
      value.zlsextent_x_z = zls->x_extent;
      value.zlsextent_y_z = zls->y_extent;
   }
   stream_ptr += ROGUE_CR_ISP_ZLSCTL_length;

   POWERVR_PACK (stream_ptr, CR_ISP_ZLOAD_BASE, value) {
      if (params->zls.present && params->zls.has_depth)
         value.addr = params->zls.zload_addr;
   }
   stream_ptr += ROGUE_CR_ISP_ZLOAD_BASE_length;

   POWERVR_PACK (stream_ptr, CR_ISP_STENCIL_LOAD_BASE, value) {
      if (params->zls.present && params->zls.has_stencil) {
         value.addr = params->zls.sload_addr;

         /* The separate stencil base is only enabled when the buffer does
          * not already contain a depth component; packed depth/stencil uses
          * the Z base and preserves the untouched aspect through it.
          */
         value.enable = !params->zls.has_depth;
      }
   }
   stream_ptr += ROGUE_CR_ISP_STENCIL_LOAD_BASE_length;

   for (unsigned mrt = 0; mrt < 8; mrt++) {
      for (unsigned w = 0; w < 3; w++) {
         uint64_t word = params->pbe_reg_words[mrt][w];

         memcpy(stream_ptr, &word, sizeof(word));
         stream_ptr += 2;
      }
   }

   POWERVR_PACK (stream_ptr, CR_TPU_BORDER_COLOUR_TABLE_PDM, value) {
      value.border_colour_table_address = params->border_table_addr;
   }
   stream_ptr += ROGUE_CR_TPU_BORDER_COLOUR_TABLE_PDM_length;

   memcpy(stream_ptr, params->bgnd_words, sizeof(params->bgnd_words));
   stream_ptr += ARRAY_SIZE(params->bgnd_words) * 2;
   memcpy(stream_ptr, params->pr_bgnd_words, sizeof(params->pr_bgnd_words));
   stream_ptr += ARRAY_SIZE(params->pr_bgnd_words) * 2;

   for (unsigned i = 0; i < ROGUE_KMD_STREAM_USC_CLEAR_REGISTER_COUNT; i++) {
      POWERVR_PACK (stream_ptr, CR_USC_CLEAR_REGISTER, value) {
         value.val = 0;
      }
      stream_ptr += ROGUE_CR_USC_CLEAR_REGISTER_length;
   }

   *stream_ptr = params->pixel_ctl;
   stream_ptr += ROGUE_CR_USC_PIXEL_OUTPUT_CTRL_length;

   POWERVR_PACK (stream_ptr, CR_ISP_BGOBJDEPTH, value) {
      /* The register format must match ZLS_STORE_FORMAT; an out-of-range
       * value is undefined behaviour in the ISP.
       */
      const float depth = params->bgobj_depth_present
                             ? (float)params->bgobj_depth
                             : 1.0f;

      switch ((enum ROGUE_CR_ZLS_FORMAT_TYPE)params->zls.zstore_format) {
      case ROGUE_CR_ZLS_FORMAT_TYPE_16BITINT:
         value.value = _mesa_float_to_unorm(depth, 16);
         break;
      case ROGUE_CR_ZLS_FORMAT_TYPE_24BITINT:
         value.value = _mesa_float_to_unorm(depth, 24);
         break;
      default:
         value.value = fui(depth);
         break;
      }
   }
   stream_ptr += ROGUE_CR_ISP_BGOBJDEPTH_length;

   POWERVR_PACK (stream_ptr, CR_ISP_BGOBJVALS, value) {
      value.enablebgtag = params->enable_bg_tag;
      value.mask = true;
      value.stencil = params->bgobj_stencil_present
                         ? params->bgobj_stencil & 0xff
                         : 0xff;
   }
   stream_ptr += ROGUE_CR_ISP_BGOBJVALS_length;

   POWERVR_PACK (stream_ptr, CR_ISP_AA, value) {
      switch (params->samples) {
      case 2:
         value.mode = ROGUE_CR_ISP_AA_MODE_TYPE_AA_2X;
         break;
      case 4:
         value.mode = ROGUE_CR_ISP_AA_MODE_TYPE_AA_4X;
         break;
      default:
         value.mode = ROGUE_CR_ISP_AA_MODE_TYPE_AA_NONE;
         break;
      }
   }
   stream_ptr += ROGUE_CR_ISP_AA_length;

   POWERVR_PACK (stream_ptr, CR_ISP_CTL, value) {
      value.sample_pos = true;
      value.process_empty_tiles = params->process_empty_tiles;
      value.dbias_is_int = params->depth_bias_is_int;
   }
   *stream_ptr |= params->isp_ctl_bits;
   stream_ptr += ROGUE_CR_ISP_CTL_length;

   {
      pdsc_program *pixel_event = pdsc_precomp_pixel_event_variant(NULL, 0);

      POWERVR_PACK (stream_ptr, CR_EVENT_PIXEL_PDS_INFO, value) {
         value.const_size =
            DIV_ROUND_UP(pdsc_program_data_size(pixel_event) /
                            sizeof(uint32_t),
                         ROGUE_CR_EVENT_PIXEL_PDS_INFO_CONST_SIZE_UNIT_SIZE);
         value.temp_stride = 0;
         value.usc_sr_size = DIV_ROUND_UP(2,
                                        ROGUE_CR_EVENT_PIXEL_PDS_INFO_USC_SR_SIZE_UNIT_SIZE);
      }
      stream_ptr += ROGUE_CR_EVENT_PIXEL_PDS_INFO_length;
      ralloc_free(pixel_event);
   }

   POWERVR_PACK (stream_ptr, KMD_STREAM_VIEW_IDX, value) {
      value.idx = 0;
   }
   stream_ptr += ROGUE_KMD_STREAM_VIEW_IDX_length;

   POWERVR_PACK (stream_ptr, CR_EVENT_PIXEL_PDS_DATA, value) {
      value.addr = PVR_DEV_ADDR(params->eot_pds_data_offset);
   }
   stream_ptr += ROGUE_CR_EVENT_PIXEL_PDS_DATA_length;

   /* zls_stride */
   *stream_ptr++ = params->zls.present ? params->zls.zls_stride : 0;
   /* sls_stride */
   *stream_ptr++ = params->zls.has_stencil ? params->zls.sls_stride : 0;

   {
      uint32_t *ext_ptr = (uint32_t *)(dst + 376);
      const bool brn49927 = PVR_HAS_QUIRK(dev_info, 49927);

      POWERVR_PACK (ext_ptr, KMD_STREAM_EXTHDR_FRAG0, header0) {
         header0.has_brn49927 = brn49927;
      }
      ext_ptr += ROGUE_KMD_STREAM_EXTHDR_FRAG0_length;

      if (brn49927) {
         POWERVR_PACK (ext_ptr, CR_TPU, value) {
            value.tag_cem_4k_face_packing = true;
         }
         ext_ptr += ROGUE_CR_TPU_length;
      }
   }

   /* Main stream length excludes the extension header. */
   {
      struct ROGUE_KMD_STREAM_HDR hdr = { ROGUE_KMD_STREAM_HDR_header };

      hdr.length = 376;
      ROGUE_KMD_STREAM_HDR_pack((uint64_t *)stream_len_ptr, &hdr);
   }

   return 384;
}
