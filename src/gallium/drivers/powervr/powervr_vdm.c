/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_vdm.h"
#include "powervr_pack.h"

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

static inline struct powervr_packet_cursor
powervr_vdm_cursor(struct util_dynarray *vdm, unsigned count)
{
   /* The production caller reserves the entire draw or terminate first. */
   uint32_t *words = util_dynarray_grow(vdm, uint32_t, count);
   assert(words);
   return (struct powervr_packet_cursor){ words, words + count };
}

void powervr_vdm_emit_ppp(struct util_dynarray *vdm,
                          pvr_dev_addr_t ppp_addr,
                          uint32_t word_count)
{
   struct powervr_packet_cursor dst = powervr_vdm_cursor(
      vdm, ROGUE_VDMCTRL_PPP_STATE0_length + ROGUE_VDMCTRL_PPP_STATE1_length);
   POWERVR_EMIT (&dst, VDMCTRL_PPP_STATE0, state0) {
      state0.word_count = word_count;
      state0.addrmsb = ppp_addr;
   }
   POWERVR_EMIT (&dst, VDMCTRL_PPP_STATE1, state1) {
      state1.addrlsb = ppp_addr;
   }
}

void powervr_vdm_emit_pds(struct util_dynarray *vdm,
                          uint32_t state0,
                          uint32_t state1,
                          uint32_t state2)
{
   const uint32_t words[] = { state0, state1, state2 };
   util_dynarray_append_array(vdm, uint32_t, words, ARRAY_SIZE(words));
}

void powervr_vdm_emit_vs(struct util_dynarray *vdm,
                         const struct powervr_vdm_vs *vs)
{
   struct powervr_packet_cursor dst = powervr_vdm_cursor(
      vdm, ROGUE_VDMCTRL_VDM_STATE0_length + ROGUE_VDMCTRL_VDM_STATE2_length +
           ROGUE_VDMCTRL_VDM_STATE3_length + ROGUE_VDMCTRL_VDM_STATE4_length +
           ROGUE_VDMCTRL_VDM_STATE5_length +
           vs->cut_index_enable * ROGUE_VDMCTRL_VDM_STATE1_length);
   POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE0, state0) {
      state0.cam_size = vs->cam_size;
      state0.cut_index_present = vs->cut_index_enable;
      state0.cut_index_enable = vs->cut_index_enable;
      state0.vs_data_addr_present = true;
      state0.vs_other_present = true;
      state0.uvs_scratch_size_select = ROGUE_VDMCTRL_UVS_SCRATCH_SIZE_SELECT_FIVE;
      state0.flatshade_control = vs->flatshade_control;
   }
   /* The cut index must precede the VS address/state words. */
   if (vs->cut_index_enable) {
      POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE1, state1) {
         state1.cut_index = vs->cut_index;
      }
   }
   POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE2, state2) {
      state2.vs_pds_data_base_addr = PVR_DEV_ADDR(vs->vs_data_addr);
   }
   POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE3, state3) {
      state3.vs_pds_code_base_addr = PVR_DEV_ADDR(vs->vs_code_addr);
   }
   POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE4, state4) {
      state4.vs_output_size = vs->vtxouts;
   }
   POWERVR_EMIT (&dst, VDMCTRL_VDM_STATE5, state5) {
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
   const bool instanced = index->instance_count > 1;
   const uint32_t offset = index->indexed ? (uint32_t)index->index_bias : index->start;
   struct powervr_packet_cursor dst = powervr_vdm_cursor(
      vdm, ROGUE_VDMCTRL_INDEX_LIST0_length + ROGUE_VDMCTRL_INDEX_LIST2_length +
           index->indexed * ROGUE_VDMCTRL_INDEX_LIST1_length +
           instanced * ROGUE_VDMCTRL_INDEX_LIST3_length +
           (offset != 0) * ROGUE_VDMCTRL_INDEX_LIST4_length);

   POWERVR_EMIT (&dst, VDMCTRL_INDEX_LIST0, list0) {
      list0.primitive_topology = index->topology;
      list0.index_count_present = true;
      list0.index_instance_count_present = instanced;
      list0.index_offset_present = offset != 0;
      if (index->indexed) {
         list0.index_addr_present = true;
         list0.index_size = index->index_u32 ? ROGUE_VDMCTRL_INDEX_SIZE_B32 :
                            index->index_u8 ? ROGUE_VDMCTRL_INDEX_SIZE_B8 :
                                              ROGUE_VDMCTRL_INDEX_SIZE_B16;
         list0.index_base_addrmsb = index->index_addr;
      }
   }
   if (index->indexed) {
      POWERVR_EMIT (&dst, VDMCTRL_INDEX_LIST1, list1) {
         list1.index_base_addrlsb = index->index_addr;
      }
   }
   POWERVR_EMIT (&dst, VDMCTRL_INDEX_LIST2, list2) {
      list2.index_count = index->index_count;
   }
   if (instanced) {
      POWERVR_EMIT (&dst, VDMCTRL_INDEX_LIST3, list3) {
         list3.instance_count = index->instance_count - 1;
      }
   }
   if (offset) {
      POWERVR_EMIT (&dst, VDMCTRL_INDEX_LIST4, list4) {
         list4.index_offset = offset;
      }
   }
}

void powervr_vdm_emit_terminate(struct util_dynarray *vdm)
{
   struct powervr_packet_cursor dst =
      powervr_vdm_cursor(vdm, ROGUE_VDMCTRL_STREAM_TERMINATE_length);
   POWERVR_EMIT (&dst, VDMCTRL_STREAM_TERMINATE, term) {}
}

void powervr_vdm_pack_scissor(uint32_t words[2], uint32_t width, uint32_t height)
{
   powervr_vdm_pack_scissor_box(words, &(struct pipe_scissor_state){
      .maxx = width, .maxy = height,
   });
}

void powervr_vdm_pack_scissor_box(uint32_t words[2],
                                 const struct pipe_scissor_state *box)
{
   struct powervr_packet_cursor dst = { words, words + 2 };
   POWERVR_EMIT (&dst, IPF_SCISSOR_WORD_0, x) {
      x.scw0_xmin = box->minx;
      x.scw0_xmax = box->maxx;
   }
   POWERVR_EMIT (&dst, IPF_SCISSOR_WORD_1, y) {
      y.scw1_ymin = box->miny;
      y.scw1_ymax = box->maxy;
   }
}

uint32_t powervr_vdm_pack_frag_stream(uint8_t *dst,
                                      const struct powervr_frag_params *params,
                                      const struct pvr_device_info *dev_info)
{
   uint32_t *words = (uint32_t *)dst;
   struct powervr_packet_cursor stream = { words, words + POWERVR_FRAG_STREAM_SIZE / 4 };
   uint32_t *header = powervr_packet_take(&stream, ROGUE_KMD_STREAM_HDR_length);

   POWERVR_EMIT (&stream, CR_ISP_SCISSOR_BASE, value) {
      value.addr = params->scissor_addr;
   }
   POWERVR_EMIT (&stream, CR_ISP_DBIAS_BASE, value) {
      value.addr = params->depth_bias_addr;
   }
   POWERVR_EMIT (&stream, CR_ISP_OCLQRY_BASE, value) {
      value.addr = params->oclqry_addr;
   }
   POWERVR_EMIT (&stream, CR_ISP_ZLSCTL, value) {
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
   POWERVR_EMIT (&stream, CR_ISP_ZLOAD_BASE, value) {
      if (params->zls.present && params->zls.has_depth)
         value.addr = params->zls.zload_addr;
   }
   POWERVR_EMIT (&stream, CR_ISP_STENCIL_LOAD_BASE, value) {
      if (params->zls.present && params->zls.has_stencil) {
         value.addr = params->zls.sload_addr;

         /* The separate stencil base is only enabled when the buffer does
          * not already contain a depth component; packed depth/stencil uses
          * the Z base and preserves the untouched aspect through it.
          */
         value.enable = !params->zls.has_depth;
      }
   }

   powervr_packet_copy(&stream, params->pbe_reg_words, sizeof(params->pbe_reg_words) / 4);
   POWERVR_EMIT (&stream, CR_TPU_BORDER_COLOUR_TABLE_PDM, value) {
      value.border_colour_table_address = params->border_table_addr;
   }
   powervr_packet_copy(&stream, params->bgnd_words, sizeof(params->bgnd_words) / 4);
   powervr_packet_copy(&stream, params->pr_bgnd_words, sizeof(params->pr_bgnd_words) / 4);

   for (unsigned i = 0; i < ROGUE_KMD_STREAM_USC_CLEAR_REGISTER_COUNT; i++) {
      POWERVR_EMIT (&stream, CR_USC_CLEAR_REGISTER, value) {}
   }
   *powervr_packet_take(&stream, ROGUE_CR_USC_PIXEL_OUTPUT_CTRL_length) = params->pixel_ctl;

   POWERVR_EMIT (&stream, CR_ISP_BGOBJDEPTH, value) {
      /* The register format must match ZLS_STORE_FORMAT; an out-of-range
       * value is undefined behaviour in the ISP. No producer overrides the
       * background depth, so encode the 1.0 default.
       */
      const float depth = 1.0f;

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
   POWERVR_EMIT (&stream, CR_ISP_BGOBJVALS, value) {
      value.enablebgtag = params->enable_bg_tag;
      value.mask = true;
      /* No producer overrides the background stencil: clear to 0xff. */
      value.stencil = 0xff;
   }
   POWERVR_EMIT (&stream, CR_ISP_AA, value) {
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
   uint32_t *isp_ctl = stream.next;
   POWERVR_EMIT (&stream, CR_ISP_CTL, value) {
      value.sample_pos = true;
      value.process_empty_tiles = params->process_empty_tiles;
      value.dbias_is_int = params->depth_bias_is_int;
   }
   *isp_ctl |= params->isp_ctl_bits;

   {
      pdsc_program *pixel_event = pdsc_precomp_pixel_event_variant(NULL, 0);

      POWERVR_EMIT (&stream, CR_EVENT_PIXEL_PDS_INFO, value) {
         value.const_size =
            DIV_ROUND_UP(pdsc_program_data_size(pixel_event) /
                            sizeof(uint32_t),
                         ROGUE_CR_EVENT_PIXEL_PDS_INFO_CONST_SIZE_UNIT_SIZE);
         value.temp_stride = 0;
         value.usc_sr_size = DIV_ROUND_UP(2,
                                        ROGUE_CR_EVENT_PIXEL_PDS_INFO_USC_SR_SIZE_UNIT_SIZE);
      }
      ralloc_free(pixel_event);
   }

   POWERVR_EMIT (&stream, KMD_STREAM_VIEW_IDX, value) {}
   POWERVR_EMIT (&stream, CR_EVENT_PIXEL_PDS_DATA, value) {
      value.addr = PVR_DEV_ADDR(params->eot_pds_data_offset);
   }
   *powervr_packet_take(&stream, 1) = params->zls.present ? params->zls.zls_stride : 0;
   *powervr_packet_take(&stream, 1) = params->zls.has_stencil ? params->zls.sls_stride : 0;

   const uint32_t main_bytes = (stream.next - words) * sizeof(*words);
   assert(main_bytes == 376);
   const bool brn49927 = PVR_HAS_QUIRK(dev_info, 49927);
   POWERVR_EMIT (&stream, KMD_STREAM_EXTHDR_FRAG0, hdr) {
      hdr.has_brn49927 = brn49927;
   }
   if (brn49927) {
      POWERVR_EMIT (&stream, CR_TPU, value) {
         value.tag_cem_4k_face_packing = true;
      }
   }

   ROGUE_KMD_STREAM_HDR_pack(header, &(struct ROGUE_KMD_STREAM_HDR){ .length = main_bytes });
   /* The KMD receives the full extension reservation on both variants. */
   return POWERVR_FRAG_STREAM_SIZE;
}
