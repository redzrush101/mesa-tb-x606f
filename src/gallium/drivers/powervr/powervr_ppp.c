/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_ppp.h"

#include <assert.h>
#include <stdint.h>

#include "util/macros.h"
#include "util/u_math.h"

#include "pco/pco_data.h"
#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/ppp.h"

#define POWERVR_PACK(dst, cmd, name)                                  \
   for (struct ROGUE_##cmd name = { ROGUE_##cmd##_header },           \
                           *_loop_terminate = &name;                  \
        __builtin_expect(_loop_terminate != NULL, 1);                 \
        ({                                                           \
           ROGUE_##cmd##_pack((dst), &name);                         \
           _loop_terminate = NULL;                                   \
        }))

static uint32_t
powervr_ppp_pack_ispctl(uint32_t *dst,
                        const struct powervr_ppp_params *params)
{
   POWERVR_PACK (dst, TA_STATE_ISPCTL, ispctl) {
      ispctl.upass = 0;
      ispctl.tagwritedisable = params->tagwrite_disable;
      ispctl.two_sided = params->two_sided;
      ispctl.bpres = params->bpres;
      ispctl.dbenable = params->dbenable;
      ispctl.vistest = params->vistest;
      ispctl.visreg = params->visreg;
      ispctl.scenable = true;
   }
   return ROGUE_TA_STATE_ISPCTL_length;
}

uint32_t powervr_ppp_primitive_objtype(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return ROGUE_TA_OBJTYPE_SPRITE_01UV;
   case MESA_PRIM_LINES:
   case MESA_PRIM_LINE_LOOP:
   case MESA_PRIM_LINE_STRIP:
      return ROGUE_TA_OBJTYPE_LINE;
   default:
      return ROGUE_TA_OBJTYPE_TRIANGLE;
   }
}

uint32_t powervr_ppp_fs_passtype(const struct _pco_fs_data *fs)
{
   if (fs->uses.depth_feedback)
      return ROGUE_TA_PASSTYPE_DEPTH_FEEDBACK;
   if (fs->uses.discard)
      return ROGUE_TA_PASSTYPE_PUNCH_THROUGH;
   if (fs->uses.fbfetch)
      return ROGUE_TA_PASSTYPE_TRANSLUCENT;
   return ROGUE_TA_PASSTYPE_OPAQUE;
}

static uint32_t
powervr_ppp_pack_ispa(uint32_t *dst,
                      const struct powervr_ppp_params *params,
                      const struct powervr_ppp_face *face)
{
   POWERVR_PACK (dst, TA_STATE_ISPA, ispa) {
      ispa.objtype = (enum ROGUE_TA_OBJTYPE)params->objtype;
      ispa.passtype = params->fs_passtype;
      ispa.dcmpmode = (enum ROGUE_TA_CMPMODE)params->dcmpmode;
      ispa.dwritedisable = params->dwritedisable;
      /* DFBZTESTENABLE is an up-front test for depth feedback, not the
       * depth-test enable. It can discard shader memory writes or test
       * against the wrong depth. PCO drops the feedback for explicit early
       * tests; otherwise wait for the shader's depth before comparing.
       */
      ispa.dfbztestenable = false;
      ispa.sref = face->sref;
      ispa.pointlinewidth = 15;
   }
   return ROGUE_TA_STATE_ISPA_length;
}

static uint32_t
powervr_ppp_pack_ispb(uint32_t *dst,
                      const struct powervr_ppp_face *face)
{
   POWERVR_PACK (dst, TA_STATE_ISPB, ispb) {
      ispb.scmpmode = (enum ROGUE_TA_CMPMODE)face->scmpmode;
      ispb.sop1 = (enum ROGUE_TA_ISPB_STENCILOP)face->sop1;
      ispb.sop2 = (enum ROGUE_TA_ISPB_STENCILOP)face->sop2;
      ispb.sop3 = (enum ROGUE_TA_ISPB_STENCILOP)face->sop3;
      ispb.swmask = face->swmask;
      ispb.scmpmask = face->scmpmask;
   }
   return ROGUE_TA_STATE_ISPB_length;
}

static uint32_t
powervr_ppp_pack_stream_out(uint32_t *dst, const struct powervr_ppp_stream_out *so)
{
   uint32_t *start = dst;
   POWERVR_PACK (dst, TA_STATE_STREAM_OUT0, so0) {
      so0.stream0_mem_output = so->mem_output;
      so0.stream0_ta_output = so->ta_output;
   }
   dst += ROGUE_TA_STATE_STREAM_OUT0_length;

   if (so->program) {
      POWERVR_PACK (dst, TA_STATE_STREAM_OUT1, so1) {
         so1.sync = so->sync;
         so1.pds_data_size =
            DIV_ROUND_UP(so->pds_data_size,
                         ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE);
         so1.pds_temp_size =
            DIV_ROUND_UP(so->pds_temp_size,
                         ROGUE_TA_STATE_STREAM_OUT1_PDS_TEMP_SIZE_UNIT_SIZE);
      }
      dst += ROGUE_TA_STATE_STREAM_OUT1_length;

      POWERVR_PACK (dst, TA_STATE_STREAM_OUT2, so2) {
         so2.pds_data_addr = PVR_DEV_ADDR(so->pds_data_addr);
      }
      dst += ROGUE_TA_STATE_STREAM_OUT2_length;
   }
   return dst - start;
}

uint32_t powervr_ppp_pack_draw(uint32_t *dst,
                               const struct powervr_ppp_params *params)
{
   uint32_t *start = dst;

   POWERVR_PACK (dst, TA_STATE_HEADER, header) {
      header.view_port_count = 0;
      header.pres_ispctl = true;
      header.pres_ispctl_fa = true;
      header.pres_ispctl_fb = params->pres_ispctl_fb;
      header.pres_ispctl_ba = params->pres_ispctl_ba;
      header.pres_ispctl_bb = params->pres_ispctl_bb;
      header.pres_ispctl_dbsc = true;
      header.pres_pds_state_ptr0 = true;
      header.pres_pds_state_ptr1 = true;
      header.pres_pds_state_ptr2 = false;
      header.pres_pds_state_ptr3 = true;
      header.pres_region_clip = true;
      header.pres_viewport = true;
      header.pres_wclamp = true;
      header.pres_outselects = true;
      header.pres_varying_word0 = true;
      header.pres_varying_word1 = true;
      header.pres_varying_word2 = true;
      header.pres_ppp_ctrl = true;
      header.pres_stream_out_size = true;
      header.pres_stream_out_program = params->so.program;
   }
   dst += ROGUE_TA_STATE_HEADER_length;

   dst += powervr_ppp_pack_ispctl(dst, params);
   dst += powervr_ppp_pack_ispa(dst, params, &params->face[0]);
   if (params->pres_ispctl_fb)
      dst += powervr_ppp_pack_ispb(dst, &params->face[0]);
   if (params->pres_ispctl_ba)
      dst += powervr_ppp_pack_ispa(dst, params, &params->face[1]);
   if (params->pres_ispctl_bb)
      dst += powervr_ppp_pack_ispb(dst, &params->face[1]);

   POWERVR_PACK (dst, TA_STATE_ISPDBSC, ispdbsc) {
      ispdbsc.dbindex = params->dbindex;
      ispdbsc.scindex = params->scindex;
   }
   dst += ROGUE_TA_STATE_ISPDBSC_length;

   POWERVR_PACK (dst, TA_STATE_PDS_SHADERBASE, shaderbase) {
      shaderbase.addr = PVR_DEV_ADDR(params->pds_shader_base);
   }
   dst += ROGUE_TA_STATE_PDS_SHADERBASE_length;

   POWERVR_PACK (dst, TA_STATE_PDS_TEXUNICODEBASE, texbase) {
      texbase.addr = PVR_DEV_ADDR(params->pds_texunicode_base);
   }
   dst += ROGUE_TA_STATE_PDS_TEXUNICODEBASE_length;

   /* Already packed by the caller. */
   *dst++ = params->pds_sizeinfo1;
   *dst++ = params->pds_sizeinfo2;

   POWERVR_PACK (dst, TA_STATE_PDS_VARYINGBASE, varyingbase) {
      varyingbase.addr = PVR_DEV_ADDR(params->pds_varying_base);
   }
   dst += ROGUE_TA_STATE_PDS_VARYINGBASE_length;

   POWERVR_PACK (dst, TA_STATE_PDS_UNIFORMDATABASE, uniformbase) {
      uniformbase.addr = PVR_DEV_ADDR(params->pds_uniform_base);
   }
   dst += ROGUE_TA_STATE_PDS_UNIFORMDATABASE_length;

   POWERVR_PACK (dst, TA_REGION_CLIP0, clip0) {
      clip0.mode = ROGUE_TA_REGION_CLIP_MODE_OUTSIDE;
      clip0.left = params->region_left;
      clip0.right = params->region_right;
   }
   dst += ROGUE_TA_REGION_CLIP0_length;

   POWERVR_PACK (dst, TA_REGION_CLIP1, clip1) {
      clip1.top = params->region_top;
      clip1.bottom = params->region_bottom;
   }
   dst += ROGUE_TA_REGION_CLIP1_length;

   memcpy(dst, params->viewport, sizeof(params->viewport));
   dst += ARRAY_SIZE(params->viewport);

   POWERVR_PACK (dst, TA_WCLAMP, wclamp) {
      wclamp.val = fui(1.0e-13f);
   }
   dst += ROGUE_TA_WCLAMP_length;

   POWERVR_PACK (dst, TA_OUTPUT_SEL, outsel) {
      outsel.rhw_pres = params->fs_uses_w;
      outsel.tsp_unclamped_z_pres = params->fs_uses_z;
      outsel.vtxsize = params->vtxsize;
      outsel.psprite_size_pres = params->has_psiz;
   }
   dst += ROGUE_TA_OUTPUT_SEL_length;

   POWERVR_PACK (dst, TA_STATE_VARYING0, varying0) {
      varying0.f32_linear = params->varying_f32_linear;
      varying0.f32_flat = params->varying_f32_flat;
      varying0.f32_npc = params->varying_f32_npc;
   }
   dst += ROGUE_TA_STATE_VARYING0_length;

   POWERVR_PACK (dst, TA_STATE_VARYING1, varying1) {
      varying1.f16_linear = 0;
      varying1.f16_flat = 0;
      varying1.f16_npc = 0;
   }
   dst += ROGUE_TA_STATE_VARYING1_length;

   POWERVR_PACK (dst, TA_STATE_VARYING2, varying2) {
      varying2.output_clip_planes = 0;
   }
   dst += ROGUE_TA_STATE_VARYING2_length;

   POWERVR_PACK (dst, TA_STATE_PPP_CTRL, ctrl) {
      ctrl.drawclippededges = true;
      ctrl.wclampen = true;
      ctrl.clip_mode = ROGUE_TA_CLIP_MODE_FRONT_REAR;
      ctrl.cullmode = (enum ROGUE_TA_CULLMODE)params->cullmode;
      ctrl.flatshade_vtx = (enum ROGUE_TA_FLATSHADE)params->flatshade_vtx;
   }
   dst += ROGUE_TA_STATE_PPP_CTRL_length;

   dst += powervr_ppp_pack_stream_out(dst, &params->so);
   return dst - start;
}

void
powervr_ppp_pack_xfb_init(uint32_t *dst, const struct powervr_ppp_stream_out *so)
{
   POWERVR_PACK (dst, TA_STATE_HEADER, header) {
      header.pres_stream_out_size = true;
      header.pres_stream_out_program = true;
   }
   uint32_t count = powervr_ppp_pack_stream_out(dst + ROGUE_TA_STATE_HEADER_length,
                                                so);
   assert(count + ROGUE_TA_STATE_HEADER_length == POWERVR_PPP_XFB_INIT_WORDS);
   (void)count;
}

uint32_t powervr_ppp_pack_clear(uint32_t *dst,
                               const struct powervr_ppp_params *params)
{
   uint32_t *start = dst;

   POWERVR_PACK (dst, TA_STATE_HEADER, header) {
      header.pres_stream_out_size = true;
      header.pres_ppp_ctrl = true;
      header.pres_varying_word2 = true;
      header.pres_varying_word1 = true;
      header.pres_varying_word0 = true;
      header.pres_outselects = true;
      header.pres_wclamp = true;
      header.pres_region_clip = true;
      header.pres_pds_state_ptr2 = false;
      header.pres_pds_state_ptr3 = params->has_fs;
      header.pres_pds_state_ptr1 = params->has_fs;
      header.pres_pds_state_ptr0 = params->has_fs;
      header.pres_ispctl_fb = true;
      header.pres_ispctl_fa = true;
      header.pres_ispctl = true;
   }
   dst += ROGUE_TA_STATE_HEADER_length;

   POWERVR_PACK (dst, TA_STATE_ISPCTL, ispctl) {
      ispctl.upass = 0;
      ispctl.tagwritedisable = params->tagwrite_disable;
      ispctl.two_sided = false;
      ispctl.bpres = true;
      ispctl.dbenable = false;
      ispctl.vistest = false;
      ispctl.scenable = false;
   }
   dst += ROGUE_TA_STATE_ISPCTL_length;

   POWERVR_PACK (dst, TA_STATE_ISPA, ispa) {
      ispa.objtype = ROGUE_TA_OBJTYPE_TRIANGLE;
      ispa.passtype = ROGUE_TA_PASSTYPE_TRANSLUCENT;
      ispa.dcmpmode = (enum ROGUE_TA_CMPMODE)params->dcmpmode;
      ispa.dwritedisable = params->dwritedisable;
      ispa.sref = params->sref;
      ispa.pointlinewidth = 15;
   }
   dst += ROGUE_TA_STATE_ISPA_length;

   POWERVR_PACK (dst, TA_STATE_ISPB, ispb) {
      ispb.scmpmode = (enum ROGUE_TA_CMPMODE)params->scmpmode;
      ispb.sop1 = (enum ROGUE_TA_ISPB_STENCILOP)params->sop1;
      ispb.sop2 = (enum ROGUE_TA_ISPB_STENCILOP)params->sop2;
      ispb.sop3 = (enum ROGUE_TA_ISPB_STENCILOP)params->sop3;
      ispb.swmask = params->swmask;
      ispb.scmpmask = params->scmpmask;
   }
   dst += ROGUE_TA_STATE_ISPB_length;

   if (params->has_fs) {
      POWERVR_PACK (dst, TA_STATE_PDS_SHADERBASE, shaderbase) {
         shaderbase.addr = PVR_DEV_ADDR(params->clear_pds_shader_base);
      }
      dst += ROGUE_TA_STATE_PDS_SHADERBASE_length;

      POWERVR_PACK (dst, TA_STATE_PDS_TEXUNICODEBASE, texbase) {
         texbase.addr = PVR_DEV_ADDR(params->clear_pds_texunicode_base);
      }
      dst += ROGUE_TA_STATE_PDS_TEXUNICODEBASE_length;

      *dst++ = params->clear_pds_sizeinfo1;
      *dst++ = params->clear_pds_sizeinfo2;

      POWERVR_PACK (dst, TA_STATE_PDS_VARYINGBASE, varyingbase) {
         varyingbase.addr = PVR_DEV_ADDR(params->clear_pds_varying_base);
      }
      dst += ROGUE_TA_STATE_PDS_VARYINGBASE_length;

      POWERVR_PACK (dst, TA_STATE_PDS_UNIFORMDATABASE, uniformbase) {
         uniformbase.addr = PVR_DEV_ADDR(params->clear_pds_uniform_base);
      }
      dst += ROGUE_TA_STATE_PDS_UNIFORMDATABASE_length;
   }

   POWERVR_PACK (dst, TA_REGION_CLIP0, clip0) {
      clip0.mode = ROGUE_TA_REGION_CLIP_MODE_OUTSIDE;
      clip0.left = 0;
      clip0.right = ROGUE_TA_REGION_CLIP_MAX;
   }
   dst += ROGUE_TA_REGION_CLIP0_length;

   POWERVR_PACK (dst, TA_REGION_CLIP1, clip1) {
      clip1.top = 0;
      clip1.bottom = ROGUE_TA_REGION_CLIP_MAX;
   }
   dst += ROGUE_TA_REGION_CLIP1_length;

   POWERVR_PACK (dst, TA_WCLAMP, wclamp) {
      wclamp.val = fui(1.0e-13f);
   }
   dst += ROGUE_TA_WCLAMP_length;

   POWERVR_PACK (dst, TA_OUTPUT_SEL, outsel) {
      outsel.rhw_pres = true;
      outsel.tsp_unclamped_z_pres = false;
      outsel.vtxsize = 4;
      outsel.psprite_size_pres = false;
   }
   dst += ROGUE_TA_OUTPUT_SEL_length;

   POWERVR_PACK (dst, TA_STATE_VARYING0, varying0) {
      varying0.f32_linear = 0;
      varying0.f32_flat = 0;
      varying0.f32_npc = 0;
   }
   dst += ROGUE_TA_STATE_VARYING0_length;

   POWERVR_PACK (dst, TA_STATE_VARYING1, varying1) {
      varying1.f16_linear = 0;
      varying1.f16_flat = 0;
      varying1.f16_npc = 0;
   }
   dst += ROGUE_TA_STATE_VARYING1_length;

   POWERVR_PACK (dst, TA_STATE_VARYING2, varying2) {
      varying2.output_clip_planes = 0;
   }
   dst += ROGUE_TA_STATE_VARYING2_length;

   POWERVR_PACK (dst, TA_STATE_PPP_CTRL, ctrl) {
      ctrl.drawclippededges = true;
      ctrl.wclampen = true;
      ctrl.clip_mode = ROGUE_TA_CLIP_MODE_FRONT_REAR;
      ctrl.pretransform = true;
      ctrl.cullmode = ROGUE_TA_CULLMODE_NO_CULLING;
      ctrl.flatshade_vtx = ROGUE_TA_FLATSHADE_VTX_VERTEX_0;
   }
   dst += ROGUE_TA_STATE_PPP_CTRL_length;

   POWERVR_PACK (dst, TA_STATE_STREAM_OUT0, so0) {}
   dst += ROGUE_TA_STATE_STREAM_OUT0_length;

   return dst - start;
}

uint32_t powervr_ppp_pack_terminate(uint32_t *dst, uint32_t left,
                                    uint32_t top, uint32_t right, uint32_t bottom)
{
   uint32_t *start = dst;

   POWERVR_PACK (dst, TA_STATE_HEADER, header) {
      header.pres_terminate = true;
   }
   dst += ROGUE_TA_STATE_HEADER_length;

   POWERVR_PACK (dst, TA_STATE_TERMINATE0, term0) {
      term0.clip_right = right;
      term0.clip_top = top;
      term0.clip_bottom = bottom;
   }
   dst += ROGUE_TA_STATE_TERMINATE0_length;

   POWERVR_PACK (dst, TA_STATE_TERMINATE1, term1) {
      term1.render_target = 0;
      term1.clip_left = left;
   }
   dst += ROGUE_TA_STATE_TERMINATE1_length;

   return dst - start;
}

uint32_t powervr_ppp_pack_terminate_pixels(uint32_t *dst, uint32_t minx,
                                           uint32_t miny, uint32_t maxx,
                                           uint32_t maxy)
{
   assert(minx < maxx && miny < maxy);
   /* PPP terminate fields are inclusive 16x16 tile indices: round the
    * starting edge down and the exclusive ending edge up.
    */
   return powervr_ppp_pack_terminate(dst, minx / 16, miny / 16,
                                    (maxx - 1) / 16, (maxy - 1) / 16);
}
