/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_ppp.h"
#include "powervr_pack.h"

#include "util/macros.h"
#include "util/u_math.h"

#include "pco/pco_data.h"
#include "pvr_types.h"

#define __pvr_address_type pvr_dev_addr_t
#define __pvr_get_address(pvr_dev_addr) (pvr_dev_addr).addr
#define __pvr_make_address(addr_u64) PVR_DEV_ADDR(addr_u64)

#include "csbgen/rogue/ppp.h"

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

static ALWAYS_INLINE void
powervr_ppp_pack_ispa(struct powervr_packet_cursor *dst,
                      const struct powervr_ppp_params *params,
                      uint32_t sref, bool clear)
{
   POWERVR_EMIT (dst, TA_STATE_ISPA, ispa) {
      ispa.objtype = clear ? ROGUE_TA_OBJTYPE_TRIANGLE : params->objtype;
      ispa.passtype = clear ? ROGUE_TA_PASSTYPE_TRANSLUCENT : params->fs_passtype;
      ispa.dcmpmode = params->dcmpmode;
      ispa.dwritedisable = params->dwritedisable;
      /* Do not enable the up-front feedback test: it can discard shader
       * writes or compare against the wrong depth before the shader runs.
       */
      ispa.dfbztestenable = false;
      ispa.sref = sref;
      ispa.pointlinewidth = 15;
   }
}

static void
powervr_ppp_pack_ispb(struct powervr_packet_cursor *dst,
                      const struct powervr_ppp_face *face)
{
   POWERVR_EMIT (dst, TA_STATE_ISPB, ispb) {
      ispb.scmpmode = face->scmpmode;
      ispb.sop1 = face->sop1;
      ispb.sop2 = face->sop2;
      ispb.sop3 = face->sop3;
      ispb.swmask = face->swmask;
      ispb.scmpmask = face->scmpmask;
   }
}

static void
powervr_ppp_pack_stream_out(struct powervr_packet_cursor *dst,
                            const struct powervr_ppp_stream_out *so)
{
   POWERVR_EMIT (dst, TA_STATE_STREAM_OUT0, so0) {
      so0.stream0_mem_output = so->mem_output;
      so0.stream0_ta_output = so->ta_output;
   }

   if (so->program) {
      POWERVR_EMIT (dst, TA_STATE_STREAM_OUT1, so1) {
         so1.sync = so->sync;
         so1.pds_data_size =
            DIV_ROUND_UP(so->pds_data_size,
                         ROGUE_TA_STATE_STREAM_OUT1_PDS_DATA_SIZE_UNIT_SIZE);
         so1.pds_temp_size =
            DIV_ROUND_UP(so->pds_temp_size,
                         ROGUE_TA_STATE_STREAM_OUT1_PDS_TEMP_SIZE_UNIT_SIZE);
      }
      POWERVR_EMIT (dst, TA_STATE_STREAM_OUT2, so2) {
         so2.pds_data_addr = PVR_DEV_ADDR(so->pds_data_addr);
      }
   }
}

/* The mode is constant at both call sites: share serialization without
 * introducing per-packet clear/draw branches on the draw path.
 */
static ALWAYS_INLINE uint32_t
powervr_ppp_pack(uint32_t *words, const struct powervr_ppp_params *params,
                  bool clear)
{
   struct powervr_packet_cursor dst = {
      words, words + (clear ? POWERVR_PPP_CLEAR_WORDS : POWERVR_PPP_DRAW_WORDS),
   };
   const bool fb = clear || params->pres_ispctl_fb;
   const bool ba = !clear && params->pres_ispctl_ba;
   const bool bb = !clear && params->pres_ispctl_bb;
   const bool pds = !clear || params->has_fs;

   POWERVR_EMIT (&dst, TA_STATE_HEADER, header) {
      header.pres_ispctl = true;
      header.pres_ispctl_fa = true;
      header.pres_ispctl_fb = fb;
      header.pres_ispctl_ba = ba;
      header.pres_ispctl_bb = bb;
      header.pres_ispctl_dbsc = !clear;
      header.pres_pds_state_ptr0 = pds;
      header.pres_pds_state_ptr1 = pds;
      header.pres_pds_state_ptr3 = pds;
      header.pres_region_clip = true;
      header.pres_viewport = !clear;
      header.pres_wclamp = true;
      header.pres_outselects = true;
      header.pres_varying_word0 = true;
      header.pres_varying_word1 = true;
      header.pres_varying_word2 = true;
      header.pres_ppp_ctrl = true;
      header.pres_stream_out_size = true;
      header.pres_stream_out_program = !clear && params->so.program;
   }

   POWERVR_EMIT (&dst, TA_STATE_ISPCTL, ctl) {
      ctl.tagwritedisable = params->tagwrite_disable;
      ctl.two_sided = !clear && params->two_sided;
      ctl.bpres = clear || params->bpres;
      ctl.dbenable = !clear && params->dbenable;
      ctl.vistest = !clear && params->vistest;
      ctl.visreg = clear ? 0 : params->visreg;
      ctl.scenable = !clear;
   }
   powervr_ppp_pack_ispa(&dst, params, params->face[0].sref, clear);
   if (fb)
      powervr_ppp_pack_ispb(&dst, &params->face[0]);
   if (ba)
      powervr_ppp_pack_ispa(&dst, params, params->face[1].sref, false);
   if (bb)
      powervr_ppp_pack_ispb(&dst, &params->face[1]);

   if (!clear) {
      POWERVR_EMIT (&dst, TA_STATE_ISPDBSC, dbsc) {
         dbsc.dbindex = params->dbindex;
         dbsc.scindex = params->scindex;
      }
   }

   if (pds) {
      POWERVR_EMIT (&dst, TA_STATE_PDS_SHADERBASE, shader) {
         shader.addr = PVR_DEV_ADDR(params->pds_shader_base);
      }
      POWERVR_EMIT (&dst, TA_STATE_PDS_TEXUNICODEBASE, tex) {
         tex.addr = PVR_DEV_ADDR(params->pds_texunicode_base);
      }
      *powervr_packet_take(&dst, 1) = params->pds_sizeinfo1;
      *powervr_packet_take(&dst, 1) = params->pds_sizeinfo2;
      POWERVR_EMIT (&dst, TA_STATE_PDS_VARYINGBASE, varying) {
         varying.addr = PVR_DEV_ADDR(params->pds_varying_base);
      }
      POWERVR_EMIT (&dst, TA_STATE_PDS_UNIFORMDATABASE, uniform) {
         uniform.addr = PVR_DEV_ADDR(params->pds_uniform_base);
      }
   }

   POWERVR_EMIT (&dst, TA_REGION_CLIP0, clip0) {
      clip0.mode = ROGUE_TA_REGION_CLIP_MODE_OUTSIDE;
      clip0.left = clear ? 0 : params->region_left;
      clip0.right = clear ? ROGUE_TA_REGION_CLIP_MAX : params->region_right;
   }
   POWERVR_EMIT (&dst, TA_REGION_CLIP1, clip1) {
      clip1.top = clear ? 0 : params->region_top;
      clip1.bottom = clear ? ROGUE_TA_REGION_CLIP_MAX : params->region_bottom;
   }
   if (!clear)
      powervr_packet_copy(&dst, params->viewport, ARRAY_SIZE(params->viewport));
   POWERVR_EMIT (&dst, TA_WCLAMP, clamp) {
      clamp.val = fui(1.0e-13f);
   }
   POWERVR_EMIT (&dst, TA_OUTPUT_SEL, out) {
      out.rhw_pres = clear || params->fs_uses_w;
      out.tsp_unclamped_z_pres = !clear && params->fs_uses_z;
      out.vtxsize = clear ? 4 : params->vtxsize;
      out.psprite_size_pres = !clear && params->has_psiz;
   }
   POWERVR_EMIT (&dst, TA_STATE_VARYING0, varying) {
      varying.f32_linear = clear ? 0 : params->varying_f32_linear;
      varying.f32_flat = clear ? 0 : params->varying_f32_flat;
      varying.f32_npc = clear ? 0 : params->varying_f32_npc;
   }
   POWERVR_EMIT (&dst, TA_STATE_VARYING1, varying) {}
   POWERVR_EMIT (&dst, TA_STATE_VARYING2, varying) {}
   POWERVR_EMIT (&dst, TA_STATE_PPP_CTRL, ctrl) {
      ctrl.drawclippededges = true;
      ctrl.wclampen = true;
      ctrl.clip_mode = ROGUE_TA_CLIP_MODE_FRONT_REAR;
      ctrl.pretransform = clear;
      ctrl.cullmode = clear ? ROGUE_TA_CULLMODE_NO_CULLING : params->cullmode;
      ctrl.flatshade_vtx = clear ? ROGUE_TA_FLATSHADE_VTX_VERTEX_0 : params->flatshade_vtx;
   }
   if (clear) {
      POWERVR_EMIT (&dst, TA_STATE_STREAM_OUT0, so) {}
   } else {
      powervr_ppp_pack_stream_out(&dst, &params->so);
   }

   return dst.next - words;
}

uint32_t powervr_ppp_pack_draw(uint32_t *dst,
                               const struct powervr_ppp_params *params)
{
   return powervr_ppp_pack(dst, params, false);
}

uint32_t powervr_ppp_pack_clear(uint32_t *dst,
                                const struct powervr_ppp_params *params)
{
   return powervr_ppp_pack(dst, params, true);
}

void
powervr_ppp_pack_xfb_init(uint32_t *words, const struct powervr_ppp_stream_out *so)
{
   struct powervr_packet_cursor dst = { words, words + POWERVR_PPP_XFB_INIT_WORDS };
   POWERVR_EMIT (&dst, TA_STATE_HEADER, header) {
      header.pres_stream_out_size = true;
      header.pres_stream_out_program = true;
   }
   powervr_ppp_pack_stream_out(&dst, so);
   assert(dst.next == dst.end);
}

uint32_t powervr_ppp_pack_terminate(uint32_t *words, uint32_t left,
                                    uint32_t top, uint32_t right, uint32_t bottom)
{
   struct powervr_packet_cursor dst = { words, words + POWERVR_PPP_TERMINATE_WORDS };
   POWERVR_EMIT (&dst, TA_STATE_HEADER, header) {
      header.pres_terminate = true;
   }
   POWERVR_EMIT (&dst, TA_STATE_TERMINATE0, term0) {
      term0.clip_right = right;
      term0.clip_top = top;
      term0.clip_bottom = bottom;
   }
   POWERVR_EMIT (&dst, TA_STATE_TERMINATE1, term1) {
      term1.clip_left = left;
   }
   return dst.next - words;
}

uint32_t powervr_ppp_pack_terminate_pixels(uint32_t *dst, uint32_t minx,
                                           uint32_t miny, uint32_t maxx,
                                           uint32_t maxy)
{
   assert(minx < maxx && miny < maxy);
   /* The end is an inclusive tile index; the caller's pixel edge isn't. */
   return powervr_ppp_pack_terminate(dst, minx / 16, miny / 16,
                                    (maxx - 1) / 16, (maxy - 1) / 16);
}
