/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_ZLS_H
#define POWERVR_ZLS_H

#include "pipe/p_state.h"

#include "powervr_vdm.h"

struct powervr_zs_usage {
   uint8_t read, write;
};

static inline struct powervr_zs_usage
powervr_zs_draw_usage(const struct pipe_depth_stencil_alpha_state *dsa)
{
   struct powervr_zs_usage usage = { 0 };
   if (!dsa)
      return usage;

   if (dsa->depth_enabled) {
      usage.read |= PIPE_CLEAR_DEPTH;
      if (dsa->depth_writemask)
         usage.write |= PIPE_CLEAR_DEPTH;
   }

   /* A conservative union also covers one-sided state mirrored to the back
    * face and two-sided state after the PPP facing/cull selection.
    */
   for (unsigned i = 0; i < 2; i++) {
      const struct pipe_stencil_state *s = &dsa->stencil[i];
      if (!s->enabled)
         continue;
      usage.read |= PIPE_CLEAR_STENCIL;
      if (s->writemask && (s->fail_op != PIPE_STENCIL_OP_KEEP ||
                           s->zfail_op != PIPE_STENCIL_OP_KEEP ||
                           s->zpass_op != PIPE_STENCIL_OP_KEEP))
         usage.write |= PIPE_CLEAR_STENCIL;
   }
   return usage;
}

/* The PR and final streams share these bits. If an aspect may be written,
 * keep both directions: PR persists it, and the next kick must reload it.
 * If it is only read, the original backing remains valid across each PR.
 */
static inline void
powervr_zls_plan(struct powervr_zls *zls, struct powervr_zs_usage usage,
                 bool drawn, bool eligible)
{
   const unsigned present = (zls->has_depth ? PIPE_CLEAR_DEPTH : 0) |
                            (zls->has_stencil ? PIPE_CLEAR_STENCIL : 0);
   const unsigned load = !drawn ? 0 : eligible ? usage.read | usage.write : present;
   const unsigned store = !drawn ? 0 : eligible ? usage.write : present;

   zls->zload = present & load & PIPE_CLEAR_DEPTH;
   zls->zstore = present & store & PIPE_CLEAR_DEPTH;
   zls->sload = present & load & PIPE_CLEAR_STENCIL;
   zls->sstore = present & store & PIPE_CLEAR_STENCIL;
}

#endif /* POWERVR_ZLS_H */
