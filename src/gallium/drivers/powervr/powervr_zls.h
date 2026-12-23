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

/* The PR and final streams share these bits. A drawn target keeps the full
 * present aspect in both directions: PR persists it, and the next kick must
 * reload it. An undrawn one neither loads nor stores.
 */
static inline void
powervr_zls_plan(struct powervr_zls *zls, bool drawn)
{
   zls->zload = zls->zstore = drawn && zls->has_depth;
   zls->sload = zls->sstore = drawn && zls->has_stencil;
}

#endif /* POWERVR_ZLS_H */
