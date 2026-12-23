/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_STATE_H
#define POWERVR_STATE_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

struct pipe_context;

struct powervr_blend_state {
   struct pipe_blend_state base;
};

struct powervr_dsa_state {
   struct pipe_depth_stencil_alpha_state base;
};

struct powervr_rasterizer_state {
   struct pipe_rasterizer_state base;
};

struct powervr_vertex_elements_state {
   unsigned count;
   struct pipe_vertex_element elements[PIPE_MAX_ATTRIBS];
};

void powervr_state_init(struct pipe_context *pctx);

#endif /* POWERVR_STATE_H */
