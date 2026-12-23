/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_DRAW_H
#define POWERVR_DRAW_H

#include <stdbool.h>
#include <stdint.h>

#include "compiler/shader_enums.h"

struct pdsc_descriptor_arguments;
struct pipe_context;
struct powervr_batch;
struct powervr_framebuffer_state;
struct powervr_variant;
typedef struct _pco_data pco_data;

void powervr_draw_init(struct pipe_context *pctx);

bool powervr_draw_disables_pixel_merge(const struct powervr_variant *variant,
                                       const struct powervr_framebuffer_state *fb);

/* Appends the stage's bank DMA spans; on failure discard the arguments. */
bool powervr_emit_stage_banks(struct powervr_batch *batch, const pco_data *data,
                              mesa_shader_stage stage, bool inline_ubo,
                              struct pdsc_descriptor_arguments *args,
                              unsigned *buffer);

#endif /* POWERVR_DRAW_H */
