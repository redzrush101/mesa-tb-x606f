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

/* Descriptor-bank uploads shared between the draw and compute paths. Each
 * function appends one PDS DMA span per used bank to args and returns false
 * on upload failure or descriptor-program overflow.
 */
bool powervr_emit_desc_set0(struct powervr_batch *batch,
                            struct powervr_variant *variant,
                            mesa_shader_stage stage,
                            bool inline_ubo,
                            struct pdsc_descriptor_arguments *args,
                            unsigned *buffer);

bool powervr_emit_desc_set1(struct powervr_batch *batch,
                            struct powervr_variant *variant,
                            mesa_shader_stage stage,
                            struct pdsc_descriptor_arguments *args,
                            unsigned *buffer);

bool powervr_emit_desc_set3(struct powervr_batch *batch,
                            struct powervr_variant *variant,
                            mesa_shader_stage stage,
                            struct pdsc_descriptor_arguments *args,
                            unsigned *buffer);

bool powervr_emit_texture_state(struct powervr_batch *batch,
                                pco_data *data,
                                mesa_shader_stage stage,
                                struct pdsc_descriptor_arguments *args,
                                unsigned *buffer);

#endif /* POWERVR_DRAW_H */
