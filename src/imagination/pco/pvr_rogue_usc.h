/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/* Alloc-free USC shader generation shared by the Vulkan and Gallium
 * frontends. The emitted binary is owned by the returned shader object.
 */

#ifndef PVR_ROGUE_USC_H
#define PVR_ROGUE_USC_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_format.h"

typedef struct _pco_ctx pco_ctx;
typedef struct _pco_shader pco_shader;

struct pvr_rogue_usc_binary {
   /* Owner of the binary and metadata. Free with ralloc_free(shader). */
   pco_shader *shader;

   const uint32_t *code;
   unsigned code_size_B;

   unsigned temps;
   unsigned entry_offset;
   unsigned coeffs;
   unsigned shareds;
   bool dual_phase;
};

/* End-of-tile program for emit_count live PBE emits. state_words holds two
 * words per emit. */
bool pvr_rogue_uscgen_eot_multi(pco_ctx *ctx,
                               const uint32_t *state_words,
                               unsigned emit_count,
                               struct pvr_rogue_usc_binary *binary_out);


/* Full-target background clear program. The packed color (dwords registers)
 * is loaded from shared register zero and stored to the output registers.
 */
bool pvr_rogue_uscgen_background_clear(pco_ctx *ctx,
                                      unsigned dwords,
                                      struct pvr_rogue_usc_binary *binary_out);

/* Background load program: samples the current render target using the image
 * record at shared registers 0..3 and the sampler record at 12..15, writing
 * the result to output register zero. Used to seed the tile buffer with the
 * previously stored contents before blending or masked writes.
 */
bool pvr_rogue_uscgen_background_load(pco_ctx *ctx,
                                     enum pipe_format format,
                                     unsigned output_dwords,
                                     bool msaa,
                                     struct pvr_rogue_usc_binary *binary_out);

/* One render target for the explicit clear draw. */
struct pvr_clear_rt {
   enum pipe_format format;
   /* First PIXOUT register and its dword count. */
   uint32_t reg;
   uint32_t dwords;
   uint8_t colormask;
};

/* Constant-color fragment program for an explicit masked clear draw. Applies
 * the requested color mask through the normal blend lowering (replace) for
 * every listed render target.
 */
bool pvr_rogue_uscgen_color_clear(pco_ctx *ctx,
                                 const float color[4],
                                 const struct pvr_clear_rt *rts,
                                 unsigned rt_count,
                                 struct pvr_rogue_usc_binary *binary_out);

#endif /* PVR_ROGUE_USC_H */
