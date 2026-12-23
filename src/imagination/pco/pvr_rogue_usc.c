/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pvr_rogue_usc.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include "common/pvr_limits.h"
#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_data.h"
#include "util/macros.h"

static void
pvr_rogue_usc_binary_init(pco_shader *shader,
                          struct pvr_rogue_usc_binary *const binary_out)
{
   const pco_data *const data = pco_shader_data(shader);

   *binary_out = (struct pvr_rogue_usc_binary){
      .shader = shader,
      .code = pco_shader_binary_data(shader),
      .code_size_B = pco_shader_binary_size(shader),
      .temps = data->common.temps,
      .entry_offset = data->common.entry_offset,
      .coeffs = data->common.coeffs,
      .shareds = data->common.shareds,
      .dual_phase = data->fs.uses.phase_change,
   };
}

static pco_shader *
pvr_rogue_build_shader_from_lowered_nir(pco_ctx *ctx,
                                        nir_shader *nir,
                                        pco_data *data)
{
   pco_postprocess_nir(ctx, nir, data);

   pco_shader *shader = pco_trans_nir(ctx, nir, data, NULL);
   if (!shader) {
      ralloc_free(nir);
      return NULL;
   }

   ralloc_steal(shader, nir);
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);

   return shader;
}

static pco_shader *
pvr_rogue_build_shader(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_preprocess_nir(ctx, nir, data);

   if (!pco_lower_nir_with_abi(ctx,
                               nir,
                               data,
                               &(const struct pco_lower_nir_opts){
                                  .is_vulkan = false,
                               })) {
      ralloc_free(nir);
      return NULL;
   }

   return pvr_rogue_build_shader_from_lowered_nir(ctx, nir, data);
}

/* End-of-tile program for up to four live PBE emits. Each emit consumes two
 * state words; WOP separates emits and only the last emit frees the pixel.
 */
bool pvr_rogue_uscgen_eot_multi(pco_ctx *ctx,
                               const uint32_t *state_words,
                               unsigned emit_count,
                               struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "eot%u", emit_count);
   nir_intrinsic_instr *last_emit = NULL;
   pco_data data = {
      .fs.uses.olchk_skip = true,
   };
   pco_shader *shader;

   assert(emit_count >= 1 && emit_count <= PVR_MAX_COLOR_ATTACHMENTS);

   for (unsigned u = 0; u < emit_count; u++) {
      if (u > 0)
         nir_wop_pco(&b);

      last_emit = nir_emitpix_pco(&b, nir_imm_int(&b, state_words[2 * u]),
                                  nir_imm_int(&b, state_words[2 * u + 1]));
   }
   nir_intrinsic_set_freep(last_emit, true);

   shader = pvr_rogue_build_shader_from_lowered_nir(ctx, b.shader, &data);
   if (!shader)
      return false;

   pvr_rogue_usc_binary_init(shader, binary_out);
   return true;
}

bool pvr_rogue_uscgen_background_clear(
   pco_ctx *ctx,
   unsigned dwords,
   struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "loadop");
   pco_data data = { 0 };
   pco_shader *shader;
   nir_def *chan;

   assert(dwords >= 1 && dwords <= 4);

   data.fs.output_formats[FRAG_RESULT_DATA0] =
      dwords > 1 ? PIPE_FORMAT_R32G32B32A32_UINT : PIPE_FORMAT_R32_UINT;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){
      .start = 0,
      .count = dwords,
   };

   nir_create_variable_with_location(b.shader,
                                     nir_var_shader_out,
                                     FRAG_RESULT_DATA0,
                                     glsl_uvec_type(dwords));

   chan = nir_load_preamble(&b, dwords, 32, .base = 0);

   nir_store_output(&b,
                    chan,
                    nir_imm_int(&b, 0),
                    .base = 0,
                    .component = 0,
                    .src_type = nir_type_invalid | 32,
                    .write_mask = BITFIELD_MASK(dwords),
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);

   shader = pvr_rogue_build_shader(ctx, b.shader, &data);
   if (!shader)
      return false;

   pvr_rogue_usc_binary_init(shader, binary_out);
   return true;
}

bool pvr_rogue_uscgen_background_load(
   pco_ctx *ctx,
   enum pipe_format format,
   unsigned output_dwords,
   bool msaa,
   struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "loadop");
   pco_data data = { 0 };
   nir_variable *pos;
   nir_def *coords;
   nir_def *tex_state, *smp_state;
   pco_smp_params params = { 0 };
   nir_intrinsic_instr *smp;
   pco_shader *shader;

   data.fs.output_formats[FRAG_RESULT_DATA0] = format;
   data.fs.outputs[FRAG_RESULT_DATA0] = (pco_range){
      .start = 0,
      .count = MAX2(output_dwords, 1),
   };

   nir_create_variable_with_location(b.shader,
                                     nir_var_shader_out,
                                     FRAG_RESULT_DATA0,
                                     glsl_vec4_type());

   /* The x/y fragment position comes from the ISP special registers, so the
    * background program needs no varying coefficients.
    */
   pos = nir_get_variable_with_location(b.shader,
                                        nir_var_shader_in,
                                        VARYING_SLOT_POS,
                                        glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   coords = nir_channels(&b, nir_load_var(&b, pos), 0x3);

   /* Image record (state at 0, metadata at 4) and sampler record (state at
    * 12) as laid out by the texture uniform program.
    */
   tex_state = nir_load_preamble(&b, 4, 32, .base = 0);
   smp_state = nir_load_preamble(&b, 4, 32, .base = 12);

   params = (pco_smp_params){
      .tex_state = tex_state,
      .smp_state = smp_state,
      .dest_type = nir_type_float32,
      .sampler_dim = GLSL_SAMPLER_DIM_2D,
      .nncoords = true,
      .coords = coords,
   };
   /* Multisampled attachments need each covered sample's own stored value.
    * The kick runs at full sample rate, so the sample ID is the current
    * sample and the TPU selects that plane through the lookup word.
    */
   if (msaa)
      params.ms_index = nir_load_sample_id(&b);
   smp = pco_emit_nir_smp(&b, &params);

   nir_store_output(&b,
                    nir_channels(&b, &smp->def, 0xf),
                    nir_imm_int(&b, 0),
                    .base = 0,
                    .component = 0,
                    .src_type = nir_type_float32,
                    .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0,
                    .io_semantics.num_slots = 1);

   nir_jump(&b, nir_jump_return);

   shader = pvr_rogue_build_shader(ctx, b.shader, &data);
   if (!shader)
      return false;

   pvr_rogue_usc_binary_init(shader, binary_out);
   return true;
}

bool pvr_rogue_uscgen_color_clear(
   pco_ctx *ctx,
   const float color[4],
   const struct pvr_clear_rt *rts,
   unsigned rt_count,
   struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "clear");
   pco_data data = { 0 };
   nir_def *value;
   pco_shader *shader;

   assert(rt_count >= 1 && rt_count <= PVR_MAX_COLOR_ATTACHMENTS);

   value = nir_vec4(&b,
                    nir_imm_float(&b, color[0]),
                    nir_imm_float(&b, color[1]),
                    nir_imm_float(&b, color[2]),
                    nir_imm_float(&b, color[3]));

   for (unsigned i = 0; i < rt_count; i++) {
      const enum pipe_format format = rts[i].format;
      const uint32_t dwords = MAX2(rts[i].dwords, 1);

      data.fs.output_formats[FRAG_RESULT_DATA0 + i] = format;
      data.fs.outputs[FRAG_RESULT_DATA0 + i] = (pco_range){
         .start = rts[i].reg,
         .count = dwords,
      };
      data.fs.blend_opts.rt[i] = (nir_lower_blend_rt){
         .format = format,
         .colormask = rts[i].colormask,
         .rgb = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         },
         .alpha = {
            .func = PIPE_BLEND_ADD,
            .src_factor = PIPE_BLENDFACTOR_ONE,
            .dst_factor = PIPE_BLENDFACTOR_ZERO,
         },
      };

      nir_create_variable_with_location(b.shader,
                                        nir_var_shader_out,
                                        FRAG_RESULT_DATA0 + i,
                                        glsl_vec4_type());

      nir_store_output(&b,
                       value,
                       nir_imm_int(&b, 0),
                       .base = 0,
                       .component = 0,
                       .src_type = nir_type_float32,
                       .write_mask = 0xf,
                       .io_semantics.location = FRAG_RESULT_DATA0 + i,
                       .io_semantics.num_slots = 1);
   }

   nir_jump(&b, nir_jump_return);

   shader = pvr_rogue_build_shader(ctx, b.shader, &data);
   if (!shader)
      return false;

   pvr_rogue_usc_binary_init(shader, binary_out);
   return true;
}
