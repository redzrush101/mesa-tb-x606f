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

bool pvr_rogue_uscgen_background_load_multi(
   pco_ctx *ctx,
   const struct pvr_rogue_bg_load_rt *rts,
   unsigned count,
   bool msaa,
   struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "loadop");
   pco_data data = { 0 };
   nir_variable *pos;
   nir_def *coords;
   pco_shader *shader;

   if (!count || count > PVR_MAX_COLOR_ATTACHMENTS)
      return false;

   for (unsigned i = 0; i < count; i++) {
      const struct glsl_type *type = util_format_is_pure_sint(rts[i].format)
                                        ? glsl_ivec4_type()
                                     : util_format_is_pure_uint(rts[i].format)
                                        ? glsl_uvec4_type()
                                        : glsl_vec4_type();
      data.fs.output_formats[FRAG_RESULT_DATA0 + i] = rts[i].format;
      data.fs.outputs[FRAG_RESULT_DATA0 + i] = (pco_range){
         .start = rts[i].reg,
         .count = MAX2(rts[i].dwords, 1),
      };
      nir_create_variable_with_location(b.shader,
                                        nir_var_shader_out,
                                        FRAG_RESULT_DATA0 + i,
                                        type);
   }

   /* The x/y fragment position comes from the ISP special registers, so the
    * background program needs no varying coefficients.
    */
   pos = nir_get_variable_with_location(b.shader,
                                        nir_var_shader_in,
                                        VARYING_SLOT_POS,
                                        glsl_vec4_type());
   pos->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   coords = nir_channels(&b, nir_load_var(&b, pos), 0x3);

   for (unsigned i = 0; i < count; i++) {
      /* Image record (state at 0, metadata at 4) and sampler record (state
       * at 12) as laid out by the texture uniform program, one 28-DW record
       * per densely indexed target.
       */
      nir_def *tex_state =
         nir_load_preamble(&b, 4, 32, .base = 28 * i);
      nir_def *smp_state =
         nir_load_preamble(&b, 4, 32, .base = 28 * i + 12);
      const bool is_sint = util_format_is_pure_sint(rts[i].format);
      const bool is_uint = util_format_is_pure_uint(rts[i].format);
      const bool is_int = is_sint || is_uint;
      const nir_alu_type type = is_sint ? nir_type_int32
                              : is_uint ? nir_type_uint32
                                        : nir_type_float32;

      pco_smp_params params = {
         .tex_state = tex_state,
         .smp_state = smp_state,
         .dest_type = type,
         .sampler_dim = GLSL_SAMPLER_DIM_2D,
         .nncoords = true,
         .coords = coords,
      };
      if (rts[i].is_3d) {
         nir_def *z = nir_load_preamble(&b, 1, 32,
                                        .base = 28 * i + 4 +
                                                PCO_IMAGE_META_Z_SLICE);
         params.sampler_dim = GLSL_SAMPLER_DIM_3D;
         params.coords = nir_vec3(&b, nir_channel(&b, coords, 0),
                                  nir_channel(&b, coords, 1), z);
      }
      /* Multisampled attachments need each covered sample's own stored
       * value. The kick runs at full sample rate, so the sample ID is the
       * current sample and the TPU selects that plane through the lookup
       * word.
       */
      if (msaa)
         params.ms_index = nir_load_sample_id(&b);
      nir_intrinsic_instr *smp = pco_emit_nir_smp(&b, &params);

      nir_store_output(&b,
                       nir_channels(&b, &smp->def, 0xf),
                       nir_imm_int(&b, 0),
                       .base = 0,
                       .component = 0,
                       .src_type = is_int ? type : nir_type_float32,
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

bool pvr_rogue_uscgen_background_load(
   pco_ctx *ctx,
   enum pipe_format format,
   unsigned output_dwords,
   bool msaa,
   struct pvr_rogue_usc_binary *const binary_out)
{
   const struct pvr_rogue_bg_load_rt rt = {
      .format = format,
      .reg = 0,
      .dwords = output_dwords,
   };

   return pvr_rogue_uscgen_background_load_multi(ctx, &rt, 1, msaa,
                                                 binary_out);
}

bool pvr_rogue_uscgen_color_clear(
   pco_ctx *ctx,
   const union pipe_color_union *color,
   const struct pvr_clear_rt *rts,
   unsigned rt_count,
   struct pvr_rogue_usc_binary *const binary_out)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "clear");
   pco_data data = { 0 };
   pco_shader *shader;

   assert(rt_count >= 1 && rt_count <= PVR_MAX_COLOR_ATTACHMENTS);

   for (unsigned i = 0; i < rt_count; i++) {
      const enum pipe_format format = rts[i].format;
      const uint32_t dwords = MAX2(rts[i].dwords, 1);
      const bool is_uint = util_format_is_pure_uint(format);
      const bool is_sint = util_format_is_pure_sint(format);
      const nir_alu_type src_type = is_uint ? nir_type_uint32
                                  : is_sint ? nir_type_int32
                                            : nir_type_float32;
      const struct glsl_type *type = is_uint ? glsl_uvec4_type()
                                   : is_sint ? glsl_ivec4_type()
                                             : glsl_vec4_type();
      nir_def *value;

      /* GL integer clear values are integers, not float bitcasts: small
       * values otherwise become subnormals and can be flushed to zero when
       * promoted to double by nir_imm_float(). Clamp before the PFO pack,
       * which inserts the low bits without saturating.
       */
      if (is_uint || is_sint) {
         nir_const_value comps[4] = { 0 };
         for (unsigned c = 0; c < ARRAY_SIZE(comps); c++) {
            unsigned bits = util_format_get_component_bits(
               format, UTIL_FORMAT_COLORSPACE_RGB, c);
            if (!bits)
               continue;

            if (is_uint) {
               comps[c].u32 = MIN2(color->ui[c], BITFIELD_MASK(bits));
            } else {
               int32_t max = BITFIELD_MASK(bits - 1);
               comps[c].i32 = CLAMP(color->i[c], -max - 1, max);
            }
         }
         value = nir_build_imm(&b, 4, 32, comps);
      } else {
         value = nir_imm_vec4(&b, color->f[0], color->f[1],
                             color->f[2], color->f[3]);
      }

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
                                        type);

      nir_store_output(&b,
                       value,
                       nir_imm_int(&b, 0),
                       .base = 0,
                       .component = 0,
                       .src_type = src_type,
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
