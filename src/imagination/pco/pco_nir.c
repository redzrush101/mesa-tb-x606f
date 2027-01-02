/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir.c
 *
 * \brief NIR-specific functions.
 */

#include "nir/nir_builder.h"
#include "nir/nir_lower_blend.h"
#include "nir/nir_xfb_info.h"
#include "pco.h"
#include "pco_internal.h"
#include "pvr_limits.h"
#include "util/os_time.h"

#include <stdio.h>

/* TODO: Spill only if needed rather than requiring on a threshold. */
/** Shared memory spill threshold (0.0f-1.0f). */
#define PCO_SHMEM_THRESHOLD (0.75f)

/** SPIR-V to NIR options. */
static const struct spirv_to_nir_options spirv_options = {
   .environment = NIR_SPIRV_VULKAN,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .phys_ssbo_addr_format = nir_address_format_2x32bit_global,
   .push_const_addr_format = nir_address_format_32bit_offset,
   .shared_addr_format = nir_address_format_32bit_offset,

   .min_ubo_alignment = PVR_UNIFORM_BUFFER_OFFSET_ALIGNMENT,
   .min_ssbo_alignment = PVR_STORAGE_BUFFER_OFFSET_ALIGNMENT,
};

/** NIR options. */
static const nir_shader_compiler_options nir_options = {
   .discard_is_demote = true,
   .has_imad32 = true,
   .float_mul_add32 = nir_float_muladd_support_has_ffma |
                      nir_float_muladd_support_fuse,

   .has_f2i32_rtne = true,
   .has_fused_comp_and_csel = true,
   .has_icsel_eqz32 = true,

   .instance_id_includes_base_index = true,

   .lower_device_index_to_zero = true,

   .lower_fdiv = true,
   .lower_ffract = true,
   .lower_find_lsb = true,
   .lower_fquantize2f16 = true,
   .lower_flrp32 = true,
   .lower_fminmax_signed_zero = true,
   .lower_fmod = true,
   .lower_fpow = true,
   .lower_fsign = true,
   .lower_fsqrt = true,
   .lower_iadd_sat = true,
   .lower_ifind_msb = true,
   .lower_layer_fs_input_to_sysval = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .scalarize_ddx = true,

   .lower_int64_options = ~0U,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,

   .lower_interpolate_at = true,

   .lower_helper_invocation = true,

   .max_unroll_iterations = 16,
   .max_samples = 4,

   .io_options = nir_io_vectorizer_ignores_types,
};

/**
 * \brief Returns the SPIR-V to NIR options.
 *
 * \return The SPIR-V to NIR options.
 */
const struct spirv_to_nir_options *pco_spirv_options(void)
{
   return &spirv_options;
}

/**
 * \brief Returns the NIR options for a PCO compiler
 * context.
 *
 * \return The NIR options.
 */
const nir_shader_compiler_options *pco_nir_options(void)
{
   return &nir_options;
}

/**
 * \brief Returns the GLSL type size.
 *
 * \param[in] type Type.
 * \param[in] bindless Whether the access is bindless.
 * \return The size.
 */
static unsigned glsl_type_size(const struct glsl_type *type, UNUSED bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/**
 * \brief Returns the vectorization with for a given instruction.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return The vectorization width.
 */
static uint8_t vectorize_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type == nir_instr_type_load_const)
      return 1;

   if (instr->type != nir_instr_type_alu)
      return 0;

   /* TODO */
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   default:
      break;
   }

   /* Basic for now. */
   return 2;
}

/**
 * \brief Filter for fragment shader inputs that need to be scalar.
 *
 * \param[in] instr Instruction.
 * \param[in] data User data.
 * \return True if the instruction was found.
 */
static bool frag_in_scalar_filter(const nir_intrinsic_instr *intr,
                                  const void *data)
{
   nir_shader *nir = (nir_shader *)data;

   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input) {
      return false;
   }

   gl_varying_slot location = nir_intrinsic_io_semantics(intr).location;
   if (location == VARYING_SLOT_POS)
      return true;

   nir_variable *var =
      nir_find_variable_with_location(nir, nir_var_shader_in, location);
   assert(var);

   enum glsl_interp_mode interp_mode = var->data.interpolation;

   if (intr->intrinsic == nir_intrinsic_load_interpolated_input) {
      nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
      assert(bary);

      interp_mode = nir_intrinsic_interp_mode(bary);
   }

   if (interp_mode == INTERP_MODE_FLAT)
      return true;

   return false;
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/**
 * \brief Checks whether two varying variables are the same.
 *
 * \param[in] out_var The first varying being compared.
 * \param[in] in_var The second varying being compared.
 * \return True if the varyings match.
 */
static bool varyings_match(nir_variable *out_var, nir_variable *in_var)
{
   return in_var->data.location == out_var->data.location &&
          in_var->data.location_frac == out_var->data.location_frac &&
          in_var->type == out_var->type;
}

/**
 * \brief Gather fragment shader data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_fs_data_pass(struct nir_builder *b,
                                nir_intrinsic_instr *intr,
                                void *cb_data)
{
   pco_data *data = cb_data;

   switch (intr->intrinsic) {
   /* Check whether the shader accesses z/w. */
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      unsigned chans = intr->def.num_components;
      assert(component == 2 || chans == 1);

      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component + chans > 3);
      break;
   }

   case nir_intrinsic_load_fs_coeffs_pco: {
      struct nir_io_semantics io_semantics = nir_intrinsic_io_semantics(intr);
      b->shader->info.inputs_read |= BITFIELD64_BIT(io_semantics.location);

      if (io_semantics.location != VARYING_SLOT_POS)
         return false;

      unsigned component = nir_intrinsic_component(intr);
      data->fs.uses.z |= (component == 2);
      data->fs.uses.w |= (component == 3);
      break;
   }

   case nir_intrinsic_load_blend_const_color_rgba:
   case nir_intrinsic_load_blend_const_color_r_float:
   case nir_intrinsic_load_blend_const_color_g_float:
   case nir_intrinsic_load_blend_const_color_b_float:
   case nir_intrinsic_load_blend_const_color_a_float:
      data->fs.blend_consts_needed |=
         pco_nir_blend_load_to_mask(intr->intrinsic);
      break;

   case nir_intrinsic_load_front_face_op_pco:
      BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
      break;

   default:
      break;
   }

   return false;
}

/**
 * \brief Gathers fragment shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_fs_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir, gather_fs_data_pass, nir_metadata_all, data);

   /* If any inputs use smooth shading, then w is needed. */
   if (!data->fs.uses.w) {
      nir_foreach_shader_in_variable (var, nir) {
         if (var->data.interpolation > INTERP_MODE_SMOOTH)
            continue;

         data->fs.uses.w = true;
         break;
      }
   }

   data->fs.uses.fbfetch = nir->info.fs.uses_fbfetch_output;
   data->fs.uses.fbfetch |= data->fs.meta_present.color_write_enable;

   data->fs.uses.sample_shading |= nir->info.fs.uses_sample_shading;
   data->fs.uses.sample_shading |= data->fs.uses.sample_locations;
}

static bool gather_vs_xfb_data(nir_shader *nir, pco_vs_data *vs_data)
{
   if (nir->info.internal)
      return true;

   nir_gather_xfb_info_from_intrinsics(nir);
   if (!nir->xfb_info)
      return true;

   unsigned xfb_info_size = nir_xfb_info_size(nir->xfb_info->output_count);
   vs_data->xfb_info = rzalloc_size(NULL, xfb_info_size);
   if (!vs_data->xfb_info)
      return false;
   memcpy(vs_data->xfb_info, nir->xfb_info, xfb_info_size);
   return true;
}

/**
 * \brief Gathers vertex shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_vs_data(nir_shader *nir, pco_data *data)
{
   pco_vs_data *vs_data = &data->vs;

   vs_data->clip_count = nir->info.clip_distance_array_size;
   vs_data->cull_count = nir->info.cull_distance_array_size;
}

/**
 * \brief Gathers compute shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_cs_data(nir_shader *nir, pco_data *data)
{
   for (unsigned u = 0; u < ARRAY_SIZE(data->cs.workgroup_size); ++u)
      data->cs.workgroup_size[u] = nir->info.workgroup_size[u];
}

/**
 * \brief Checks whether a NIR intrinsic op is atomic.
 *
 * \param[in] op The NIR intrinsic op.
 * \return True if the intrinsic op is atomic, else false.
 */
/* TODO: what about emulated atomic ops? */
static inline bool intr_op_is_atomic(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
   case nir_intrinsic_global_atomic_pco:
      return true;

   default:
      break;
   }
   return false;
}

static void gather_common_store_data(nir_intrinsic_instr *intr,
                                     pco_common_data *common)
{
   nir_src *offset_src;
   unsigned num_components;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      offset_src = &intr->src[0];
      num_components = intr->def.num_components;
      break;

   default:
      return;
   }

   if (nir_src_is_const(*offset_src) && common->push_consts.used != ~0U) {
      unsigned offset = nir_src_as_uint(*offset_src);
      common->push_consts.used =
         MAX2(common->push_consts.used, offset + num_components);
   } else {
      common->push_consts.used = ~0U;
   }
}

/**
 * \brief Gather common data pass.
 *
 * \param[in] b NIR builder.
 * \param[in] intr NIR intrinsic instruction.
 * \param[in,out] cb_data Callback data.
 * \return True if the shader was modified (always return false).
 */
static bool gather_common_data_pass(UNUSED struct nir_builder *b,
                                    nir_intrinsic_instr *intr,
                                    void *cb_data)
{
   pco_data *data = cb_data;
   data->common.uses.atomics |= intr_op_is_atomic(intr->intrinsic);
   gather_common_store_data(intr, &data->common);

   return false;
}

/**
 * \brief Gathers data common to all shader stages.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static void gather_common_data(nir_shader *nir, pco_data *data)
{
   nir_shader_intrinsics_pass(nir,
                              gather_common_data_pass,
                              nir_metadata_all,
                              data);

   data->common.scratch = nir->scratch_size;
}

/**
 * \brief Gathers shader data.
 *
 * \param[in] nir NIR shader.
 * \param[in,out] data Shader data.
 */
static bool gather_data(nir_shader *nir, pco_data *data)
{
   gather_common_data(nir, data);

   switch (nir->info.stage) {
   case MESA_SHADER_FRAGMENT:
      gather_fs_data(nir, data);
      return true;

   case MESA_SHADER_VERTEX:
      gather_vs_data(nir, data);
      return gather_vs_xfb_data(nir, &data->vs);

   case MESA_SHADER_COMPUTE:
      gather_cs_data(nir, data);
      return true;

   default:
      break;
   }

   UNREACHABLE("");
}

static inline const pco_binding_data *
get_binding(const pco_common_data *common, unsigned desc_set, unsigned binding)
{
   assert(desc_set < ARRAY_SIZE(common->desc_sets));
   const pco_descriptor_set_data *set = &common->desc_sets[desc_set];
   assert(set->bindings && binding < set->binding_count);
   return &set->bindings[binding];
}

static bool should_vectorize_mem_cb(unsigned align_mul,
                                    unsigned align_offset,
                                    unsigned bit_size,
                                    unsigned num_components,
                                    int64_t hole_size,
                                    nir_intrinsic_instr *low,
                                    nir_intrinsic_instr *high,
                                    void *data)
{
   /* Don't bother with derefs, only try to vectorize after we're lowered. */
   switch (low->intrinsic) {
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_ssbo_atomic:

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_ubo:

   case nir_intrinsic_store_global:
   case nir_intrinsic_store_ssbo:
      break;

   default:
      return false;
   }

   if (bit_size > 32 || hole_size > 0)
      return false;

   if (!nir_num_components_valid(num_components))
      return false;

   if (low->intrinsic == nir_intrinsic_load_ubo) {
      const pco_common_data *common = data;
      unsigned desc_set;
      unsigned binding;

      nir_def *desc = low->src[0].ssa;
      if (desc->num_components != 2)
         return false;

      /* Only lane 0 is the packed descriptor; lane 1 can be dynamic. */
      nir_scalar scalar = nir_scalar_resolved(desc, 0);
      if (!nir_scalar_is_const(scalar))
         return false;

      pco_unpack_desc(nir_scalar_as_uint(scalar), &desc_set, &binding);
      const pco_binding_data *ubo = get_binding(common, desc_set, binding);
      /* Widening would bypass inline-bank or per-load bounds. */
      return !ubo->is_inline_ubo && !ubo->ubo_range_checked;
   }

   return true;
}

static void pco_nir_opt(pco_ctx *ctx, nir_shader *nir, pco_data *data,
                        bool algebraic, bool lowered_resources)
{
   bool progress;

   unsigned count = 0;
   do {
      progress = false;

      if (count++ > 1000) {
         printf("WARNING! Infinite opt loop!\n");
         break;
      }

      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_memcpy);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);

      if (!nir->info.var_copies_lowered)
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);

      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, nir_opt_if_optimize_phi_true_false);
      nir_opt_peephole_select_options peep_opts = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peep_opts);

      NIR_PASS(progress, nir, nir_lower_int64);

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_lower_alu);
      NIR_PASS(progress, nir, pco_nir_lower_alu);
      NIR_PASS(progress, nir, nir_lower_pack);

      if (algebraic) {
         NIR_PASS(progress, nir, nir_opt_algebraic);
         NIR_PASS(progress, nir, pco_nir_lower_algebraic);
      }

      NIR_PASS(progress, nir, nir_opt_constant_folding);

      nir_load_store_vectorize_options vectorize_opts = {
         /* Before ABI lowering, UBO source 0 is not a packed descriptor.
          * In Gallium it is the (possibly dynamic) constant-buffer slot.
          */
         .modes = nir_var_mem_ssbo | nir_var_mem_global |
                  (lowered_resources ? nir_var_mem_ubo : 0),
         .callback = should_vectorize_mem_cb,
         .cb_data = &data->common,
      };

      if (data->common.robust_buffer_access)
         vectorize_opts.robust_modes = nir_var_mem_ubo | nir_var_mem_ssbo;

      NIR_PASS(progress, nir, nir_opt_load_store_vectorize, &vectorize_opts);

      NIR_PASS(progress, nir, nir_opt_shrink_stores, false);
      NIR_PASS(progress, nir, nir_opt_shrink_vectors, true);

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_alu_to_scalar, NULL, NULL);
      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static bool check_mem_writes(nir_builder *b,
                             nir_intrinsic_instr *intr,
                             UNUSED void *cb_data)
{
   b->shader->info.writes_memory |= nir_intrinsic_writes_external_memory(intr);
   return false;
}

/**
 * \brief Runs pre-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_preprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   const int64_t start_time = os_time_get();

   bool internal = nir->info.internal;

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      nir_shader_intrinsics_pass(nir, check_mem_writes, nir_metadata_all, NULL);

   if (nir->info.stage == MESA_SHADER_COMPUTE && !internal)
      NIR_PASS(_, nir, pco_nir_compute_instance_check);

   if (internal)
      NIR_PASS(_, nir, nir_lower_returns);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const struct nir_lower_sysvals_to_varyings_options sysvals_to_varyings = {
         .frag_coord = true,
         .point_coord = true,
         .primitive_id = nir->info.stage == MESA_SHADER_FRAGMENT,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysvals_to_varyings);
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }

   NIR_PASS(_, nir, nir_lower_system_values);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_,
               nir,
               nir_lower_compute_system_values,
               &(nir_lower_compute_system_values_options){
                  .lower_cs_local_id_to_index = true,
               });
   }

   NIR_PASS(_, nir, nir_lower_subgroups, &(nir_lower_subgroups_options){
         .subgroup_size = ROGUE_MAX_INSTANCES_PER_TASK,
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_to_scalar = true,
         .lower_vote_feq = true,
         .lower_vote_ieq = true,
         .lower_vote_bool_eq = true,
         .lower_read_first_invocation = true,
         .lower_subgroup_masks = true,
         .lower_relative_shuffle = true,
         .lower_quad_vote = true,
         .lower_elect = true,
         .lower_rotate_to_shuffle = true,
         .lower_rotate_clustered_to_shuffle = true,
         .lower_inverse_ballot = true,
         .lower_boolean_reduce = true,
         .lower_boolean_shuffle = true,
      });

   NIR_PASS(_, nir, pco_nir_lower_subgroups);

   NIR_PASS(_,
            nir,
            nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir),
            nir_var_shader_out | nir_var_shader_in);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_,
            nir,
            nir_split_struct_vars,
            nir_var_function_temp | nir_var_shader_temp);
   NIR_PASS(_,
            nir,
            nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_temp);

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);

   const struct nir_lower_var_copies_options var_copies_options = {
      .loop_array_copy_modes = nir_var_all,
      .early_lowering = true
   };
   NIR_PASS(_, nir, nir_lower_var_copies_with_options, &var_copies_options);
   NIR_PASS(_, nir, nir_opt_deref);
   NIR_PASS(_, nir, nir_opt_dce);

   pco_nir_opt(ctx, nir, data, true, false);

   if (!internal) {
      /* TODO: test with different size_threshold values. */
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_scratch,
               8,
               glsl_get_natural_size_align_bytes,
               glsl_get_word_size_align_bytes);
   }

   NIR_PASS(_,
            nir,
            nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp,
            UINT32_MAX);

   pco_nir_opt(ctx, nir, data, true, false);
   NIR_PASS(_, nir, nir_opt_idiv_const, 32);
   NIR_PASS(_,
            nir,
            nir_lower_idiv,
            &(nir_lower_idiv_options){
               .allow_fp16 = false,
            });

   NIR_PASS(_, nir, nir_scale_fdiv);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 32, true);

   NIR_PASS(_, nir, nir_remove_dead_derefs);
   NIR_PASS(_, nir, nir_opt_undef);
   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_,
            nir,
            nir_remove_dead_variables,
            nir_var_function_temp | nir_var_shader_temp,
            NULL);

   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io_array_vars_to_elements_no_indirects,
            nir->info.stage == MESA_SHADER_VERTEX);

   pco_nir_opt(ctx, nir, data, true, false);

   data->common.compile_times[PCO_PROF_TIME_PREPROCESS_NIR] =
      os_time_get() - start_time;

   if (pco_should_print_nir(nir)) {
      puts("after pco_preprocess_nir:");
      nir_print_shader(nir, stdout);
   }
}

static bool can_remove_var(nir_variable *var, UNUSED void *data)
{
   return !var->data.always_active_io;
}

/**
 * \brief Performs linking optimizations on consecutive NIR shader stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_link_nir(pco_ctx *ctx,
                  nir_shader *producer,
                  nir_shader *consumer,
                  pco_data *producer_data,
                  pco_data *consumer_data)
{
   const int64_t start_time = os_time_get();

   pco_nir_link_multiview(producer, consumer, consumer_data);
   pco_nir_link_clip_cull_vars(producer, consumer);

   nir_lower_io_array_vars_to_elements(producer, consumer);
   nir_validate_shader(producer, "after nir_lower_io_array_vars_to_elements");
   nir_validate_shader(consumer, "after nir_lower_io_array_vars_to_elements");

   NIR_PASS(_, producer, nir_lower_io_vars_to_scalar, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_lower_io_vars_to_scalar, nir_var_shader_in);

   pco_nir_opt(ctx, producer, producer_data, true, false);
   pco_nir_opt(ctx, consumer, consumer_data, true, false);

   if (nir_link_opt_varyings(producer, consumer))
      pco_nir_opt(ctx, consumer, consumer_data, true, false);

   nir_remove_dead_variables_options rdv = {
      .can_remove_var = can_remove_var,
   };

   NIR_PASS(_, producer, nir_remove_dead_variables, nir_var_shader_out, &rdv);
   NIR_PASS(_, consumer, nir_remove_dead_variables, nir_var_shader_in, &rdv);

   bool progress = nir_remove_unused_varyings(producer, consumer);
   nir_compact_varyings(producer, consumer, true);

   if (progress) {
      NIR_PASS(_, producer, nir_lower_global_vars_to_local);
      NIR_PASS(_, consumer, nir_lower_global_vars_to_local);

      NIR_PASS(_,
               producer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);
      NIR_PASS(_,
               consumer,
               nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_in | nir_var_shader_out,
               UINT32_MAX);

      pco_nir_opt(ctx, producer, producer_data, true, false);
      pco_nir_opt(ctx, consumer, consumer_data, true, false);
   }

   NIR_PASS(_, producer, nir_opt_vectorize_io_vars, nir_var_shader_out);
   NIR_PASS(_, producer, nir_opt_combine_stores, nir_var_shader_out);
   NIR_PASS(_, consumer, nir_opt_vectorize_io_vars, nir_var_shader_in);

   const int64_t elapsed_time = os_time_get() - start_time;
   /* Add on the elapsed time, as one shader stage can end up being both a
    * consumer and a producer.
    */
   producer_data->common.compile_times[PCO_PROF_TIME_LINK_NIR] += elapsed_time;
   consumer_data->common.compile_times[PCO_PROF_TIME_LINK_NIR] += elapsed_time;

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

/**
 * \brief Performs reverse linking optimizations on consecutive NIR shader
 * stages.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] producer NIR producer shader.
 * \param[in,out] consumer NIR consumer shader.
 * \param[in,out] producer_data Producer shader data.
 * \param[in,out] consumer_data Consumer shader data.
 */
void pco_rev_link_nir(pco_ctx *ctx,
                      nir_shader *producer,
                      nir_shader *consumer,
                      pco_data *producer_data,
                      pco_data *consumer_data)
{
   const int64_t start_time = os_time_get();

   /* Propagate back/adjust the interpolation qualifiers. */
   nir_foreach_shader_in_variable (in_var, consumer) {
      if (in_var->data.location == VARYING_SLOT_POS ||
          in_var->data.location == VARYING_SLOT_PNTC) {
         in_var->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      } else if (in_var->data.interpolation == INTERP_MODE_NONE) {
         in_var->data.interpolation = INTERP_MODE_SMOOTH;
      }

      nir_foreach_shader_out_variable (out_var, producer) {
         if (!varyings_match(out_var, in_var))
            continue;

         out_var->data.interpolation = in_var->data.interpolation;
         break;
      }
   }

   const int64_t elapsed_time = os_time_get() - start_time;
   /* Add on the elapsed time, as one shader stage can end up being both a
    * producer and a consumer.
    */
   consumer_data->common.compile_times[PCO_PROF_TIME_REV_LINK_NIR] +=
      elapsed_time;
   producer_data->common.compile_times[PCO_PROF_TIME_REV_LINK_NIR] +=
      elapsed_time;

   if (pco_should_print_nir(producer)) {
      puts("producer after pco_rev_link_nir:");
      nir_print_shader(producer, stdout);
   }

   if (pco_should_print_nir(consumer)) {
      puts("consumer after pco_rev_link_nir:");
      nir_print_shader(consumer, stdout);
   }
}

static bool robustness_filter(const nir_intrinsic_instr *intr, const void *data)
{
   const pco_common_data *common = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;

   case nir_intrinsic_load_ubo: {
      nir_scalar scalar = nir_scalar_resolved(intr->src[0].ssa, 0);
      nir_intrinsic_instr *load_desc = nir_scalar_as_intrinsic(scalar);
      assert(load_desc->intrinsic == nir_intrinsic_load_vulkan_descriptor);

      nir_intrinsic_instr *res_idx = nir_src_as_intrinsic(load_desc->src[0]);
      assert(res_idx->intrinsic == nir_intrinsic_vulkan_resource_index);

      unsigned desc_set = nir_intrinsic_desc_set(res_idx);
      unsigned binding = nir_intrinsic_binding(res_idx);

      return !get_binding(common, desc_set, binding)->is_inline_ubo;
   }

   default:
      break;
   }

   return false;
}

/**
 * \brief Returns if shared memory should be spilled according to the threshold.
 *
 * \param[in,out] ctx PCO compiler context.
 * \param[in] shared_size The shared memory size in bytes.
 * \return True if shared memory should be spilled, else false.
 */
static inline bool should_spill_shmem(const pco_ctx *ctx, unsigned shared_size)
{
   if (!shared_size)
      return false;

   const unsigned max_shmem_regs =
      ctx->dev_runtime_info->cdm_max_local_mem_size_regs;
   assert(max_shmem_regs);

   /* Dword -> byte granularity. */
   const unsigned max_shmem = max_shmem_regs << 2u;

   return ((float)shared_size / (float)max_shmem) > PCO_SHMEM_THRESHOLD;
}

static void
nir_remove_non_entrypoints_or_preamble(nir_shader *nir)
{
   nir_foreach_function_safe(func, nir) {
      if (!func->is_entrypoint && !func->is_preamble)
         exec_node_remove(&func->node);
   }
}

/**
 * \brief Lowers a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
void pco_lower_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   pco_lower_nir_with_abi(ctx,
                          nir,
                          data,
                          &(const struct pco_lower_nir_opts){
                             .is_vulkan = true,
                          });
}

void pco_lower_nir_with_tex_fixup_cb(pco_ctx *ctx, nir_shader *nir,
                                    pco_data *data,
                                    pco_skip_tex_fixup_cb skip_fixup,
                                    void *cb_data)
{
   pco_lower_nir_with_abi(ctx,
                          nir,
                          data,
                          &(const struct pco_lower_nir_opts){
                             .is_vulkan = true,
                             .skip_fixup = skip_fixup,
                             .fixup_data = cb_data,
                          });
}

static bool
clamp_gallium_frag_depth(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *cb_data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
      return false;

   /* GLES clamps explicit fragment depth to [0, 1] before the depth
    * comparison as well as the write, independently of the viewport.
    */
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_fsat(b, intr->src[0].ssa));
   return true;
}

static bool is_demote(UNUSED nir_builder *b,
                      nir_intrinsic_instr *intr,
                      UNUSED void *cb_data)
{
   return intr->intrinsic == nir_intrinsic_demote ||
          intr->intrinsic == nir_intrinsic_demote_if;
}

/* The encodings and their precision are only known for this GPU. */
static bool use_f16sop(const pco_ctx *ctx)
{
   return (pco_ctx_perf_options(ctx) & PCO_PERF_F16SOP) &&
          PVR_HAS_FEATURE(ctx->dev_info, usc_f16sop_u8) &&
          pvr_get_packed_bvnc(ctx->dev_info) == PVR_BVNC_PACK(22, 87, 104, 18);
}

/* Run after blend lowering (which can introduce destination reads), but
 * before synthetic sample-mask discards obscure real coverage changes.
 */
static bool can_skip_isp_feedback(nir_shader *nir,
                                  const pco_fs_data *fs,
                                  bool allow_blend)
{
   if (nir->info.writes_memory || nir->info.fs.early_fragment_tests ||
       fs->z_replicate != ~0u || fs->uses.depth_clamp ||
       fs->meta_present.color_write_enable)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_demote:
            case nir_intrinsic_demote_if:
            case nir_intrinsic_demote_samples:
            case nir_intrinsic_terminate:
            case nir_intrinsic_terminate_if:
               return false;
            case nir_intrinsic_load_output:
               /* Blending gets the translucent pass type through
                * uses.fbfetch. On-chip input attachment reads aren't flagged
                * as fb fetch, so they would wrongly become opaque.
                */
               if (!allow_blend ||
                   !nir_intrinsic_io_semantics(intr).fb_fetch_output)
                  return false;
               break;
            case nir_intrinsic_store_output: {
               unsigned loc = nir_intrinsic_io_semantics(intr).location;
               if (loc == FRAG_RESULT_DEPTH || loc == FRAG_RESULT_SAMPLE_MASK)
                  return false;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return true;
}

bool pco_lower_nir_with_abi(pco_ctx *ctx, nir_shader *nir, pco_data *data,
                            const struct pco_lower_nir_opts *opts)
{
   const int64_t start_time = os_time_get();

   bool internal = nir->info.internal;
   bool resources_ok = true;

   if (nir->info.stage == MESA_SHADER_VERTEX && nir->xfb_info)
      pco_nir_link_clip_cull_vars(nir, NULL);

   NIR_PASS(_,
            nir,
            nir_opt_access,
            &(nir_opt_access_options){ .is_vulkan = opts->is_vulkan });

   /* GL has already lowered buffer/shared derefs. The deref-only mode
    * optimization would discard modes for explicit accesses here.
    */
   const bool gallium = !opts->is_vulkan && opts->lower_resources;
   if (!gallium)
      NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);
   NIR_PASS(_, nir, pco_nir_lower_barriers, data, gallium);

   NIR_PASS(_, nir, nir_opt_licm, NULL);

   NIR_PASS(_, nir, nir_lower_memcpy);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

   NIR_PASS(_, nir, pco_nir_prop_access);

   bool progress = false;
   NIR_PASS(progress,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   if (progress)
      NIR_PASS(_, nir, nir_opt_idiv_const, 32);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_global,
            nir_address_format_2x32bit_global);

   nir_move_options move_options = nir_move_load_global | nir_move_load_ubo |
                                   nir_move_load_ssbo | nir_move_load_input |
                                   nir_move_load_frag_coord | nir_move_alu |
                                   nir_move_comparisons | nir_move_copies;

   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   NIR_PASS(_,
            nir,
            nir_lower_vars_to_explicit_types,
            nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_,
            nir,
            nir_lower_explicit_io,
            nir_var_mem_push_const | nir_var_mem_shared,
            nir_address_format_32bit_offset);
   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_mem_push_const | nir_var_mem_shared,
            NULL,
            NULL);

   if (data->common.robust_buffer_access) {
      NIR_PASS(_,
               nir,
               nir_lower_robust_access,
               robustness_filter,
               &data->common);
   }

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       (PCO_DEBUG(GLOBAL_SHMEM) ||
        should_spill_shmem(ctx, nir->info.shared_size))) {
      unsigned usc_slots = PVR_GET_FEATURE_VALUE(ctx->dev_info, usc_slots, 0U);
      NIR_PASS(_, nir, pco_nir_lower_shared_io_to_global, usc_slots);
      data->cs.global_shmem = true;
   }

   const bool preamble_on =
      PCO_DEBUG(PREAMBLE) ||
      (opts->is_vulkan && (pco_ctx_perf_options(ctx) & PCO_PERF_PREAMBLE));
   bool late_ubo = opts->is_vulkan && opts->checked_ubo_layout &&
      !opts->lower_resources && !internal && preamble_on &&
      data->common.null_descriptor && data->common.robust_buffer_access &&
      (nir->info.stage == MESA_SHADER_VERTEX ||
       (nir->info.stage == MESA_SHADER_FRAGMENT && !nir->info.fs.uses_discard));

   if (data->common.null_descriptor) {
      NIR_PASS(_,
               nir,
               pco_nir_lower_null_descriptors,
               late_ubo
                  ? (pco_nir_lower_null_descriptor_all &
                     ~pco_nir_lower_null_descriptor_ubo)
                  : pco_nir_lower_null_descriptor_all);
   }

   if (opts->lower_resources)
      resources_ok = opts->lower_resources(nir, data, opts->resource_data);
   else if (opts->is_vulkan)
      NIR_PASS(_, nir, pco_nir_lower_vk, data);

   NIR_PASS(_, nir, pco_nir_lower_io, data);

   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_,
            nir,
            nir_lower_io,
            nir_var_shader_in | nir_var_shader_out,
            glsl_type_size,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   nir_variable_mode vec_modes = nir->info.stage == MESA_SHADER_FRAGMENT
                                    ? nir_var_shader_out
                                    : nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, vec_modes, NULL, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_vectorize_io, vec_modes, false);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_constant_folding);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal)
      NIR_PASS(_, nir, nir_lower_helper_writes, true);

   /* Internal shaders will be using invalid32 types at this stage. */
   if (!internal)
      NIR_PASS(_, nir, nir_unlower_io_to_vars, true);

   if (nir->info.stage == MESA_SHADER_VERTEX && !internal)
      pco_nir_lower_clip_cull_vars(nir);

   NIR_PASS(_, nir, pco_nir_lower_images, data, ctx);
   NIR_PASS(_, nir, pco_nir_lower_atomics, data);
   NIR_PASS(_,
            nir,
            nir_lower_tex,
            &(nir_lower_tex_options){
               .lower_txd_cube_map = true,
               .lower_tg4_offsets = true,
            });
   NIR_PASS(_, nir, pco_nir_lower_tex, data, ctx, opts->skip_fixup,
            opts->fixup_data);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const bool fs_1x_no_a2c = opts->fs_1x_no_a2c;
      /* Only Vulkan checks the sample mask before setting fs_1x_no_a2c. */
      const bool static_1x = fs_1x_no_a2c && opts->is_vulkan && !internal;
      if (!internal)
         NIR_PASS(_, nir, pco_nir_lower_alpha_to_coverage, fs_1x_no_a2c);

      nir_lower_blend_options blend_opts = data->fs.blend_opts;
      /* Explicit shader fetches predate the destination reads added below. */
      bool explicit_fetch = false;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_output &&
                   nir_intrinsic_io_semantics(intr).fb_fetch_output)
                  explicit_fetch = true;
            }
         }
      }
      const bool f16sop = !internal && use_f16sop(ctx);
      if (f16sop)
         NIR_PASS(_, nir, pco_nir_lower_blend_f16sop, &blend_opts, false);
      NIR_PASS(_, nir, nir_lower_blend, &blend_opts);
      /* The ZERO factor is built as 1.0 - 1.0. Fold it before the preamble pass
       * hoists it, otherwise the multiplications by zero can't be removed.
       */
      NIR_PASS(_, nir, nir_opt_constant_folding);

      nir_opt_peephole_select_options peep_opts = {
         .limit = 0,
         .discard_ok = true,
      };
      NIR_PASS(_, nir, nir_opt_peephole_select, &peep_opts);
      NIR_PASS(_, nir, pco_nir_lower_interpolation, &data->fs);

      data->fs.uses.demote =
         nir_shader_intrinsics_pass(nir, is_demote, nir_metadata_all, NULL);

      /* Without a coverage change, the ISP tag already carries the
       * raster coverage. Keep the shader's own helper/derivative handling;
       * only the synthetic sample check and ISP feedback are unnecessary.
       * Internal shaders still need ISP feedback when they discard, e.g. a
       * fixed-function fragment shader with alpha test lowered into it.
       */
      const bool gallium_blend = gallium && !internal && !explicit_fetch &&
                                 !data->fs.blend_opts.logicop_enable;
      const bool isp_feedback = (!internal || data->fs.uses.demote) &&
         !(fs_1x_no_a2c &&
           can_skip_isp_feedback(nir, &data->fs,
                                 opts->is_vulkan || gallium_blend));
      if (isp_feedback)
         NIR_PASS(_, nir, pco_nir_lower_sample_mask_out, static_1x);
      if (gallium)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, clamp_gallium_frag_depth,
                  nir_metadata_control_flow, NULL);
      NIR_PASS(_, nir, pco_nir_pfo, &data->fs, isp_feedback,
               !opts->fs_no_alpha_to_one);
      if (f16sop)
         NIR_PASS(_, nir, pco_nir_opt_pack_unpack);
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      NIR_PASS(_, nir, pco_nir_lower_fs_intrinsics, static_1x);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* If needed, duplicate the point size for xfb prior to it being clamped.
       */
      NIR_PASS(_, nir, pco_nir_point_size_xfb);

      NIR_PASS(_,
               nir,
               nir_lower_point_size,
               PVR_POINT_SIZE_RANGE_MIN,
               PVR_POINT_SIZE_RANGE_MAX);

      /* Mesa's fixed-function vertex shader is marked internal, but may
       * draw points without an explicit size. Supply the Gallium default
       * just as for an application vertex shader; leave Vulkan's internal
       * shader layouts alone.
       */
      if (!internal || gallium)
         NIR_PASS(_, nir, pco_nir_point_size);

      NIR_PASS(_, nir, pco_nir_pvi, &data->vs);
      NIR_PASS(_, nir, pco_nir_lower_vs_intrinsics);
   }

   if (late_ubo && nir->info.stage == MESA_SHADER_FRAGMENT &&
       (data->fs.uses.demote || nir->info.fs.uses_discard)) {
      NIR_PASS(_, nir, pco_nir_lower_null_descriptors,
               pco_nir_lower_null_descriptor_ubo);
      late_ubo = false;
   }

   /* The early reassociating preamble path is Vulkan-only; Gallium enables
    * its graphics preambles later, after resource lowering, and rejects
    * preamble artifacts in its linked disk cache.
    */
   if (!nir->info.internal && preamble_on && !gallium) {
      NIR_PASS(_, nir, nir_opt_reassociate, nir_reassociate_scalar_math |
                                            nir_reassociate_cse_heuristic);

      NIR_PASS(_, nir, pco_nir_opt_preamble, data,
               late_ubo ? PCO_PREAMBLE_CHECKED_UBO : PCO_PREAMBLE_VULKAN);
      NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
      /* Perform the same guard in the implementation that will execute each
       * load/size; never transport a precomputed value across it. Not
       * conditional on extraction progress. */
      if (late_ubo)
         NIR_PASS(_, nir, pco_nir_lower_null_descriptors,
                  pco_nir_lower_null_descriptor_ubo);
   }

   if (data->common.uses.usclib) {
      assert(ctx->usclib);

      nir_link_shader_functions(nir, ctx->usclib);
      NIR_PASS(_, nir, nir_inline_functions);
      nir_remove_non_entrypoints_or_preamble(nir);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_remove_dead_derefs);
      NIR_PASS(_,
               nir,
               nir_remove_dead_variables,
               nir_var_function_temp | nir_var_shader_temp,
               NULL);
      NIR_PASS(_,
               nir,
               nir_lower_vars_to_explicit_types,
               nir_var_shader_temp | nir_var_function_temp,
               glsl_get_cl_type_size_align);

      NIR_PASS(_, nir, nir_opt_idiv_const, 32);
      NIR_PASS(_,
               nir,
               nir_lower_idiv,
               &(nir_lower_idiv_options){
                  .allow_fp16 = false,
               });
   }

   NIR_PASS(_,
            nir,
            nir_lower_io_to_scalar,
            nir_var_shader_in | nir_var_shader_out,
            NULL,
            NULL);

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dead_write_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   pco_nir_opt(ctx, nir, data, true, resources_ok);

   /* Graphics descriptor kicks precede vertex fetch and raster coverage.
    * Draw parameters, sample inputs and coverage stay in the entrypoint.
    */
   if (gallium && !opts->disable_preamble && !nir->info.internal &&
       (nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_FRAGMENT) && resources_ok &&
       nir->info.num_ubos &&
       !nir->info.num_ssbos && !nir->info.num_abos &&
       !nir->info.num_images && !nir->info.writes_memory &&
       !nir->scratch_size && !data->common.scratch &&
       !data->common.native_image_mask) {
      NIR_PASS(_, nir, pco_nir_opt_preamble, data, PCO_PREAMBLE_GALLIUM);
      NIR_PASS(_, nir, pco_nir_lower_preamble_to_scalar);
   }

   /* Allow holes for FS inputs so a dropped middle component (e.g. after
    * folding a ZERO blend factor) does not split one DITRP span into two
    * fenced iterations. POS and flat inputs are re-scalarized immediately below.
    */
   NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in,
            nir->info.stage == MESA_SHADER_FRAGMENT);

   /* Special case for frag coords:
    * - x,y come from (non-consecutive) special regs - always scalar.
    * - z,w are iterated and driver will make sure they're consecutive.
    *   - TODO: keep scalar for now, but add pass to vectorize.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_,
               nir,
               nir_lower_io_to_scalar,
               nir_var_shader_in,
               frag_in_scalar_filter,
               nir);
   }

   pco_nir_opt(ctx, nir, data, true, resources_ok);

   data->common.compile_times[PCO_PROF_TIME_LOWER_NIR] =
      os_time_get() - start_time;

   if (pco_should_print_nir(nir)) {
      puts("after pco_lower_nir:");
      nir_print_shader(nir, stdout);
   }

   return resources_ok;
}

static bool
lower_phi_with_undefs(nir_builder *b, nir_phi_instr *phi, UNUSED void *cb_data)
{
   /* An if-merge phi with at least one defined source has every definition
    * strictly before the merge block in linear order, so nir_convert_from_ssa
    * can omit the undef predecessor copy without breaking PCO's linear live
    * ranges (unlike loop-header or all-undef phis).
    */
   nir_cf_node *prev = nir_cf_node_prev(&phi->instr.block->cf_node);
   if (prev && prev->type == nir_cf_node_if) {
      bool has_def = false;
      nir_foreach_phi_src (phi_src, phi) {
         if (!nir_src_is_undef(phi_src->src)) {
            has_def = true;
            break;
         }
      }
      if (has_def)
         return false;
   }

   bool progress = false;
   nir_foreach_phi_src (phi_src, phi) {
      if (nir_src_is_undef(phi_src->src)) {
         b->cursor = nir_after_block(phi_src->pred);
         nir_src_rewrite(&phi_src->src,
                         nir_imm_intN_t(b, 0, phi_src->src.ssa->bit_size));
         progress = true;
      }
   }

   return progress;
}

/**
 * \brief Runs post-processing passes on a NIR shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] nir NIR shader.
 * \param[in,out] data Shader data.
 */
bool pco_postprocess_nir(pco_ctx *ctx, nir_shader *nir, pco_data *data)
{
   const int64_t start_time = os_time_get();

   bool internal = nir->info.internal;

   /* Before sinking, which would move the discard condition down. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT && !internal &&
       data->fs.uses.demote) {
      NIR_PASS(_, nir, pco_nir_opt_discard_exit, &data->fs);
   }

   nir_move_options move_options = nir_move_const_undef | nir_move_copies |
                                   nir_move_comparisons | nir_move_alu;
   NIR_PASS(_, nir, nir_opt_sink, move_options);
   NIR_PASS(_, nir, nir_opt_move, move_options);

   bool progress;
   do {
      progress = false;

      NIR_PASS(_, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, pco_nir_lower_algebraic_late);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
      NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   } while (progress);

   NIR_PASS(_, nir, nir_opt_uadd_carry, 32);

   pco_nir_opt(ctx, nir, data, false, true);

   NIR_PASS(_, nir, nir_lower_all_phis_to_scalar);

   /* Temporary: lower phi undefs to zero because at this stage we don't want to
    * lower *all* undefs to zero, but still want to avoid undefined behaviour...
    */
   nir_shader_phi_pass(nir,
                       lower_phi_with_undefs,
                       nir_metadata_control_flow,
                       NULL);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_move_vec_src_uses_to_dest, false);
   NIR_PASS(_, nir, nir_opt_dce);

   progress = false;
   NIR_PASS(progress, nir, nir_opt_rematerialize_compares);
   if (progress)
      NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_trivialize_registers);

   /* Re-index everything. */
   nir_foreach_function_with_impl (_, impl, nir) {
      nir_index_blocks(impl);
      nir_index_instrs(impl);
      nir_index_ssa_defs(impl);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (!gather_data(nir, data))
      return false;

   data->common.compile_times[PCO_PROF_TIME_POSTPROCESS_NIR] =
      os_time_get() - start_time;

   if (pco_should_print_nir(nir)) {
      puts("after pco_postprocess_nir:");
      nir_print_shader(nir, stdout);
   }
   return true;
}
