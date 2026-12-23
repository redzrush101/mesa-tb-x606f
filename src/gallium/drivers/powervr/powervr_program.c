/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "compiler/glsl_types.h"
#include "pipe/p_defines.h"
#include "compiler/shader_enums.h"
#include "nir/nir.h"
#include "pco/pco.h"
#include "pco/pco_data.h"
#include "util/bitscan.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_math.h"

#include "common/pvr_iface.h"
#include "common/pvr_limits.h"
#include "hwdef/rogue_hw_defs.h"
#include "hwdef/rogue_hw_utils.h"

#include "powervr_context.h"
#include "powervr_disk_cache.h"
#include "powervr_format.h"
#include "powervr_nir.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_shader.h"

#define ROGUE_USC_COEFFICIENT_SET_SIZE 4

static void
powervr_alloc_val(pco_range *list, unsigned *counter, unsigned location,
                  unsigned dwords)
{
   list[location] = (pco_range){
      .start = *counter,
      .count = dwords,
   };
   *counter += dwords;
}

static void
powervr_allocate_var(pco_range *list, unsigned *counter,
                     nir_variable *var, unsigned dwords_each)
{
   unsigned slots = glsl_count_dword_slots(var->type, false);

   list[var->data.location] = (pco_range){
      .start = *counter,
      .count = slots * dwords_each,
   };
   *counter += slots * dwords_each;
}

static void
powervr_try_allocate_var(pco_range *list, unsigned *counter, nir_shader *nir,
                         uint64_t bitset, nir_variable_mode mode,
                         int location, unsigned dwords_each)
{
   if (!(bitset & BITFIELD64_BIT(location)))
      return;

   nir_variable *var = nir_find_variable_with_location(nir, mode, location);
   assert(var);

   powervr_allocate_var(list, counter, var, dwords_each);
}

static void
powervr_setup_vs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_VERTEX_ID,     SYSTEM_VALUE_INSTANCE_ID,
      SYSTEM_VALUE_BASE_INSTANCE, SYSTEM_VALUE_BASE_VERTEX,
      SYSTEM_VALUE_DRAW_ID,      SYSTEM_VALUE_VIEW_INDEX,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;

         assert(dwords > 0);
         powervr_alloc_val(data->common.sys_vals,
                           &data->common.vtxins,
                           sys_vals[u],
                           dwords);
         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }
}

static void
powervr_setup_vs_attribs(pco_data *data, nir_shader *nir)
{
   nir_foreach_shader_in_variable (var, nir)
      powervr_allocate_var(data->vs.attribs, &data->common.vtxins, var, 1);
}

static void
powervr_setup_vs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.outputs_written &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   /* Position is always first. */
   powervr_try_allocate_var(data->vs.varyings,
                            &data->vs.vtxouts,
                            nir,
                            nir->info.outputs_written,
                            nir_var_shader_out,
                            VARYING_SLOT_POS,
                            1);

   nir_foreach_variable_with_modes (var, nir, nir_var_shader_out) {
      if (var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location >= VARYING_SLOT_VAR0 + MAX_VARYING)
         continue;

      unsigned components = glsl_get_components(var->type);

      switch (var->data.interpolation) {
      case INTERP_MODE_NONE:
         var->data.interpolation = INTERP_MODE_SMOOTH;
         FALLTHROUGH;

      case INTERP_MODE_SMOOTH:
         data->vs.f32_smooth += components;
         break;

      case INTERP_MODE_FLAT:
         data->vs.f32_flat += components;
         break;

      case INTERP_MODE_NOPERSPECTIVE:
         data->vs.f32_npc += components;
         break;

      default:
         UNREACHABLE("");
      }
   }

   /* Allocate smooth, non-perspective and flat varyings in a stable order. */
   for (enum glsl_interp_mode interp = INTERP_MODE_SMOOTH;
        interp <= INTERP_MODE_NOPERSPECTIVE; ++interp) {
      uint64_t mask = vars_mask;

      while (mask) {
         int location = u_bit_scan64(&mask);
         unsigned accum = 0;
         bool match = true;

         nir_foreach_variable_with_modes (var, nir, nir_var_shader_out) {
            if (var->data.location != location)
               continue;

            if (var->data.interpolation != interp) {
               match = false;
               break;
            }

            accum += glsl_count_dword_slots(var->type, false);
         }

         if (match && accum)
            powervr_alloc_val(data->vs.varyings,
                              &data->vs.vtxouts,
                              location,
                              accum);
      }
   }

   const gl_varying_slot last_slots[] = {
      VARYING_SLOT_PSIZ,       VARYING_SLOT_VIEWPORT,   VARYING_SLOT_LAYER,
      VARYING_SLOT_CLIP_DIST0, VARYING_SLOT_CLIP_DIST1,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(last_slots); ++u) {
      powervr_try_allocate_var(data->vs.varyings,
                               &data->vs.vtxouts,
                               nir,
                               nir->info.outputs_written,
                               nir_var_shader_out,
                               last_slots[u],
                               1);
   }
}

static void
powervr_setup_fs_varyings(pco_data *data, nir_shader *nir)
{
   uint64_t vars_mask = nir->info.inputs_read &
                        BITFIELD64_RANGE(VARYING_SLOT_VAR0, MAX_VARYING);

   assert(!data->common.coeffs);

   unsigned zw_count = !!data->fs.uses.z + !!data->fs.uses.w;
   powervr_alloc_val(data->fs.varyings,
                     &data->common.coeffs,
                     VARYING_SLOT_POS,
                     zw_count * ROGUE_USC_COEFFICIENT_SET_SIZE);

   nir_variable *pntc = nir_find_variable_with_location(nir,
                                                       nir_var_shader_in,
                                                       VARYING_SLOT_PNTC);
   if (pntc) {
      powervr_allocate_var(data->fs.varyings,
                           &data->common.coeffs,
                           pntc,
                           ROGUE_USC_COEFFICIENT_SET_SIZE);
      data->fs.uses.pntc = true;
   }

   while (vars_mask) {
      int location = u_bit_scan64(&vars_mask);
      unsigned accum = 0;

      nir_foreach_variable_with_modes (var, nir, nir_var_shader_in) {
         if (var->data.location != location)
            continue;

         accum += glsl_count_dword_slots(var->type, false);
      }

      if (accum)
         powervr_alloc_val(data->fs.varyings,
                           &data->common.coeffs,
                           location,
                           accum * ROGUE_USC_COEFFICIENT_SET_SIZE);
   }
}

static void
powervr_setup_fs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_FRONT_FACE,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); ++u) {
      if (BITSET_TEST(system_values_read, sys_vals[u])) {
         nir_intrinsic_op op = nir_intrinsic_from_system_value(sys_vals[u]);
         unsigned dwords = nir_intrinsic_infos[op].dest_components;

         assert(dwords > 0);
         powervr_alloc_val(data->common.sys_vals,
                           &data->common.shareds,
                           sys_vals[u],
                           dwords);
         BITSET_CLEAR(system_values_read, sys_vals[u]);
      }
   }

   data->fs.meta = (pco_range){
      .start = data->common.shareds++,
      .count = 1,
   };

   if (data->fs.uses.sample_locations) {
      data->fs.sample_locations = (pco_range){
         .start = data->common.shareds,
         .count = 2, /* 2x and 4x, contiguous with meta for one DMA */
      };
      data->common.shareds += 2;
   }
}

/* Highest dword end reached by a constant inline-UBO access in the final NIR.
 * The state tracker's buffer size should already cover it, but a vec3 tail or
 * a mis-sized default block must not make PCO index past the allocated bank.
 */
static unsigned
powervr_max_cb0_dword(nir_shader *nir)
{
   unsigned max = 0;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if (intr->intrinsic != nir_intrinsic_load_ubo ||
                !nir_src_is_const(intr->src[1]))
               continue;

            /* Set 0, binding 0 has packed descriptor zero. Offsets in
             * other buffers are unrelated to the inline constant bank.
             */
            if (!nir_src_is_const(intr->src[0]) ||
                nir_src_comp_as_uint(intr->src[0], 0) != 0)
               continue;

            const unsigned end =
               ((uint64_t)nir_src_as_uint(intr->src[1]) +
                intr->num_components * (intr->def.bit_size / 8) + 3) / 4;

            max = MAX2(max, end);
         }
      }
   }

   return max;
}

static void
powervr_setup_descriptors(pco_data *data,
                          nir_shader *nir,
                          const struct powervr_variant_key *key,
                          mesa_shader_stage stage,
                          const struct powervr_lower_data *lower)
{
   bool has_ubo;
   bool inline_ubo;
   unsigned size;

   switch (stage) {
   case MESA_SHADER_VERTEX:
      has_ubo = key->vs_has_ubo;
      inline_ubo = key->vs_ubo_inline;
      size = key->vs_ubo_size;
      break;
   case MESA_SHADER_FRAGMENT:
      has_ubo = key->fs_has_ubo;
      inline_ubo = key->fs_ubo_inline;
      size = key->fs_ubo_size;
      break;
   case MESA_SHADER_COMPUTE:
      has_ubo = key->cs_has_ubo;
      inline_ubo = key->cs_ubo_inline;
      size = key->cs_ubo_size;
      break;
   default:
      UNREACHABLE("unsupported shader stage");
   }

   /* Set 0 layout is fixed: binding 0 is the ordinary default-uniform UBO
    * (inline data or one 4-dword address record) and binding 1 is the
    * contiguous bank of 12 explicit UBO records at a 4-dword stride. One PDS
    * DMA uploads the whole set range. bindings[i] i+1 maps to GL constant
    * buffer slot i+1, i.e. explicit block ordinal i.
    */
   {
      pco_descriptor_set_data *set = &data->common.desc_sets[0];

      if (set->used) {
         data->common.shareds = ALIGN_POT(data->common.shareds, 4);

         const unsigned base = data->common.shareds;
         unsigned count = 0;

         if (set->bindings[0].used && has_ubo) {
            unsigned inline_dwords = MAX2(DIV_ROUND_UP(size, 4), 1);
            /* A vec3 (or the last element of an array) can be read across
             * its declared size: cover every constant access and pad with a
             * zeroed vec4 so the shader never addresses past the range.
             */
            unsigned n = inline_ubo
                            ? MAX2(MAX2(inline_dwords, powervr_max_cb0_dword(nir)),
                                   POWERVR_UBO_INLINE_MIN_DWORDS) + 4
                            : 4;

            set->bindings[0].range = (pco_range){
               .start = base,
               .count = n,
               .stride = inline_ubo ? 0 : 4,
            };
            count += n;
         }

         if (set->bindings[1].used) {
            set->bindings[1].range = (pco_range){
               .start = base + count,
               .count = POWERVR_EXPLICIT_UBO_COUNT * 4,
               .stride = 4,
            };
            count += POWERVR_EXPLICIT_UBO_COUNT * 4;
         }

         set->range = (pco_range){
            .start = base,
            .count = count,
         };
         data->common.shareds += count;
      }
   }

   /* Descriptor set 2: [0, N) are image records and [N, 2N) sampler records.
    * Only the contiguous prefix that is reachable through the highest used
    * slot of each bank is allocated.
    */
   {
      pco_descriptor_set_data *set = &data->common.desc_sets[2];

      if (set->used) {
         unsigned icnt = 0, scnt = 0;

         for (unsigned i = 0; i < POWERVR_MAX_TEXTURE_UNITS; i++) {
            if (set->bindings[i].used)
               icnt = i + 1;
            if (set->bindings[POWERVR_MAX_TEXTURE_UNITS + i].used)
               scnt = i + 1;
         }

         data->common.shareds = ALIGN_POT(data->common.shareds, 4);

         const unsigned base = data->common.shareds;

         for (unsigned i = 0; i < icnt; i++) {
            if (!set->bindings[i].used)
               continue;
            set->bindings[i].range = (pco_range){
               .start = base + 12 * i,
               .count = 12,
               .stride = 12,
            };
         }

         for (unsigned j = 0; j < scnt; j++) {
            if (!set->bindings[POWERVR_MAX_TEXTURE_UNITS + j].used)
               continue;
            set->bindings[POWERVR_MAX_TEXTURE_UNITS + j].range = (pco_range){
               .start = base + 12 * icnt + 16 * j,
               .count = 16,
               .stride = 16,
            };
         }

         set->range = (pco_range){
            .start = base,
            .count = 12 * icnt + 16 * scnt,
         };

         data->common.shareds += set->range.count;
      }
   }

   /* Descriptor set 1: SSBO and atomic-counter records, four dwords each.
    * One binding is indexed by the Gallium shader-buffer slot.
    */
   {
      pco_descriptor_set_data *set = &data->common.desc_sets[1];

      if (set->used) {
         unsigned n = 0;

         for (unsigned i = 0; i < lower->ssbo_binding_count; i++) {
            if (lower->ssbo_used_mask & (1u << i))
               n = i + 1;
         }

         if (n) {
            data->common.shareds = ALIGN_POT(data->common.shareds, 4);

            const unsigned base = data->common.shareds;

            set->bindings[0].range = (pco_range){
               .start = base,
               .count = 4 * n,
               .stride = 4,
            };
            set->range = (pco_range){
               .start = base,
               .count = 4 * n,
            };
            data->common.shareds += 4 * n;
         }
      }
   }

   /* Descriptor set 3: storage-image records, twelve dwords each. */
   {
      pco_descriptor_set_data *set = &data->common.desc_sets[3];

      if (set->used) {
         unsigned n = 0;

         for (unsigned i = 0; i < lower->image_binding_count; i++) {
            if (lower->image_used_mask & (1u << i))
               n = i + 1;
         }

         if (n) {
            data->common.shareds = ALIGN_POT(data->common.shareds, 4);

            const unsigned base = data->common.shareds;

            set->bindings[0].range = (pco_range){
               .start = base,
               .count = 12 * n,
               .stride = 12,
            };
            set->range = (pco_range){
               .start = base,
               .count = 12 * n,
            };
            data->common.shareds += 12 * n;
         }
      }
   }

   if (data->common.uses.point_sampler) {
      data->common.shareds = ALIGN_POT(data->common.shareds, 4);
      data->common.point_sampler = (pco_range){
         .start = data->common.shareds,
         .count = ROGUE_NUM_TEXSTATE_DWORDS,
      };
      data->common.shareds += ROGUE_NUM_TEXSTATE_DWORDS;
   }

   if (stage == MESA_SHADER_FRAGMENT && data->fs.blend_consts_needed) {
      const unsigned count = util_bitcount(data->fs.blend_consts_needed);

      data->fs.blend_consts = (pco_range){
         .start = data->common.shareds,
         .count = count,
      };
      data->common.shareds += count;
   }
}

static void
powervr_setup_fs_outputs(pco_data *data)
{
   unsigned reg = 0;

   /* Dense PIXOUT allocation in Gallium slot order, matching the dense PBE
    * emit index used for the FRAG stream and the EOT program.
    */
   for (unsigned i = 0; i < PVR_MAX_COLOR_ATTACHMENTS; i++) {
      const enum pipe_format format =
         data->fs.output_formats[FRAG_RESULT_DATA0 + i];
      const uint32_t dwords = powervr_pbe_accum_dwords(format);

      if (!dwords)
         continue;

      data->fs.outputs[FRAG_RESULT_DATA0 + i] = (pco_range){
         .start = reg,
         .count = dwords,
      };
      reg += dwords;
   }
}

static void
powervr_setup_vs_data(pco_data *data,
                      nir_shader *nir,
                      const struct powervr_variant_key *key,
                      const struct powervr_lower_data *lower)
{
   if (data->common.uses.preamble) {
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   powervr_setup_vs_sysvals(data, nir);
   powervr_setup_vs_attribs(data, nir);
   powervr_setup_vs_varyings(data, nir);
   powervr_setup_descriptors(data, nir, key, MESA_SHADER_VERTEX, lower);
}

static void
powervr_setup_fs_data(pco_data *data,
                      nir_shader *nir,
                      const struct powervr_variant_key *key,
                      const struct powervr_lower_data *lower)
{
   if (data->common.uses.preamble) {
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   powervr_setup_fs_sysvals(data, nir);
   powervr_setup_fs_varyings(data, nir);
   powervr_setup_descriptors(data, nir, key, MESA_SHADER_FRAGMENT, lower);
   powervr_setup_fs_outputs(data);
}

static void
powervr_setup_cs_sysvals(pco_data *data, nir_shader *nir)
{
   BITSET_DECLARE(system_values_read, SYSTEM_VALUE_MAX);
   BITSET_COPY(system_values_read, nir->info.system_values_read);

   gl_system_value sys_vals[] = {
      SYSTEM_VALUE_WORKGROUP_ID,
      SYSTEM_VALUE_LOCAL_INVOCATION_INDEX,
      SYSTEM_VALUE_NUM_WORKGROUPS,
   };

   for (unsigned u = 0; u < ARRAY_SIZE(sys_vals); u++) {
      nir_intrinsic_op op;
      unsigned dwords;

      if (!BITSET_TEST(system_values_read, sys_vals[u]))
         continue;

      op = nir_intrinsic_from_system_value(sys_vals[u]);
      dwords = nir_intrinsic_infos[op].dest_components;
      assert(dwords > 0);

      switch (sys_vals[u]) {
      case SYSTEM_VALUE_LOCAL_INVOCATION_INDEX:
         powervr_alloc_val(data->common.sys_vals,
                           &data->common.vtxins,
                           sys_vals[u],
                           dwords);
         break;

      case SYSTEM_VALUE_WORKGROUP_ID:
      case SYSTEM_VALUE_NUM_WORKGROUPS:
         /* Multi-dword coefficient values start on an even register. */
         if (dwords > 1 && (data->common.coeffs & 1))
            data->common.coeffs++;
         powervr_alloc_val(data->common.sys_vals,
                           &data->common.coeffs,
                           sys_vals[u],
                           dwords);
         break;

      default:
         break;
      }
   }
}

/* Shared memory lives in the coefficient bank unless PCO spilled it to
 * global memory, in which case only the buffer address is on-chip.
 */
static void
powervr_setup_cs_shmem(pco_data *data, nir_shader *nir)
{
   data->cs.zero_shmem = nir->info.zero_initialize_shared_memory;
   data->cs.shmem.count = nir->info.shared_size;

   if (data->cs.global_shmem) {
      data->cs.shmem.start = data->common.shareds;
      data->common.shareds += 2;
   } else {
      data->cs.shmem.start = data->common.coeffs;
      /* Dword granularity: a non-word byte size still occupies a dword. */
      data->cs.shmem.count = DIV_ROUND_UP(data->cs.shmem.count, 4);
      data->common.coeffs += data->cs.shmem.count;
   }
}

static void
powervr_setup_cs_data(pco_data *data,
                      nir_shader *nir,
                      const struct powervr_variant_key *key,
                      const struct powervr_lower_data *lower)
{
   if (data->common.uses.preamble) {
      data->common.preamble.start = data->common.shareds;
      data->common.shareds += data->common.preamble.count;
   }

   powervr_setup_cs_sysvals(data, nir);
   powervr_setup_cs_shmem(data, nir);
   powervr_setup_descriptors(data, nir, key, MESA_SHADER_COMPUTE, lower);
}

bool
powervr_init_bindings(void *storage, pco_data *data, bool inline_ubo)
{
   static const unsigned counts[] = {
      POWERVR_UBO_BINDING_COUNT, POWERVR_SSBO_BINDING_COUNT,
      2 * POWERVR_MAX_TEXTURE_UNITS, POWERVR_IMAGE_BINDING_COUNT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(counts); i++) {
      pco_descriptor_set_data *set = &data->common.desc_sets[i];
      set->binding_count = counts[i];
      set->bindings = rzalloc_array(storage, pco_binding_data, counts[i]);
      if (!set->bindings)
         return false;
   }
   pco_binding_data *cb = data->common.desc_sets[0].bindings;
   cb->is_inline_ubo = inline_ubo;
   /* PCO must not vectorize the guarded scalar address-mode CB0 loads. */
   cb->no_ubo_vectorize = !inline_ubo;
   /* powervr_pack_cb_address_record folds the buffer offset into the VA
    * for address-mode CB0 and every explicit UBO array element. */
   cb[0].ubo_dynamic_offset_is_zero = !inline_ubo;
   cb[1].ubo_dynamic_offset_is_zero = true;
   return true;
}

void
powervr_blend_options(pco_fs_data *fs, const struct powervr_variant_key *key)
{
   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; i++) {
      const struct powervr_blend_rt_key *rt = &key->blend_rt[i];

      fs->blend_opts.rt[i] = (nir_lower_blend_rt){
         .format = key->fs_output_format[i],
         .colormask = rt->colormask,
         .rgb = {
            .func = rt->blend_enable ? rt->rgb_func : PIPE_BLEND_ADD,
            .src_factor = rt->blend_enable ? rt->rgb_src
                                           : PIPE_BLENDFACTOR_ONE,
            .dst_factor = rt->blend_enable ? rt->rgb_dst
                                           : PIPE_BLENDFACTOR_ZERO,
         },
         .alpha = {
            .func = rt->blend_enable ? rt->alpha_func : PIPE_BLEND_ADD,
            .src_factor = rt->blend_enable ? rt->alpha_src
                                           : PIPE_BLENDFACTOR_ONE,
            .dst_factor = rt->blend_enable ? rt->alpha_dst
                                           : PIPE_BLENDFACTOR_ZERO,
         },
      };
   }
   fs->blend_opts.logicop_enable = key->logicop_enable;
   fs->blend_opts.logicop_func = key->logicop_func;
}

static bool
powervr_skip_filtered(void *opaque, struct pco_tex_ref image,
                      struct pco_tex_ref sampler, unsigned fixup)
{
   const struct powervr_shader_state *shader = opaque;

   /* The proof is of this exact descriptor pair, regardless of which
    * filtered opcode uses it. No other fixup is covered by this bit.
    */
   return fixup == PCO_TEX_FIXUP_FILTERED &&
          image.set == 2 && sampler.set == 2 &&
          image.binding < POWERVR_MAX_TEXTURE_UNITS &&
          sampler.binding == POWERVR_MAX_TEXTURE_UNITS + image.binding &&
          image.element == 0 && sampler.element == 0 &&
          (shader->filtered_units & BITFIELD_BIT(image.binding));
}

static unsigned
powervr_private_shared_limit(struct powervr_screen *screen,
                             mesa_shader_stage stage,
                             const pco_common_data *common)
{
   if (stage == MESA_SHADER_VERTEX)
      return ROGUE_MAX_VERTEX_SHARED_REGISTERS;
   if (stage == MESA_SHADER_FRAGMENT)
      return ROGUE_MAX_PIXEL_SHARED_REGISTERS;

   const struct pvr_device_runtime_info *runtime = pvr_drm_runtime(screen->drm);
   const unsigned local = runtime->cdm_max_local_mem_size_regs;
   const unsigned available = local - MIN2(local, common->coeffs);
   return MIN2(available, rogue_max_compute_shared_registers(pvr_drm_info(screen->drm)));
}

static bool
powervr_uses_scratch(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
               if (op == nir_intrinsic_load_scratch || op == nir_intrinsic_store_scratch)
                  return true;
            }
         }
      }
   }
   return false;
}

struct powervr_artifact *
powervr_compile_artifact(struct powervr_screen *screen,
                         const struct powervr_link *link)
{
   const struct powervr_variant_key *key = link->key;
   struct powervr_artifact *a = rzalloc(NULL, struct powervr_artifact);
   if (!a)
      return NULL;
   a->storage = ralloc_context(a);
   if (!a->storage)
      goto fail;

   const bool inl[] = { key->vs_ubo_inline, key->fs_ubo_inline, key->cs_ubo_inline };
   nir_shader *nir[3] = { 0 };
   struct powervr_lower_data lower[3] = { 0 };
   const unsigned sizes[] = { key->vs_ubo_size, key->fs_ubo_size, key->cs_ubo_size };
   for (unsigned i = 0; i < 3; i++) {
      if (!link->stages[i])
         continue;
      nir[i] = nir_shader_clone(a, link->stages[i]->nir);
      if (!nir[i] || !powervr_init_bindings(a->storage, &a->data[i], inl[i]))
         goto fail;
      lower[i] = (struct powervr_lower_data){
         .ubo_inline = inl[i],
         .ubo_size = sizes[i],
         .binding_count = POWERVR_UBO_BINDING_COUNT,
         .ssbo_binding_count = POWERVR_MAX_SHADER_BUFFERS,
         .image_binding_count = POWERVR_MAX_SHADER_IMAGES,
      };
   }
   nir_shader *vs_nir = nir[0], *fs_nir = nir[1], *cs_nir = nir[2];
   powervr_nir_prepare(vs_nir, fs_nir, key->clip_halfz);

   if (vs_nir) {
      for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++)
         a->data[0].vs.attrib_formats[i] = key->attrib_format[i];
   }
   if (fs_nir) {
      pco_fs_data *fs = &a->data[1].fs;
      fs->z_replicate = ~0u;
      for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; i++)
         fs->output_formats[FRAG_RESULT_DATA0 + i] = key->fs_output_format[i];
      powervr_blend_options(fs, key);
   }

   for (unsigned i = 0; i < 3; i++) {
      if (nir[i])
         pco_preprocess_nir(screen->pco, nir[i], &a->data[i]);
   }
   if (vs_nir && fs_nir) {
      pco_link_nir(screen->pco, vs_nir, fs_nir, &a->data[0], &a->data[1]);
      pco_rev_link_nir(screen->pco, vs_nir, fs_nir);
   }
   for (unsigned i = 0; i < 3; i++) {
      const bool skip_filtered = (i == 0 && key->vs_skip_filtered) ||
                                 (i == 1 && key->fs_skip_filtered);
      const struct pco_lower_nir_opts opts = {
         .is_vulkan = false,
         .fs_1x_no_a2c = i == 1 && key->fs_1x_no_a2c,
         .lower_resources = powervr_lower_nir_resources,
         .resource_data = &lower[i],
         .skip_fixup = skip_filtered ? powervr_skip_filtered : NULL,
         .fixup_data = link->stages[i],
      };
      if (nir[i] && !pco_lower_nir_with_abi(screen->pco, nir[i], &a->data[i], &opts))
         goto fail;
   }
   for (unsigned i = 0; i < 3; i++) {
      if (nir[i] && !pco_postprocess_nir(screen->pco, nir[i], &a->data[i]))
         goto fail;
      if (i == 0 && a->data[0].vs.xfb_info)
         ralloc_steal(a->storage, a->data[0].vs.xfb_info);
   }
   if (vs_nir)
      powervr_setup_vs_data(&a->data[0], vs_nir, key, &lower[0]);
   if (fs_nir) {
      powervr_setup_fs_data(&a->data[1], fs_nir, key, &lower[1]);
      a->data[1].common.uses.side_effects = fs_nir->info.writes_memory;
   }
   if (cs_nir)
      powervr_setup_cs_data(&a->data[2], cs_nir, key, &lower[2]);

   for (unsigned i = 0; i < 3; i++) {
      if (!nir[i])
         continue;
      pco_common_data *common = &a->data[i].common;
      /* The optional PCO preamble is not kicked by the native descriptor ABI. */
      const unsigned limit = common->uses.preamble ? 0 :
         powervr_private_shared_limit(screen, nir[i]->info.stage, common);
      if (common->scratch && !powervr_uses_scratch(nir[i]))
         common->scratch = 0;
      if (common->scratch) {
         if (common->shareds > limit || limit - common->shareds < 3)
            goto fail;
         common->scratch_info = (pco_range){ .start = common->shareds, .count = 3 };
         common->shareds += 3;
      }
      pco_shader *pco = pco_trans_nir(screen->pco, nir[i], &a->data[i], a);
      if (!pco || !pco_process_ir_checked(screen->pco, pco, limit))
         goto fail;
      pco_encode_ir(screen->pco, pco);
      /* RA changes register counts. Keep PCO alive for the binary span. */
      a->data[i] = *pco_shader_data(pco);
      a->code[i] = pco_shader_binary_data(pco);
      a->bytes[i] = pco_shader_binary_size(pco);
   }

   if (fs_nir) {
      uint64_t outputs_written = fs_nir->info.outputs_written;

      /* gl_FragColor is still COLOR when the unlower pass runs; it reaches
       * the same DATA0 pixel output register.
       */
      if (outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR))
         outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0);

      a->fs_rt_mask =
         (uint32_t)((outputs_written >> FRAG_RESULT_DATA0) & 0xf);

      /* Record the final linked interpolation qualifiers for the DOUTI
       * coefficient loads.
       */
      nir_foreach_variable_with_modes (var, fs_nir, nir_var_shader_in) {
         if (var->data.location >= VARYING_SLOT_VAR0 &&
             var->data.location < VARYING_SLOT_VAR0 + MAX_VARYING)
            a->fs_interp[var->data.location] = var->data.interpolation;
      }
   }

   return a;

fail:
   ralloc_free(a);
   return NULL;
}

struct powervr_variant *
powervr_install_artifact(struct powervr_screen *screen,
                         const struct powervr_variant_key *key,
                         struct powervr_artifact *a)
{
   struct powervr_variant *v = rzalloc(NULL, struct powervr_variant);
   if (!v)
      return NULL;
   v->key = *key;
   v->refcount = 1;
   struct powervr_pool_alloc *usc[] = { &v->vs_usc, &v->fs_usc, &v->cs_usc };
   unsigned *entry[] = { &v->vs_entry, &v->fs_entry, &v->cs_entry };
   for (unsigned i = 0; i < 3; i++) {
      if (!a->code[i])
         continue;
      if (!powervr_pool_upload_usc(&screen->usc_pool, a->code[i],
                                   a->bytes[i], usc[i])) {
         powervr_program_destroy(v);
         return NULL;
      }
      *entry[i] = a->data[i].common.entry_offset;
   }
   v->vs_data = a->data[0];
   v->fs_data = a->data[1];
   v->cs_data = a->data[2];
   v->fs_rt_mask = a->fs_rt_mask;
   memcpy(v->fs_interp, a->fs_interp, sizeof(v->fs_interp));
   ralloc_steal(v, a->storage);
   return v;
}

void powervr_program_destroy(struct powervr_variant *variant)
{
   if (variant->cs_usc.block)
      powervr_pool_alloc_unref(&variant->cs_usc);
   if (variant->fs_usc.block)
      powervr_pool_alloc_unref(&variant->fs_usc);
   if (variant->vs_usc.block)
      powervr_pool_alloc_unref(&variant->vs_usc);
   ralloc_free(variant);
}
