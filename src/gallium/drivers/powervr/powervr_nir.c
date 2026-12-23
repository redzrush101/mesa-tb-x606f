/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_nir.h"

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

#include "nir.h"
#include "nir_builder.h"
#include "pco/pco_data.h"
#include "util/macros.h"

#include "powervr_shader.h"

#define POWERVR_DESC_SET_UBO 0
#define POWERVR_DESC_SET_SSBO 1
#define POWERVR_DESC_SET_TEX 2
#define POWERVR_DESC_SET_IMAGE 3
#define POWERVR_MAX_TEXTURE_UNITS 16

/* Same packing as PCO's pco_pack_desc(): descriptor set in the low 16 bits and
 * binding in the high 16 bits.
 */
static uint32_t
powervr_pack_desc(unsigned desc_set, unsigned binding)
{
   return desc_set | (binding << 16);
}

/* Issue one scalar UBO load from an already range-checked byte offset. */
static nir_def *
powervr_load_ubo_scalar(nir_builder *b,
                        nir_def *desc,
                        nir_def *offset,
                        unsigned bit_size,
                        unsigned range,
                        unsigned align)
{
   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b->shader, nir_intrinsic_load_ubo);

   load->num_components = 1;
   nir_def_init(&load->instr, &load->def, 1, bit_size);
   load->src[0] = nir_src_for_ssa(desc);
   load->src[1] = nir_src_for_ssa(offset);
   nir_intrinsic_set_range(load, MAX2(range, 1));
   nir_intrinsic_set_align(load, align, 0);
   nir_builder_instr_insert(b, &load->instr);

   return &load->def;
}

static unsigned
powervr_scalar_align(uint32_t offset, unsigned lane_B)
{
   unsigned align = 1;

   while (align * 2 <= lane_B && !(offset & (align * 2 - 1)))
      align *= 2;

   return align;
}

/* Range-guard a CB0 address-mode load. The hardware descriptor range is not
 * enforced by PCO, so every lane is either a scalar load from an offset
 * proven inside the declared range or a literal zero. Returns true when a
 * load remains (the vector access was fully in range, or lanes were emitted).
 */
static bool
powervr_guard_cb0_load(nir_builder *b,
                       nir_intrinsic_instr *intr,
                       unsigned range)
{
   const unsigned bit_size = intr->def.bit_size;
   const unsigned lane_B = bit_size / 8;
   const unsigned ncomp = intr->num_components;
   nir_def *desc = intr->src[0].ssa;
   nir_def *base = intr->src[1].ssa;
   nir_def *lanes[4];
   bool emitted = false;

   if (!lane_B || ncomp > ARRAY_SIZE(lanes))
      return false;

   /* Fully in-range constant vector: keep the wide load. */
   if (nir_src_is_const(intr->src[1])) {
      const uint64_t off = nir_src_as_uint(intr->src[1]);

      if (off <= range && (uint64_t)ncomp * lane_B <= range - off)
         return true;
   }

   b->cursor = nir_before_instr(&intr->instr);

   for (unsigned i = 0; i < ncomp; i++) {
      const unsigned d = i * lane_B;
      nir_def *zero = nir_imm_zero(b, 1, bit_size);

      /* This lane can never be fully inside the range. */
      if (range < d + lane_B) {
         lanes[i] = zero;
         continue;
      }

      if (nir_src_is_const(intr->src[1])) {
         const uint32_t off = nir_src_as_uint(intr->src[1]);

         if (off > range - d - lane_B) {
            lanes[i] = zero;
            continue;
         }

         lanes[i] = powervr_load_ubo_scalar(b, desc, nir_imm_int(b, off + d),
                                            bit_size, range,
                                            powervr_scalar_align(off + d,
                                                                 lane_B));
         emitted = true;
      } else {
         /* ok = base <= range - d - lane_B. Select a safe base first, then
          * add the lane delta, so no intermediate can wrap.
          */
         nir_def *ok = nir_ult(b, base,
                               nir_imm_int(b, range - d - lane_B + 1));
         nir_def *safe_base = nir_bcsel(b, ok, base, nir_imm_int(b, 0));
         nir_def *offset = nir_iadd_imm(b, safe_base, d);
         nir_def *value = powervr_load_ubo_scalar(b, desc, offset, bit_size,
                                                 range, 1);

         lanes[i] = nir_bcsel(b, ok, value, zero);
         emitted = true;
      }
   }

   nir_def *vec = ncomp == 1 ? lanes[0] : nir_vec(b, lanes, ncomp);

   nir_def_rewrite_uses(&intr->def, vec);
   nir_instr_remove(&intr->instr);

   return emitted;
}

static bool
powervr_lower_load_ubo(nir_builder *b,
                       nir_intrinsic_instr *intr,
                       void *cb_data)
{
   struct powervr_lower_data *lower = cb_data;
   nir_def *desc;
   nir_def *elem;
   unsigned binding;

   if (intr->intrinsic != nir_intrinsic_load_ubo &&
       intr->intrinsic != nir_intrinsic_load_ubo_vec4)
      return false;

   if (lower->binding_count == 0)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   /* PCO only knows load_ubo with a byte offset. Undo load_ubo_vec4's vec4
    * offset and component encoding first. The element offset is unsigned; a
    * saturating check keeps a huge index from wrapping into a valid-looking
    * small byte offset (the CB0 guard then treats it as out of range).
    */
   if (intr->intrinsic == nir_intrinsic_load_ubo_vec4) {
      const unsigned component = nir_intrinsic_component(intr);
      const unsigned component_bytes = component * (intr->def.bit_size / 8);
      const unsigned limit =
         component_bytes > UINT32_MAX - 15
            ? 0
            : (UINT32_MAX - component_bytes) / 16;
      nir_def *elem = nir_iadd_imm(b, intr->src[1].ssa,
                                  nir_intrinsic_base(intr));
      nir_def *overflow = nir_uge(b, elem, nir_imm_int(b, limit + 1));
      nir_def *safe_elem = nir_bcsel(b, overflow, nir_imm_int(b, limit), elem);
      nir_def *offset = nir_imul_imm(b, safe_elem, 16);

      if (component_bytes)
         offset = nir_iadd_imm(b, offset, component_bytes);
      nir_src_rewrite(&intr->src[1], offset);

      intr->intrinsic = nir_intrinsic_load_ubo;
      nir_intrinsic_set_range(intr, MAX2(lower->ubo_size, 1));
      /* The byte offset is a multiple of the channel size. */
      nir_intrinsic_set_align(intr, MAX2(intr->def.bit_size / 8, 1), 0);
   }

   /* Source 0 is the Gallium constant buffer slot: slot 0 is the ordinary
    * default-uniform block, slots 1..12 are explicit uniform blocks in
    * linked block order. Slot 0 stays on binding 0; an explicit slot i+1
    * addresses element i of the binding-1 record bank. A dynamic block
    * index only spans explicit blocks, so lane 1 carries slot - 1.
    */
   if (nir_src_is_const(intr->src[0])) {
      unsigned slot = nir_src_as_uint(intr->src[0]);

      if (slot == 0) {
         binding = 0;
         elem = nir_imm_int(b, 0);
      } else {
         binding = 1;
         elem = nir_imm_int(b, slot - 1);
      }
   } else {
      binding = 1;
      elem = nir_iadd_imm(b, intr->src[0].ssa, -1);
   }

   /* Track the highest constant access so the inline bank can cover reads
    * that cross the declared block size (e.g. the tail of a vec3).
    */
   if (nir_src_is_const(intr->src[1])) {
      const unsigned end = (nir_src_as_uint(intr->src[1]) +
                            intr->num_components * (intr->def.bit_size / 8) + 3) /
                           4;

      lower->max_ubo_dword = MAX2(lower->max_ubo_dword, end);
   }

   /* PCO expects {packed descriptor, element}. The buffer byte offset stays
    * in source 1 and is added by the translator.
    */
   desc = nir_vec2(b,
                   nir_imm_int(b, powervr_pack_desc(POWERVR_DESC_SET_UBO,
                                                   binding)),
                   elem);
   nir_src_rewrite(&intr->src[0], desc);

   /* Address-mode CB0 has no hardware range guard: the descriptor range must
    * be enforced here. Inline CB0 reads shared registers, not memory.
    */
   if (binding == 0 && !lower->ubo_inline) {
      if (powervr_guard_cb0_load(b, intr, lower->ubo_size))
         lower->used_mask |= 1u << binding;
   } else {
      lower->used_mask |= 1u << binding;
   }

   return true;
}

/* Rewrite the buffer source of an SSBO/atomic-counter access to the PCO
 * descriptor form {packed descriptor, element}. The element is the Gallium
 * shader-buffer slot; the bank is one binding of set 1 with a 4-dword stride.
 */
static bool
powervr_lower_ssbo(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct powervr_lower_data *lower = cb_data;
   unsigned desc_src;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      desc_src = 0;
      break;

   case nir_intrinsic_store_ssbo:
      desc_src = 1;
      break;

   default:
      return false;
   }

   if (lower->ssbo_binding_count == 0)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *elem;
   if (nir_src_is_const(intr->src[desc_src])) {
      unsigned slot = nir_src_as_uint(intr->src[desc_src]);

      if (slot >= lower->ssbo_binding_count)
         return false;

      elem = nir_imm_int(b, slot);
      lower->ssbo_used_mask |= 1u << slot;
   } else {
      elem = intr->src[desc_src].ssa;
      /* A dynamic index can reach any slot of the bank. */
      lower->ssbo_used_mask = (1u << lower->ssbo_binding_count) - 1;
   }

   nir_src_rewrite(&intr->src[desc_src],
                   nir_vec2(b,
                            nir_imm_int(
                               b,
                               powervr_pack_desc(POWERVR_DESC_SET_SSBO, 0)),
                            elem));

   return true;
}

/* Flatten a deref chain to an image-unit index: the array indices in
 * row-major order plus the variable's driver location.
 */
static nir_def *
powervr_image_unit(nir_builder *b, nir_deref_instr *deref, nir_variable *var)
{
   nir_def *offset = nir_imm_int(b, var->data.driver_location);
   unsigned stride = 1;

   while (deref && deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type == nir_deref_type_array) {
         offset = nir_iadd(b,
                           offset,
                           nir_imul_imm(b, deref->arr.index.ssa, stride));
         stride *= glsl_get_length(nir_deref_instr_parent(deref)->type);
      }

      deref = nir_deref_instr_parent(deref);
   }

   return offset;
}

/* Turn image derefs into the PCO image reference {set, binding, element}.
 * The image bank is one binding of set 3 with a 12-dword stride.
 */
static bool
powervr_lower_image(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   struct powervr_lower_data *lower = cb_data;

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
      break;

   default:
      return false;
   }

   if (lower->image_binding_count == 0)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref)
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var)
      return false;

   if (nir_intrinsic_format(intr) == PIPE_FORMAT_NONE)
      nir_intrinsic_set_format(intr, var->data.image.format);

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *elem = powervr_image_unit(b, deref, var);

   /* Reserve only the reachable slots: a constant unit is known here, a
    * dynamic index can reach the whole bank.
    */
   {
      bool const_unit = true;
      unsigned unit = var->data.driver_location;
      unsigned stride = 1;

      for (nir_deref_instr *d = deref;
           d && d->deref_type != nir_deref_type_var;
           d = nir_deref_instr_parent(d)) {
         if (d->deref_type != nir_deref_type_array)
            continue;

         if (!nir_src_is_const(d->arr.index)) {
            const_unit = false;
            break;
         }

         unit += nir_src_as_uint(d->arr.index) * stride;
         stride *= glsl_get_length(nir_deref_instr_parent(d)->type);
      }

      if (!const_unit || unit >= lower->image_binding_count)
         lower->image_used_mask = (1u << lower->image_binding_count) - 1;
      else
         lower->image_used_mask |= 1u << unit;
   }

   nir_src_rewrite(&intr->src[0],
                   nir_vec3(b,
                            nir_imm_int(
                               b,
                               powervr_pack_desc(POWERVR_DESC_SET_IMAGE, 0)),
                            nir_imm_int(b, 0),
                            elem));

   if (intr->intrinsic == nir_intrinsic_image_deref_load ||
       intr->intrinsic == nir_intrinsic_image_deref_store)
      lower->uses_point_sampler = true;

   return true;
}

static bool
powervr_tex_uses_sampler(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txs:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_samples_identical:
      return false;
   default:
      return true;
   }
}

static bool
powervr_lower_tex(nir_builder *b, nir_tex_instr *tex, void *cb_data)
{
   struct powervr_lower_data *lower = cb_data;
   const unsigned unit = tex->texture_index;
   const unsigned smp_unit = tex->sampler_index;
   const bool uses_sampler = powervr_tex_uses_sampler(tex);
   const bool is_txf = tex->op == nir_texop_txf ||
                       tex->op == nir_texop_txf_ms;
   nir_def *image_elem = NULL;
   nir_def *sampler_elem = NULL;

   if (unit >= POWERVR_MAX_TEXTURE_UNITS)
      return false;

   b->cursor = nir_before_instr(&tex->instr);

   /* GL flattens texture and sampler arrays to a unit index plus an offset.
    * The offset becomes the descriptor array element.
    */
   int src = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   if (src >= 0) {
      image_elem = tex->src[src].src.ssa;
      nir_tex_instr_remove_src(tex, src);
   }

   src = nir_tex_instr_src_index(tex, nir_tex_src_sampler_offset);
   if (src >= 0) {
      sampler_elem = tex->src[src].src.ssa;
      nir_tex_instr_remove_src(tex, src);
   }

   tex->texture_index = powervr_pack_desc(POWERVR_DESC_SET_TEX, unit);

   if (is_txf) {
      /* No combined image/sampler exists in GL: use the internal point
       * sampler for texel fetches.
       */
      tex->sampler_index = powervr_pack_desc(0xffff, 0xffff);
      sampler_elem = nir_imm_int(b, 0);
      lower->tex_image_mask |= 1u << unit;
      lower->uses_point_sampler = true;
   } else if (uses_sampler) {
      if (smp_unit >= POWERVR_MAX_TEXTURE_UNITS)
         return false;

      tex->sampler_index =
         powervr_pack_desc(POWERVR_DESC_SET_TEX,
                           POWERVR_MAX_TEXTURE_UNITS + smp_unit);

      lower->tex_image_mask |= 1u << unit;
      lower->tex_sampler_mask |= 1u << smp_unit;
   } else {
      lower->tex_image_mask |= 1u << unit;
   }

   /* A dynamic element can reach any slot of the bank; reserve all of it. */
   if (image_elem)
      lower->tex_image_mask = (1u << POWERVR_MAX_TEXTURE_UNITS) - 1;
   if (sampler_elem && !is_txf)
      lower->tex_sampler_mask = (1u << POWERVR_MAX_TEXTURE_UNITS) - 1;

   if (image_elem)
      nir_tex_instr_add_src(tex, nir_tex_src_backend1, image_elem);
   if (sampler_elem)
      nir_tex_instr_add_src(tex, nir_tex_src_backend2, sampler_elem);

   return true;
}

static bool
powervr_lower_texes(nir_shader *nir, struct powervr_lower_data *lower)
{
   bool progress = false;

   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block_safe (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;

            nir_builder b = nir_builder_at(nir_before_instr(instr));

            progress |= powervr_lower_tex(&b, nir_instr_as_tex(instr),
                                          lower);
         }
      }
   }

   return progress;
}

bool powervr_lower_nir_resources(nir_shader *nir,
                                 pco_data *data,
                                 void *cb_data)
{
   struct powervr_lower_data *lower = cb_data;
   bool progress;

   progress = nir_shader_intrinsics_pass(nir,
                                        powervr_lower_load_ubo,
                                        nir_metadata_control_flow,
                                        lower);

   progress |= nir_shader_intrinsics_pass(nir,
                                          powervr_lower_ssbo,
                                          nir_metadata_control_flow,
                                          lower);

   progress |= nir_shader_intrinsics_pass(nir,
                                          powervr_lower_image,
                                          nir_metadata_control_flow,
                                          lower);

   progress |= powervr_lower_texes(nir, lower);
   (void)progress;

   if (lower->used_mask) {
      pco_descriptor_set_data *set = &data->common.desc_sets[POWERVR_DESC_SET_UBO];

      set->used = true;
      for (unsigned i = 0; i < lower->binding_count; i++) {
         if (lower->used_mask & (1u << i))
            set->bindings[i].used = true;
      }
   }

   if (lower->ssbo_used_mask) {
      pco_descriptor_set_data *set =
         &data->common.desc_sets[POWERVR_DESC_SET_SSBO];

      set->used = true;
      for (unsigned i = 0; i < lower->ssbo_binding_count; i++) {
         if (lower->ssbo_used_mask & (1u << i))
            set->bindings[0].used = true;
      }
   }

   if (lower->image_used_mask) {
      data->common.native_image_slots = lower->image_binding_count;
      data->common.native_image_mask = lower->image_used_mask;
      data->common.image_2d_view_of_3d = true;
      pco_descriptor_set_data *set =
         &data->common.desc_sets[POWERVR_DESC_SET_IMAGE];

      set->used = true;
      set->bindings[0].used = true;
   }

   if (lower->uses_point_sampler)
      data->common.uses.point_sampler = true;

   if (lower->tex_image_mask || lower->tex_sampler_mask) {
      pco_descriptor_set_data *set =
         &data->common.desc_sets[POWERVR_DESC_SET_TEX];

      set->used = true;
      for (unsigned i = 0; i < POWERVR_MAX_TEXTURE_UNITS; i++) {
         if (lower->tex_image_mask & (1u << i))
            set->bindings[i].used = true;
         if (lower->tex_sampler_mask & (1u << i))
            set->bindings[POWERVR_MAX_TEXTURE_UNITS + i].used = true;
      }
   }

   return true;
}

/* GL exposes gl_FrontFacing as a builtin input variable at VARYING_SLOT_FACE,
 * which is not an interpolated coefficient: it comes from the ISP face
 * registers. Turn the reads into load_front_face so PCO can lower them to the
 * face_ccw special register and the front-face-op select.
 */
static bool
powervr_lower_face_input(nir_builder *b, nir_intrinsic_instr *intr,
                         UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref)
      return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.mode != nir_var_shader_in ||
       var->data.location != VARYING_SLOT_FACE)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *front = nir_b2i32(b, nir_load_front_face(b, 1));
   nir_def_rewrite_uses(&intr->def, front);
   nir_instr_remove(&intr->instr);
   return true;
}

void powervr_nir_prepare(nir_shader *vs, nir_shader *fs, bool clip_halfz)
{
   if (vs && !clip_halfz)
      NIR_PASS(_, vs, nir_lower_clip_halfz);

   /* PCO addresses vertex inputs as GENERIC0 + element and the Gallium
    * vertex element array is compacted to the inputs the shader reads, so
    * the shader input location must be the compacted driver location, not
    * the GL attribute number. The linker already assigned driver_location
    * (nir_assign_io_var_locations) and lowered IO in the same order; only
    * rewrite the semantics here, never renumber after linking.
    *
    * Mesa's fixed-function VS is internal too. Its legacy semantic numbers
    * can have holes; use the compact IO base. Preserve explicit generic
    * locations on hand-built shaders (e.g. the two-input blit VS).
    */
   if (vs) {
      if (vs->info.internal) {
         nir_foreach_shader_in_variable (var, vs) {
            if (var->data.location < VERT_ATTRIB_GENERIC0)
               var->data.location = VERT_ATTRIB_GENERIC0 +
                                    var->data.driver_location;
         }
      } else {
         nir_foreach_shader_in_variable (var, vs)
            var->data.location = VERT_ATTRIB_GENERIC0 +
                                 var->data.driver_location;

         /* The link-time IO lowering already turned the variables into
          * intrinsics. Keep the intrinsic semantics in sync so PCO's
          * unlower pass recreates the variables with the normalized
          * location.
          */
         nir_foreach_function_impl (impl, vs) {
            nir_foreach_block (block, impl) {
               nir_foreach_instr (instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;

                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic != nir_intrinsic_load_input &&
                      intr->intrinsic != nir_intrinsic_load_per_vertex_input)
                     continue;

                  nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
                  sem.location = VERT_ATTRIB_GENERIC0 +
                                 nir_intrinsic_base(intr);
                  nir_intrinsic_set_io_semantics(intr, sem);
               }
            }
         }
      }
   }

   if (fs) {
      if (nir_shader_intrinsics_pass(fs, powervr_lower_face_input,
                                     nir_metadata_control_flow, NULL)) {
         fs->info.inputs_read &= ~VARYING_BIT_FACE;
         BITSET_SET(fs->info.system_values_read, SYSTEM_VALUE_FRONT_FACE);
         nir_remove_dead_variables(fs, nir_var_shader_in, NULL);
      }

      NIR_PASS(_, fs, nir_lower_fragcolor, 1);

      /* PCO addresses fragment color outputs by semantic location, not by a
       * driver location base. The linker assigned a compacted base to every
       * output, so an MRT store to DATA1 arrives with base 1 and PCO rejects
       * it. Drop the base for fragment outputs: the dense output range is
       * assigned from the locations in powervr_setup_fs_outputs(). The
       * variables may still be derefs at this point, so normalize both the
       * variable and the already lowered intrinsics.
       */
      nir_foreach_variable_with_modes (var, fs, nir_var_shader_out)
         var->data.driver_location = 0;

      nir_foreach_function_impl (impl, fs) {
         nir_foreach_block (block, impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;

               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

               if ((intr->intrinsic == nir_intrinsic_store_output ||
                    intr->intrinsic == nir_intrinsic_load_output) &&
                   nir_intrinsic_has_base(intr))
                  nir_intrinsic_set_base(intr, 0);
            }
         }
      }
   }
}
