/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "nir_builder.h"
#include "pco_test_helpers.h"

static void
check_masked_cb0(pco_ctx *ctx, unsigned mask, bool inl, bool dynamic)
{
   const unsigned shared_base = 16;
   const unsigned first = ffs(mask) - 1;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "inline CB0 mask %x", mask);
   b.shader->info.internal = true;
   pco_binding_data binding = {
      .used = true,
      .is_inline_ubo = inl,
      .range = { .start = shared_base, .count = inl ? 8 : 4 },
   };
   pco_data data = { 0 };
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;
   data.common.shareds = 24;
   data.common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true, .binding_count = 1, .bindings = &binding,
   };

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *offset = zero;
   if (dynamic) {
      data.common.preamble.count = 1;
      offset = nir_iand_imm(&b, nir_load_preamble(&b, 1, 32, .base = 0), 16);
   }
   nir_def *desc = nir_imm_ivec2(&b, pco_pack_desc(0, 0), 0);
   nir_def *color = nir_load_ubo(&b, 4, 32, desc, offset, .align_mul = 16, .range = 32);
   u_foreach_bit (c, mask) {
      nir_store_output(&b, nir_channel(&b, color, c), zero,
                       .component = c, .src_type = nir_type_invalid | 32,
                       .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
   }

   /* The selected component becomes live only after generic vector
    * shrinking, just as when blend lowering installs a GL color mask.
    */
   NIR_PASS(_, b.shader, pco_nir_lower_io, &data);
   NIR_PASS(_, b.shader, nir_opt_shrink_vectors, true);
   NIR_PASS(_, b.shader, nir_opt_constant_folding);
   nir_src *src = nir_get_io_offset_src(nir_def_as_intrinsic(color));
   if (!dynamic)
      CHECK(nir_src_is_const(*src) && nir_src_as_uint(*src) == 4 * first);

   CHECK(pco_postprocess_nir(ctx, b.shader, &data));
   pco_shader *shader = pco_trans_nir(ctx, b.shader, &data, b.shader);
   CHECK(shader);
   unsigned loads = 0, offsets = 0, shifts = 0;
   pco_ref shifted = pco_ref_null();
   pco_foreach_instr_in_func (instr, pco_entrypoint(shader)) {
      if (instr->op == PCO_OP_LD)
         loads++;
      if (instr->op == PCO_OP_SHIFT &&
          pco_instr_get_shiftop(instr) == PCO_SHIFTOP_SHR) {
         CHECK(pco_refs_are_equal(instr->src[1], pco_2, true));
         shifted = instr->dest[0];
         shifts++;
      }
      if (instr->op == PCO_OP_MOV_OFFSET) {
         CHECK(dynamic && pco_refs_are_equal(instr->src[1], shifted, true));
         CHECK(pco_ref_get_reg_index(instr->src[0]) == shared_base);
         offsets++;
      }
   }
   CHECK(loads == !inl && offsets == dynamic && shifts == dynamic);

   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);
   CHECK(pco_shader_binary_size(shader));
   if (inl && !dynamic) {
      /* Check the physical shared operands selected for encoding, not just
       * the NIR offset. Each source register must correspond to a live lane.
       */
      unsigned seen = 0;
      pco_foreach_igrp_in_func (group, pco_entrypoint(shader)) {
         for (unsigned i = 0; i < ARRAY_SIZE(group->srcs.s); i++) {
            pco_ref r = group->srcs.s[i];
            if (!pco_ref_is_reg(r) || pco_ref_get_reg_class(r) != PCO_REG_CLASS_SHARED)
               continue;
            const unsigned index = pco_ref_get_reg_index(r);
            CHECK(index >= shared_base + first && index < shared_base + 4);
            seen |= BITFIELD_BIT(index - shared_base);
         }
      }
      CHECK(seen & BITFIELD_BIT(first));
   }
   ralloc_free(b.shader);
}

int
main(void)
{
   struct pvr_device_info dev;
   glsl_type_singleton_init_or_ref();
   pco_ctx *ctx = test_context("ge8320", &dev);
   check_masked_cb0(ctx, 0x2, true, false);
   check_masked_cb0(ctx, 0x4, true, false);
   check_masked_cb0(ctx, 0xc, true, false);
   check_masked_cb0(ctx, 0xf, true, false);
   check_masked_cb0(ctx, 0x4, false, false);
   check_masked_cb0(ctx, 0x2, true, true);
   ralloc_free(ctx);
   glsl_type_singleton_decref();
   return EXIT_SUCCESS;
}
