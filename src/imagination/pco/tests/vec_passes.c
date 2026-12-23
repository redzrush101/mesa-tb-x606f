/* SPDX-License-Identifier: MIT */

#include "pco_test_helpers.h"

static void
check_vreg_copies(void)
{
   nir_shader nir = { .info.stage = MESA_SHADER_FRAGMENT };
   pco_builder b = test_builder(NULL, &nir);
   pco_func *func = b.func;
   pco_ref reg = pco_ref_new_vreg(func);
   pco_ref other = pco_ref_new_vreg(func);
   pco_ref loaded = pco_ref_new_ssa32(func);
   pco_ref added = pco_ref_new_ssa32(func);
   pco_ref old = pco_ref_new_ssa32(func);

   pco_mbyp(&b, loaded, reg);
   pco_instr *add = pco_fadd(&b, added, loaded, pco_one);
   pco_mbyp(&b, other, added);

   pco_mbyp(&b, old, reg);
   pco_mbyp(&b, reg, pco_zero);
   pco_instr *mul = pco_fmul(&b, pco_ref_new_ssa32(func), old, pco_one);

   CHECK(pco_opt(func->parent_shader));
   CHECK(pco_refs_are_equal(add->src[0], reg, true));
   CHECK(pco_refs_are_equal(add->dest[0], other, true));
   CHECK(pco_refs_are_equal(mul->src[0], old, true));
   ralloc_free(func->parent_shader);
}

int
main(void)
{
   nir_shader nir = { .info.stage = MESA_SHADER_COMPUTE };
   pco_builder b = test_builder(NULL, &nir);
   pco_func *func = b.func;
   pco_shader *shader = func->parent_shader;

   /* A component in the middle of a collated source keeps that whole source.
    * A repeat can require more channels than the source ref's nominal size.
    */
   pco_ref inputs[] = { pco_ref_chans(pco_zero, 2), pco_one, pco_zero };
   pco_ref v0 = pco_ref_new_ssa(func, 32, 4);
   pco_ref v1 = pco_ref_new_ssa(func, 32, 4);
   pco_instr *collated = pco_vec(&b, v0, ARRAY_SIZE(inputs), inputs);
   pco_instr *repeated = pco_vec(&b, v1, ARRAY_SIZE(inputs), inputs);
   pco_comp(&b, pco_ref_new_ssa32(func), v0, pco_ref_val16(0));
   pco_mov(&b, pco_ref_new_ssa(func, 32, 3), pco_ref_chans(v1, 1), .rpt = 3);

   /* A VEC writing a register is not SSA, even if its register index is v0. */
   pco_ref reg = pco_ref_hwreg_vec(v0.val, PCO_REG_CLASS_TEMP, 4);
   pco_instr *reg_vec = pco_vec(&b, reg, ARRAY_SIZE(inputs), inputs);
   pco_comp(&b, pco_ref_new_ssa32(func), v0, pco_ref_val16(0));

   CHECK(pco_shrink_vecs(shader));
   CHECK(collated->num_srcs == 1 && pco_ref_get_chans(collated->dest[0]) == 2);
   CHECK(repeated->num_srcs == 2 && pco_ref_get_chans(repeated->dest[0]) == 3);
   CHECK(reg_vec->num_srcs == 3 && pco_ref_get_chans(reg_vec->dest[0]) == 4);
   CHECK(!pco_shrink_vecs(shader));

   /* A COMP from a hardware register must not be rewritten from a VEC's
    * scalar sources just because it has the same numeric index.
    */
   pco_ref scalar_inputs[] = { pco_zero, pco_one };
   pco_ref v2 = pco_ref_new_ssa(func, 32, 2);
   reg = pco_ref_hwreg_vec(v2.val, PCO_REG_CLASS_TEMP, 2);
   pco_vec(&b, v2, ARRAY_SIZE(scalar_inputs), scalar_inputs);
   pco_instr *real = pco_comp(&b, pco_ref_new_ssa32(func), v2, pco_ref_val16(0));
   pco_instr *other = pco_comp(&b, pco_ref_new_ssa32(func), reg, pco_ref_val16(1));
   CHECK(!pco_opt_comp_only_vecs(shader));
   CHECK(real->op == PCO_OP_COMP && other->op == PCO_OP_COMP);

   /* Having two real COMPs makes v2 eligible regardless of the register
    * COMP. A vector with the right number of COMPs plus a MOV is not.
    */
   pco_ref replaced[] = { real->dest[0], pco_ref_new_ssa32(func) };
   pco_comp(&b, replaced[1], v2, pco_ref_val16(1));
   pco_ref mixed = pco_ref_new_ssa(func, 32, 2);
   pco_vec(&b, mixed, ARRAY_SIZE(scalar_inputs), scalar_inputs);
   pco_comp(&b, pco_ref_new_ssa32(func), mixed, pco_ref_val16(0));
   pco_comp(&b, pco_ref_new_ssa32(func), mixed, pco_ref_val16(1));
   pco_mov(&b, pco_ref_new_ssa(func, 32, 2), mixed);

   CHECK(pco_opt_comp_only_vecs(shader));
   unsigned seen = 0, mixed_comps = 0;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_MOV) {
         for (unsigned i = 0; i < ARRAY_SIZE(replaced); ++i) {
            if (pco_refs_are_equal(instr->dest[0], replaced[i], false)) {
               CHECK(pco_refs_are_equal(instr->src[0], scalar_inputs[i], false));
               seen |= 1U << i;
            }
         }
      } else if (instr->op == PCO_OP_COMP &&
                 pco_refs_are_equal(instr->src[0], mixed, false)) {
         ++mixed_comps;
      }
   }
   CHECK(seen == 3 && mixed_comps == 2 && other->op == PCO_OP_COMP);
   CHECK(!pco_opt_comp_only_vecs(shader));

   ralloc_free(shader);
   check_vreg_copies();
   return EXIT_SUCCESS;
}
