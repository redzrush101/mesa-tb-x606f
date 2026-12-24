/* SPDX-License-Identifier: MIT */

#include "hwdef/rogue_hw_utils.h"
#include "pco_test_helpers.h"

static nir_shader nir = {
   .info.stage = MESA_SHADER_FRAGMENT,
   .info.internal = true,
};

static void
emit_pieces(pco_builder *b, pco_ref *pieces, unsigned count)
{
   for (unsigned i = 0; i < count; ++i) {
      pieces[i] = pco_ref_new_ssa32(b->func);
      pco_mbyp(b, pieces[i], pco_ref_hwreg(i, PCO_REG_CLASS_CONST));
   }
}

static void
test_shared_vector(pco_ctx *ctx, unsigned chans)
{
   pco_builder b = test_builder(ctx, &nir);
   pco_func *func = b.func;
   pco_shader *shader = func->parent_shader;

   pco_ref pieces[6];
   CHECK(chans <= ARRAY_SIZE(pieces));
   emit_pieces(&b, pieces, chans);
   pco_ref shared = pco_ref_new_ssa(func, 32, chans);
   pco_vec(&b, shared, chans, pieces);
   pco_ref y = pco_ref_new_ssa32(func);
   pco_ref z = pco_ref_new_ssa32(func);
   pco_instr *write_y = pco_mbyp(&b, y, pco_zero);
   pco_instr *write_z = pco_mbyp(&b, z, pco_one);
   pco_ref a = pco_ref_new_ssa(func, 32, chans + 1);
   pco_ref c = pco_ref_new_ssa(func, 32, chans + 1);
   pco_ref a_sources[] = { shared, y };
   pco_ref c_sources[] = { shared, z };
   pco_vec(&b, a, ARRAY_SIZE(a_sources), a_sources);
   pco_vec(&b, c, ARRAY_SIZE(c_sources), c_sources);
   pco_ref read_a = pco_ref_new_ssa32(func);
   pco_ref read_c = pco_ref_new_ssa32(func);
   pco_comp(&b, read_a, a, pco_ref_val16(chans));
   pco_comp(&b, read_c, c, pco_ref_val16(chans));
   pco_instr *out_a =
      pco_mbyp(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), read_a);
   pco_instr *out_c =
      pco_mbyp(&b, pco_ref_hwreg(1, PCO_REG_CLASS_PIXOUT), read_c);

   CHECK(pco_ra(shader));
   /* Narrow shared sources are copied; wide sources are expanded. The
    * following scalar still belongs to the same logical vector component.
    */
   CHECK(pco_refs_are_equal(write_y->dest[0], out_a->src[0], true));
   CHECK(pco_refs_are_equal(write_z->dest[0], out_c->src[0], true));

   ralloc_free(shader);
}

static unsigned
test_pressure(pco_ctx *ctx, unsigned narrow_count, bool expire_wide)
{
   pco_builder b = test_builder(ctx, &nir);
   pco_func *func = b.func;
   pco_shader *shader = func->parent_shader;

   pco_ref pieces[16];
   emit_pieces(&b, pieces, ARRAY_SIZE(pieces));
   pco_ref wide = pco_ref_new_ssa(func, 32, ARRAY_SIZE(pieces));
   pco_vec(&b, wide, ARRAY_SIZE(pieces), pieces);
   pco_ref lane = pco_ref_new_ssa32(func);
   pco_comp(&b, lane, wide, pco_ref_val16(4));

   pco_ref output = pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT);
   if (expire_wide)
      pco_mbyp(&b, output, lane);

   pco_ref narrow[9];
   CHECK(narrow_count <= ARRAY_SIZE(narrow));
   emit_pieces(&b, narrow, narrow_count);
   if (!expire_wide)
      pco_mbyp(&b, output, lane);

   for (unsigned i = 0; i < narrow_count; ++i)
      pco_mbyp(&b, output, narrow[i]);

   CHECK(pco_ra(shader));
   CHECK(func->temps <= rogue_get_temps(ctx->dev_info));
   unsigned temps = func->temps;
   ralloc_free(shader);
   return temps;
}

static void
test_spill_info(pco_ctx *ctx, unsigned free_shared)
{
   pco_builder b = test_builder(ctx, &nir);
   pco_shader *shader = b.func->parent_shader;
   const unsigned live = rogue_get_temps(ctx->dev_info) + 1;
   pco_ref *values = ralloc_array(shader, pco_ref, live);
   shader->data.common.shareds = 11;
   shader->spill_shared_limit = shader->data.common.shareds + free_shared;

   for (unsigned i = 0; i < live; i++) {
      values[i] = pco_ref_new_ssa32(b.func);
      pco_mbyp(&b, values[i], pco_zero);
   }
   for (unsigned i = 0; i < live; i++)
      pco_mbyp(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), values[i]);

   CHECK(pco_ra(shader) == (free_shared >= 3));
   CHECK(shader->ra_failed == (free_shared < 3));
   const pco_common_data *common = &shader->data.common;
   if (free_shared >= 3) {
      CHECK(common->shareds == 14 && common->spill_info.start == 11);
      CHECK(common->spill_info.count == 3 && common->spilled_temps);
   } else {
      CHECK(common->shareds == 11 && !common->spill_info.count);
   }
   ralloc_free(shader);
}

/* Several spilled operands of one instruction must not share a register, and
 * operand modifiers must survive the replacement.
 */
static void
test_spill_operands(pco_ctx *ctx)
{
   pco_builder b = test_builder(ctx, &nir);
   pco_func *func = b.func;
   pco_shader *shader = func->parent_shader;
   shader->is_internal = false;
   shader->data.common.shareds = 8;
   shader->spill_shared_limit = 11;

   pco_ref x = pco_ref_new_ssa32(func);
   pco_ref y = pco_ref_new_ssa32(func);
   pco_ref v = pco_ref_new_vreg(func);
   pco_mbyp(&b, x, pco_one);
   pco_mbyp(&b, y, pco_zero);
   pco_mbyp(&b, v, pco_one);
   pco_ref sum = pco_ref_new_ssa32(func);
   pco_instr *add = pco_fadd(&b, sum, pco_ref_neg(x), y);
   pco_instr *mul =
      pco_fmul(&b, pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT), sum, v);
   pco_ref addr = pco_ref_new_ssa(func, 32, 2);
   pco_ref addr_comps[] = {
      pco_ref_hwreg(3, PCO_REG_CLASS_SHARED),
      pco_ref_hwreg(4, PCO_REG_CLASS_SHARED),
   };
   pco_vec(&b, addr, ARRAY_SIZE(addr_comps), addr_comps);
   pco_ld(&b,
          pco_ref_hwreg(1, PCO_REG_CLASS_PIXOUT),
          pco_ref_drc(PCO_DRC_0),
          pco_ref_imm8(1),
          addr);
   pco_index(shader, false);

   const uint64_t debug = pco_debug;
   pco_debug |= PCO_DEBUG_RA_FORCE_SPILL;
   CHECK(pco_ra(shader) && !shader->ra_failed);
   pco_debug = debug;

   CHECK(shader->data.common.spilled_temps == 4);
   CHECK(add->src[0].val != add->src[1].val);
   CHECK(add->src[0].neg && !add->src[1].neg);
   CHECK(mul->src[0].val != mul->src[1].val);
   /* The base, address and data registers stay reserved. */
   for (unsigned i = 0; i < 2; ++i)
      CHECK(add->src[i].val >= 5 && mul->src[i].val >= 5);

   /* Only allocated registers move past them, and all of them are counted. */
   unsigned addr_srcs = 0;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_MBYP &&
          pco_ref_get_reg_class(instr->src[0]) == PCO_REG_CLASS_SHARED) {
         CHECK(instr->src[0].val == 3 + addr_srcs);
         ++addr_srcs;
      }
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_temp(*pdest))
            CHECK(pdest->val + pco_ref_get_chans(*pdest) <= func->temps);
      }
   }
   CHECK(addr_srcs == 2);

   ralloc_free(shader);
}

int
main(void)
{
   struct pvr_device_info dev;
   pco_ctx *ctx = test_context("ge8320", &dev);
   test_case = "wide shared vector";
   test_shared_vector(ctx, 6);
   test_case = "narrow shared vector";
   test_shared_vector(ctx, 2);

   test_case = "preferred TEMP tier";
   CHECK(rogue_get_optimal_temps(&dev) == 24);

   /* Account for the wide vector just once and only while it is live. */
   CHECK(test_pressure(ctx, 8, false) == 24);
   CHECK(test_pressure(ctx, 9, false) == 25);
   CHECK(test_pressure(ctx, 9, true) < 24);

   test_case = "spill shared-register capacity";
   test_spill_info(ctx, 2);
   test_spill_info(ctx, 3);
   test_case = "spilled operands";
   test_spill_operands(ctx);

   ralloc_free(ctx);
   return EXIT_SUCCESS;
}
