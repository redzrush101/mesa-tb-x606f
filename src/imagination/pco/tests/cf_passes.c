/* SPDX-License-Identifier: MIT */

#include "pco.h"
#include "pco_builder.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

static pco_block *
make_block(pco_func *func, pco_cf_node *parent, struct list_head *body)
{
   pco_block *block = pco_block_create(func);
   block->cf_node.parent = parent;
   list_addtail(&block->cf_node.link, body);
   return block;
}

static void
add_if(pco_func *func, pco_ref cond, pco_ref dest)
{
   pco_if *pif = pco_if_create(func);
   pif->cf_node.parent = &func->cf_node;
   pif->cond = cond;
   list_addtail(&pif->cf_node.link, &func->body);
   make_block(func, &func->cf_node, &func->body);

   pco_block *then = make_block(func, &pif->cf_node, &pif->then_body);
   then->cf_node.flag = PCO_CF_NODE_FLAG_IF_THEN;
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(then));
   pco_mov(&b, dest, pco_one);
}

static bool
ssa_defined(pco_func *func, pco_ref ref)
{
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (dest, instr) {
         if (dest->val == ref.val)
            return true;
      }
   }
   return false;
}

static pco_ref
compare(pco_builder *b)
{
   pco_ref cond = pco_ref_new_ssa(b->func, 1, 1);
   pco_bcmp(b, cond, pco_ref_hwreg(0, PCO_REG_CLASS_TEMP), pco_zero,
            .tst_op_main = PCO_TST_OP_MAIN_EQUAL,
            .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   return cond;
}

static void
test_if_uses(void)
{
   nir_shader nir = { .info.stage = MESA_SHADER_COMPUTE };
   pco_shader *shader = pco_shader_create(NULL, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *entry = make_block(func, &func->cf_node, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(entry));

   pco_ref cond = compare(&b);
   pco_ref copy = pco_ref_new_ssa(func, 1, 1);
   pco_mov(&b, copy, cond);

   pco_ref standalone = compare(&b);
   pco_ref standalone_copy = pco_ref_new_ssa(func, 1, 1);
   pco_mov(&b, standalone_copy, standalone);

   add_if(func, cond, pco_ref_new_vreg(func));
   add_if(func, copy, pco_ref_new_vreg(func));

   CHECK(pco_opt(shader));
   /* An if condition is a use distinct from the MOV. */
   CHECK(ssa_defined(func, cond) && ssa_defined(func, copy));
   /* Back-propagation is still allowed for an actual single use. */
   CHECK(!ssa_defined(func, standalone) && ssa_defined(func, standalone_copy));

   ralloc_free(shader);
}

static void
test_else_only(bool predicated)
{
   nir_shader nir = { .info.stage = MESA_SHADER_COMPUTE };
   pco_shader *shader = pco_shader_create(NULL, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   make_block(func, &func->cf_node, &func->body);

   pco_if *pif = pco_if_create(func);
   pif->cf_node.parent = &func->cf_node;
   pif->cond = pco_zero;
   list_addtail(&pif->cf_node.link, &func->body);

   pco_block *first = make_block(func, &pif->cf_node, &pif->else_body);
   first->cf_node.flag = PCO_CF_NODE_FLAG_IF_ELSE;
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(first));
   pco_instr *mbyp = pco_mbyp(&b, pco_ref_new_vreg(func), pco_one);
   pco_block *last = first;
   if (!predicated) {
      last = make_block(func, &pif->cf_node, &pif->else_body);
      last->cf_node.flag = PCO_CF_NODE_FLAG_IF_ELSE;
      b.cursor = pco_cursor_after_block(last);
      pco_mbyp(&b, pco_ref_new_vreg(func), pco_zero);
   }
   make_block(func, &func->cf_node, &func->body);

   CHECK(pco_cf(shader));
   CHECK(pco_ref_is_null(pif->cond) && pif->pred_exec == predicated);
   CHECK(list_is_empty(&pif->else_body));
   CHECK(pco_cf_node_head(&pif->then_body) == &first->cf_node);
   CHECK(pco_cf_node_tail(&pif->then_body) == &last->cf_node);
   CHECK(first->cf_node.flag == PCO_CF_NODE_FLAG_IF_THEN);
   CHECK(last->cf_node.flag == PCO_CF_NODE_FLAG_IF_THEN);

   if (predicated) {
      CHECK(pco_instr_get_exec_cnd(mbyp) == PCO_EXEC_CND_E1_Z1);
   } else {
      bool inverted_guard = false;
      pco_block *prologue = pco_cf_node_as_block(pco_cf_node_head(&pif->prologue));
      pco_foreach_instr_in_block (instr, prologue) {
         inverted_guard |= instr->op == PCO_OP_CNDST &&
                           pco_instr_get_cnd(instr) == PCO_CND_P0_TRUE;
      }
      CHECK(inverted_guard);
   }

   ralloc_free(shader);
}

static void
test_hw_comp_if_use(void)
{
   nir_shader nir = { .info.stage = MESA_SHADER_COMPUTE };
   pco_shader *shader = pco_shader_create(NULL, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *entry = make_block(func, &func->cf_node, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(entry));

   pco_ref input = pco_ref_hwreg_vec(8, PCO_REG_CLASS_TEMP, 2);
   pco_ref cond = pco_ref_new_ssa32(func);
   pco_ref part = pco_ref_new_ssa32(func);
   pco_comp(&b, cond, input, pco_ref_val16(1));
   pco_comp(&b, part, cond, pco_ref_val16(0));
   pco_instr *read = pco_mbyp(&b, pco_ref_new_vreg(func), pco_ref_neg(part));

   add_if(func, cond, pco_ref_new_vreg(func));

   CHECK(pco_opt(shader));
   CHECK(ssa_defined(func, cond) && !ssa_defined(func, part));
   CHECK(pco_refs_are_equal(
      read->src[0], pco_ref_neg(pco_ref_hwreg(9, PCO_REG_CLASS_TEMP)), false));

   ralloc_free(shader);
}

static void
test_modifier_use_order(void)
{
   nir_shader nir = { .info.stage = MESA_SHADER_COMPUTE };
   pco_shader *shader = pco_shader_create(NULL, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *entry = make_block(func, &func->cf_node, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(entry));

   pco_ref base_a = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
   pco_ref base_b = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);
   pco_ref neg = pco_ref_new_ssa32(func);
   pco_ref floor = pco_ref_new_ssa32(func);
   pco_fneg(&b, neg, base_a);
   pco_fflr(&b, floor, base_b);
   pco_instr *use = pco_fadd(&b, pco_ref_new_ssa32(func), neg, floor);

   CHECK(pco_opt(shader));
   /* Both modifiers compete for src0. The later definition wins. */
   CHECK(pco_refs_are_equal(use->src[0], pco_ref_flr(base_b), false));
   CHECK(use->src[1].val == neg.val && pco_ref_is_ssa(use->src[1]));

   ralloc_free(shader);
}

int
main(void)
{
   test_if_uses();
   test_else_only(true);
   test_else_only(false);
   test_modifier_use_order();
   test_hw_comp_if_use();
   return EXIT_SUCCESS;
}
