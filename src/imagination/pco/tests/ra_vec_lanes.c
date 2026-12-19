/* SPDX-License-Identifier: MIT */

#include "common/pvr_device_info.h"
#include "hwdef/rogue_hw_utils.h"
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

static void
test_shared_vector(unsigned chans)
{
   struct pvr_device_info dev;
   struct pvr_device_runtime_info runtime = { 0 };
   CHECK(pvr_device_info_init_public_name(&dev, "ge8320"));
   pco_ctx *ctx = pco_ctx_create(&dev, &runtime, NULL);
   nir_shader nir = {
      .info.stage = MESA_SHADER_FRAGMENT,
      .info.internal = true,
   };
   pco_shader *shader = pco_shader_create(ctx, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *entry = pco_block_create(func);
   entry->cf_node.parent = &func->cf_node;
   list_addtail(&entry->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(entry));

   pco_ref pieces[6];
   CHECK(chans <= ARRAY_SIZE(pieces));
   for (unsigned i = 0; i < chans; ++i) {
      pieces[i] = pco_ref_new_ssa32(func);
      pco_mbyp(&b, pieces[i], pco_ref_hwreg(i, PCO_REG_CLASS_CONST));
   }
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
   ralloc_free(ctx);
}

static unsigned
test_pressure(pco_ctx *ctx, unsigned narrow_count, bool expire_wide)
{
   nir_shader nir = {
      .info.stage = MESA_SHADER_FRAGMENT,
      .info.internal = true,
   };
   pco_shader *shader = pco_shader_create(ctx, &nir, NULL);
   pco_func *func = pco_func_create(shader, PCO_FUNC_TYPE_ENTRYPOINT, 0);
   pco_block *entry = pco_block_create(func);
   entry->cf_node.parent = &func->cf_node;
   list_addtail(&entry->cf_node.link, &func->body);
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(entry));

   pco_ref pieces[16];
   for (unsigned i = 0; i < ARRAY_SIZE(pieces); ++i) {
      pieces[i] = pco_ref_new_ssa32(func);
      pco_mbyp(&b, pieces[i], pco_ref_hwreg(i, PCO_REG_CLASS_CONST));
   }
   pco_ref wide = pco_ref_new_ssa(func, 32, ARRAY_SIZE(pieces));
   pco_vec(&b, wide, ARRAY_SIZE(pieces), pieces);
   pco_ref lane = pco_ref_new_ssa32(func);
   pco_comp(&b, lane, wide, pco_ref_val16(4));

   pco_ref output = pco_ref_hwreg(0, PCO_REG_CLASS_PIXOUT);
   if (expire_wide)
      pco_mbyp(&b, output, lane);

   pco_ref narrow[9];
   CHECK(narrow_count <= ARRAY_SIZE(narrow));
   for (unsigned i = 0; i < narrow_count; ++i) {
      narrow[i] = pco_ref_new_ssa32(func);
      pco_mbyp(&b, narrow[i], pco_ref_hwreg(i, PCO_REG_CLASS_CONST));
   }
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

int
main(void)
{
   test_shared_vector(6);
   test_shared_vector(2);

   struct pvr_device_info dev;
   struct pvr_device_runtime_info runtime = { 0 };
   CHECK(pvr_device_info_init_public_name(&dev, "ge8320"));
   CHECK(rogue_get_optimal_temps(&dev) == 24);
   pco_ctx *ctx = pco_ctx_create(&dev, &runtime, NULL);

   /* Account for the wide vector just once and only while it is live. */
   CHECK(test_pressure(ctx, 8, false) == 24);
   CHECK(test_pressure(ctx, 9, false) == 25);
   CHECK(test_pressure(ctx, 9, true) < 24);

   ralloc_free(ctx);
   return EXIT_SUCCESS;
}
