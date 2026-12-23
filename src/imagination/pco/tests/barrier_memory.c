/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "nir_builder.h"
#include "pco_test_helpers.h"

static nir_builder
fixture(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                   "%s", test_case);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 4;
   return b;
}

static void
check_barriers(nir_shader *shader, unsigned helpers, unsigned slots,
               unsigned counter)
{
   unsigned instances = 0, slot_checks = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(intr->intrinsic != nir_intrinsic_barrier);
            if (intr->intrinsic == nir_intrinsic_load_instance_num_pco)
               instances++;
            if (helpers && (intr->intrinsic == nir_intrinsic_load_shared ||
                            intr->intrinsic == nir_intrinsic_store_shared)) {
               nir_src *offset = nir_get_io_offset_src(intr);
               CHECK(nir_src_is_const(*offset));
               CHECK(nir_src_as_uint(*offset) == counter ||
                     nir_src_as_uint(*offset) == counter + 4);
            }
         } else if (helpers && instr->type == nir_instr_type_alu) {
            /* usclib is inlined from serialized NIR. Each rendezvous has
             * a comparison between the counter and the slot count.
             */
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_ine)
               continue;
            for (unsigned i = 0; i < 2; i++) {
               nir_src a = alu->src[i].src, b = alu->src[1 - i].src;
               if (!nir_src_is_const(a) ||
                   nir_def_instr(b.ssa)->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_def_as_intrinsic(b.ssa);
               CHECK(intr->intrinsic == nir_intrinsic_load_shared);
               CHECK(nir_src_as_uint(intr->src[0]) == counter);
               CHECK(nir_src_as_uint(a) == slots);
               slot_checks++;
            }
         }
      }
   }
   CHECK(instances == helpers);
   CHECK(slot_checks == helpers);
}

static void
test_gl(const char *name, unsigned semantics, nir_variable_mode modes)
{
   test_case = name;
   nir_builder b = fixture();
   pco_data data = { 0 };
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *ssbo = nir_load_ssbo(&b, 1, 32, zero, zero, .align_mul = 4,
                                .access = ACCESS_CAN_REORDER | ACCESS_RESTRICT);
   nir_def *shared = nir_load_shared(&b, 1, 32, zero, .align_mul = 4);
   if (semantics)
      nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP, semantics, modes);
   nir_intrinsic_instr *store = nir_store_shared(&b, ssbo, zero, .align_mul = 4);
   nir_store_ssbo(&b, shared, zero, zero, .align_mul = 4);

   nir_validate_shader(b.shader, "before GL barrier lowering");
   CHECK(pco_nir_lower_barriers(b.shader, &data, true) == !!semantics);
   nir_validate_shader(b.shader, "after GL barrier lowering");
   check_barriers(b.shader, 0, 0, 0);
   CHECK(data.common.uses.barriers == !!semantics);
   CHECK(!data.common.uses.usclib);

   const unsigned ordered = ACCESS_COHERENT | ACCESS_VOLATILE;
   CHECK(nir_intrinsic_access(nir_def_as_intrinsic(ssbo)) ==
         (ACCESS_RESTRICT | ((modes & nir_var_mem_ssbo) ? ordered : ACCESS_CAN_REORDER)));
   const unsigned shared_flags = (modes & nir_var_mem_shared) ? ordered : 0;
   CHECK(nir_intrinsic_access(nir_def_as_intrinsic(shared)) == shared_flags);
   CHECK(nir_intrinsic_access(store) == shared_flags);

   CHECK(pco_nir_lower_shared_io_to_global(b.shader, 1));
   nir_validate_shader(b.shader, "after shared spill lowering");
   unsigned spilled = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_2x32 ||
             intr->intrinsic == nir_intrinsic_store_global_2x32) {
            CHECK(nir_intrinsic_access(intr) == shared_flags);
            spilled++;
         }
      }
   }
   CHECK(spilled == 2);
   ralloc_free(b.shader);
}

static void
test_vulkan(void)
{
   test_case = "Vulkan directional MAKE_AVAILABLE / MAKE_VISIBLE";
   nir_builder b = fixture();
   pco_data data = { 0 };
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *before = nir_load_ssbo(&b, 1, 32, zero, zero, .align_mul = 4);
   nir_intrinsic_instr *prior = nir_store_ssbo(&b, before, zero, zero, .align_mul = 4);
   nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP,
               NIR_MEMORY_RELEASE | NIR_MEMORY_MAKE_AVAILABLE, nir_var_mem_ssbo);
   nir_barrier(&b, SCOPE_NONE, SCOPE_WORKGROUP,
               NIR_MEMORY_ACQUIRE | NIR_MEMORY_MAKE_VISIBLE, nir_var_mem_ssbo);
   nir_def *after = nir_load_ssbo(&b, 1, 32, zero, zero, .align_mul = 4);
   nir_intrinsic_instr *later = nir_store_ssbo(&b, after, zero, zero, .align_mul = 4);

   nir_validate_shader(b.shader, "before Vulkan barrier lowering");
   CHECK(pco_nir_lower_barriers(b.shader, &data, false));
   nir_validate_shader(b.shader, "after Vulkan barrier lowering");
   check_barriers(b.shader, 0, 0, 0);
   CHECK(data.common.uses.barriers);
   CHECK(!data.common.uses.usclib);
   CHECK(nir_intrinsic_access(nir_def_as_intrinsic(before)) == 0);
   CHECK(nir_intrinsic_access(prior) == ACCESS_COHERENT);
   CHECK(nir_intrinsic_access(nir_def_as_intrinsic(after)) == ACCESS_COHERENT);
   CHECK(nir_intrinsic_access(later) == 0);
   ralloc_free(b.shader);
}

static void
test_execution(mesa_scope scope, unsigned x, unsigned y, unsigned z,
               unsigned slots)
{
   char name[64];
   snprintf(name, sizeof(name), "scope %u, %ux%ux%u", (unsigned)scope, x, y, z);
   test_case = name;
   nir_builder b = fixture();
   pco_data data = { 0 };
   b.shader->info.shared_size = 5;
   b.shader->info.workgroup_size[0] = x;
   b.shader->info.workgroup_size[1] = y;
   b.shader->info.workgroup_size[2] = z;
   for (unsigned i = 0; i < 2; i++)
      nir_barrier(&b, scope, SCOPE_NONE, 0, 0);

   nir_validate_shader(b.shader, "before execution barrier lowering");
   CHECK(pco_nir_lower_barriers(b.shader, &data, true));
   nir_validate_shader(b.shader, "after execution barrier lowering");
   check_barriers(b.shader, slots ? 2 : 0, slots, 8);
   CHECK(data.common.uses.barriers);
   CHECK(data.common.uses.usclib == !!slots);
   CHECK(b.shader->info.zero_initialize_shared_memory == !!slots);
   CHECK(b.shader->info.shared_size == (slots ? 16 : 5));
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   test_gl("GL no barrier", 0, 0);
   test_gl("GL SSBO acquire", NIR_MEMORY_ACQUIRE, nir_var_mem_ssbo);
   test_gl("GL shared release", NIR_MEMORY_RELEASE, nir_var_mem_shared);
   test_gl("GL shared and SSBO acquire/release", NIR_MEMORY_ACQ_REL,
           nir_var_mem_shared | nir_var_mem_ssbo);
   test_vulkan();
   test_execution(SCOPE_INVOCATION, 64, 1, 1, 0);
   test_execution(SCOPE_SUBGROUP, 64, 1, 1, 0);
   test_execution(SCOPE_WORKGROUP, 1, 1, 1, 0);
   test_execution(SCOPE_WORKGROUP, 31, 1, 1, 0);
   test_execution(SCOPE_WORKGROUP, 2, 4, 4, 0);
   test_execution(SCOPE_WORKGROUP, 3, 11, 1, 2);
   test_execution(SCOPE_WORKGROUP, 8, 8, 1, 2);
   test_execution(SCOPE_WORKGROUP, 8, 4, 4, 4);
   glsl_type_singleton_decref();
   return EXIT_SUCCESS;
}
