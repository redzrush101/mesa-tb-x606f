/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ir.c
 *
 * \brief PCO IR-specific functions.
 */

#include "pco.h"
#include "pco_internal.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * \brief Runs passes on a PCO shader.
 *
 * \param[in] ctx PCO compiler context.
 * \param[in,out] shader PCO shader.
 */
bool pco_process_ir_checked(pco_ctx *ctx, pco_shader *shader,
                            unsigned spill_shared_limit)
{
   shader->spill_shared_limit = spill_shared_limit;
   pco_validate_shader(shader, "before passes");

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt);

   bool progress;
   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   PCO_PASS(_, shader, pco_bool);
   PCO_PASS(_, shader, pco_cf);

   PCO_PASS(_, shader, pco_shrink_vecs);

   PCO_PASS(_, shader, pco_const_imms);
   PCO_PASS(_, shader, pco_opt_comp_only_vecs);
   pco_validate_shader(shader, "after vec passes");
   PCO_PASS(_, shader, pco_opt);

   do {
      progress = false;
      PCO_PASS(progress, shader, pco_dce);
   } while (progress);

   /* TODO: schedule after RA instead as e.g. vecs may no longer be the first
    * time a drc result is used.
    */
   PCO_PASS(_, shader, pco_schedule);
   PCO_PASS(_, shader, pco_pre_ra_legalize);
   PCO_PASS(_, shader, pco_ra);
   if (shader->ra_failed)
      return false;
   PCO_PASS(_, shader, pco_post_ra_legalize);
   PCO_PASS(_, shader, pco_end);
   /* The optional scheduling passes also honor PCO_PASS's skip predicate
    * when called directly, and use it in the pipeline cache options.
    */
   PCO_PASS(_, shader, pco_delay_wdf);
   PCO_PASS(_, shader, pco_group_instrs);

   pco_validate_shader(shader, "after passes");

   if (pco_should_print_shader(shader))
      pco_print_shader(shader, stdout, "after passes");

   return true;
}

/* Legacy callers do not have a recoverable failure path. Never let them
 * encode unallocated IR or a shader with an unbound spill address.
 */
void pco_process_ir(pco_ctx *ctx, pco_shader *shader)
{
   if (!pco_process_ir_checked(ctx, shader, 0))
      abort();
}
