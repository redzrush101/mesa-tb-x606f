/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_opt.c
 *
 * \brief PCO optimization passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

/** Source use. */
struct pco_use {
   pco_instr *instr;
   pco_ref *psrc;
};

/** Shared optimization context. */
struct pco_opt_ctx {
   void *mem_ctx;
   struct util_dynarray mods;
};

struct prep_mod {
   unsigned order;
   enum pco_op op;
};

static bool
prep_mod_use(pco_instr *instr, enum pco_op op, unsigned src)
{
   const unsigned other = 1 - src;
   bool can_apply, can_swap;

   switch (op) {
   case PCO_OP_FNEG:
      can_apply = pco_instr_src_has_neg(instr, src);
      can_swap = pco_instr_src_has_neg(instr, other);
      break;

   case PCO_OP_FABS:
      can_apply = pco_instr_src_has_abs(instr, src);
      can_swap = pco_instr_src_has_abs(instr, other);
      break;

   case PCO_OP_FFLR:
      can_apply = pco_instr_src_has_flr(instr, src);
      can_swap = pco_instr_src_has_flr(instr, other);
      break;

   default:
      UNREACHABLE("");
   }

   if (can_apply || !can_swap)
      return false;

   pco_ref tmp = instr->src[src];
   instr->src[src] = instr->src[other];
   instr->src[other] = tmp;
   return true;
}

/* Place modifiers on compatible operands of commutative instructions.
 * Apply competing modifiers in definition order, as with a forward
 * walk over the modifier definitions and their consumers.
 */
static bool
prep_mod_consumers(pco_func *func, const struct prep_mod *mods)
{
   bool progress = false;

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL)
         continue;

      assert(instr->num_srcs == 2);
      const struct prep_mod *match[2];
      for (unsigned s = 0; s < 2; ++s) {
         pco_ref src = instr->src[s];
         match[s] = pco_ref_is_ssa(src) && mods[src.val].order
                       ? &mods[src.val] : NULL;
      }

      if (match[0] == match[1])
         continue;

      unsigned first = 0;
      if (!match[0] || (match[1] && match[1]->order < match[0]->order))
         first = 1;
      bool swapped = prep_mod_use(instr, match[first]->op, first);
      progress |= swapped;

      unsigned second = 1 - first;
      if (match[second])
         progress |= prep_mod_use(instr, match[second]->op,
                                  swapped ? first : second);
   }

   return progress;
}

static bool pco_opt_prep_mods(pco_shader *shader, struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_init(&ctx->mods, ctx->mem_ctx);

   pco_foreach_func_in_shader (func, shader) {
      struct prep_mod *mods = NULL;
      unsigned order = 0;

      pco_foreach_instr_in_func_safe (mod, func) {
         if (mod->op != PCO_OP_FNEG && mod->op != PCO_OP_FABS &&
             mod->op != PCO_OP_FFLR)
            continue;

         if (pco_ref_is_ssa(mod->dest[0])) {
            if (!mods)
               mods = rzalloc_array(ctx->mem_ctx, struct prep_mod,
                                    func->next_ssa);
            mods[mod->dest[0].val] =
               (struct prep_mod){ .order = ++order, .op = mod->op };
         }

         /* Rewrite the mod op to a mov. */
         pco_ref src = mod->src[0];
         switch (mod->op) {
         case PCO_OP_FNEG:
            src = pco_ref_neg(src);
            break;

         case PCO_OP_FABS:
            src = pco_ref_abs(src);
            break;

         case PCO_OP_FFLR:
            src = pco_ref_flr(src);
            break;

         default:
            UNREACHABLE("");
         }

         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(mod));
         pco_instr *mov = pco_mov(&b, mod->dest[0], src);
         util_dynarray_append(&ctx->mods, mov);
         pco_instr_delete(mod);

         progress = true;
      }

      if (mods) {
         progress |= prep_mod_consumers(func, mods);
         ralloc_free(mods);
      }
   }

   return progress;
}

/**
 * \brief Lowers modifiers to hardware instructions.
 *
 * \param[in,out] shader PCO shader.
 * \param[in,out] ctx Shared optimization context.
 * \return True if any instructions were modified.
 */
static inline bool pco_opt_lower_mods(pco_shader *shader,
                                      struct pco_opt_ctx *ctx)
{
   bool progress = false;

   util_dynarray_foreach (&ctx->mods, pco_instr *, pmod) {
      pco_instr *mod = *pmod;

      pco_builder b =
         pco_builder_create(mod->parent_func, pco_cursor_before_instr(mod));

      if (mod->src[0].flr)
         pco_fadd(&b, mod->dest[0], mod->src[0], pco_nzero);
      else
         pco_mbyp(&b, mod->dest[0], mod->src[0]);

      pco_instr_delete(mod);

      progress = true;
   }

   return progress;
}

/**
 * \brief Checks if an instruction can be back-propagated.
 *
 * \param[in] to Instruction being back-propagated to.
 * \param[in] from Instruction being back-propagated from.
 * \return True if from can be back-propagated.
 */
static inline bool can_back_prop_instr(const pco_instr *to,
                                       const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Ensure any op mods set in from can also be set in to. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod) &&
          !pco_instr_has_mod(to, mod))
         return false;
   }

   return true;
}

/**
 * \brief Transfers any op mods that have been set.
 *
 * \param[in] to Instruction receiving the op mods.
 * \param[in] from Instruction providing the op mods.
 */
static inline void xfer_set_op_mods(pco_instr *to, const pco_instr *from)
{
   const struct pco_op_info *info = &pco_op_info[from->op];

   /* Transfer set op mods. */
   u_foreach_bit64 (mod, info->mods) {
      if (pco_instr_has_mod(from, mod) && pco_instr_mod_is_set(from, mod)) {
         assert(pco_instr_has_mod(to, mod));
         pco_instr_set_mod(to, mod, pco_instr_get_mod(from, mod));
      }
   }
}

/* Register intrinsics translate to MBYP rather than MOV so that the
 * unrestricted SSA copy passes do not propagate mutable operands. */
static bool is_skip_target(pco_instr *instr)
{
   pco_instr *prev = pco_prev_instr(instr);
   return prev && prev->op == PCO_OP_BR_SKIP_NEXT;
}

static bool is_plain_vreg_alu(pco_instr *instr)
{
   if (instr->parent_func->parent_shader->stage != MESA_SHADER_FRAGMENT ||
       instr->parent_func->parent_shader->is_internal || is_skip_target(instr))
      return false;

   switch (instr->op) {
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
      return pco_instr_has_plain_scalar_alu_shape(instr);
   default:
      return false;
   }
}

static bool is_plain_vreg_copy(pco_instr *instr)
{
   return instr->op == PCO_OP_MBYP &&
          !is_skip_target(instr) &&
          pco_instr_has_plain_scalar_alu_shape(instr) &&
          pco_ref_is_scalar(instr->dest[0]) &&
          pco_ref_get_bits(instr->dest[0]) == 32 &&
          !pco_ref_has_mods_set(instr->dest[0]) &&
          !pco_ref_has_mods_set(instr->src[0]);
}

/**
 * \brief Tries to back-propagate an instruction.
 *
 * \param[in] uses Global list of uses.
 * \param[in] instr Instruction to try and back-propagate.
 * \return True if back-propagation was successful.
 */
static inline bool try_back_prop_instr(struct pco_use *uses, pco_instr *instr)
{
   pco_ref *pdest_to = &instr->dest[0];
   if (instr->num_dests != 1 || !pco_ref_is_ssa(*pdest_to))
      return false;

   struct pco_use *use = &uses[pdest_to->val];
   if (!use->instr)
      return false;

   /* TODO: allow propagating instructions which can have their dest/op
    * modifiers set to perform the same operations as use source modifiers.
    *
    * Make sure to check in can_back_prop_instr when implementing this.
    * We're fine for now since mov has no settable dest mods.
    */
   if (pco_ref_has_mods_set(*use->psrc))
      return false;

   if (use->instr->op != PCO_OP_MOV &&
       !(is_plain_vreg_alu(instr) && is_plain_vreg_copy(use->instr) &&
         pco_ref_is_vreg(use->instr->dest[0]) &&
         !pco_ref_has_mods_set(*pdest_to) &&
         instr->parent_block == use->instr->parent_block &&
         !pco_is_last_instr(instr) && pco_next_instr(instr) == use->instr))
      return false;

   if (!can_back_prop_instr(instr, use->instr))
      return false;

   pco_ref *pdest_from = &use->instr->dest[0];

   if (pco_ref_is_idx_reg(*pdest_from))
      return false;

   if (pco_ref_is_reg(*pdest_from) &&
       pco_ref_get_reg_class(*pdest_from) == PCO_REG_CLASS_PIXOUT) {
      return false;

      bool has_isp_fb = false;

      pco_foreach_instr_in_func_from_rev (rev_instr, use->instr) {
         if (rev_instr == instr)
            break;

         if (rev_instr->op == PCO_OP_ALPHAF || rev_instr->op == PCO_OP_DEPTHF) {
            has_isp_fb = true;
            break;
         }
      }

      if (has_isp_fb)
         return false;

      /* Don't move pixout regs into instructions that already use them. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_reg(*psrc) &&
             pco_ref_get_reg_class(*psrc) == PCO_REG_CLASS_PIXOUT) {
            return false;
         }
      }
   }

   assert(pco_ref_get_bits(*pdest_from) == pco_ref_get_bits(*pdest_to));
   assert(pco_ref_get_chans(*pdest_from) == pco_ref_get_chans(*pdest_to));
   assert(!pco_ref_has_mods_set(*pdest_from) &&
          !pco_ref_has_mods_set(*pdest_to));

   /* Propagate the destination and the set op mods. */
   /* TODO: types? */
   *pdest_to = *pdest_from;
   xfer_set_op_mods(instr, use->instr);
   pco_instr_delete(use->instr);

   return true;
}

/**
 * \brief Instruction back-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any back-propagations were performed.
 */
static inline bool pco_opt_back_prop(pco_shader *shader)
{
   bool progress = false;
   struct pco_use *uses;
   BITSET_WORD *multi_uses;

   pco_foreach_func_in_shader_rev (func, shader) {
      uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      multi_uses = rzalloc_array_size(uses,
                                      sizeof(*multi_uses),
                                      BITSET_WORDS(func->next_ssa));

      /* A structured condition is a use we cannot replace with a MOV
       * destination. Keep the condition's definition live across this pass.
       */
      pco_foreach_ssa_if_in_func (pif, func)
         BITSET_SET(multi_uses, pif->cond.val);

      pco_foreach_instr_in_func_safe_rev (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (BITSET_TEST(multi_uses, psrc->val) || uses[psrc->val].instr) {
               BITSET_SET(multi_uses, psrc->val);
               uses[psrc->val].instr = NULL;
               continue;
            }

            uses[psrc->val] = (struct pco_use){
               .instr = instr,
               .psrc = psrc,
            };
         }

         progress |= try_back_prop_instr(uses, instr);
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Checks if a source can be forward-propagated.
 *
 * \param[in] to_instr Instruction being forward-propagated to.
 * \param[in] to Source being forward-propagated to.
 * \param[in] from Source being forward-propagated from.
 * \return True if from can be forward-propagated.
 */
static inline bool can_fwd_prop_src(const pco_instr *to_instr,
                                    const pco_ref *to,
                                    const pco_ref *from)
{
   /* Check sizes. */
   if (pco_ref_get_bits(*from) != pco_ref_get_bits(*to))
      return false;

   if (pco_ref_get_chans(*from) != pco_ref_get_chans(*to))
      return false;

   /* See if the modifiers can be propagated. */
   unsigned to_src_index = to - to_instr->src;
   if (pco_ref_has_mods_set(*from)) {
      if (from->oneminus && !pco_instr_src_has_oneminus(to_instr, to_src_index))
         return false;
      if (from->clamp && !pco_instr_src_has_clamp(to_instr, to_src_index))
         return false;
      if (from->flr && !pco_instr_src_has_flr(to_instr, to_src_index))
         return false;
      if (from->abs && !pco_instr_src_has_abs(to_instr, to_src_index))
         return false;
      if (from->neg && !pco_instr_src_has_neg(to_instr, to_src_index))
         return false;
      if (from->elem && !pco_instr_src_has_elem(to_instr, to_src_index))
         return false;
   }

   /* TODO: Also need to consider whether the source can be represented in the
    * propagated instruction.
    *  Or, a legalize pass to insert movs; probably better since
    * feature/arch-agnostic.
    */

   if (pco_ref_is_reg(*from) &&
       pco_ref_get_reg_class(*from) == PCO_REG_CLASS_PIXOUT) {
      return false;
   }

   return true;
}

static bool can_forward_vreg_load(pco_instr *load, pco_instr *use)
{
   if (!is_plain_vreg_copy(load) || !pco_ref_is_vreg(load->src[0]) ||
       !is_plain_vreg_alu(use) || load->parent_block != use->parent_block)
      return false;

   /* A local register read is reusable only until its next write. Limit the
    * walk to nearby consumers and don't forward across a skip-next. */
   unsigned distance = 0;
   for (pco_instr *i = pco_next_instr(load); i != use; i = pco_next_instr(i)) {
      if (++distance > 8 || i->op == PCO_OP_BR_SKIP_NEXT)
         return false;
      pco_foreach_instr_dest (dest, i) {
         if (pco_ref_is_vreg(*dest) && dest->val == load->src[0].val)
            return false;
      }
   }
   return true;
}

/**
 * \brief Tries to forward-propagate an instruction.
 *
 * \param[in] writes Global list of writes.
 * \param[in] instr Instruction to try and forward-propagate.
 * \return True if forward-propagation was successful.
 */
static inline bool try_fwd_prop_instr(pco_instr **writes, pco_instr *instr)
{
   bool progress = false;

   pco_foreach_instr_src_ssa (psrc, instr) {
      pco_instr *parent_instr = writes[psrc->val];

      if (!parent_instr ||
          (parent_instr->op != PCO_OP_MOV &&
           !can_forward_vreg_load(parent_instr, instr)))
         continue;

      if (!can_fwd_prop_src(instr, psrc, &parent_instr->src[0]))
         continue;

      /* Propagate the source. */
      pco_ref repl = parent_instr->src[0];
      if (psrc->flr)
         repl = pco_ref_flr(repl);
      else if (psrc->abs)
         repl = pco_ref_abs(repl);

      repl.neg ^= psrc->neg;

      /* TODO: types? */
      *psrc = repl;

      if (pco_instr_has_olchk(parent_instr) &&
          pco_instr_get_olchk(parent_instr)) {
         assert(pco_instr_has_olchk(instr));
         pco_instr_set_olchk(instr, true);
      }

      progress = true;
   }

   return progress;
}

/**
 * \brief Instruction forward-propagation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if any forward-propagations were performed.
 */
static inline bool pco_opt_fwd_prop(pco_shader *shader)
{
   bool progress = false;
   pco_instr **writes;

   pco_foreach_func_in_shader (func, shader) {
      writes = rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_fwd_prop_instr(writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}

/* Propagate hardware components in SSA definition order. Once a COMP
 * finds a physical source, its later users can read that component
 * directly, including another COMP which reads this result.
 */
static bool pco_opt_prop_hw_comps(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      pco_ref *replacements = NULL;
      BITSET_WORD *conditions = NULL;

      pco_foreach_instr_in_func_safe (instr, func) {
         if (replacements) {
            pco_foreach_instr_src_ssa (src, instr) {
               pco_ref repl = replacements[src->val];
               if (pco_ref_is_null(repl))
                  continue;

               if (src->flr)
                  repl = pco_ref_flr(repl);
               else if (src->abs)
                  repl = pco_ref_abs(repl);
               repl.neg ^= src->neg;
               *src = repl;
            }
         }

         if (instr->op != PCO_OP_COMP || pco_ref_is_ssa(instr->src[0]))
            continue;

         pco_ref dest = instr->dest[0];
         assert(pco_ref_is_ssa(dest));

         if (!replacements) {
            replacements = rzalloc_array(func, pco_ref, func->next_ssa);
            conditions = rzalloc_array(replacements, BITSET_WORD,
                                       BITSET_WORDS(func->next_ssa));
            pco_foreach_ssa_if_in_func (pif, func)
               BITSET_SET(conditions, pif->cond.val);
         }

         unsigned offset = pco_ref_get_imm(instr->src[1]);
         pco_ref repl = pco_ref_offset(pco_ref_chans(instr->src[0], 1), offset);
         replacements[dest.val] = repl;

         /* Keep a definition for a structured if condition. */
         if (BITSET_TEST(conditions, dest.val)) {
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b, dest, repl);
         }

         pco_instr_delete(instr);
         progress = true;
      }
      ralloc_free(replacements);
   }

   return progress;
}

/**
 * \brief Performs shader optimizations.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt(pco_shader *shader)
{
   bool progress = false;
   struct pco_opt_ctx ctx = { .mem_ctx = ralloc_context(NULL) };

   PCO_PASS(progress, shader, pco_opt_prep_mods, &ctx);
   PCO_PASS(progress, shader, pco_opt_back_prop);
   PCO_PASS(progress, shader, pco_opt_fwd_prop);
   /* TODO: Track whether there are any comp instructions referencing hw
    * registers resulting from the previous passes, and only run
    * pco_opt_prop_hw_comps if this is the case.
    */

   PCO_PASS(progress, shader, pco_opt_prop_hw_comps);

   PCO_PASS(progress, shader, pco_opt_lower_mods, &ctx);
   ralloc_free(ctx.mem_ctx);
   return progress;
}

/**
 * \brief Checks whether an instruction has side-effects.
 *
 * \param[in] instr Instruction to check.
 * \return True if the instruction has side-effects.
 */
static inline bool instr_has_side_effects(pco_instr *instr)
{
   /* Atomic instructions. */
   if (pco_instr_has_atom(instr) && pco_instr_get_atom(instr))
      return true;

   switch (instr->op) {
   case PCO_OP_ATOMIC:
   case PCO_OP_FDSX:
   case PCO_OP_FDSY:

   /* TODO: we don't really want to mark this as having side-effects, but
    * idfwdf does smp without using the results.
    */
   case PCO_OP_SMP:

   case PCO_OP_IADD32_ATOMIC:
   case PCO_OP_XCHG_ATOMIC:
   case PCO_OP_CMPXCHG_ATOMIC:
   case PCO_OP_MIN_ATOMIC:
   case PCO_OP_MAX_ATOMIC:
   case PCO_OP_LOGICAL_ATOMIC:

   case PCO_OP_OP_ATOMIC_OFFSET:

   case PCO_OP_FLUSH_DMA:

      return true;

   default:
      break;
   }

   /* TODO:
    * - gradient
    * - conditional
    * - sample writes (+ set the destination pointer to point to the write data)
    * - others
    */
   return false;
}

/**
 * \brief Performs DCE.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_dce(pco_shader *shader)
{
   bool progress = false;
   BITSET_WORD *ssa_used;
   BITSET_WORD *vreg_used;

   pco_foreach_func_in_shader (func, shader) {
      ssa_used = rzalloc_array_size(NULL,
                                    sizeof(*ssa_used),
                                    BITSET_WORDS(func->next_ssa));

      vreg_used = rzalloc_array_size(NULL,
                                     sizeof(*vreg_used),
                                     BITSET_WORDS(func->next_vreg));

      /* Collect used SSA/vreg sources. */
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_vreg_ssa (psrc, instr) {
            if (pco_ref_is_ssa(*psrc))
               BITSET_SET(ssa_used, psrc->val);
            else
               BITSET_SET(vreg_used, psrc->val);
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            BITSET_SET(ssa_used, pif->cond.val);
         else
            BITSET_SET(vreg_used, pif->cond.val);
      }

      /* Remove instructions with unused SSA/vreg destinations (if they also
       * have no side-effects).
       */
      pco_foreach_instr_in_func_safe (instr, func) {
         bool has_dce_dests = false;
         bool dests_used = false;

         pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
            has_dce_dests = true;
            if (pco_ref_is_ssa(*pdest))
               dests_used |= BITSET_TEST(ssa_used, pdest->val);
            else
               dests_used |= BITSET_TEST(vreg_used, pdest->val);
         }

         if (has_dce_dests && !dests_used && !instr_has_side_effects(instr)) {
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(vreg_used);
      ralloc_free(ssa_used);
   }

   return progress;
}

/**
 * \brief Shrinks vectors with unused components.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_shrink_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      /* Visit each use once rather than walking the rest of the function
       * for every VEC. Record reads before shortening any source list so
       * earlier producers see the same prefixes as in the original IR.
       */
      unsigned *used = rzalloc_array(func, unsigned, func->next_ssa);
      pco_foreach_instr_in_func_rev (instr, func) {
         pco_foreach_instr_src_ssa (src, instr) {
            unsigned width = pco_ref_get_chans(*src);
            if (instr->op == PCO_OP_COMP) {
               width = pco_ref_get_imm(instr->src[1]) + 1;
            } else if (pco_instr_has_rpt(instr)) {
               width = MAX2(width, pco_instr_get_rpt(instr));
            }
            used[src->val] = MAX2(used[src->val], width);
         }

         if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]))
            continue;

         pco_instr *vec = instr;
         pco_ref *pdest = &vec->dest[0];
         unsigned chans = pco_ref_get_chans(*pdest);
         unsigned src_chans_total = 0;
         pco_foreach_instr_src (psrc, vec)
            src_chans_total += pco_ref_get_chans(*psrc);
         ASSERTED bool src_sum_matches_dest = src_chans_total == chans;
         assert(src_sum_matches_dest);

         unsigned chans_used = used[pdest->val];
         assert(chans_used <= chans);

         /* Whole vec is unused or fully used, skip. DCE removes unused vecs. */
         if (chans_used == 0 || chans_used >= chans)
            continue;

         /* PCO SSA vector references denote a prefix of the defined vector.
          * Drop only complete trailing sources, never part of a source: a
          * partial source reference would not preserve the collated layout
          * expected by RA and the comp-only pass. Defer in-source truncation
          * until comp lookup, expansion and coalescing understand prefixes.
          */
         unsigned new_num_srcs = 0;
         unsigned kept_chans = 0;
         for (unsigned s = 0; s < vec->num_srcs && kept_chans < chans_used;
              s++) {
            kept_chans += pco_ref_get_chans(vec->src[s]);
            new_num_srcs++;
         }

         assert(new_num_srcs <= vec->num_srcs);
         assert(kept_chans >= chans_used);
         assert(kept_chans <= chans);

         if (kept_chans == chans)
            continue;

         vec->num_srcs = new_num_srcs;
         *pdest = pco_ref_chans(*pdest, kept_chans);
         assert(new_num_srcs > 0);
         assert(pco_ref_get_chans(*pdest) == kept_chans);

         progress = true;
      }

      ralloc_free(used);
   }

   return progress;
}

bool pco_opt_comp_only_vecs(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      struct vec_use {
         pco_instr *vec;
         unsigned num_comps;
      } *uses = rzalloc_array(func, struct vec_use, func->next_ssa);

      /* SSA definitions precede their uses. Remember scalar-only VECs, then
       * disqualify a candidate on its first non-COMP use. Channel offsets
       * only index source slots directly when all the sources are scalar.
       */
      pco_foreach_instr_in_func (instr, func) {
         if (instr->op == PCO_OP_COMP) {
            pco_ref src = instr->src[0];
            if (pco_ref_is_ssa(src))
               uses[src.val].num_comps++;
            continue;
         }

         pco_foreach_instr_src_ssa (src, instr)
            uses[src->val].vec = NULL;

         if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]))
            continue;

         bool all_scalar = true;
         pco_foreach_instr_src (src, instr) {
            if (!pco_ref_is_scalar(*src)) {
               all_scalar = false;
               break;
            }
         }
         if (all_scalar)
            uses[instr->dest[0].val].vec = instr;
      }

      pco_foreach_instr_in_func_safe (comp, func) {
         if (comp->op != PCO_OP_COMP || !pco_ref_is_ssa(comp->src[0]))
            continue;

         const struct vec_use *use = &uses[comp->src[0].val];
         pco_instr *vec = use->vec;
         if (!vec || use->num_comps != vec->num_srcs)
            continue;

         assert(pco_ref_get_chans(vec->dest[0]) == vec->num_srcs);
         unsigned offset = pco_ref_get_imm(comp->src[1]);
         assert(offset < vec->num_srcs);
         assert(pco_ref_is_ssa(comp->dest[0]));
         pco_builder b = pco_builder_create(func, pco_cursor_before_instr(comp));
         pco_mov(&b, comp->dest[0], vec->src[offset]);
         pco_instr_delete(comp);
         progress = true;
      }

      ralloc_free(uses);
   }

   return progress;
}
