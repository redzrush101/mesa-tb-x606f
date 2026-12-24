/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
};

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

static inline const struct vec_override *
get_vec_override(const struct vec_override *overrides, unsigned ssa)
{
   const struct vec_override *override = &overrides[ssa];
   return pco_ref_is_null(override->ref) ? NULL : override;
}

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spilled_temps;
   unsigned num_spillable_ssas;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_addr;
   pco_ref spill_addr_data;
} pco_ra_ctx;

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

static void pco_extend_live_range(pco_ref origin,
                                  pco_ref current_ref,
                                  pco_instr *current_instr,
                                  const struct vec_override *overrides,
                                  struct live_range *live_ranges)
{
   pco_foreach_instr_in_func_from (instr, current_instr) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (current_ref.val != psrc->val)
            continue;

         pco_foreach_instr_dest_ssa (pdest, instr) {
            const struct vec_override *override =
               get_vec_override(overrides, pdest->val);

            if (override) {
               live_ranges[origin.val].end =
                  MAX2(live_ranges[origin.val].end,
                       live_ranges[override->ref.val].end);
               break;
            }

            live_ranges[origin.val].end =
               MAX2(live_ranges[origin.val].end, instr->index);
         }

         break;
      }
   }
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

static const pco_instr *
get_shared_wide_vec(pco_ref src,
                    const pco_use *defs,
                    const BITSET_WORD *shared,
                    unsigned num_ssas)
{
   if (!pco_ref_is_ssa(src) || src.val >= num_ssas ||
       !BITSET_TEST(shared, src.val))
      return NULL;

   const pco_use *def = &defs[src.val];
   assert(def->instr);
   if (pco_ref_get_chans(*def->ref) <= 4)
      return NULL;

   assert(def->instr->op == PCO_OP_VEC);
   return def->instr;
}

static bool
expand_shared_wide_vecs(pco_func *func,
                        pco_use *defs,
                        const BITSET_WORD *shared,
                        unsigned num_ssas)
{
   bool progress = false;

   /* A producer precedes its users in the order used for SSA indexing. */
   pco_foreach_instr_in_func_safe (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      unsigned num_srcs = vec->num_srcs;
      bool expand = false;
      pco_foreach_instr_src (src, vec) {
         const pco_instr *producer = get_shared_wide_vec(*src, defs, shared,
                                                         num_ssas);
         if (producer) {
            num_srcs += producer->num_srcs - 1;
            expand = true;
         }
      }
      if (!expand)
         continue;

      pco_instr *expanded = pco_instr_create(func, 1, num_srcs);
      expanded->op = PCO_OP_VEC;
      expanded->dest[0] = vec->dest[0];
      pco_instr_set_exec_cnd(expanded, pco_instr_get_exec_cnd(vec));

      unsigned i = 0;
      pco_foreach_instr_src (src, vec) {
         const pco_instr *producer = get_shared_wide_vec(*src, defs, shared,
                                                         num_ssas);
         if (producer) {
            for (unsigned j = 0; j < producer->num_srcs; ++j)
               expanded->src[i++] = producer->src[j];
         } else {
            expanded->src[i++] = *src;
         }
      }
      assert(i == num_srcs);

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(vec));
      pco_builder_insert_instr(&b, expanded);
      if (pco_ref_is_ssa(expanded->dest[0])) {
         defs[expanded->dest[0].val] =
            (pco_use){ .instr = expanded, .ref = &expanded->dest[0] };
      }
      pco_instr_delete(vec);
      progress = true;
   }

   return progress;
}

static bool preproc_vecs(pco_func *func)
{
   unsigned num_ssas = func->next_ssa;
   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems =
      rzalloc_array(mem_ctx, BITSET_WORD, BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);
   pco_use *defs = rzalloc_array(mem_ctx, pco_use, num_ssas);

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (dest, instr) {
         defs[dest->val] = (pco_use){ .instr = instr, .ref = dest };
      }
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   /* Keep all VEC instructions alive while processing saved operand uses. */
   bool progress = false;
   bool has_shared_wide_vec = false;
   unsigned ssa;
   BITSET_FOREACH_SET (ssa, multi_use_elems, num_ssas) {
      const pco_instr *producer = defs[ssa].instr;
      assert(producer);
      pco_ref var = *defs[ssa].ref;
      unsigned chans = pco_ref_get_chans(var);
      if (chans > 4) {
         has_shared_wide_vec = true;
         continue;
      }

      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, ssa);
      util_dynarray_foreach (uses, pco_use, use) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(use->instr));
         pco_ref dest = pco_ref_new_ssa_clone(func, var);
         pco_mbyp(&b, dest, var,
                  .exec_cnd = pco_instr_has_exec_cnd(producer)
                                 ? pco_instr_get_exec_cnd(producer)
                                 : PCO_EXEC_CND_E1_ZX,
                  .rpt = chans);
         *use->ref = dest;
      }
      progress = true;
   }
   _mesa_hash_table_u64_destroy(elem_uses);

   /* Rebuild each wide consumer once, using current producer definitions. */
   bool expanded = has_shared_wide_vec &&
                   expand_shared_wide_vecs(func, defs, multi_use_elems, num_ssas);
   ralloc_free(mem_ctx);

   /* Narrow copies insert instructions but keep the SSA namespace intact.
    * Liveness must still see monotonically ordered instruction indices.
    */
   if (expanded || progress)
      pco_index(func->parent_shader, !expanded);

   return progress || expanded;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

/* Vulkan can supply this ABI up front. Other frontends may let us append it
 * only when allocation first needs a spill, leaving non-spilling code and
 * shared-register allocation unchanged.
 */
static bool
ensure_spill_info(pco_shader *shader)
{
   pco_common_data *common = &shader->data.common;
   if (common->spill_info.count)
      return common->spill_info.count == 3;

   if (common->shareds > shader->spill_shared_limit ||
       shader->spill_shared_limit - common->shareds < 3)
      return false;

   common->spill_info = (pco_range){ .start = common->shareds, .count = 3 };
   common->shareds += 3;
   return true;
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

static void emit_spill_addr(pco_builder *b,
                            const pco_ra_ctx *ctx,
                            unsigned offset,
                            enum pco_exec_cnd exec_cnd)
{
   pco_movi32(b, ctx->spill_data, pco_ref_imm32(offset), .exec_cnd = exec_cnd);
   pco_imadd64(b,
               ctx->spill_addr_comps[0],
               ctx->spill_addr_comps[1],
               ctx->spill_data,
               pco_4,
               ctx->spill_inst_addr_comps[0],
               ctx->spill_inst_addr_comps[1],
               pco_ref_null(),
               .exec_cnd = exec_cnd);
}

static bool is_same_var(pco_ref a, pco_ref b)
{
   return pco_ref_is_ssa(a) == pco_ref_is_ssa(b) && a.val == b.val;
}

static void replace_var(pco_ref *ref, pco_ref var)
{
   var.dtype = ref->dtype;
   pco_ref_xfer_mods(&var, ref, false);
   *ref = var;
}

/* Replace every access to a scalar with a short-lived SSA value. The fixed
 * address and data registers are only live inside one uninterrupted load or
 * store sequence, so an instruction may use any number of spilled values.
 */
static void spill(pco_ref spilled, pco_func *func, pco_ra_ctx *ctx)
{
   const unsigned offset = ctx->spilled_temps++;

   pco_foreach_instr_in_func (instr, func) {
      const enum pco_exec_cnd exec_cnd = pco_instr_has_exec_cnd(instr)
                                            ? pco_instr_get_exec_cnd(instr)
                                            : PCO_EXEC_CND_E1_ZX;
      pco_ref reload = pco_ref_null();

      pco_foreach_instr_src_vreg_ssa (psrc, instr) {
         if (!is_same_var(*psrc, spilled))
            continue;

         if (pco_ref_is_null(reload)) {
            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));

            reload = pco_ref_new_ssa32(func);
            emit_spill_addr(&b, ctx, offset, exec_cnd);
            pco_ld(&b,
                   reload,
                   pco_ref_drc(PCO_DRC_0),
                   pco_ref_imm8(1),
                   ctx->spill_addr,
                   .exec_cnd = exec_cnd,
                   .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);
            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         replace_var(psrc, reload);
      }

      pco_foreach_instr_dest_vreg_ssa (pdest, instr) {
         if (!is_same_var(*pdest, spilled))
            continue;

         pco_ref value = pco_ref_new_ssa32(func);
         replace_var(pdest, value);

         /* An asynchronous result is only valid after its wait. */
         pco_instr *next_instr = pco_next_instr(instr);
         pco_instr *after =
            next_instr && next_instr->op == PCO_OP_WDF ? next_instr : instr;
         pco_builder b =
            pco_builder_create(func, pco_cursor_after_instr(after));

         emit_spill_addr(&b, ctx, offset, exec_cnd);
         pco_mbyp(&b, ctx->spill_data, value, .exec_cnd = exec_cnd);
         pco_st32(&b,
                  ctx->spill_data,
                  pco_ref_drc(PCO_DRC_0),
                  pco_ref_imm8(1),
                  ctx->spill_addr_data,
                  pco_ref_null(),
                  .exec_cnd = exec_cnd,
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);
         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         break;
      }
   }
}

static void
add_live_dwords(int64_t *deltas, struct live_range range, unsigned dwords)
{
   if (range.start >= range.end)
      return;

   deltas[range.start] += dwords;
   deltas[range.end] -= dwords;
}

/* Overlapping nonempty intervals interfere, so their combined widths are a
 * lower bound on the register budget. Ignore point writes and aliases.
 */
static bool
live_dwords_exceed_budget(pco_func *func,
                          const struct live_range *ranges,
                          const struct vec_override *overrides,
                          unsigned num_ssas,
                          unsigned num_vars,
                          unsigned budget)
{
   const unsigned num_instr = func->next_instr;
   int64_t *deltas = calloc((size_t)num_instr + 1, sizeof(*deltas));
   if (!deltas)
      return false;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (dest, instr) {
         if (!get_vec_override(overrides, dest->val))
            add_live_dwords(deltas, ranges[dest->val], pco_ref_get_chans(*dest));
      }
   }

   /* Counting virtual registers as scalar is conservative. */
   for (unsigned v = num_ssas; v < num_vars; ++v)
      add_live_dwords(deltas, ranges[v], 1);

   int64_t live = 0;
   bool impossible = false;
   for (unsigned i = 0; i < num_instr; ++i) {
      live += deltas[i];
      if (live > budget) {
         impossible = true;
         break;
      }
   }

   free(deltas);
   return impossible;
}

/* Spill the best candidates and return how many there were. Every attempt
 * rebuilds the interference graph, so spill more values at once the more it
 * takes. Reloads and stored values cannot get any shorter and are left alone.
 */
static unsigned
spill_batch(pco_func *func, pco_ra_ctx *ctx, struct ra_graph *graph, bool all)
{
   const unsigned num_ssas = func->next_ssa;
   const unsigned num_vars = num_ssas + func->next_vreg;
   const unsigned batch = all ? num_vars : 1 + ctx->spilled_temps / 4;
   unsigned count = 0;

   unsigned *uses = rzalloc_array_size(graph, sizeof(*uses), num_vars);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_vreg_ssa (psrc, instr) {
         if (pco_ref_get_chans(*psrc) > 1)
            continue;

         if (pco_ref_is_vreg(*psrc))
            ++uses[num_ssas + psrc->val];
         else if (psrc->val < ctx->num_spillable_ssas)
            ++uses[psrc->val];
      }
   }

   for (unsigned var = 0; var < num_vars; ++var)
      ra_set_node_spill_cost(graph, var, (float)uses[var]);

   while (count < batch) {
      const unsigned node = ra_get_best_spill_node(graph);
      if (node == ~0U)
         break;

      ra_set_node_spill_cost(graph, node, 0.0f);
      spill(node < num_ssas ? pco_ref_ssa(node, 32, 1)
                            : pco_ref_vreg(node - num_ssas),
            func,
            ctx);
      ++count;
   }

   /* Keep the SSA numbering: it tells original values from reloads. */
   if (count)
      pco_index(func->parent_shader, true);
   return count;
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT ||
          func->type == PCO_FUNC_TYPE_PREAMBLE);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
#ifndef NDEBUG
   unsigned next_index = 0;
#endif
   pco_foreach_instr_in_func (instr, func) {
#ifndef NDEBUG
      assert(instr->index == next_index && "RA requires instruction order");
      ++next_index;
#endif
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   BITSET_WORD *comps =
      rzalloc_array_size(ra_regs, sizeof(*comps), BITSET_WORDS(num_ssas));

   /* SSA indices were compacted before allocation. Store the override in
    * its SSA slot instead of looking it up in a hash table.
    */
   struct vec_override *overrides =
      rzalloc_array(ra_regs, struct vec_override, num_ssas);
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      /* Can't override vec ssa sources if they're referenced more than once. */
      if (vec_has_repeated_ssas(instr))
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      const struct vec_override *src_override =
         dest.val < num_ssas ? get_vec_override(overrides, dest.val) : NULL;

      if (src_override) {
         dest = src_override->ref;
         offset += src_override->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         if (pco_ref_is_ssa(*psrc)) {
            if (get_vec_override(overrides, psrc->val)) {
               BITSET_SET(comps, psrc->val);
            } else {
               overrides[psrc->val] =
                  (struct vec_override){ .ref = dest, .offset = offset };
            }
         }

         /* A copied source still occupies its full span in this vector. */
         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* Overrides for vector component uses. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      if (!pco_ref_is_ssa(dest))
         continue;

      BITSET_SET(comps, dest.val);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      const struct vec_override *vec_override =
         get_vec_override(overrides, src.val);

      if (vec_override) {
         src = vec_override->ref;
         offset += vec_override->offset;
      }

      overrides[dest.val] =
         (struct vec_override){ .ref = src, .offset = offset };
   }

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (get_vec_override(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   unsigned max_class_width = 0;
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      max_class_width = MAX2(max_class_width, stride);
      struct ra_class *ra_class = entry.data;

      for (unsigned t = 0; t < ctx->allocable_temps - (stride - 1); ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t < ctx->allocable_temps + ctx->allocable_vtxins - (stride - 1);
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (dest, instr) {
         const struct vec_override *override = NULL;
         unsigned var = dest->val;
         if (pco_ref_is_ssa(*dest)) {
            override = get_vec_override(overrides, var);
            if (override)
               var = override->ref.val;
         } else if (pco_ref_is_vreg(*dest)) {
            var += num_ssas;
         } else {
            continue;
         }

         live_ranges[var].start = MIN2(live_ranges[var].start, instr->index);
         if (!override) {
            struct ra_class *ra_class =
               _mesa_hash_table_u64_search(ra_classes, pco_ref_get_chans(*dest));
            assert(ra_class);
            ra_set_node_class(ra_graph, var, ra_class);
         }
      }

      pco_foreach_instr_src (src, instr) {
         unsigned var = src->val;
         if (pco_ref_is_ssa(*src)) {
            const struct vec_override *override = get_vec_override(overrides, var);
            if (override)
               var = override->ref.val;
         } else if (pco_ref_is_vreg(*src)) {
            var += num_ssas;
         } else {
            continue;
         }
         live_ranges[var].end = MAX2(live_ranges[var].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      if (!pco_ref_is_ssa(dest))
         continue;

      const struct vec_override *vec_override =
         get_vec_override(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      pco_extend_live_range(src_vec, dest, instr, overrides, live_ranges);
   }

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

   const bool force_spill = PCO_DEBUG(RA_FORCE_SPILL) &&
                            func->type == PCO_FUNC_TYPE_ENTRYPOINT &&
                            !func->parent_shader->is_internal;
   const unsigned budget = ctx->allocable_temps + ctx->allocable_vtxins;
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL &&
       max_class_width >= DIV_ROUND_UP(budget, 2) &&
       live_dwords_exceed_budget(func, live_ranges, overrides,
                                 num_ssas, num_vars, budget)) {
      ralloc_free(ra_regs);
      return false;
   }

   /* Build interference graph from overlapping live ranges. */
   for (unsigned var0 = 0; var0 < num_vars; ++var0) {
      for (unsigned var1 = var0 + 1; var1 < num_vars; ++var1) {
         /* If the live ranges overlap, the register nodes interfere. */
         if ((live_ranges[var0].start != ~0U && live_ranges[var1].end != ~0U) &&
             !(live_ranges[var0].start >= live_ranges[var1].end ||
               live_ranges[var1].start >= live_ranges[var0].end)) {
            ra_add_node_interference(ra_graph, var0, var1);
         }
      }
   }

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ra_add_node_interference(ra_graph, pdest->val, psrc->val);
         }
      }
   }

   bool allocated = ra_allocate(ra_graph);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated) {
      ralloc_free(ra_regs);
      return false;
   }
   if (!allocated || force_spill) {
      /* The base is initialized at the entrypoint, not in other phases. */
      if (func->type != PCO_FUNC_TYPE_ENTRYPOINT ||
          !ensure_spill_info(func->parent_shader)) {
         func->parent_shader->ra_failed = true;
         ralloc_free(ra_regs);
         return false;
      }

      if (ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         if (ctx->allocable_temps <= 5) {
            func->parent_shader->ra_failed = true;
            ralloc_free(ra_regs);
            return false;
         }

         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);

         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 3);

         ctx->allocable_temps -= 5;
         ctx->temp_alloc_offset = 5;

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->num_spillable_ssas = num_ssas;
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      if (spill_batch(func, ctx, ra_graph, force_spill)) {
         ralloc_free(ra_regs);
         return false;
      }
      if (!allocated) {
         func->parent_shader->ra_failed = true;
         ralloc_free(ra_regs);
         return false;
      }
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      bool printed_overrides = false;
      for (unsigned ssa = 0; ssa < num_ssas; ++ssa) {
         const struct vec_override *override = get_vec_override(overrides, ssa);
         if (!override)
            continue;
         if (!printed_overrides) {
            printf("RA overrides:\n");
            printed_overrides = true;
         }
         printf("  %%%u: ref = ", ssa);
         pco_print_ref(func->parent_shader, override->ref);
         printf(", offset = %u\n", override->offset);
      }
      if (printed_overrides)
         printf("\n");
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         unsigned dest_id = instr->dest[0].val;
         const struct vec_override *override =
            dest_id < num_ssas ? get_vec_override(overrides, dest_id) : NULL;

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? ra_get_node_reg(ra_graph, override->ref.val)
                     : ra_get_node_reg(ra_graph, dest_id);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            const struct vec_override *src_override =
               pco_ref_is_ssa(*psrc) ? get_vec_override(overrides, psrc->val)
                                     : NULL;
            if (!src_override || BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = ra_get_node_reg(ra_graph, psrc->val);

                  if (src_override) {
                     temp_src_base =
                        ra_get_node_reg(ra_graph, src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     ra_get_node_reg(ra_graph, psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset +
                                             ctx->temp_alloc_offset,
                                          PCO_REG_CLASS_TEMP);
                  }

                  dest = pco_ref_offset(dest, u);

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src = pco_ref_hwreg(temp_src_base +
                                               ctx->temp_alloc_offset,
                                            PCO_REG_CLASS_TEMP);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               temps = MAX2(temps,
                            temp_dest_base + offset + chans +
                               ctx->temp_alloc_offset);
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         if (pco_ref_is_ssa(instr->dest[0])) {
            pco_instr_delete(instr);
            continue;
         }
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         const struct vec_override *override =
            get_vec_override(overrides, pdest->val);

         unsigned val = ra_get_node_reg(ra_graph, pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = ra_get_node_reg(ra_graph, override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         const struct vec_override *override =
            get_vec_override(overrides, psrc->val);

         unsigned val =
            override
               ? ra_get_node_reg(ra_graph, override->ref.val) + override->offset
               : ra_get_node_reg(ra_graph, psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = ra_get_node_reg(ra_graph, pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = ra_get_node_reg(ra_graph, psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops. */
      if (instr->op == PCO_OP_MBYP &&
          (pco_ref_is_ssa(instr->src[0]) || pco_ref_is_vreg(instr->src[0])) &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   bool alloc_max = PCO_DEBUG(RA_FORCE_SPILL) || PCO_DEBUG(RA_SKIP_OPT);

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = rogue_max_wg_temps(shader->ctx->dev_info,
                                     max_temps,
                                     wg_size,
                                     shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;
   }

   bool progress = false;

   /* Perform register allocation for the preamble function, if present. */
   pco_func *preamble = pco_preamble(shader);
   if (preamble) {
      /* We don't care about utilization as there's only one instance running,
       * use up to all of the available temps (but only temps).
       */
      pco_ra_ctx preamble_ctx = {
         .state = PCO_RA_CTX_STATE_MAXIMUM,
         .allocable_temps = max_temps,
         .allocable_vtxins = 0u,
         .allocable_interns = 0u,
      };

      progress |= pco_ra_func(preamble, &preamble_ctx);
      if (shader->ra_failed)
         return false;
      assert(preamble_ctx.state == PCO_RA_CTX_STATE_DONE);

      shader->data.common.preamble_temps = preamble->temps;
      assert(!preamble->vtxins);
   }

   /* Perform register allocation for each function. */
   pco_foreach_func_in_shader (func, shader) {
      /* Skip preamble, has its own temps. */
      if (func->type == PCO_FUNC_TYPE_PREAMBLE)
         continue;

      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = max_temps;
      }
      progress |= preproc_vecs(func);
      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         progress |= pco_ra_func(func, &ctx);
         if (shader->ra_failed)
            return false;
         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails
             */
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
