/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_group_instrs.c
 *
 * \brief PCO instruction grouping pass.
 */

#include "common/pvr_device_info.h"
#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_map.h"
#include "util/macros.h"

#include <stdbool.h>

/**
 * \brief Calculates the decode-assist value for an instruction group.
 *
 * \param[in] igrp PCO instruction group.
 * \return The decode-assist value.
 */
static inline unsigned calc_da(pco_igrp *igrp)
{
   unsigned da = igrp->enc.len.hdr;
   bool no_srcs_dests = !igrp->enc.len.lower_srcs &&
                        !igrp->enc.len.upper_srcs && !igrp->enc.len.dests;

   switch (igrp->hdr.alutype) {
   case PCO_ALUTYPE_MAIN:
   case PCO_ALUTYPE_BITWISE: {
      pco_foreach_phase_rev (p) {
         if (igrp->hdr.alutype == PCO_ALUTYPE_BITWISE || p > PCO_OP_PHASE_1)
            da += igrp->enc.len.instrs[p];
      }
      break;
   }

   case PCO_ALUTYPE_CONTROL:
      if (no_srcs_dests)
         return 0;

      da += igrp->enc.len.instrs[PCO_OP_PHASE_CTRL];
      break;

   default:
      UNREACHABLE("");
   }

   return da;
}

/**
 * \brief Calculates the lengths for an instruction group.
 *
 * \param[in,out] igrp PCO instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_lengths(pco_igrp *igrp, unsigned *offset_bytes)
{
   unsigned total_length = 0;

   igrp->enc.len.hdr = pco_igrp_hdr_bytes(igrp->variant.hdr);
   total_length += igrp->enc.len.hdr;

   igrp->enc.len.lower_srcs = pco_src_bytes(igrp->variant.lower_src);
   total_length += igrp->enc.len.lower_srcs;

   igrp->enc.len.upper_srcs = pco_src_bytes(igrp->variant.upper_src);
   total_length += igrp->enc.len.upper_srcs;

   igrp->enc.len.iss = pco_iss_bytes(igrp->variant.iss);
   total_length += igrp->enc.len.iss;

   igrp->enc.len.dests = pco_dst_bytes(igrp->variant.dest);
   total_length += igrp->enc.len.dests;

   pco_foreach_phase_in_igrp (igrp, phase) {
      switch (igrp->hdr.alutype) {
      case PCO_ALUTYPE_MAIN:
         if (phase == PCO_OP_PHASE_BACKEND) {
            igrp->enc.len.instrs[phase] =
               pco_backend_bytes(igrp->variant.instr[phase].backend);
         } else {
            igrp->enc.len.instrs[phase] =
               pco_main_bytes(igrp->variant.instr[phase].main);
         }
         break;

      case PCO_ALUTYPE_BITWISE:
         igrp->enc.len.instrs[phase] =
            pco_bitwise_bytes(igrp->variant.instr[phase].bitwise);
         break;

      case PCO_ALUTYPE_CONTROL:
         igrp->enc.len.instrs[phase] =
            pco_ctrl_bytes(igrp->variant.instr[phase].control);
         break;

      default:
         UNREACHABLE("");
      }

      total_length += igrp->enc.len.instrs[phase];
   }

   igrp->enc.len.word_padding = total_length % 2;
   total_length += igrp->enc.len.word_padding;

   igrp->enc.len.total = total_length;

   /* Set igrp header length and decode-assist. */
   igrp->hdr.length = igrp->enc.len.total / 2;
   igrp->hdr.da = calc_da(igrp);

   /* Set offset and update running offset byte count. */
   igrp->enc.offset = *offset_bytes;
   *offset_bytes += igrp->enc.len.total;
}

/**
 * \brief Calculates the alignment padding to be applied to
 *        the last instruction group in the shader.
 *
 * \param[in,out] last_igrp The last instruction group.
 * \param[in,out] offset_bytes The cumulative shader offset (in bytes).
 */
static inline void calc_align_padding(pco_igrp *last_igrp,
                                      unsigned *offset_bytes)
{
   /* We should never end up with a completely empty shader. */
   assert(last_igrp);

   unsigned total_align = last_igrp->enc.len.total % ROGUE_ICACHE_ALIGN;
   unsigned offset_align = last_igrp->enc.offset % ROGUE_ICACHE_ALIGN;

   if (total_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - total_align;
      *offset_bytes += padding;

      /* Pad the size of the last igrp. */
      last_igrp->enc.len.align_padding += padding;
      last_igrp->enc.len.total += padding;

      /* Update the last igrp header length. */
      last_igrp->hdr.length = last_igrp->enc.len.total / 2;
   }

   if (offset_align) {
      unsigned padding = ROGUE_ICACHE_ALIGN - offset_align;
      *offset_bytes += padding;

      /* Pad the size of the penultimate igrp. */
      pco_igrp *penultimate_igrp = pco_prev_igrp(last_igrp);

      /* If we only have one igrp then its offset will be zero. */
      assert(penultimate_igrp);

      penultimate_igrp->enc.len.align_padding += padding;
      penultimate_igrp->enc.len.total += padding;

      /* Update the penultimate igrp header length. */
      penultimate_igrp->hdr.length = penultimate_igrp->enc.len.total / 2;

      /* Update the offset of the last igrp. */
      last_igrp->enc.offset += padding;
   }
}

static void emit_igrp(pco_builder *b, pco_igrp *igrp, unsigned *offset_bytes)
{
   igrp->variant.hdr = pco_igrp_hdr_variant(igrp);
   igrp->variant.lower_src = pco_igrp_src_variant(igrp, false);
   igrp->variant.upper_src = pco_igrp_src_variant(igrp, true);
   igrp->variant.iss = pco_igrp_iss_variant(igrp);
   igrp->variant.dest = pco_igrp_dest_variant(igrp);

   calc_lengths(igrp, offset_bytes);
   pco_builder_insert_igrp(b, igrp);
}

/* Only sources may use read-only input banks. */
static bool is_coissue_reg(pco_ref ref, unsigned num_temps, unsigned slot,
                           bool allow_banks)
{
   if (!pco_ref_is_hwreg(ref) || pco_ref_get_bits(ref) != 32 ||
       !pco_ref_is_scalar(ref) || ref.val > ROGUE_MAX_REG_OFFSET)
      return false;

   switch (ref.reg_class) {
   case PCO_REG_CLASS_TEMP:
      return ref.val < num_temps;
   case PCO_REG_CLASS_CONST:
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_COEFF:
      /* Fit the widest records of either half. B and C have at most
       * two bank bits and eight index bits in the upper half. */
      return allow_banks &&
             (slot == 0 || (pco_map_reg_bank_bits(ref) <= 2 && ref.val < 256));
   default:
      return false;
   }
}

/* Both phases accept ABS on all inputs. NEG and FLR depend on the op. */
static const struct coissue_op {
   uint8_t neg, flr;
   bool allowed;
} coissue_ops[_PCO_OP_COUNT] = {
   [PCO_OP_FADD] = { 0b001, 0b001, true },
   [PCO_OP_FMUL] = { 0b001, 0b001, true },
   [PCO_OP_FMAD] = { 0b111, 0b100, true },
   [PCO_OP_MBYP] = { 0b001, 0b000, true },
};

static bool is_coissue_alu_candidate(const pco_instr *instr,
                                     unsigned num_temps)
{
   if (!instr)
      return false;

   const struct coissue_op *op = &coissue_ops[instr->op];
   if (!op->allowed || (instr->op == PCO_OP_FMAD && pco_instr_get_lp(instr)) ||
       !pco_instr_has_plain_scalar_alu_shape(instr))
      return false;

   if (!is_coissue_reg(instr->dest[0], num_temps, 0, false) ||
       pco_ref_has_mods_set(instr->dest[0]))
      return false;

   for (unsigned j = 0; j < instr->num_srcs; ++j) {
      pco_ref src = instr->src[j];
      if (!is_coissue_reg(src, num_temps, j, true) ||
          !ref_src_map_valid(src, PCO_IO_S0 + j, NULL))
         return false;
      if (src.elem || src.oneminus || src.clamp ||
          (src.neg && !(op->neg & BITFIELD_BIT(j))) ||
          (src.flr && !(op->flr & BITFIELD_BIT(j))))
         return false;
   }
   return true;
}

static bool coissue_p1_ports(const pco_instr *instr)
{
   /* Encodable bank/index bits are not an actual port grant. In particular
    * COEFF can use S2 for a singleton FMAD addend, but it cannot use S5. */
   for (unsigned j = 0; j < instr->num_srcs; ++j)
      if (!ref_src_map_valid(instr->src[j], PCO_IO_S3 + j, NULL))
         return false;
   return true;
}

static bool coissue_reads_temp(const pco_instr *instr, unsigned temp)
{
   pco_foreach_instr_src (src, instr) {
      if (src->reg_class == PCO_REG_CLASS_TEMP && src->val == temp)
         return true;
   }
   return false;
}

/* The matcher guarantees scalar TEMP destinations and direct sources. */
static bool coissue_independent(const pco_instr *a, const pco_instr *b)
{
   return a->dest[0].val != b->dest[0].val &&
          !coissue_reads_temp(b, a->dest[0].val) &&
          !coissue_reads_temp(a, b->dest[0].val);
}

/* With no adjacent pair at the head, try A/C + B/D or A/D + B/C in a
 * four-instruction window. Require two pairs rather than moving an issue
 * merely to steal an adjacent pairing opportunity. Only the instruction
 * pulled into P1 moves: it must commute with every instruction it crosses.
 * Using the pair whitelist for the whole window excludes implicit state,
 * waits and side effects, as well as unencodable sources in either phase.
 */
static bool find_coissue_window(const struct list_head *pending,
                                pco_instr *window[4], unsigned wide_temps)
{
   /* The caller already checked the first two instructions. */
   const struct list_head *link = window[1]->link.next;
   for (unsigned i = 2; i < 4; ++i, link = link->next) {
      if (link == pending)
         return false;
      window[i] = list_entry(link, pco_instr, link);
      if (!is_coissue_alu_candidate(window[i], wide_temps))
         return false;
   }

   pco_instr *a = window[0], *b = window[1], *c = window[2], *d = window[3];
   /* Both successful permutations place C and D in P1. */
   if (!coissue_p1_ports(c) || !coissue_p1_ports(d) ||
       !coissue_independent(b, c) || !coissue_independent(b, d))
      return false;

   if (coissue_independent(a, c)) {
      SWAP(window[1], window[2]);
      return true;
   }

   if (coissue_independent(a, d) && coissue_independent(c, d)) {
      window[1] = d;
      window[2] = b;
      window[3] = c;
      return true;
   }

   return false;
}

static void pco_map_pair_phase(pco_igrp *igrp, pco_instr *instr, unsigned slot)
{
   enum pco_op_phase phase = slot ? PCO_OP_PHASE_1 : PCO_OP_PHASE_0;
   enum pco_io ft = slot ? PCO_IO_FT1 : PCO_IO_FT0;

   /* The matcher already requires default execution modifiers. */
   list_del(&instr->link);
   igrp->instrs[phase] = instr;
   instr->phase = phase;
   instr->parent_igrp = igrp;
   ralloc_steal(igrp, instr);

   for (unsigned j = 0; j < instr->num_srcs; ++j) {
      unsigned s = 3 * slot + j;
      igrp->srcs.s[s] = instr->src[j];
      instr->src[j] = pco_ref_io(PCO_IO_S0 + s);
      pco_ref_xfer_mods(&instr->src[j], &igrp->srcs.s[s], true);
   }

   igrp->iss.is[4 + slot] = pco_ref_io(ft);
   igrp->dests.w[slot] = instr->dest[0];
   instr->dest[0] = pco_ref_io(ft);

   switch (instr->op) {
   case PCO_OP_FADD: igrp->variant.instr[phase].main = pco_fadd_variant(instr); break;
   case PCO_OP_FMUL: igrp->variant.instr[phase].main = pco_fmul_variant(instr); break;
   case PCO_OP_FMAD: igrp->variant.instr[phase].main = pco_fmad_variant(instr); break;
   case PCO_OP_MBYP: igrp->variant.instr[phase].main = pco_mbyp_variant(instr); break;
   default: UNREACHABLE("Not a co-issue ALU op");
   }
}

static pco_igrp *emit_coissue_pair(pco_builder *b, pco_instr *first,
                                   pco_instr *second, unsigned *offset_bytes)
{
   pco_igrp *igrp = pco_igrp_create(b->func);
   igrp->hdr.oporg = PCO_OPORG_P0_P1;
   igrp->hdr.w1p = true;
   igrp->hdr.w0p = true;
   igrp->hdr.cc = pco_map_exec_cnd_to_cc(PCO_EXEC_CND_E1_ZX);
   igrp->hdr.rpt = 1;
   igrp->hdr.alutype = PCO_ALUTYPE_MAIN;
   pco_map_pair_phase(igrp, first, 0);
   pco_map_pair_phase(igrp, second, 1);
   emit_igrp(b, igrp, offset_bytes);
   return igrp;
}

/**
 * \brief Groups PCO instructions into instruction groups.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_group_instrs(pco_shader *shader)
{
   pco_builder b;
   pco_igrp *igrp = NULL;
   unsigned offset_bytes = 0;
   const bool enable_coissue = pco_ctx_perf_options(shader->ctx) & PCO_PERF_COISSUE;
   unsigned wide_temps = 0;
   if (enable_coissue && shader->is_legalized && !shader->is_internal &&
       (shader->stage == MESA_SHADER_FRAGMENT ||
        shader->stage == MESA_SHADER_VERTEX) && shader->ctx &&
       shader->ctx->dev_info &&
       pvr_get_packed_bvnc(shader->ctx->dev_info) == PVR_BVNC_PACK(22, 87, 104, 18))
      wide_temps = rogue_get_temps(shader->ctx->dev_info);

   assert(!shader->is_grouped);

   pco_foreach_func_in_shader (func, shader) {
      const unsigned func_temps =
         func->type == PCO_FUNC_TYPE_ENTRYPOINT ? wide_temps : 0;
      bool skip_next_pending = false;

      /* TODO: double check that *start* alignment is satisfied by
       * calc_align_padding when having multiple functions?
       */
      pco_foreach_block_in_func (block, func) {
         struct list_head pending_instrs;
         list_replace(&block->instrs, &pending_instrs);
         list_inithead(&block->instrs);
         b = pco_builder_create(func, pco_cursor_after_block(block));

         while (!list_is_empty(&pending_instrs)) {
            pco_instr *instr =
               list_first_entry(&pending_instrs, pco_instr, link);
            pco_instr *next =
               list_is_singular(&pending_instrs)
                  ? NULL
                  : list_entry(instr->link.next, pco_instr, link);

            const bool pair_candidates = func_temps && !skip_next_pending &&
               is_coissue_alu_candidate(instr, func_temps) &&
               is_coissue_alu_candidate(next, func_temps);
            pco_instr *window[4] = { instr, next };
            if (pair_candidates && coissue_p1_ports(next) &&
                coissue_independent(instr, next)) {
               igrp = emit_coissue_pair(&b, instr, next, &offset_bytes);
            } else if (pair_candidates &&
                       find_coissue_window(&pending_instrs, window, func_temps)) {
               emit_coissue_pair(&b, window[0], window[1], &offset_bytes);
               igrp = emit_coissue_pair(&b, window[2], window[3], &offset_bytes);
            } else {
               skip_next_pending = (instr->op == PCO_OP_BR_SKIP_NEXT);
               igrp = pco_igrp_create(func);
               pco_map_igrp(igrp, instr);
               emit_igrp(&b, igrp, &offset_bytes);
            }
         }
      }

      /* Ensure the final instruction group has a total size and offset
       * that are a multiple of the icache alignment.
       */
      calc_align_padding(igrp, &offset_bytes);
   }

   shader->is_grouped = true;
   return true;
}
