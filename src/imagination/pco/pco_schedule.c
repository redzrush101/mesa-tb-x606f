/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"

#include "common/pvr_device_info.h"
#include "hwdef/rogue_hw_defs.h"
#include "util/u_debug.h"

#include <stdbool.h>

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   pco_builder b;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            b = pco_builder_create(func, pco_cursor_after_instr(instr));

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_instr *wdf = pco_wdf(&b, *psrc);
            wdf->delayable_smp_wdf = instr->op == PCO_OP_SMP;

            progress = true;
            break;
         }
      }
   }

   return progress;
}

static bool
wdf_direct_dword_ref(pco_ref ref)
{
   if (!pco_ref_is_hwreg(ref) || pco_ref_get_bits(ref) != 32 ||
       ref.val > ROGUE_MAX_REG_OFFSET ||
       pco_ref_get_chans(ref) - 1 > ROGUE_MAX_REG_OFFSET - ref.val)
      return false;

   /* These classes are disjoint physical banks. In particular, do not mix
    * CONST with other refs that can map to the SPECIAL bank. */
   switch (ref.reg_class) {
   case PCO_REG_CLASS_TEMP:
   case PCO_REG_CLASS_SHARED:
   case PCO_REG_CLASS_COEFF:
   case PCO_REG_CLASS_VTXIN:
   case PCO_REG_CLASS_CONST:
      return true;
   default:
      return false;
   }
}

static bool
wdf_sample_op(const pco_instr *smp)
{
   if (smp->op != PCO_OP_SMP || smp->num_dests != 1 || smp->num_srcs != 6 ||
       !pco_instr_has_plain_exec(smp) || pco_instr_get_dim(smp) != PCO_DIM_2D ||
       pco_instr_get_sb_mode(smp) != PCO_SB_MODE_NONE ||
       pco_instr_get_schedswap(smp) != PCO_SCHEDSWAP_NONE ||
       pco_instr_get_mcu_cache_mode_ld(smp) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
       pco_instr_get_lod_mode(smp) == PCO_LOD_MODE_GRADIENTS ||
       pco_instr_get_f16(smp) || pco_instr_get_array(smp) ||
       pco_instr_get_integer(smp) || pco_instr_get_proj(smp) ||
       pco_instr_get_pplod(smp) || pco_instr_get_tao(smp) ||
       pco_instr_get_soo(smp) || pco_instr_get_sno(smp) ||
       !pco_ref_is_drc(smp->src[0]) ||
       smp->src[0].val > PCO_DRC_1 ||
       !pco_ref_is_null(smp->src[4]) || !pco_ref_is_imm(smp->src[5]))
      return false;

   return true;
}

static bool
wdf_sample_regs(const pco_instr *smp)
{
   pco_ref dst = smp->dest[0];
   unsigned chans = pco_ref_get_chans(dst);
   if (!wdf_direct_dword_ref(dst) || dst.reg_class != PCO_REG_CLASS_TEMP ||
       pco_ref_has_mods_set(dst) || chans > 4 ||
       pco_ref_get_imm(smp->src[5]) != chans)
      return false;

   /* Image state, coordinate/LOD payload, sampler state. */
   for (unsigned j = 1; j <= 3; ++j) {
      pco_ref src = smp->src[j];
      if (!wdf_direct_dword_ref(src) || pco_ref_has_mods_set(src))
         return false;
      if (j != 2 && (src.reg_class != PCO_REG_CLASS_SHARED ||
                     pco_ref_get_chans(src) != ROGUE_NUM_TEXSTATE_DWORDS))
         return false;
   }
   return true;
}

static bool
wdf_scalar_alu(const pco_instr *instr)
{
   /* Only scalar ALU with no implicit persistent writes. In particular,
    * never cross a DRC use, memory operation, mask change or branch. */
   switch (instr->op) {
   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD: break;
   default: return false;
   }

   if (!pco_instr_has_plain_scalar_alu_shape(instr))
      return false;

   pco_ref dst = instr->dest[0];
   if (!wdf_direct_dword_ref(dst) || dst.reg_class != PCO_REG_CLASS_TEMP ||
       !pco_ref_is_scalar(dst) || pco_ref_has_mods_set(dst))
      return false;

   for (unsigned j = 0; j < instr->num_srcs; ++j) {
      pco_ref src = instr->src[j];
      if (!pco_ref_is_scalar(src) || pco_ref_get_bits(src) != 32 ||
          src.elem || src.oneminus || src.clamp)
         return false;
      if (instr->op == PCO_OP_MOVI32) {
         if (!pco_ref_is_imm(src) || pco_ref_has_mods_set(src))
            return false;
      } else if (!wdf_direct_dword_ref(src)) {
         return false;
      }
   }
   return true;
}

static bool
reads_reg(const pco_instr *instr, pco_ref dest)
{
   pco_foreach_instr_src (src, instr) {
      if (pco_ref_is_hwreg(*src) && pco_refs_are_overlapping_regs(*src, dest))
         return true;
   }
   return false;
}

/* Shape checks guarantee direct register footprints and one destination.
 * Check cross-instruction aliases only: a sample may reuse its own UV.
 */
static bool
regs_independent(const pco_instr *a, const pco_instr *b)
{
   return !pco_refs_are_overlapping_regs(a->dest[0], b->dest[0]) &&
          !reads_reg(a, b->dest[0]) && !reads_reg(b, a->dest[0]);
}

static pco_instr *
wdf_next_local(pco_instr *instr)
{
   return pco_is_last_instr(instr) ? NULL :
          list_entry(instr->link.next, pco_instr, link);
}

/* Find the last safe position of each wait, independently. Stop on
 * unknown ops and never cross a block boundary or another DRC use. */
static inline void
wdf_find_positions(pco_instr *wait, pco_instr *const *samples,
                   pco_instr **after, unsigned count)
{
   unsigned moving = BITFIELD_MASK(count);
   pco_instr *next = wdf_next_local(wait);
   for (unsigned n = 0; moving && next && n < 4 && wdf_scalar_alu(next); ++n) {
      u_foreach_bit (i, moving) {
         if (regs_independent(samples[i], next))
            after[i] = next;
         else
            moving &= ~BITFIELD_BIT(i);
      }
      next = wdf_next_local(next);
   }
}

static bool
wdf_ge8320_fs(const pco_shader *shader)
{
   return !shader->is_grouped && shader->ctx && shader->ctx->dev_info &&
          !shader->is_internal && shader->stage == MESA_SHADER_FRAGMENT &&
          pvr_get_packed_bvnc(shader->ctx->dev_info) == PVR_BVNC_PACK(22, 87, 104, 18);
}

static pco_instr *
wdf_matching_wait(pco_instr *smp)
{
   pco_instr *wait = wdf_next_local(smp);
   if (!wait || wait->op != PCO_OP_WDF || !wait->delayable_smp_wdf ||
       wait->num_dests != 0 || wait->num_srcs != 1 ||
       !pco_ref_is_drc(wait->src[0]) || wait->src[0].val != smp->src[0].val)
      return NULL;

   return wait;
}

static pco_instr *
wdf_movable_wait(pco_instr *smp)
{
   pco_instr *wait = wdf_matching_wait(smp);
   if (!wait)
      return NULL;

   /* A skip can land at the wait without executing the sample, including
    * across empty blocks. */
   pco_instr *prev = pco_prev_instr(smp);
   return prev && prev->op == PCO_OP_BR_SKIP_NEXT ? NULL : wait;
}

bool pco_dual_drc_sample_op(const pco_instr *smp)
{
   return wdf_sample_op(smp) && smp->src[0].val == PCO_DRC_0 &&
          pco_instr_get_lod_mode(smp) == PCO_LOD_MODE_NORMAL &&
          pco_ref_get_chans(smp->src[2]) == 2;
}

/* A four-channel MUL+ADD tap and its next UV setup fit in this window. */
#define DUAL_DRC_MAX_ALU 12

static pco_instr *
dual_drc_find_second(pco_instr *first, pco_instr *wait0,
                     pco_instr *late[DUAL_DRC_MAX_ALU], unsigned *nlate)
{
   pco_instr *next = wdf_next_local(wait0);
   for (unsigned n = 0; next && n < DUAL_DRC_MAX_ALU && wdf_scalar_alu(next); ++n) {
      /* Stable-partition the window: keep independent setup before SMP1,
       * and sink ALU needing WDF0 (e.g. the weighted sum) past SMP1. An
       * early instruction must not cross a late instruction with a RAW,
       * WAR, or WAW dependency.
       */
      bool early = regs_independent(first, next);
      for (unsigned i = 0; early && i < *nlate; ++i)
         early = regs_independent(late[i], next);
      if (!early)
         late[(*nlate)++] = next;
      next = wdf_next_local(next);
   }

   if (!next || !pco_dual_drc_sample_op(next) || !wdf_sample_regs(next) ||
       !regs_independent(first, next))
      return NULL;

   /* SMP1 cannot be hoisted over any late ALU that supplies its inputs
    * (including dependent UV math) or touches its result. */
   for (unsigned i = 0; i < *nlate; ++i)
      if (!regs_independent(next, late[i]))
         return NULL;

   return next;
}

static bool
dual_drc_counter_available(pco_func *func)
{
   /* The original schedule drains each DRC0 issue. Only use DRC1 if it
    * belongs exclusively to this pass, including across block entries. */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src (src, instr) {
         if (pco_ref_is_drc(*src) && src->val != PCO_DRC_0)
            return false;
      }
   }
   return true;
}

bool pco_dual_drc_shader(const pco_shader *shader)
{
   return wdf_ge8320_fs(shader) &&
          (pco_ctx_perf_options(shader->ctx) & PCO_PERF_DUAL_DRC);
}

static void
move_after(pco_instr *instr, pco_instr *after)
{
   list_del(&instr->link);
   list_add(&instr->link, &after->link);
}

/* Run after RA and pco_end so the physical footprints and final issue are
 * known. A pair first partitions the setup/consumer window, then uses the
 * same four-issue wait placement as a singleton. Insert in reverse order
 * so WDF0 precedes WDF1 when they have the same insertion point.
 */
static bool
schedule_sample_waits(pco_shader *shader, bool pair)
{
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      if (func->type != PCO_FUNC_TYPE_ENTRYPOINT ||
          (pair && !dual_drc_counter_available(func)))
         continue;

      pco_foreach_block_in_func (block, func) {
         for (pco_instr *first = pco_first_instr(block); first;
              first = wdf_next_local(first)) {
            if (!(pair ? pco_dual_drc_sample_op(first) : wdf_sample_op(first)) ||
                !wdf_sample_regs(first))
               continue;

            pco_instr *wait = wdf_movable_wait(first);
            if (!wait)
               continue;

            pco_instr *samples[2] = { first };
            pco_instr *waits[2] = { wait };
            pco_instr *after[2] = { wait };
            if (pair) {
               pco_instr *late[DUAL_DRC_MAX_ALU];
               unsigned nlate = 0;
               pco_instr *second = dual_drc_find_second(first, wait, late, &nlate);
               pco_instr *wait1 = second ? wdf_matching_wait(second) : NULL;
               if (!wait1)
                  continue;

               pco_instr *at = wait1;
               for (unsigned i = 0; i < nlate; ++i) {
                  move_after(late[i], at);
                  at = late[i];
               }
               second->src[0] = wait1->src[0] = pco_ref_drc(PCO_DRC_1);
               samples[1] = first = second;
               waits[1] = wait1;
               after[0] = after[1] = second;
            }

            unsigned count = pair ? 2 : 1;
            wdf_find_positions(waits[count - 1], samples, after, count);
            while (count--) {
               if (after[count] != waits[count]) {
                  move_after(waits[count], after[count]);
                  progress = true;
               }
            }
         }
      }
   }
   return progress;
}

bool pco_dual_drc(pco_shader *shader)
{
   return shader->is_legalized && pco_dual_drc_shader(shader) &&
          schedule_sample_waits(shader, true);
}

bool pco_delay_wdf(pco_shader *shader)
{
   return (pco_ctx_perf_options(shader->ctx) & PCO_PERF_DELAY_WDF) &&
          shader->is_legalized && wdf_ge8320_fs(shader) &&
          schedule_sample_waits(shader, false);
}
