/* SPDX-License-Identifier: MIT */

#include "common/pvr_iface.h"
#include "hwdef/rogue_hw_utils.h"
#include "pco_test_helpers.h"
#include "pco_uscgen_programs.h"

enum fixture { FILTERED, GATHER, CUBE, SHADOW, EXTERNAL };

static bool is_filtered_2d(enum fixture kind)
{
   return kind == FILTERED || kind == EXTERNAL;
}

static const struct { const char *name; nir_texop op; unsigned fixups; } fixtures[] = {
   [FILTERED] = { "filtered 2D", nir_texop_tex, PCO_TEX_FIXUP_FILTERED },
   [EXTERNAL] = { "external 2D", nir_texop_tex, PCO_TEX_FIXUP_FILTERED },
   [GATHER] = { "2D gather with offset", nir_texop_tg4,
                PCO_TEX_FIXUP_GATHER_MIRRORED | PCO_TEX_FIXUP_GATHER_BORDER },
   [CUBE] = { "cube LOD", nir_texop_txl, PCO_TEX_FIXUP_NONSEAMLESS_CUBE },
   [SHADOW] = { "2D shadow", nir_texop_tex, PCO_TEX_FIXUP_SHADOW_DREF },
};

struct test_state {
   unsigned skip, seen;
   bool dynamic;
};

static bool
skip_workaround(void *data, struct pco_tex_ref image, struct pco_tex_ref sampler,
                unsigned fixup)
{
   struct test_state *state = data;
   CHECK(fixup && !(state->seen & fixup));
   state->seen |= fixup;
   CHECK(image.set == 1 && image.binding == 2);
   CHECK(sampler.set == image.set && sampler.binding == image.binding);
   CHECK(image.element == (state->dynamic ? UINT_MAX : 0));
   CHECK(sampler.element == image.element);
   return !state->dynamic && !(fixup & ~state->skip);
}

static nir_shader *make_shader(enum fixture kind, bool dynamic)
{
   unsigned num_coords = kind == CUBE ? 3 : 2;
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(),
                                                  "GE8320 texture fast path");
   nir_def *coords = nir_load_preamble(&b, num_coords, 32, .base = 0);
   nir_def *elem = dynamic ? nir_load_preamble(&b, 1, 32, .base = num_coords)
                           : nir_imm_int(&b, 0);
   nir_tex_instr *tex = nir_tex_instr_create(b.shader, is_filtered_2d(kind) ? 3 : 4);
   tex->op = fixtures[kind].op;
   tex->sampler_dim = kind == CUBE ? GLSL_SAMPLER_DIM_CUBE :
                      kind == EXTERNAL ? GLSL_SAMPLER_DIM_EXTERNAL : GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = num_coords;
   tex->texture_index = tex->sampler_index = pco_pack_desc(1, 2);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coords);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_backend1, elem);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_backend2, elem);
   switch (kind) {
   case FILTERED:
   case EXTERNAL: break;
   case CUBE:
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 1.0f));
      break;
   case GATHER:
      tex->component = 3;
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_offset, nir_imm_ivec2(&b, 1, -1));
      break;
   case SHADOW:
      tex->is_shadow = tex->is_new_style_shadow = true;
      tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_comparator,
         nir_load_preamble(&b, 1, 32, .base = num_coords + dynamic));
      break;
   }
   nir_def_init(&tex->instr, &tex->def, kind == SHADOW ? 1 : 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   if (kind == SHADOW) {
      /* Model one already-packed R32 output: Dref must remain live through
       * PFO and instruction encoding, not just texture lowering. */
      nir_store_output(&b, &tex->def, nir_imm_int(&b, 0),
                       .src_type = nir_type_invalid | 32,
                       .io_semantics = { .location = FRAG_RESULT_DATA0, .num_slots = 1 });
   } else {
      for (unsigned i = 0; i < 4; i++)
         nir_store_output(&b, nir_channel(&b, &tex->def, i), nir_imm_int(&b, 0),
                          .component = i,
                          .io_semantics = { .location = FRAG_RESULT_DATA0 });
   }

   return b.shader;
}

static void check_seen(enum fixture kind, unsigned skipped, unsigned seen)
{
   CHECK(seen == (skipped == PCO_TEX_FIXUP_SHADOW_UNORM
                 ? skipped : fixtures[kind].fixups));
}

static void check_lowering(pco_ctx *ctx, enum fixture kind, unsigned skip, bool dynamic)
{
   nir_shader *nir = make_shader(kind, dynamic);
   pco_data data = { 0 };
   struct test_state state = { .skip = skip, .dynamic = dynamic };
   CHECK(pco_nir_lower_tex(nir, &data, ctx, skip_workaround, &state));
   const unsigned skipped = dynamic ? 0 : skip;
   check_seen(kind, skipped, state.seen);
   nir_validate_shader(nir, "after GE8320 test sample lowering");

   unsigned native = 0, raw = 0, image_meta = 0, compare_meta = 0, border = 0;
   unsigned compares = 0;
   nir_foreach_block (block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr (instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_smp_pco: native++; break;
         case nir_intrinsic_smp_raw_pco:
            CHECK(intr->def.num_components == 16);
            raw++;
            break;
         case nir_intrinsic_load_tex_meta_pco: image_meta++; break;
         case nir_intrinsic_load_smp_meta_pco:
            border += nir_intrinsic_component(intr) == PCO_SAMPLER_META_BORDER_R;
            compare_meta += nir_intrinsic_component(intr) == PCO_SAMPLER_META_COMPARE_OP;
            break;
         case nir_intrinsic_alphatst_pco: {
            compares++;
            nir_def *dref = intr->src[1].ssa;
            if (skipped == PCO_TEX_FIXUP_SHADOW_FLOAT) {
               CHECK(nir_def_as_intrinsic(dref)->intrinsic == nir_intrinsic_load_preamble);
            } else {
               nir_alu_instr *alu = nir_def_as_alu(dref);
               CHECK(alu->op == (skipped ? nir_op_fsat : nir_op_bcsel));
               if (!skipped) {
                  CHECK(nir_def_as_alu(alu->src[1].src.ssa)->op == nir_op_fsat);
                  CHECK(nir_def_as_alu(alu->src[1].src.ssa)->src[0].src.ssa ==
                        alu->src[2].src.ssa);
               }
            }
            CHECK(nir_def_as_alu(intr->src[2].ssa)->op == nir_op_iand);
            break;
         }
         default: break;
         }
      }
   }

   const unsigned needed = fixtures[kind].fixups & ~skipped;
   const bool needs_border = (is_filtered_2d(kind) && needed) ||
                             (kind == GATHER && (needed & PCO_TEX_FIXUP_GATHER_BORDER));
   CHECK(compares == (kind == SHADOW));
   CHECK(border == needs_border && compare_meta == (needs_border || kind == SHADOW));
   CHECK(data.common.uses.usclib == (kind != SHADOW && needed));
   CHECK(raw == (kind == GATHER || (is_filtered_2d(kind) && needed)));
   CHECK(native == (kind != GATHER) + (kind == CUBE && needed));
   CHECK((is_filtered_2d(kind) ? !!image_meta : image_meta) ==
         (kind == SHADOW ? !skipped : kind != GATHER && !!needed));
   ralloc_free(nir);
}

static void check_fixup_prefilter(const struct pvr_device_info *dev)
{
   const struct {
      nir_texop op;
      unsigned expect;
      bool array, shadow, cube, integer;
   } cases[] = {
      { nir_texop_tex, PCO_TEX_FIXUP_FILTERED },
      { nir_texop_tex, PCO_TEX_FIXUP_FILTERED, .array = true }, /* ETC2 layer view. */
      { nir_texop_tex, PCO_TEX_FIXUP_SHADOW_DREF, .array = true, .shadow = true },
      { nir_texop_txl, PCO_TEX_FIXUP_SHADOW_DREF, .array = true, .shadow = true },
      { nir_texop_tg4, PCO_TEX_FIXUP_GATHER_MIRRORED, .array = true, .shadow = true },
      { nir_texop_txf, 0, .array = true },
      { nir_texop_tg4, PCO_TEX_FIXUP_GATHER_MIRRORED | PCO_TEX_FIXUP_GATHER_BORDER, .array = true },
      { nir_texop_tg4, PCO_TEX_FIXUP_GATHER_MIRRORED, .array = true, .integer = true },
      { nir_texop_txs, 0, .array = true },
      { nir_texop_txl, PCO_TEX_FIXUP_FILTERED, .array = true },
      { nir_texop_txl, 0, .array = true, .cube = true },
      { nir_texop_txl, PCO_TEX_FIXUP_NONSEAMLESS_CUBE, .cube = true },
      { nir_texop_txd, PCO_TEX_FIXUP_NONSEAMLESS_CUBE, .cube = true }, /* Lowered to txl. */
      { nir_texop_txd, PCO_TEX_FIXUP_NONSEAMLESS_CUBE | PCO_TEX_FIXUP_SHADOW_DREF,
        .cube = true, .shadow = true },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const nir_tex_instr tex = {
         .op = cases[i].op, .is_array = cases[i].array, .is_shadow = cases[i].shadow,
         .sampler_dim = cases[i].cube ? GLSL_SAMPLER_DIM_CUBE : GLSL_SAMPLER_DIM_2D,
         .dest_type = cases[i].integer ? nir_type_int32 : nir_type_float32,
      };
      CHECK(pco_tex_possible_fixups(&tex, dev) == cases[i].expect);
   }

   const nir_tex_instr external = {
      .op = nir_texop_tex, .sampler_dim = GLSL_SAMPLER_DIM_EXTERNAL,
      .dest_type = nir_type_float32,
   };
   CHECK(pco_tex_possible_fixups(&external, dev) == PCO_TEX_FIXUP_FILTERED);
}

static void check_dref_proof(void)
{
   const unsigned depth = PCO_IMAGE_PCK_DEPTH_VIEW;
   const unsigned unorm = PVR_PCK_INFO_UNORM_BIT;
   CHECK(pco_tex_shadow_dref_proof(depth | unorm) == PCO_TEX_FIXUP_SHADOW_UNORM);
   CHECK(pco_tex_shadow_dref_proof(depth) == PCO_TEX_FIXUP_SHADOW_FLOAT);
   CHECK(!pco_tex_shadow_dref_proof(0));
   CHECK(!pco_tex_shadow_dref_proof(unorm)); /* Not a depth view. */
   CHECK(!pco_tex_shadow_dref_proof(depth | PCO_IMAGE_PCK_SNORM_FORMAT));
   CHECK(!pco_tex_shadow_dref_proof(depth | unorm | PCO_IMAGE_PCK_ETC2_RGB8A1));
}

struct shader_size {
   unsigned bytes, temps, groups;
};

static struct shader_size compile(pco_ctx *ctx, enum fixture kind, unsigned skip)
{
   nir_shader *nir = make_shader(kind, false);
   pco_binding_data bindings[3] = { [2] = {
      .is_img_smp = true,
      .used = true,
      .range = { .start = 4, .count = 28, .stride = 28 },
   } };
   pco_data data = { 0 };
   data.fs.outputs[FRAG_RESULT_DATA0].count = kind == SHADOW ? 1 : 4;
   data.common.preamble.count = kind == CUBE || kind == SHADOW ? 3 : 2;
   data.common.shareds = 32;
   data.common.desc_sets[1] = (pco_descriptor_set_data){
      .binding_count = ARRAY_SIZE(bindings),
      .bindings = bindings,
      .used = true,
   };

   /* The fixture already contains lowered I/O and descriptor references. */
   nir->info.internal = true;
   struct test_state state = { .skip = skip };
   pco_lower_nir_with_tex_fixup_cb(ctx, nir, &data, skip_workaround, &state);
   check_seen(kind, skip, state.seen);
   pco_shader *shader = compile_fixture(ctx, nir, &data);
   struct shader_size size = {
      .bytes = pco_shader_binary_size(shader),
      .temps = pco_shader_data(shader)->common.temps,
   };
   unsigned compares = 0;
   pco_foreach_igrp_in_func (group, pco_entrypoint(shader)) {
      const pco_instr *backend = group->instrs[PCO_OP_PHASE_BACKEND];
      compares += backend && backend->op == PCO_OP_ALPHATST;
      size.groups++;
   }
   CHECK(compares == (kind == SHADOW));
   ralloc_free(nir);
   return size;
}

int
main(void)
{
   struct pvr_device_info dev;
   glsl_type_singleton_init_or_ref();
   pco_ctx *ctx = test_context("ge8320", &dev);
   pco_ctx_setup_usclib(ctx, pco_usclib_0_nir, sizeof(pco_usclib_0_nir));

   check_fixup_prefilter(&dev);
   check_dref_proof();
   static const struct {
      enum fixture kind;
      unsigned proof;
      const char *name;
   } cases[] = {
      { FILTERED }, { GATHER }, { CUBE }, { EXTERNAL },
      { SHADOW, PCO_TEX_FIXUP_SHADOW_UNORM, "2D shadow UNORM" },
      { SHADOW, PCO_TEX_FIXUP_SHADOW_FLOAT, "2D shadow float" },
      { GATHER, PCO_TEX_FIXUP_GATHER_MIRRORED, "gather, mirrored only" },
      { GATHER, PCO_TEX_FIXUP_GATHER_BORDER, "gather, border only" },
   };
   struct shader_size generic[ARRAY_SIZE(fixtures)];
   for (unsigned i = 0; i < ARRAY_SIZE(fixtures); ++i) {
      test_case = fixtures[i].name;
      check_lowering(ctx, i, 0, false);
      check_lowering(ctx, i, fixtures[i].fixups, true);
      generic[i] = compile(ctx, i, 0);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const enum fixture kind = cases[i].kind;
      unsigned proof = cases[i].proof ? cases[i].proof : fixtures[kind].fixups;
      test_case = cases[i].name ? cases[i].name : fixtures[kind].name;
      check_lowering(ctx, kind, proof, false);
      if (kind == GATHER && proof != fixtures[GATHER].fixups)
         continue; /* One missing gather proof still needs the generic lowering. */
      struct shader_size base = generic[kind];
      struct shader_size native = compile(ctx, kind, proof);
      printf("GE8320 %s: %u bytes / %u temps / %u groups -> "
             "%u bytes / %u temps / %u groups\n", test_case,
             base.bytes, base.temps, base.groups,
             native.bytes, native.temps, native.groups);
      CHECK(native.bytes < base.bytes && native.groups < base.groups);
      CHECK(native.temps <= base.temps);
      if (kind != SHADOW) {
         CHECK(base.bytes > 4 * native.bytes && native.bytes < 1000);
         CHECK(native.temps <= rogue_get_optimal_temps(&dev));
      }
   }

   ralloc_free(ctx);
   glsl_type_singleton_decref();
   return EXIT_SUCCESS;
}
