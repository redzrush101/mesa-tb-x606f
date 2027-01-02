/* SPDX-License-Identifier: MIT */
/*
 * Small static corpus for fragment-codegen regressions. Each fixture is a
 * hand-built GE8320 fragment NIR shader that runs through the real PCO
 * backend. The test reports and checks instruction groups, allocated TEMPs
 * and spill slots per shader; it deliberately allows a stressed fixture to
 * spill, unlike compile_fixture().
 */

#include "hwdef/rogue_hw_defs.h"
#include "nir_builder.h"
#include "pco_test_helpers.h"

struct corpus_result {
   unsigned groups, temps, spills, bytes;
   unsigned vecs, comps, identity_mbyps;
};

static struct corpus_result corpus_total;
static unsigned corpus_shaders;

static void
store_rgba(nir_builder *b, nir_def *color)
{
   nir_def *zero = nir_imm_int(b, 0);
   for (unsigned i = 0; i < 4; i++)
      nir_store_output(b, nir_channel(b, color, i), zero,
                       .component = i, .src_type = nir_type_invalid | 32,
                       .io_semantics = { .location = FRAG_RESULT_DATA0,
                                         .num_slots = 1 });
}

static nir_def *
preamble(nir_builder *b, unsigned base, unsigned comps)
{
   return nir_load_preamble(b, comps, 32, .base = base);
}

/* One plain 2D sample: uv at base, TEX state at base + 2, SMP state after.
 * The fixture is the already-lowered shape so the corpus does not depend on
 * the workaround library.
 */
static nir_def *
sample_2d(nir_builder *b, unsigned base)
{
   nir_def *uv = preamble(b, base, 2);
   nir_def *tex_state = preamble(b, base + 2, ROGUE_NUM_TEXSTATE_DWORDS);
   nir_def *smp_state =
      preamble(b, base + 2 + ROGUE_NUM_TEXSTATE_DWORDS, ROGUE_NUM_TEXSTATE_DWORDS);

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   comps[0] = nir_channel(b, uv, 0);
   comps[1] = nir_channel(b, uv, 1);
   for (unsigned i = 2; i < ARRAY_SIZE(comps); i++)
      comps[i] = nir_undef(b, 1, 32);

   const pco_smp_flags flags = {
      .dim = PCO_DIM_2D,
      .fcnorm = true,
      .lod_mode = PCO_LOD_MODE_NORMAL,
   };
   return nir_smp_pco(b, 4, nir_vec(b, comps, ARRAY_SIZE(comps)),
                      tex_state, smp_state,
                      .smp_flags_pco = flags._, .range = 2);
}

static nir_def *
ubo_load(nir_builder *b, unsigned comps, unsigned byte_offset,
         nir_def *elem, bool dynamic)
{
   nir_def *desc;
   if (dynamic) {
      desc = nir_vec2(b, nir_imm_int(b, pco_pack_desc(0, 0)),
                      nir_channel(b, elem, 0));
   } else {
      desc = nir_imm_ivec2(b, pco_pack_desc(0, 0), 0);
   }
   nir_def *offset = nir_imm_int(b, byte_offset);
   return nir_load_ubo(b, comps, 32, desc, offset,
                       .align_mul = 16, .range = comps * 4);
}

/* Shared descriptor data for the UBO fixtures. Address-mode CB0 has its
 * dynamic offset folded into the base address by Gallium; explicit UBO
 * records always do.
 */
static void
setup_ubo_data(pco_data *data, pco_binding_data *bindings, bool inline_ubo)
{
   bindings[0] = (pco_binding_data){
      .used = true,
      .is_inline_ubo = inline_ubo,
      .range = { .start = 16, .count = inline_ubo ? 8u : 4u,
                 .stride = inline_ubo ? 0u : 4u },
      /* Gallium folds the dynamic offset into the address record. */
      .ubo_dynamic_offset_is_zero = !inline_ubo,
   };
   bindings[1] = (pco_binding_data){
      .used = true,
      .range = { .start = 24, .count = 16, .stride = 4 },
      .ubo_dynamic_offset_is_zero = true,
   };
   data->common.shareds = 40;
   data->common.desc_sets[0] = (pco_descriptor_set_data){
      .used = true,
      .binding_count = 2,
      .bindings = bindings,
   };
   data->fs.outputs[FRAG_RESULT_DATA0].count = 4;
}

static struct corpus_result
compile_corpus(pco_ctx *ctx, const char *name, nir_shader *nir, pco_data *data)
{
   test_case = name;
   pco_postprocess_nir(ctx, nir, data);
   pco_shader *shader = pco_trans_nir(ctx, nir, data, nir);
   CHECK(shader);
   pco_process_ir(ctx, shader);
   pco_encode_ir(ctx, shader);

   const pco_common_data *common = &pco_shader_data(shader)->common;
   struct corpus_result result = {
      .groups = count_igrps(pco_entrypoint(shader)),
      .temps = common->temps,
      .spills = common->spilled_temps,
      .bytes = pco_shader_binary_size(shader),
   };
   pco_foreach_instr_in_func (instr, pco_entrypoint(shader)) {
      if (instr->op == PCO_OP_VEC)
         result.vecs++;
      else if (instr->op == PCO_OP_COMP)
         result.comps++;
      else if (instr->op == PCO_OP_MBYP &&
               pco_refs_are_equal(instr->src[0], instr->dest[0], true))
         result.identity_mbyps++;
   }
   printf("%s: groups=%u temps=%u spills=%u bytes=%u vec=%u comp=%u ident=%u\n",
          name, result.groups, result.temps, result.spills, result.bytes,
          result.vecs, result.comps, result.identity_mbyps);

   CHECK(result.groups);
   CHECK(result.bytes);
   corpus_total.groups += result.groups;
   corpus_total.temps += result.temps;
   corpus_total.spills += result.spills;
   corpus_shaders++;
   return result;
}

/* (A) Textured tint: sample * a scalar/vector/dynamic tint. */
static void
test_tint(pco_ctx *ctx)
{
   static pco_binding_data bindings[2];

   for (unsigned variant = 0; variant < 4; ++variant) {
      const bool inl = variant < 2;
      const bool dynamic = variant == 3;
      const char *const names[] = {
         "tint inline scalar", "tint inline vector",
         "tint explicit CB", "tint dynamic SH",
      };
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                     pco_nir_options(),
                                                     "%s", names[variant]);
      /* Real application fragment, not an internal helper shader. */
      b.shader->info.internal = false;
      pco_data data = { 0 };
      setup_ubo_data(&data, bindings, inl);
      data.common.preamble.count = dynamic ? 12 : 10;

      nir_def *color = sample_2d(&b, 0);
      nir_def *out;
      if (variant == 0) {
         /* Three independent single-use scalar inline reads: FMUL src0,
          * FFMA src0 and FFMA src2.
          */
         nir_def *t0 = ubo_load(&b, 1, 0, NULL, false);
         nir_def *t1 = ubo_load(&b, 1, 4, NULL, false);
         nir_def *t2 = ubo_load(&b, 1, 8, NULL, false);
         nir_def *r = nir_fmul(&b, t0, nir_channel(&b, color, 0));
         nir_def *g = nir_ffma(&b, t1, nir_channel(&b, color, 1),
                              nir_channel(&b, color, 1));
         nir_def *bl = nir_ffma(&b, nir_channel(&b, color, 2), t2,
                               nir_channel(&b, color, 2));
         out = nir_vec4(&b, r, g, bl, nir_channel(&b, color, 3));
      } else if (variant == 1) {
         nir_def *tint = ubo_load(&b, 4, 0, NULL, false);
         out = nir_fmul(&b, color, tint);
      } else {
         nir_def *elem = dynamic ? preamble(&b, 10, 1) : NULL;
         nir_def *tint = ubo_load(&b, 4, 0, elem, dynamic);
         out = nir_fadd(&b, color, tint);
      }

      store_rgba(&b, out);
      compile_corpus(ctx, names[variant], b.shader, &data);
   }
}

/* (B) Rounded clip with distance AA, plus a coverage-masked twin. The
 * corpus stops before PFO, so a discard is modelled as the mask select that
 * decides the same writes without an ISP feedback instruction.
 */
static void
test_rounded_clip(pco_ctx *ctx, bool masked)
{
   const char *name = masked ? "rounded clip masked" : "rounded clip";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(), "%s", name);
   b.shader->info.internal = true;
   pco_data data = { 0 };
   data.common.preamble.count = 9;
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;

   nir_def *p = preamble(&b, 0, 2);
   nir_def *center = preamble(&b, 2, 2);
   nir_def *radius = preamble(&b, 4, 1);
   nir_def *base = preamble(&b, 5, 4);

   nir_def *q = nir_fsub(&b, nir_fabs(&b, nir_fsub(&b, p, center)),
                        nir_vec2(&b, radius, radius));
   nir_def *qmax = nir_fmax(&b, q, nir_imm_float(&b, 0.0f));
   nir_def *len2 = nir_ffma(&b, nir_channel(&b, qmax, 1),
                           nir_channel(&b, qmax, 1),
                           nir_fmul(&b, nir_channel(&b, qmax, 0),
                                    nir_channel(&b, qmax, 0)));
   nir_def *len = nir_fmul(&b, len2, nir_frsq(&b, len2));
   nir_def *outside = nir_fadd(&b, len,
                              nir_fmin(&b, nir_fmax(&b, nir_channel(&b, q, 0),
                                                   nir_channel(&b, q, 1)),
                                       nir_imm_float(&b, 0.0f)));
   nir_def *cov = nir_fsat(&b, nir_ffma(&b, nir_fneg(&b, outside),
                                        nir_imm_float(&b, 400.0f),
                                        nir_imm_float(&b, 0.5f)));
   nir_def *color = nir_fmul(&b, base, cov);
   if (masked)
      color = nir_bcsel(&b, nir_fge(&b, cov, nir_imm_float(&b, 0.01f)),
                        color, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f));
   store_rgba(&b, color);

   compile_corpus(ctx, name, b.shader, &data);
}

/* (C) STK-style lit surface: three taps, one dependent UV, shadow compare,
 * specular power and fog mix.
 */
static void
test_stk_lit(pco_ctx *ctx, bool dependent_uv)
{
   const char *name = dependent_uv ? "stk dependent uv" : "stk independent taps";
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(), "%s", name);
   b.shader->info.internal = true;
   pco_data data = { 0 };
   data.common.preamble.count = 44;
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;
   data.common.shareds = 0;

   nir_def *albedo = sample_2d(&b, 0);
   nir_def *detail = sample_2d(&b, 10);
   nir_def *shadow = sample_2d(&b, 20);
   if (dependent_uv) {
      /* The second coordinate depends on the first sample's result. */
      nir_def *uv = nir_fadd(&b, preamble(&b, 30, 2),
                            nir_fmul(&b, nir_channel(&b, albedo, 0),
                                     nir_imm_float(&b, 0.01f)));
      nir_def *tex_state = preamble(&b, 32, ROGUE_NUM_TEXSTATE_DWORDS);
      nir_def *smp_state =
         preamble(&b, 32 + ROGUE_NUM_TEXSTATE_DWORDS, ROGUE_NUM_TEXSTATE_DWORDS);
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      comps[0] = nir_channel(&b, uv, 0);
      comps[1] = nir_channel(&b, uv, 1);
      for (unsigned i = 2; i < ARRAY_SIZE(comps); i++)
         comps[i] = nir_undef(&b, 1, 32);
      const pco_smp_flags flags = {
         .dim = PCO_DIM_2D, .fcnorm = true, .lod_mode = PCO_LOD_MODE_NORMAL,
      };
      detail = nir_smp_pco(&b, 4, nir_vec(&b, comps, ARRAY_SIZE(comps)),
                           tex_state, smp_state,
                           .smp_flags_pco = flags._, .range = 2);
   }

   nir_def *nraw = preamble(&b, 40, 3);
   nir_def *lraw = preamble(&b, 36, 3);
   nir_def *nl2 = nir_ffma(&b, nir_channel(&b, nraw, 2),
                          nir_channel(&b, nraw, 2),
                          nir_ffma(&b, nir_channel(&b, nraw, 1),
                                   nir_channel(&b, nraw, 1),
                                   nir_fmul(&b, nir_channel(&b, nraw, 0),
                                            nir_channel(&b, nraw, 0))));
   nir_def *ll2 = nir_ffma(&b, nir_channel(&b, lraw, 2),
                          nir_channel(&b, lraw, 2),
                          nir_ffma(&b, nir_channel(&b, lraw, 1),
                                   nir_channel(&b, lraw, 1),
                                   nir_fmul(&b, nir_channel(&b, lraw, 0),
                                            nir_channel(&b, lraw, 0))));
   nir_def *n = nir_fmul(&b, nraw, nir_frsq(&b, nl2));
   nir_def *l = nir_fmul(&b, lraw, nir_frsq(&b, ll2));
   nir_def *ndotl = nir_fmax(&b,
                            nir_ffma(&b, nir_channel(&b, n, 2),
                                     nir_channel(&b, l, 2),
                                     nir_ffma(&b, nir_channel(&b, n, 1),
                                              nir_channel(&b, l, 1),
                                              nir_fmul(&b, nir_channel(&b, n, 0),
                                                       nir_channel(&b, l, 0)))),
                            nir_imm_float(&b, 0.0f));
   nir_def *spec = nir_fmul(&b, ndotl, ndotl);
   spec = nir_fmul(&b, spec, spec);
   spec = nir_fmul(&b, spec, spec);
   spec = nir_fmul(&b, spec, spec);
   nir_def *diff = nir_fmul(&b, nir_channel(&b, albedo, 0),
                            nir_channel(&b, detail, 1));
   nir_def *lit = nir_ffma(&b, ndotl, diff, nir_fmul(&b, spec,
                          nir_channel(&b, shadow, 0)));
   nir_def *fog = preamble(&b, 43, 1);
   nir_def *fogc = nir_channel(&b, albedo, 1);
   nir_def *lit3 = nir_vec3(&b, lit, lit, lit);
   nir_def *rgb = nir_ffma(&b, fog, nir_fsub(&b, fogc, lit3), lit3);
   store_rgba(&b, nir_vec4(&b, nir_channel(&b, rgb, 0),
                           nir_channel(&b, rgb, 1),
                           nir_channel(&b, rgb, 2),
                           nir_channel(&b, albedo, 3)));

   compile_corpus(ctx, name, b.shader, &data);
}

/* (D) Long vector lifetimes: N independent chains stay live to the end, and
 * every iteration builds a vector from contiguous lanes and reads it back
 * per component.
 */
static struct corpus_result
test_pressure(pco_ctx *ctx, unsigned chains, const char *name)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(), "%s", name);
   b.shader->info.internal = true;
   pco_data data = { 0 };
   data.common.preamble.count = 6;
   /* Scratch base/block size for the stressed variant that spills. */
   data.common.spill_info = (pco_range){ .start = 6, .count = 3 };
   data.common.shareds = 9;
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;

   nir_def *seed = preamble(&b, 0, 2);
   nir_def *scale = preamble(&b, 2, 1);
   nir_def *bias = preamble(&b, 3, 3);

   nir_def *live[64];
   CHECK(chains < ARRAY_SIZE(live));
   for (unsigned i = 0; i < chains; i++) {
      nir_def *lo = nir_fadd(&b, seed, nir_imm_float(&b, (float)i));
      nir_def *hi = nir_fmul(&b, seed, scale);
      nir_def *mid = nir_fadd(&b, nir_channel(&b, bias, i % 3),
                              nir_imm_float(&b, 0.25f * i));
      /* Scalar NIR vec of contiguous lanes: PCO collates lo.xy and hi.xy
       * back into whole sources, giving a mixed-width VEC.
       */
      nir_def *mixed = nir_vec5(&b,
                                nir_channel(&b, lo, 0),
                                nir_channel(&b, lo, 1),
                                mid,
                                nir_channel(&b, hi, 0),
                                nir_channel(&b, hi, 1));
      nir_def *lane4 = nir_channel(&b, mixed, 4);
      nir_def *lane2 = nir_channel(&b, mixed, 2);
      nir_def *x = nir_ffma(&b, lane4, lane2, nir_channel(&b, mixed, 0));
      nir_def *y = nir_ffma(&b, lane2, scale, x);
      nir_def *z = nir_fmul(&b, lane4, nir_channel(&b, mixed, 1));
      nir_def *w = nir_fadd(&b, x, nir_channel(&b, mixed, 3));
      live[i] = nir_vec4(&b, x, y, z, w);
   }

   nir_def *sum = live[0];
   for (unsigned i = 1; i < chains; i++)
      sum = nir_fadd(&b, sum, live[i]);
   store_rgba(&b, sum);
   return compile_corpus(ctx, name, b.shader, &data);
}

static void
test_weighted(pco_ctx *ctx)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                  pco_nir_options(), "weighted");
   b.shader->info.internal = false;
   pco_data data = { 0 };
   data.common.preamble.count = data.common.shareds = 110;
   data.fs.outputs[FRAG_RESULT_DATA0].count = 4;
   nir_def *sum = nir_imm_vec4(&b, 0, 0, 0, 0);
   for (unsigned t = 0; t < 11; t++) {
      nir_def *tap = sample_2d(&b, 10 * t);
      float weight = (1 + MIN2(t, 10 - t)) * 0.013437f;
      sum = nir_ffma(&b, tap, nir_imm_float(&b, weight), sum);
   }
   for (unsigned i = 0; i < 4; i++)
      nir_frag_store_pco(&b, nir_channel(&b, sum, i), .base = i);
   struct corpus_result r = compile_corpus(ctx, "weighted", b.shader, &data);
   CHECK(!r.spills && r.temps <= 24);
   CHECK(r.groups <= 80 && r.bytes <= 960);
}

int
main(void)
{
   struct pvr_device_info dev;
   glsl_type_singleton_init_or_ref();
   pco_ctx *ctx = test_context("ge8320", &dev);

   test_tint(ctx);
   test_rounded_clip(ctx, false);
   test_rounded_clip(ctx, true);
   test_stk_lit(ctx, false);
   test_stk_lit(ctx, true);
   test_pressure(ctx, 5, "pressure 5 chains");
   test_pressure(ctx, 6, "pressure 6 chains dword pair");
   test_pressure(ctx, 8, "pressure 8 chains");
   test_pressure(ctx, 63, "pressure 63 chains spilling");
   test_weighted(ctx);

   printf("corpus totals: shaders=%u groups=%u temps=%u spills=%u\n",
          corpus_shaders, corpus_total.groups, corpus_total.temps,
          corpus_total.spills);

   ralloc_free(ctx);
   glsl_type_singleton_decref();
   return EXIT_SUCCESS;
}
