/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "powervr_shader.h"

#include <assert.h>
#include <stdint.h>
#include <string.h>

#include "util/hash_table.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

#include "common/pvr_device_info.h"

#include "powervr_context.h"
#include "powervr_disk_cache.h"
#include "powervr_format.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "powervr_state.h"

/* Shader states are created on any context of the screen, so the serial
 * counter is shared mutable state: allocate ids atomically instead of with a
 * plain read-modify-write. Serials are never reused.
 */
static uint_least64_t powervr_shader_serial;

DEBUG_GET_ONCE_BOOL_OPTION(vs_tex_proof, "POWERVR_VS_TEX_PROOF", false)

static uint32_t
powervr_filtered_units(struct powervr_context *ctx, nir_shader *nir,
                       mesa_shader_stage stage)
{
   const bool vs = stage == MESA_SHADER_VERTEX;

   /* Internal shaders and non-GE8320 parts, or any texture that the proof
    * below cannot cover, keep the full correction path. The fragment proof is
    * unconditional; the vertex one stays opt-in until measured.
    */
   if (nir->info.internal || (vs && !debug_get_option_vs_tex_proof()))
      return 0;

   const struct pvr_device_info *dev = pvr_drm_info(ctx->screen->drm);
   if (pvr_get_packed_bvnc(dev) != PVR_BVNC_PACK(22, 87, 104, 18))
      return 0;

   uint32_t mask = 0;
   nir_foreach_function_impl (impl, nir) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            /* VS texture() can arrive as either tex or explicit LOD 0. */
            const bool coord_only = tex->op == nir_texop_tex && tex->num_srcs == 1 &&
                                    tex->src[0].src_type == nir_tex_src_coord;
            const bool coord_lod = vs && tex->op == nir_texop_txl && tex->num_srcs == 2 &&
                                   nir_tex_instr_src_index(tex, nir_tex_src_coord) >= 0 &&
                                   nir_tex_instr_src_index(tex, nir_tex_src_lod) >= 0;
            if ((coord_only || coord_lod) && tex->sampler_dim == GLSL_SAMPLER_DIM_2D &&
                !tex->is_array && !tex->is_shadow &&
                !tex->texture_non_uniform && !tex->sampler_non_uniform &&
                tex->texture_index < POWERVR_MAX_TEXTURE_UNITS &&
                tex->texture_index == tex->sampler_index &&
                (pco_tex_possible_fixups(tex, dev) & PCO_TEX_FIXUP_FILTERED))
               mask |= BITFIELD_BIT(tex->texture_index);
         }
      }
   }
   return mask;
}

static bool
powervr_can_skip_filtered(const struct powervr_context *ctx,
                         mesa_shader_stage stage, uint32_t units)
{
   if (!units || ctx->internal_draw)
      return false;

   u_foreach_bit (i, units) {
      const struct pipe_sampler_view *pv = ctx->sampler_views[stage][i];
      const struct powervr_sampler_state *s = ctx->sampler_states[stage][i];
      if (!pv || pv == ctx->dummy_view || !pv->texture ||
          pv->target != PIPE_TEXTURE_2D || pv->texture->target != PIPE_TEXTURE_2D ||
          pv->format != pv->texture->format || pv->texture->nr_samples > 1 ||
          pv->texture->nr_storage_samples > 1 || !s ||
          s == ctx->dummy_sampler_state || s->base.compare_mode != PIPE_TEX_COMPARE_NONE)
         return false;

      const struct powervr_sampler_view *v = (const struct powervr_sampler_view *)pv;
      if (v->meta[PCO_IMAGE_META_PCK_INFO] & s->meta[PCO_SAMPLER_META_COMPARE_OP] &
          PCO_GE8320_TEX_FIXUP)
         return false;
   }
   return true;
}

static void *
powervr_create_shader_state(struct pipe_context *pctx,
                            const struct pipe_shader_state *state,
                            mesa_shader_stage stage)
{
   struct powervr_shader_state *shader;

   shader = CALLOC_STRUCT(powervr_shader_state);
   if (!shader)
      return NULL;

   shader->base = *state;
   shader->stage = stage;
   shader->serial = p_atomic_inc_return(&powervr_shader_serial);

   /* Adopt the input NIR: Gallium transfers ownership of pipe_shader_state's
    * NIR to the driver, and the backend links and rewrites variants of it.
    * Cloning here would leak the original.
    */
   shader->nir = state->ir.nir;
   if (!shader->nir) {
      FREE(shader);
      return NULL;
   }

   if (stage == MESA_SHADER_FRAGMENT || stage == MESA_SHADER_VERTEX)
      shader->filtered_units = powervr_filtered_units(powervr_context(pctx), shader->nir, stage);
   powervr_shader_digest(powervr_context(pctx)->screen, shader);
   return shader;
}

static void *
powervr_create_vs_state(struct pipe_context *pctx,
                        const struct pipe_shader_state *state)
{
   return powervr_create_shader_state(pctx, state, MESA_SHADER_VERTEX);
}

static void *
powervr_create_fs_state(struct pipe_context *pctx,
                        const struct pipe_shader_state *state)
{
   return powervr_create_shader_state(pctx, state, MESA_SHADER_FRAGMENT);
}

static void *
powervr_create_cs_state(struct pipe_context *pctx,
                        const struct pipe_compute_state *state)
{
   /* GL compute shaders arrive through the generic compute-state entry
    * point with NIR payload.
    */
   struct pipe_shader_state shader = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = (nir_shader *)state->prog,
   };

   return powervr_create_shader_state(pctx, &shader, MESA_SHADER_COMPUTE);
}

static void
powervr_bind_vs_state(struct pipe_context *pctx, void *state)
{
   struct powervr_context *ctx = powervr_context(pctx);

   ctx->vs = state;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_KEY);
}

static void
powervr_bind_fs_state(struct pipe_context *pctx, void *state)
{
   struct powervr_context *ctx = powervr_context(pctx);

   ctx->fs = state;
   powervr_dirty_mark(ctx, POWERVR_DIRTY_KEY);
}

static void
powervr_bind_cs_state(struct pipe_context *pctx, void *state)
{
   struct powervr_context *ctx = powervr_context(pctx);

   ctx->cs = state;
}

static void
powervr_delete_shader_state(struct pipe_context *pctx, void *state)
{
   struct powervr_shader_state *shader = state;

   if (!shader)
      return;

   ralloc_free(shader->nir);
   FREE(shader);
}

/* CB0 key mode: the (has, inline, size) triple encodes unbound, inline user
 * data, or an address record. A resource is always addressed, even when small;
 * user data is inlined only up to the shared-register threshold. Contents and
 * addresses never enter the key.
 */
static void
powervr_cb0_key(const struct pipe_constant_buffer *cb,
                uint8_t *has,
                uint8_t *inl,
                uint32_t *size)
{
   if (!cb || (!cb->buffer && !cb->user_buffer) || !cb->buffer_size) {
      *has = 0;
      *inl = 0;
      *size = 0;
      return;
   }

   *has = 1;
   *size = cb->buffer_size;
   /* Ambiguous dual-source bindings are not inlined; the emitter rejects
    * them instead of silently choosing one source.
    */
   *inl = !cb->buffer &&
          cb->buffer_size <= POWERVR_UBO_INLINE_MAX_BYTES;
}

bool
powervr_cb0_key_changed(const struct pipe_constant_buffer *a,
                        const struct pipe_constant_buffer *b)
{
   uint8_t has_a, has_b, inline_a, inline_b;
   uint32_t size_a, size_b;
   powervr_cb0_key(a, &has_a, &inline_a, &size_a);
   powervr_cb0_key(b, &has_b, &inline_b, &size_b);
   return has_a != has_b || inline_a != inline_b || size_a != size_b;
}

static void
powervr_variant_key_init(struct powervr_context *ctx,
                         struct powervr_shader_state *vs,
                         struct powervr_shader_state *fs,
                         bool clip_halfz,
                         struct powervr_variant_key *key)
{
   memset(key, 0, sizeof(*key));
   key->vs_serial = vs ? p_atomic_read(&vs->serial) : 0;
   key->fs_serial = fs ? p_atomic_read(&fs->serial) : 0;
   key->clip_halfz = clip_halfz;
   key->perf_options = pco_ctx_perf_options(ctx->screen->pco);
   key->vs_skip_filtered = vs &&
      powervr_can_skip_filtered(ctx, MESA_SHADER_VERTEX, vs->filtered_units);
   key->fs_skip_filtered = fs &&
      powervr_can_skip_filtered(ctx, MESA_SHADER_FRAGMENT, fs->filtered_units);
   key->fs_1x_no_a2c = fs && ctx->fb && ctx->fb->base.samples <= 1 &&
                       (!ctx->blend || !ctx->blend->base.alpha_to_coverage);

   /* Match the Gallium color buffer span, holes included: the variant's
    * outputs and blend state are indexed by Gallium slot.
    */
   const unsigned nr_rt = ctx->fb ? MIN2(ctx->fb->nr_atts, PIPE_MAX_COLOR_BUFS) : 0;
   for (unsigned i = 0; i < nr_rt; i++) {
      if (!ctx->fb->att[i].present)
         continue;
      key->fs_output_format[i] =
         powervr_fs_output_format(ctx->fb->att[i].format);
   }

   if (ctx->blend) {
      const struct pipe_blend_state *blend = &ctx->blend->base;

      for (unsigned i = 0; i < nr_rt; i++) {
         const struct pipe_rt_blend_state *rt =
            &blend->rt[blend->independent_blend_enable ? i : 0];

         struct powervr_blend_rt_key *dst = &key->blend_rt[i];
         dst->blend_enable = rt->blend_enable;
         dst->colormask = rt->colormask;
         /* powervr_blend_options substitutes fixed copy equations when
          * blending is disabled. Those unused fields must not key USC.
          */
         if (dst->blend_enable) {
            dst->rgb_func = rt->rgb_func;
            dst->alpha_func = rt->alpha_func;
            dst->rgb_src = rt->rgb_src_factor;
            dst->rgb_dst = rt->rgb_dst_factor;
            dst->alpha_src = rt->alpha_src_factor;
            dst->alpha_dst = rt->alpha_dst_factor;
         }
      }
      key->logicop_enable = blend->logicop_enable;
      if (key->logicop_enable)
         key->logicop_func = blend->logicop_func;
   } else {
      for (unsigned i = 0; i < nr_rt; i++)
         key->blend_rt[i].colormask = 0xf;
   }

   if (ctx->velems) {
      for (unsigned i = 0; i < ctx->velems->count; i++) {
         const struct pipe_vertex_element *elem = &ctx->velems->elements[i];

         if (VERT_ATTRIB_GENERIC0 + i >= VERT_ATTRIB_MAX)
            continue;

         key->attrib_format[VERT_ATTRIB_GENERIC0 + i] = elem->src_format;
         key->attrib_location_mask |= 1u << ((VERT_ATTRIB_GENERIC0 + i) & 31);
      }
   }

   if (vs) {
      struct pipe_constant_buffer *cb =
         &ctx->stage[MESA_SHADER_VERTEX].const_bufs[0];

      powervr_cb0_key(cb, &key->vs_has_ubo, &key->vs_ubo_inline,
                      &key->vs_ubo_size);
   }

   if (fs) {
      struct pipe_constant_buffer *cb =
         &ctx->stage[MESA_SHADER_FRAGMENT].const_bufs[0];

      powervr_cb0_key(cb, &key->fs_has_ubo, &key->fs_ubo_inline,
                      &key->fs_ubo_size);
   }
}

/* Bounded variant cache. Every entry owns one reference; a variant is only
 * evicted while that is the sole reference, i.e. no context or in-flight
 * batch still uses its USC code.
 *
 * Reference protocol: refcount is atomic, and the cache owns exactly one
 * reference for as long as the entry is inserted. A reference may only be
 * taken from a pointer the caller already owns or from a hash lookup done
 * under program_lock. Drops happen lock-free from the owning context/batch.
 * Eviction runs under program_lock: seeing count 1 there means no other
 * owner can exist, because a new owner is only born under the same lock.
 */
#define POWERVR_VARIANT_CACHE_MAX 64

static void
powervr_variant_cache_trim(struct powervr_context *ctx)
{
   struct powervr_screen *screen = ctx->screen;
   for (;;) {
      struct powervr_variant *victim = NULL;
      simple_mtx_lock(&screen->program_lock);
      if (_mesa_hash_table_num_entries(screen->programs) > POWERVR_VARIANT_CACHE_MAX) {
         hash_table_foreach (screen->programs, entry) {
            struct powervr_variant *v = entry->data;
            if (p_atomic_read(&v->refcount) == 1) {
               victim = v;
               _mesa_hash_table_remove(screen->programs, entry);
               break;
            }
         }
      }
      simple_mtx_unlock(&screen->program_lock);
      if (!victim)
         return;
      powervr_variant_unref(ctx, victim);
   }
}

/* The immutable key is part of the variant, alive for the entire duration
 * of the table's reference. An allocation failure simply skips publication.
 */
static struct powervr_variant *
powervr_l1(struct powervr_screen *screen, const struct powervr_variant_key *key,
           struct powervr_variant *candidate)
{
   struct powervr_variant *v = candidate;
   if (!screen->programs)
      return v;
   simple_mtx_lock(&screen->program_lock);
   struct hash_entry *entry = _mesa_hash_table_search(screen->programs, key);
   if (entry) {
      v = entry->data;
      powervr_variant_ref(v);
   } else if (candidate && _mesa_hash_table_insert(screen->programs, &candidate->key,
                                                    candidate)) {
      powervr_variant_ref(candidate);
   }
   simple_mtx_unlock(&screen->program_lock);
   return v;
}

static struct powervr_variant *
powervr_variant_lookup(struct powervr_context *ctx,
                       struct powervr_shader_state *vs,
                       struct powervr_shader_state *fs,
                       struct powervr_shader_state *cs,
                       struct powervr_variant_key *key)
{
   struct powervr_screen *screen = ctx->screen;
   struct powervr_variant *v = powervr_l1(screen, key, NULL);
   if (v)
      return v;

   const struct powervr_link link = { .key = key, .stages = { vs, fs, cs } };
   cache_key id;
   simple_mtx_t *stripe = powervr_disk_key(screen, &link, id);
   if (stripe) {
      simple_mtx_lock(stripe);
      v = powervr_l1(screen, key, NULL);
      if (v)
         goto done;
      void *blob = NULL;
      struct powervr_artifact *a = powervr_disk_load(screen, &link, id, &blob);
      if (a)
         v = powervr_install_artifact(screen, key, a);
      ralloc_free(a);
      free(blob);
   }
   if (!v) {
      struct powervr_artifact *a = powervr_compile_artifact(screen, &link);
      if (!a)
         goto done;
      v = powervr_install_artifact(screen, key, a);
      if (v && stripe)
         powervr_disk_store(screen, &link, id, a);
      ralloc_free(a);
   }
   if (v && screen->programs) {
      struct powervr_variant *winner = powervr_l1(screen, key, v);
      if (winner != v)
         powervr_variant_unref(ctx, v);
      v = winner;
      powervr_variant_cache_trim(ctx);
   }

done:
   if (stripe)
      simple_mtx_unlock(stripe);
   return v;
}

struct powervr_variant *
powervr_variant_get(struct powervr_context *ctx,
                    struct powervr_shader_state *vs,
                    struct powervr_shader_state *fs,
                    bool clip_halfz)
{
   struct powervr_variant_key key;

   powervr_variant_key_init(ctx, vs, fs, clip_halfz, &key);

   struct powervr_variant *variant = powervr_variant_lookup(ctx, vs, fs, NULL, &key);
   if (!variant && (key.vs_skip_filtered || key.fs_skip_filtered)) {
      key.vs_skip_filtered = false;
      key.fs_skip_filtered = false;
      variant = powervr_variant_lookup(ctx, vs, fs, NULL, &key);
   }
   return variant;
}

struct powervr_variant *
powervr_compute_variant_get(struct powervr_context *ctx,
                            struct powervr_shader_state *cs)
{
   struct powervr_variant_key key;

   memset(&key, 0, sizeof(key));
   key.cs_serial = cs ? cs->serial : 0;
   key.perf_options = pco_ctx_perf_options(ctx->screen->pco);

   if (cs) {
      struct pipe_constant_buffer *cb =
         &ctx->stage[MESA_SHADER_COMPUTE].const_bufs[0];

      powervr_cb0_key(cb, &key.cs_has_ubo, &key.cs_ubo_inline,
                      &key.cs_ubo_size);
   }

   return powervr_variant_lookup(ctx, NULL, NULL, cs, &key);
}

void powervr_variant_ref(struct powervr_variant *variant)
{
   if (!variant)
      return;

   /* The caller already owns a reference; this only shares it. */
   p_atomic_inc(&variant->refcount);
}

void powervr_variant_unref(UNUSED struct powervr_context *ctx,
                           struct powervr_variant *variant)
{
   if (!variant)
      return;

   if (!p_atomic_dec_return(&variant->refcount))
      powervr_program_destroy(variant);
}

void powervr_shader_context_init(struct pipe_context *pctx)
{
   pctx->create_vs_state = powervr_create_vs_state;
   pctx->create_fs_state = powervr_create_fs_state;
   pctx->create_compute_state = powervr_create_cs_state;
   pctx->bind_vs_state = powervr_bind_vs_state;
   pctx->bind_fs_state = powervr_bind_fs_state;
   pctx->bind_compute_state = powervr_bind_cs_state;
   pctx->delete_vs_state = powervr_delete_shader_state;
   pctx->delete_fs_state = powervr_delete_shader_state;
   pctx->delete_compute_state = powervr_delete_shader_state;
}
