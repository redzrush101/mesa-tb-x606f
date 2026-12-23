/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

/* Native linked PCO cache. This is a same-build wire, not a NIR import
 * path. Never serialize host pointers, GPU uploads or packet state.
 */
#include "powervr_disk_cache.h"
#include "powervr_format.h"
#include "powervr_sampler.h"
#include "powervr_screen.h"
#include "common/pvr_device_info.h"
#include "hwdef/rogue_hw_utils.h"
#include "nir/nir_serialize.h"
#include "util/blob.h"
#include "util/build_id.h"
#include "util/u_math.h"
#ifdef ENABLE_SHADER_CACHE
#include "util/disk_cache_os.h"
#endif
#include "winsys/pvr_drm.h"

#define KEY_SCHEMA 4u
#define WIRE_VERSION 1u
#define LINK_ABI 1u
#define MAX_BLOB (4u << 20)
#define MAX_BINARY (1u << 20)
#define HEADER_BYTES (24 + CACHE_KEY_SIZE + BLAKE3_OUT_LEN)

struct powervr_disk {
   struct disk_cache *cache;
   blake3_hash build;
   simple_mtx_t fill[8];
};

#ifdef ENABLE_SHADER_CACHE
static struct disk_cache *
get_cache(struct pipe_screen *pscreen)
{
   struct powervr_disk *disk = powervr_screen(pscreen)->disk;
   return disk ? disk->cache : NULL;
}
#endif

static void
encode_word(uint8_t *dst, uint32_t v)
{
   for (unsigned i = 0; i < 4; i++)
      dst[i] = v >> (8 * i);
}

static uint32_t
decode_word(const uint8_t *src)
{
   return src[0] | (src[1] << 8) | (src[2] << 16) | ((uint32_t)src[3] << 24);
}

void
powervr_disk_init(struct powervr_screen *screen)
{
#ifdef ENABLE_SHADER_CACHE
   screen->base.get_disk_shader_cache = get_cache;
#if HAVE_BUILD_ID
   if (!disk_cache_enabled())
      return;

   /* PCO and the generated USC library are statically linked into this DSO. */
   const struct build_id_note *note = build_id_find_nhdr_for_addr(powervr_disk_init);
   if (!note || !build_id_length(note))
      return;
   struct powervr_disk *disk = rzalloc(screen, struct powervr_disk);
   if (!disk)
      return;
   const char domain[] = "powervr-gallium/build-v1";
   struct mesa_blake3 hash;
   uint8_t length[4];
   encode_word(length, build_id_length(note));
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, domain, sizeof(domain) - 1);
   _mesa_blake3_update(&hash, length, sizeof(length));
   _mesa_blake3_update(&hash, build_id_data(note), build_id_length(note));
   _mesa_blake3_final(&hash, disk->build);
   char name[64], id[2 * BLAKE3_OUT_LEN + 1];
   snprintf(name, sizeof(name), "powervr-gallium-%016" PRIx64,
            pvr_get_packed_bvnc(pvr_drm_info(screen->drm)));
   _mesa_blake3_format(id, disk->build);
   disk->cache = disk_cache_create(name, id, 0);
   if (!disk->cache) {
      ralloc_free(disk);
      return;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(disk->fill); i++)
      simple_mtx_init(&disk->fill[i], mtx_plain);
   screen->disk = disk;
#endif
#endif
}

void
powervr_disk_fini(struct powervr_screen *screen)
{
   struct powervr_disk *disk = screen->disk;
   if (!disk)
      return;
   disk_cache_destroy(disk->cache);
   for (unsigned i = 0; i < ARRAY_SIZE(disk->fill); i++)
      simple_mtx_destroy(&disk->fill[i]);
   ralloc_free(disk);
   screen->disk = NULL;
}

void
powervr_shader_digest(struct powervr_screen *screen,
                       struct powervr_shader_state *shader)
{
   const nir_shader *src = shader->nir;
   const char *nir_skip = os_get_option("NIR_SKIP");
   if (!screen->disk || !pco_disk_cache_allowed() || NIR_DEBUG(PRINT) ||
       NIR_DEBUG(SERIALIZE) || (nir_skip && *nir_skip) || src->info.internal ||
       src->info.uses_printf || src->info.stage != shader->stage ||
       src->options != screen->base.nir_options[shader->stage] ||
       (src->xfb_info && shader->stage != MESA_SHADER_VERTEX))
      return;

   /* Preserve variable locations and callable symbols. XFB gets a separate
    * scalar record. Drop only the diagnostic shader and I/O variable names:
    * the GLSL cache does not serialize I/O intrinsic names, so st/mesa may
    * reconstruct different names when it unlowers I/O after a cache hit.
    */
   nir_shader *nir = nir_shader_clone(NULL, src);
   if (!nir)
      return;
   nir->info.name = nir->info.label = NULL;
   nir->has_debug_info = false;
   nir->xfb_info = NULL;
   memset(nir->info.source_blake3, 0, sizeof(nir->info.source_blake3));
   nir->info.hash_type = SHADER_INFO_HASH_TYPE_RAW;
   nir_foreach_variable_with_modes (var, nir, nir_var_shader_in | nir_var_shader_out)
      nir_variable_set_name(nir, var, NULL);
#if __has_builtin(__builtin_clear_padding)
   __builtin_clear_padding(&nir->info);
   nir_foreach_variable_in_shader (var, nir)
      __builtin_clear_padding(&var->data);
#endif
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (!blob.out_of_memory && blob.size) {
      _mesa_blake3_compute(blob.data, blob.size, shader->digest);
      shader->digest_valid = true;
   }
   blob_finish(&blob);
   ralloc_free(nir);
}

/* Exactly one cursor is used for measurement, writing and reading. Read
 * bounds are checked before every access, including variable-length tails.
 */
struct wire {
   const uint8_t *in;
   uint8_t *out;
   size_t pos, limit;
   bool oom;
};

#define REQUIRE(expr) do { if (!(expr)) return false; } while (0)

static bool
word(struct wire *w, uint32_t *scalar)
{
   REQUIRE(w->limit - w->pos >= 4);
   if (w->in)
      *scalar = decode_word(w->in + w->pos);
   if (w->out)
      encode_word(w->out + w->pos, *scalar);
   w->pos += 4;
   return true;
}

/* Check the wide wire value before accepting a narrowing conversion. */
#define FIELD(field) do {                           \
   uint32_t tmp_ = (field);                         \
   REQUIRE(word(w, &tmp_));                         \
   if (w->in) {                                     \
      (field) = tmp_;                               \
      REQUIRE((uint32_t)(field) == tmp_);           \
   }                                                \
} while (0)

static bool
constant(struct wire *w, uint32_t expected)
{
   uint32_t scalar = expected;
   return word(w, &scalar) && scalar == expected;
}

#define CONST(v) REQUIRE(constant(w, (v)))

static bool
bytes(struct wire *w, const void *value, size_t count)
{
   REQUIRE(count <= w->limit - w->pos);
   if (w->in)
      REQUIRE(!memcmp(w->in + w->pos, value, count));
   if (w->out)
      memcpy(w->out + w->pos, value, count);
   w->pos += count;
   return true;
}

static bool
xfb_wire(struct wire *w, nir_xfb_info **ptr, void *storage)
{
   bool present = *ptr != NULL;
   FIELD(present);
   if (!present)
      return true;

   nir_xfb_info head = { 0 };
   nir_xfb_info *x = w->in ? &head : *ptr;
   FIELD(x->buffers_written);
   FIELD(x->streams_written);
   for (unsigned b = 0; b < NIR_MAX_XFB_BUFFERS; b++) {
      FIELD(x->buffers[b].stride);
      FIELD(x->buffers[b].varying_count);
      FIELD(x->buffer_to_stream[b]);
   }
   FIELD(x->output_count);
   REQUIRE(x->output_count && x->output_count <= PVR_XFB_MAX_TOTAL_VARYINGS &&
           x->output_count <= (w->limit - w->pos) / 36);
   if (w->in) {
      x = rzalloc_size(storage, nir_xfb_info_size(head.output_count));
      if (!x) {
         w->oom = true;
         return false;
      }
      *x = head;
      *ptr = x;
   }
   for (unsigned i = 0; i < x->output_count; i++) {
      nir_xfb_output_info *o = &x->outputs[i];
      FIELD(o->buffer);
      FIELD(o->offset);
      FIELD(o->location);
      FIELD(o->data_is_16bit);
      FIELD(o->high_16bits);
      FIELD(o->mediump);
      FIELD(o->mediump_upconvert_type);
      FIELD(o->component_mask);
      FIELD(o->component_offset);
      REQUIRE(o->buffer < NIR_MAX_XFB_BUFFERS && o->location < VARYING_SLOT_MAX &&
              !o->data_is_16bit && !o->high_16bits && !o->mediump &&
              (!o->mediump_upconvert_type || o->mediump_upconvert_type == nir_type_float ||
               o->mediump_upconvert_type == nir_type_int ||
               o->mediump_upconvert_type == nir_type_uint) && o->component_mask &&
              o->component_mask <= 15 && o->component_offset < 4);
   }
   return true;
}

static unsigned
stage_mask(const struct powervr_link *link)
{
   return link->stages[2] ? 4 : 3;
}

static bool
key_stream(struct wire *w, struct powervr_screen *screen, const struct powervr_link *link)
{
   const struct powervr_variant_key *k = link->key;
   const char domain[] = "PVR GALLIUM LINKED PCO";
   const uint64_t bvnc = pvr_get_packed_bvnc(pvr_drm_info(screen->drm));
   const uint64_t local = pvr_drm_runtime(screen->drm)->cdm_max_local_mem_size_regs;
   REQUIRE(bytes(w, domain, sizeof(domain) - 1));
   CONST(KEY_SCHEMA);
   CONST(WIRE_VERSION);
   CONST(LINK_ABI);
   CONST(BLAKE3_OUT_LEN);
   REQUIRE(bytes(w, screen->disk->build, BLAKE3_OUT_LEN));
   CONST(bvnc);
   CONST(bvnc >> 32);
   CONST(local);
   CONST(local >> 32);
   CONST(stage_mask(link));
   CONST(k->perf_options);
   CONST(0);
   CONST(screen->base.caps.max_varyings);
   CONST(MAX_VARYING);
   for (unsigned i = 0; i < 3; i++) {
      const struct powervr_shader_state *stage = link->stages[i];
      REQUIRE(!!stage == !!(stage_mask(link) & BITFIELD_BIT(i)));
      if (stage) {
         CONST(i);
         REQUIRE(stage->digest_valid && bytes(w, stage->digest, BLAKE3_OUT_LEN));
      }
   }
   CONST(VERT_ATTRIB_MAX);
   CONST(k->attrib_location_mask);
   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++)
      CONST(k->attrib_format[i]);
   CONST(PIPE_MAX_COLOR_BUFS);
   for (unsigned i = 0; i < PIPE_MAX_COLOR_BUFS; i++) {
      const struct powervr_blend_rt_key *rt = &k->blend_rt[i];
      CONST(k->fs_output_format[i]); /* Already mapped by powervr_fs_output_format. */
      CONST(rt->blend_enable);
      CONST(rt->colormask);
      CONST(rt->rgb_func);
      CONST(rt->alpha_func);
      CONST(rt->rgb_src);
      CONST(rt->rgb_dst);
      CONST(rt->alpha_src);
      CONST(rt->alpha_dst);
   }
   CONST(k->clip_halfz);
   CONST(k->fs_meta);
   CONST(k->fs_skip_filtered);
   CONST(k->vs_skip_filtered);
   CONST(k->fs_1x_no_a2c);
   CONST(k->logicop_enable);
   CONST(k->logicop_func);
   CONST(k->vs_has_ubo); CONST(k->vs_ubo_inline); CONST(k->vs_ubo_size);
   CONST(k->fs_has_ubo); CONST(k->fs_ubo_inline); CONST(k->fs_ubo_size);
   CONST(k->cs_has_ubo); CONST(k->cs_ubo_inline); CONST(k->cs_ubo_size);
   CONST(POWERVR_UBO_BINDING_COUNT);
   CONST(POWERVR_SSBO_BINDING_COUNT);
   CONST(2 * POWERVR_MAX_TEXTURE_UNITS);
   CONST(POWERVR_IMAGE_BINDING_COUNT);
   CONST(POWERVR_EXPLICIT_UBO_COUNT);
   CONST(POWERVR_MAX_SHADER_BUFFERS);
   CONST(POWERVR_MAX_SHADER_IMAGES);
   CONST(POWERVR_UBO_INLINE_MIN_DWORDS);
   CONST(POWERVR_UBO_INLINE_MAX_BYTES);
   nir_xfb_info *xfb = link->stages[0] ? link->stages[0]->nir->xfb_info : NULL;
   REQUIRE(xfb_wire(w, &xfb, NULL));
   if (link->stages[1]) {
      const shader_info *info = &link->stages[1]->nir->info;
      CONST(!!(info->outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)));
      CONST(!!info->fs.early_fragment_tests);
      CONST(!!info->writes_memory);
   }
   return true;
}

simple_mtx_t *
powervr_disk_key(struct powervr_screen *screen, const struct powervr_link *link,
                  cache_key key)
{
   uint8_t buf[8192];
   struct wire w = { .out = buf, .limit = sizeof(buf) };
   if (!screen->disk || !key_stream(&w, screen, link))
      return NULL;
   disk_cache_compute_key(screen->disk->cache, buf, w.pos, key);
   return &screen->disk->fill[key[0] % ARRAY_SIZE(screen->disk->fill)];
}

static bool
flags(struct wire *w, bool **fields, unsigned n)
{
   unsigned mask = 0;
   for (unsigned i = 0; i < n; i++)
      mask |= (unsigned)*fields[i] << i;
   FIELD(mask);
   REQUIRE(mask <= BITFIELD_MASK(n));
   if (w->in) {
      for (unsigned i = 0; i < n; i++)
         *fields[i] = mask & BITFIELD_BIT(i);
   }
   return true;
}

static bool
range(struct wire *w, pco_range *r, bool binding)
{
   FIELD(r->start);
   FIELD(r->count);
   FIELD(r->stride);
   REQUIRE(binding || !r->stride);
   return true;
}

#define RANGE(r) REQUIRE(range(w, &(r), false))
#define RANGES(rs) do { for (unsigned j_ = 0; j_ < ARRAY_SIZE(rs); j_++) RANGE((rs)[j_]); } while (0)

static bool
common_wire(struct wire *w, pco_common_data *c)
{
   RANGES(c->sys_vals);
   for (unsigned i = 0; i < ARRAY_SIZE(c->desc_sets); i++) {
      pco_descriptor_set_data *s = &c->desc_sets[i];
      RANGE(s->range);
      RANGE(s->dynamic_range);
      FIELD(s->used);
      /* The native ABI, not the file, determines allocations. */
      CONST(s->binding_count);
      for (unsigned j = 0; j < s->binding_count; j++) {
         pco_binding_data *b = &s->bindings[j];
         REQUIRE(range(w, &b->range, true));
         FIELD(b->used);
         FIELD(b->is_img_smp);
         FIELD(b->is_inline_ubo);
         FIELD(b->no_ubo_vectorize);
      }
   }
   RANGE(c->push_consts.range);
   FIELD(c->push_consts.used);
   RANGE(c->point_sampler);
   RANGE(c->ia_sampler);
   FIELD(c->temps);
   FIELD(c->vtxins);
   FIELD(c->interns);
   FIELD(c->preamble_temps);
   FIELD(c->spilled_temps);
   RANGE(c->spill_info);
   FIELD(c->scratch);
   RANGE(c->scratch_info);
   FIELD(c->coeffs);
   FIELD(c->shareds);
   FIELD(c->entry_offset);
   FIELD(c->preamble_offset);
   RANGE(c->preamble);
   bool *uses[] = {
      &c->uses.atomics, &c->uses.barriers, &c->uses.side_effects,
      &c->uses.empty, &c->uses.point_sampler, &c->uses.ia_sampler,
      &c->uses.usclib, &c->uses.preamble,
   };
   bool *features[] = {
      &c->robust_buffer_access, &c->null_descriptor, &c->image_2d_view_of_3d,
      &c->sampler_2d_view_of_3d, &c->image_sliced_view_of_3d, &c->multiview,
   };
   REQUIRE(flags(w, uses, ARRAY_SIZE(uses)) && flags(w, features, ARRAY_SIZE(features)));
   FIELD(c->native_image_slots);
   FIELD(c->native_image_mask);
   return true;
}

static bool
vs_wire(struct wire *w, pco_vs_data *v, void *storage)
{
   RANGES(v->attribs);
   for (unsigned i = 0; i < ARRAY_SIZE(v->attrib_formats); i++)
      FIELD(v->attrib_formats[i]);
   RANGES(v->varyings);
   FIELD(v->clip_count);
   FIELD(v->cull_count);
   REQUIRE(xfb_wire(w, &v->xfb_info, storage));
   FIELD(v->f32_smooth);
   FIELD(v->f32_flat);
   FIELD(v->f32_npc);
   FIELD(v->f16_smooth);
   FIELD(v->f16_flat);
   FIELD(v->f16_npc);
   FIELD(v->vtxouts);
   return true;
}

static bool
fs_wire(struct wire *w, pco_fs_data *f)
{
   RANGES(f->varyings);
   RANGES(f->outputs);
   FIELD(f->output_tile_buffers);
   for (unsigned i = 0; i < ARRAY_SIZE(f->output_formats); i++)
      FIELD(f->output_formats[i]);
   RANGES(f->ias_onchip);
   for (unsigned i = 0; i < ARRAY_SIZE(f->ia_formats); i++)
      FIELD(f->ia_formats[i]);
   FIELD(f->ia_tile_buffers);
   FIELD(f->ia_has_stencil);
   FIELD(f->num_tile_buffers);
   RANGE(f->meta);
   FIELD(f->z_replicate);
   RANGE(f->blend_consts);
   FIELD(f->blend_consts_needed);
   FIELD(f->rasterization_samples);
   RANGE(f->tile_buffers);
   RANGE(f->sample_locations);
   FIELD(f->view_index_slot);
   RANGE(f->depth_clamp);
   bool *uses[] = {
      &f->uses.w, &f->uses.z, &f->uses.pntc, &f->uses.phase_change,
      &f->uses.fbfetch, &f->uses.depth_feedback, &f->uses.depth_clamp,
      &f->uses.discard, &f->uses.sample_shading, &f->uses.sample_locations,
      &f->uses.alpha_to_coverage, &f->uses.olchk_skip,
   };
   REQUIRE(flags(w, uses, ARRAY_SIZE(uses)));
   FIELD(f->meta_present.color_write_enable);
   return true;
}

static bool
cs_wire(struct wire *w, pco_cs_data *c)
{
   for (unsigned i = 0; i < 3; i++)
      FIELD(c->workgroup_size[i]);
   RANGE(c->shmem);
   FIELD(c->zero_shmem);
   FIELD(c->global_shmem);
   return true;
}

/* The encoder places the reversed phase list directly after the header.
 * Reject PC materialization and absolute/link branches. Check relative
 * displacements against group boundaries in a second pass. This is not a
 * sandbox for untrusted machine code.
 */
static bool
scan_groups(const uint8_t *code, unsigned size, uint8_t *starts)
{
   for (unsigned pass = 0; pass < 2; pass++) {
      for (unsigned pos = 0; pos < size;) {
         REQUIRE(size - pos >= 2);
         const uint8_t *p = code + pos;
         unsigned len = (p[0] & 15) ? (p[0] & 15) * 2 : 32;
         unsigned da = p[0] >> 4;
         bool ext = p[1] & 128;
         REQUIRE(len >= (ext ? 3 : 2) && len <= size - pos && da <= len &&
                 (ext || da >= 2));
         starts[pos / 2] = 1;
         if (ext) {
            unsigned alu = (p[2] >> 5) & 3;
            REQUIRE(alu != 1 && (alu == 3 || !(p[2] & 16)));
            if (alu == 3) {
               REQUIRE(!(p[1] & 0x70) && (!da || da >= 3));
               switch ((p[2] >> 1) & 15) {
               case 0: {
                  REQUIRE(len >= 8 && !da && !(p[2] & 128) &&
                          !(p[3] & ~12u) && p[3] != 12 && !(p[4] & 1));
                  uint32_t bits = decode_word(p + 4);
                  int64_t delta = (int64_t)bits - ((bits >> 31) ? INT64_C(0x100000000) : 0);
                  int64_t target = pos + delta;
                  REQUIRE(target >= 0 && target < size && (!pass || starts[target / 2]));
                  break;
               }
               case 3: /* CND */
                  REQUIRE(len >= 4 && !(p[3] & 128));
                  break;
               case 4: /* WOP */
               case 5: /* WDF */
                  break;
               case 7: /* NOP */
                  REQUIRE(len >= 4 && !p[3]);
                  break;
               case 8: /* ITRSMP */
                  REQUIRE(len >= 8);
                  break;
               case 11: /* SBO */
                  REQUIRE(len >= 6 && !(p[4] & 0xfe));
                  break;
               case 12: /* DITR */
                  REQUIRE(len >= 8);
                  break;
               default:
                  return false;
               }
            }
         }
         pos += len;
      }
   }
   return true;
}

static bool
span(pco_range r, unsigned start, unsigned count)
{
   return r.start == (count ? start : 0) && r.count == count;
}

static bool
within(pco_range r, unsigned limit)
{
   return r.start <= limit && r.count <= limit - r.start && (r.count || !r.start);
}

/* Replay the native shared register layout, including the two independently
 * sparse texture banks. No decoded offset can select a different DMA bank.
 */
static bool
bindings_valid(const pco_data *data, unsigned slot, unsigned next,
               bool inl, unsigned cb_size)
{
   const pco_common_data *c = &data->common;
   const unsigned order[] = { 0, 2, 1, 3 };
   for (unsigned i = 0; i < ARRAY_SIZE(c->desc_sets); i++) {
      unsigned id = i < ARRAY_SIZE(order) ? order[i] : i;
      const pco_descriptor_set_data *s = &c->desc_sets[id];
      REQUIRE(span(s->dynamic_range, 0, 0));
      unsigned base = align(next, 4), end = base;
      if (id == 2) {
         for (unsigned bank = 0; bank < 2; bank++) {
            unsigned start = end, stride = bank ? 16 : 12;
            for (unsigned j = 0; j < POWERVR_MAX_TEXTURE_UNITS; j++) {
               const pco_binding_data *b = &s->bindings[bank * POWERVR_MAX_TEXTURE_UNITS + j];
               REQUIRE(span(b->range, start + j * stride, b->used ? stride : 0));
               if (b->used)
                  end = start + (j + 1) * stride;
            }
         }
      } else {
         for (unsigned j = 0; j < s->binding_count; j++) {
            const pco_binding_data *b = &s->bindings[j];
            unsigned n = 0;
            if (b->used) {
               if (!id && !j) {
                  REQUIRE(cb_size);
                  n = inl ? b->range.count : 4;
                  REQUIRE(!inl || (cb_size <= POWERVR_UBO_INLINE_MAX_BYTES &&
                                   n >= MAX2(POWERVR_UBO_INLINE_MIN_DWORDS,
                                             DIV_ROUND_UP(cb_size, 4)) + 4 &&
                                   n <= c->shareds));
               } else if (!id) {
                  n = POWERVR_EXPLICIT_UBO_COUNT * 4;
               } else if (id == 1) {
                  n = b->range.count;
                  REQUIRE(n && n % 4 == 0 && n <= 4 * POWERVR_MAX_SHADER_BUFFERS);
               } else {
                  n = util_last_bit(c->native_image_mask) * 12;
                  REQUIRE(n);
               }
            }
            REQUIRE(span(b->range, end, n));
            end += n;
         }
      }
      REQUIRE(s->used == (end > base) && span(s->range, base, end - base));
      if (s->used)
         next = end;
      for (unsigned j = 0; j < s->binding_count; j++) {
         const pco_binding_data *b = &s->bindings[j];
         bool cb = !id && !j;
         unsigned stride = id == 2 ? (j < POWERVR_MAX_TEXTURE_UNITS ? 12 : 16)
                                   : id == 3 ? 12 : 4;
         REQUIRE(!b->is_img_smp && b->is_inline_ubo == (cb && inl) &&
                 b->no_ubo_vectorize == (cb && !inl) &&
                 b->range.stride == (b->used && !b->is_inline_ubo ? stride : 0));
      }
   }
   if (c->uses.point_sampler) {
      next = align(next, 4);
      REQUIRE(span(c->point_sampler, next, ROGUE_NUM_TEXSTATE_DWORDS));
      next += ROGUE_NUM_TEXSTATE_DWORDS;
   } else {
      REQUIRE(span(c->point_sampler, 0, 0));
   }
   if (slot == 1) {
      unsigned mask = data->fs.blend_consts_needed;
      REQUIRE(mask <= 15 && span(data->fs.blend_consts, next, util_bitcount(mask)));
      next += util_bitcount(mask);
   }

   /* Same tail order as the native compiler: scratch before translation,
    * then (only if needed) spill during RA. No GPU addresses are cached.
    */
   const unsigned scratch = c->scratch ? 3 : 0;
   const unsigned spill = c->spilled_temps ? 3 : 0;
   REQUIRE(span(c->scratch_info, next, scratch) &&
           span(c->spill_info, next + scratch, spill));
   return next + scratch + spill == c->shareds;
}

static bool
common_valid(struct powervr_screen *screen, const pco_data *data, unsigned slot,
             const struct powervr_variant_key *key)
{
   const pco_common_data *c = &data->common;
   const bool images = !!c->native_image_mask;
   REQUIRE(c->temps <= rogue_get_temps(pvr_drm_info(screen->drm)) &&
           c->interns <= 8 && c->vtxins <= 128 &&
           c->spilled_temps <= UINT32_MAX / sizeof(uint32_t) &&
           !c->preamble_temps && !c->preamble_offset &&
           !c->uses.ia_sampler && !c->uses.preamble && !c->push_consts.used &&
           !c->robust_buffer_access && !c->null_descriptor && !c->multiview &&
           !c->image_sliced_view_of_3d && !c->sampler_2d_view_of_3d &&
           span(c->push_consts.range, 0, 0) && span(c->ia_sampler, 0, 0) &&
           span(c->preamble, 0, 0));
   REQUIRE(c->native_image_slots == (images ? POWERVR_MAX_SHADER_IMAGES : 0) &&
           c->native_image_mask <= BITFIELD_MASK(POWERVR_MAX_SHADER_IMAGES) &&
           c->image_2d_view_of_3d == images && c->desc_sets[3].used == images);

   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++) {
      pco_range r = c->sys_vals[i];
      if (!r.count) {
         REQUIRE(!r.start);
         continue;
      }
      if (slot == 0) {
         REQUIRE((i == SYSTEM_VALUE_VERTEX_ID || i == SYSTEM_VALUE_INSTANCE_ID ||
                  i == SYSTEM_VALUE_BASE_INSTANCE || i == SYSTEM_VALUE_BASE_VERTEX ||
                  i == SYSTEM_VALUE_DRAW_ID || i == SYSTEM_VALUE_VIEW_INDEX) &&
                 r.count == 1 && within(r, c->vtxins));
      } else if (slot == 1) {
         REQUIRE(i == SYSTEM_VALUE_FRONT_FACE && span(r, 0, 1));
      } else if (i == SYSTEM_VALUE_LOCAL_INVOCATION_INDEX) {
         REQUIRE(span(r, 0, 1));
      } else {
         REQUIRE((i == SYSTEM_VALUE_WORKGROUP_ID || i == SYSTEM_VALUE_NUM_WORKGROUPS) &&
                 r.count == 3 && !(r.start & 1) && within(r, c->coeffs));
      }
   }
   if (slot == 0) {
      REQUIRE(!c->coeffs && c->shareds <= ROGUE_MAX_VERTEX_SHARED_REGISTERS);
      return bindings_valid(data, slot, 0, key->vs_ubo_inline, key->vs_ubo_size);
   }
   if (slot == 1) {
      const pco_fs_data *f = &data->fs;
      unsigned start = c->sys_vals[SYSTEM_VALUE_FRONT_FACE].count;
      REQUIRE(!c->vtxins && c->shareds <= ROGUE_MAX_PIXEL_SHARED_REGISTERS &&
              c->coeffs <= 63 * 16 && span(f->meta, start, 1) &&
              span(f->sample_locations, start + 1, f->uses.sample_locations ? 2 : 0));
      return bindings_valid(data, slot, start + 1 + f->sample_locations.count,
                            key->fs_ubo_inline, key->fs_ubo_size);
   }
   const struct pipe_compute_caps *caps = &screen->base.compute_caps;
   const pco_cs_data *cs = &data->cs;
   unsigned product = 1;
   for (unsigned i = 0; i < 3; i++) {
      unsigned dim = cs->workgroup_size[i];
      REQUIRE(dim && dim <= caps->max_block_size[i] &&
              dim <= caps->max_threads_per_block / product);
      product *= dim;
   }
   const struct pvr_device_info *dev = pvr_drm_info(screen->drm);
   REQUIRE(c->temps <= rogue_max_wg_temps(dev, c->temps, product, false) &&
           c->shareds <= rogue_max_compute_shared_registers(dev) &&
           (uint64_t)c->coeffs + c->shareds <=
              pvr_drm_runtime(screen->drm)->cdm_max_local_mem_size_regs &&
           c->vtxins == c->sys_vals[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX].count);
   unsigned coeffs = c->sys_vals[SYSTEM_VALUE_WORKGROUP_ID].count;
   REQUIRE(!coeffs || !c->sys_vals[SYSTEM_VALUE_WORKGROUP_ID].start);
   if (c->sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].count) {
      coeffs = align(coeffs, 2);
      REQUIRE(c->sys_vals[SYSTEM_VALUE_NUM_WORKGROUPS].start == coeffs);
      coeffs += 3;
   }
   if (cs->global_shmem) {
      REQUIRE(!cs->shmem.start && cs->shmem.count &&
              cs->shmem.count <= caps->max_local_size && c->coeffs == coeffs);
   } else {
      REQUIRE(cs->shmem.start == coeffs && cs->shmem.count <= caps->max_local_size / 4 &&
              c->coeffs == coeffs + cs->shmem.count);
   }
   return bindings_valid(data, slot, cs->global_shmem ? 2 : 0,
                         key->cs_ubo_inline, key->cs_ubo_size);
}

static bool
xfb_valid(const pco_vs_data *vs)
{
   const nir_xfb_info *x = vs->xfb_info;
   if (!x)
      return true;
   unsigned counts[4] = { 0 }, mask = 0;
   REQUIRE(x->streams_written == 1);
   for (unsigned i = 0; i < x->output_count; i++) {
      const nir_xfb_output_info *o = &x->outputs[i];
      unsigned b = o->buffer, n = util_bitcount(o->component_mask);
      unsigned stride = x->buffers[b].stride;
      pco_range r = vs->varyings[o->location];
      REQUIRE(o->component_mask == BITFIELD_RANGE(o->component_offset, n) &&
              o->component_offset + n <= r.count &&
              !(stride % 4) && stride / 4 <= 511 && !(o->offset % 4) &&
              o->offset + 4 * n <= stride);
      for (unsigned j = 0; j < i; j++) {
         const nir_xfb_output_info *prev = &x->outputs[j];
         REQUIRE(prev->buffer != b || o->offset + 4 * n <= prev->offset ||
                 prev->offset + 4 * util_bitcount(prev->component_mask) <= o->offset);
      }
      counts[b]++;
      mask |= BITFIELD_BIT(b);
   }
   for (unsigned b = 0; b < 4; b++) {
      REQUIRE(!x->buffer_to_stream[b] && counts[b] == x->buffers[b].varying_count);
   }
   return mask == x->buffers_written;
}

static bool
mark_registers(bool used[128], pco_range r, unsigned limit)
{
   REQUIRE(within(r, limit));
   for (unsigned i = r.start; i < r.start + r.count; i++) {
      REQUIRE(!used[i]);
      used[i] = true;
   }
   return true;
}

static bool
graphics_valid(const struct powervr_artifact *a, const struct powervr_variant_key *key)
{
   const pco_vs_data *v = &a->data[0].vs;
   const pco_fs_data *f = &a->data[1].fs;
   REQUIRE(a->fs_rt_mask <= 15 && v->vtxouts >= 4 && v->vtxouts <= 128 &&
           span(v->varyings[VARYING_SLOT_POS], 0, 4) &&
           v->clip_count <= 8 && v->cull_count <= 8 - v->clip_count &&
           !v->f16_flat && !v->f16_npc && !v->f16_smooth &&
           v->f32_flat <= 127 && v->f32_smooth <= 127 && v->f32_npc <= 127 &&
           v->f32_flat + v->f32_smooth + v->f32_npc <= v->vtxouts - 4);
   const pco_common_data *vc = &a->data[0].common;
   bool inputs[128] = { 0 }, outputs[128] = { 0 };
   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++)
      REQUIRE(mark_registers(inputs, vc->sys_vals[i], vc->vtxins));
   for (unsigned i = 0; i < VERT_ATTRIB_MAX; i++) {
      REQUIRE(v->attrib_formats[i] == key->attrib_format[i] &&
              v->attrib_formats[i] < PIPE_FORMAT_COUNT && v->attribs[i].count <= 4 &&
              mark_registers(inputs, v->attribs[i], vc->vtxins));
   }
   REQUIRE(!f->output_tile_buffers && !f->ia_tile_buffers && !f->ia_has_stencil &&
           !f->num_tile_buffers && span(f->tile_buffers, 0, 0) &&
           !f->uses.depth_clamp && span(f->depth_clamp, 0, 0) &&
           !f->view_index_slot && !f->rasterization_samples && f->z_replicate == ~0u);
   for (unsigned i = 0; i < ARRAY_SIZE(f->ias_onchip); i++)
      REQUIRE(!f->ia_formats[i] && span(f->ias_onchip[i], 0, 0));
   unsigned reg = 0;
   for (unsigned i = 0; i < FRAG_RESULT_MAX; i++) {
      unsigned rt = i - FRAG_RESULT_DATA0;
      enum pipe_format format = rt < PIPE_MAX_COLOR_BUFS ? key->fs_output_format[rt] : 0;
      REQUIRE(format < PIPE_FORMAT_COUNT && f->output_formats[i] == format);
      unsigned count = rt < PVR_MAX_COLOR_ATTACHMENTS ? powervr_pbe_accum_dwords(format) : 0;
      REQUIRE(span(f->outputs[i], reg, count));
      reg += count;
   }
   unsigned coeffs = 4 * (f->uses.z + f->uses.w);
   REQUIRE(span(f->varyings[VARYING_SLOT_POS], 0, coeffs) &&
           f->uses.pntc == !!f->varyings[VARYING_SLOT_PNTC].count &&
           (!f->meta_present.color_write_enable || f->uses.fbfetch) &&
           (!f->uses.sample_locations || f->uses.sample_shading));
   for (unsigned i = 0; i < VARYING_SLOT_MAX; i++) {
      const bool generic = i >= VARYING_SLOT_VAR0 && i < VARYING_SLOT_VAR0 + MAX_VARYING;
      pco_range r = f->varyings[i];
      REQUIRE(mark_registers(outputs, v->varyings[i], v->vtxouts) &&
              within(r, a->data[1].common.coeffs) &&
              a->fs_interp[i] <= (generic ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_NONE));
      if (v->varyings[i].count && !generic) {
         REQUIRE(i == VARYING_SLOT_POS || i == VARYING_SLOT_PSIZ ||
                 i == VARYING_SLOT_VIEWPORT || i == VARYING_SLOT_LAYER ||
                 i == VARYING_SLOT_CLIP_DIST0 || i == VARYING_SLOT_CLIP_DIST1);
      }
      if (!r.count || i == VARYING_SLOT_POS)
         continue;
      REQUIRE(r.start == coeffs && r.count % 4 == 0 && r.count <= 16);
      if (i != VARYING_SLOT_PNTC) {
         REQUIRE(generic && v->varyings[i].start >= 4 &&
                 v->varyings[i].count >= r.count / 4);
      }
      coeffs += r.count;
   }
   return coeffs == a->data[1].common.coeffs && xfb_valid(v);
}

static bool
payload(struct wire *w, struct powervr_screen *screen,
        const struct powervr_link *link, struct powervr_artifact *a)
{
   const struct powervr_variant_key *k = link->key;
   const bool inl[] = { k->vs_ubo_inline, k->fs_ubo_inline, k->cs_ubo_inline };
   for (unsigned i = 0; i < 3; i++) {
      if (!link->stages[i])
         continue;
      size_t start = w->pos;
      size_t limit = w->limit;
      unsigned length = 0;
      FIELD(length);
      if (w->in) {
         REQUIRE(length >= 16 && length <= limit - start);
         w->limit = start + length;
      }
      CONST(i);
      FIELD(a->bytes[i]);
      CONST(0); /* no relocations */
      unsigned n = a->bytes[i];
      REQUIRE(n && n <= MAX_BINARY && !(n % ROGUE_ICACHE_ALIGN));
      pco_data *data = &a->data[i];
      if (w->in && !powervr_init_bindings(a->storage, data, inl[i])) {
         w->oom = true;
         return false;
      }
      REQUIRE(common_wire(w, &data->common));
      if (i == 0) {
         REQUIRE(vs_wire(w, &data->vs, a->storage));
      } else if (i == 1) {
         REQUIRE(fs_wire(w, &data->fs));
         if (w->in)
            powervr_blend_options(&data->fs, k);
      } else {
         REQUIRE(cs_wire(w, &data->cs));
      }
      REQUIRE(common_valid(screen, data, i, k));
      REQUIRE(n <= w->limit - w->pos && !data->common.entry_offset);
      if (w->in) {
         REQUIRE(n == w->limit - w->pos);
         a->code[i] = w->in + w->pos;
      }
      REQUIRE(a->code[i]);
      if (w->out)
         encode_word(w->out + start, w->pos - start + n);
      if (!w->out) {
         uint8_t *starts = calloc(n / 2, 1);
         if (!starts) {
            w->oom = true;
            return false;
         }
         bool valid = scan_groups(a->code[i], n, starts);
         free(starts);
         REQUIRE(valid);
      }
      REQUIRE(bytes(w, a->code[i], n));
      w->limit = limit;
   }
   if (link->stages[0]) {
      FIELD(a->fs_rt_mask);
      for (unsigned i = 0; i < VARYING_SLOT_MAX; i++)
         FIELD(a->fs_interp[i]);
      REQUIRE(graphics_valid(a, k));
   }
   return true;
}

static bool
header(struct wire *w, const struct powervr_link *link, const cache_key id,
       const blake3_hash digest)
{
   REQUIRE(bytes(w, "PVGL", 4));
   CONST(WIRE_VERSION);
   CONST(KEY_SCHEMA);
   CONST(w->limit);
   CONST(stage_mask(link));
   CONST(0);
   return bytes(w, id, CACHE_KEY_SIZE) && bytes(w, digest, BLAKE3_OUT_LEN);
}

struct powervr_artifact *
powervr_disk_load(struct powervr_screen *screen, const struct powervr_link *link,
                  const cache_key key, void **blob)
{
   size_t size = 0;
   *blob = disk_cache_get(screen->disk->cache, key, &size);
   if (!*blob)
      return NULL;
   struct wire w = { .in = *blob, .limit = size };
   if (size >= HEADER_BYTES && size <= MAX_BLOB) {
      blake3_hash digest;
      _mesa_blake3_compute(w.in + HEADER_BYTES, size - HEADER_BYTES, digest);
      if (header(&w, link, key, digest)) {
         struct powervr_artifact *a = rzalloc(NULL, struct powervr_artifact);
         if (!a)
            return NULL;
         a->storage = ralloc_context(a);
         if (a->storage && payload(&w, screen, link, a) && w.pos == size)
            return a;
         bool oom = !a->storage || w.oom;
         ralloc_free(a);
         if (oom)
            return NULL;
      }
   }
   disk_cache_remove(screen->disk->cache, key);
   return NULL;
}

void
powervr_disk_store(struct powervr_screen *screen, const struct powervr_link *link,
                   const cache_key key, struct powervr_artifact *a)
{
   struct wire measure = { .pos = HEADER_BYTES, .limit = MAX_BLOB };
   if (!payload(&measure, screen, link, a))
      return;
   size_t size = measure.pos;
   uint8_t *buf = malloc(size);
   if (!buf)
      return;
   struct wire w = { .out = buf, .pos = HEADER_BYTES, .limit = size };
   if (payload(&w, screen, link, a) && w.pos == size) {
      blake3_hash digest;
      _mesa_blake3_compute(buf + HEADER_BYTES, size - HEADER_BYTES, digest);
      w.pos = 0;
      if (header(&w, link, key, digest)) {
         disk_cache_put_nocopy(screen->disk->cache, key, buf, size, NULL);
         return;
      }
   }
   free(buf);
}
