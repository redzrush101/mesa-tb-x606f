/* Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */
#ifndef POWERVR_DISK_CACHE_H
#define POWERVR_DISK_CACHE_H

#include "powervr_shader.h"
#include "util/disk_cache.h"
#include "util/simple_mtx.h"

/* No GPU lifetime here. The binary spans borrow either compiler memory or
 * a Mesa cache blob. Only storage (XFB and bindings) moves on installation.
 */
struct powervr_artifact {
   void *storage;
   pco_data data[3];
   const uint8_t *code[3];
   unsigned bytes[3];
   unsigned fs_rt_mask;
   uint8_t fs_interp[VARYING_SLOT_MAX];
};

struct powervr_link {
   const struct powervr_variant_key *key;
   struct powervr_shader_state *stages[3];
};

struct powervr_artifact *
powervr_compile_artifact(struct powervr_screen *screen, const struct powervr_link *link);
struct powervr_variant *
powervr_install_artifact(struct powervr_screen *screen,
                         const struct powervr_variant_key *key,
                         struct powervr_artifact *artifact);
void powervr_blend_options(pco_fs_data *fs, const struct powervr_variant_key *key);
bool powervr_init_bindings(void *storage, pco_data *data, bool inline_ubo);

void powervr_disk_init(struct powervr_screen *screen);
void powervr_disk_fini(struct powervr_screen *screen);
void powervr_shader_digest(struct powervr_screen *screen,
                           struct powervr_shader_state *shader);
simple_mtx_t *powervr_disk_key(struct powervr_screen *screen,
                               const struct powervr_link *link, cache_key key);
struct powervr_artifact *
powervr_disk_load(struct powervr_screen *screen, const struct powervr_link *link,
                  const cache_key key, void **blob);
void powervr_disk_store(struct powervr_screen *screen,
                        const struct powervr_link *link, const cache_key key,
                        struct powervr_artifact *artifact);

#endif
