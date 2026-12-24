/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_TRANSFER_H
#define POWERVR_TRANSFER_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

struct pipe_blit_info;
struct pipe_context;

struct powervr_context;

void powervr_transfer_init(struct pipe_context *pctx);
void powervr_transfer_cache_fini(struct powervr_context *ctx);

/* DMA-BUF sync directions requested by a Gallium map usage: READ and WRITE
 * are independent bits.
 */
uint64_t powervr_transfer_sync_flags(unsigned usage);

bool powervr_blit_cpu_copy(const struct pipe_blit_info *info,
                          uint8_t *dst_map, const uint8_t *src_map);

#endif /* POWERVR_TRANSFER_H */
