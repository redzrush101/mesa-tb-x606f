/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_TRANSFER_H
#define POWERVR_TRANSFER_H

#include <stdbool.h>
#include <stdint.h>

#include "util/format/u_formats.h"

struct pipe_context;

void powervr_transfer_init(struct pipe_context *pctx);

/* DMA-BUF sync directions requested by a Gallium map usage: READ and WRITE
 * are independent bits.
 */
uint64_t powervr_transfer_sync_flags(unsigned usage);

bool powervr_copy_zs_row(enum pipe_format format, unsigned mask,
                         unsigned samples, unsigned width,
                         uint8_t *dst, const uint8_t *src);

#endif /* POWERVR_TRANSFER_H */
