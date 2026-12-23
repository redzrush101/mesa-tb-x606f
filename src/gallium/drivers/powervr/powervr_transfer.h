/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_TRANSFER_H
#define POWERVR_TRANSFER_H

#include <stdint.h>

struct pipe_context;

void powervr_transfer_init(struct pipe_context *pctx);

/* DMA-BUF sync directions requested by a Gallium map usage: READ and WRITE
 * are independent bits.
 */
uint64_t powervr_transfer_sync_flags(unsigned usage);

#endif /* POWERVR_TRANSFER_H */
