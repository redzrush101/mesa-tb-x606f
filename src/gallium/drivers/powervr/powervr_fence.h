/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_FENCE_H
#define POWERVR_FENCE_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_state.h"

#include "winsys/pvr_drm.h"

struct pipe_fence_handle;
struct pipe_screen;
struct powervr_screen;

struct powervr_sync_file;
struct powervr_timeline;
struct powervr_context;

struct powervr_fence {
   struct pipe_reference reference;
   struct powervr_sync_file *file;
   struct powervr_timeline *timeline;
   struct pvr_drm_point point;
};

enum powervr_wait_result {
   POWERVR_WAIT_COMPLETE,
   POWERVR_WAIT_PENDING,
   POWERVR_WAIT_ERROR,
};

enum powervr_wait_reason {
   POWERVR_WAIT_CLIENT,
   POWERVR_WAIT_MAP_READ,
   POWERVR_WAIT_MAP_WRITE,
   POWERVR_WAIT_UPLOAD,
   POWERVR_WAIT_CPU_RESOLVE,
   POWERVR_WAIT_DMA_START,
   POWERVR_WAIT_DMA_END,
   POWERVR_WAIT_QUERY,
   POWERVR_WAIT_QUERY_PRESSURE,
   POWERVR_WAIT_INDIRECT_DRAW,
   POWERVR_WAIT_PUBLISH,
   POWERVR_WAIT_WRITER_REAP,
   POWERVR_WAIT_PENDING_FENCE,
   POWERVR_WAIT_SERVER_FENCE,
   POWERVR_WAIT_BARRIER,
   POWERVR_WAIT_CDM_PREDECESSOR,
   POWERVR_WAIT_CDM_COMPLETE,
   POWERVR_WAIT_PRESSURE,
   POWERVR_WAIT_REAP,
   POWERVR_WAIT_IDLE,
   POWERVR_WAIT_REASONS,
};

void powervr_fence_screen_init(struct pipe_screen *pscreen);

bool powervr_sync_init(struct powervr_screen *screen);
void powervr_sync_fini(struct powervr_screen *screen);
struct powervr_timeline *powervr_timeline_create(struct powervr_screen *screen);
void powervr_timeline_unref(struct powervr_timeline *timeline);

struct pipe_fence_handle *powervr_fence_create(struct powervr_context *ctx,
                                               bool signaled);

void powervr_wait_record(struct powervr_sync_file *file,
                         enum powervr_wait_reason reason, bool timeline,
                         bool poll, uint64_t ns, int ret);

enum powervr_wait_result
powervr_fence_wait_status(struct pipe_fence_handle *fence, uint64_t timeout_ns,
                          enum powervr_wait_reason reason);

static inline bool
powervr_fence_wait(struct pipe_fence_handle *fence, uint64_t timeout_ns,
                   enum powervr_wait_reason reason)
{
   return powervr_fence_wait_status(fence, timeout_ns, reason) ==
          POWERVR_WAIT_COMPLETE;
}

/* Absolute CLOCK_MONOTONIC deadline for a Gallium timeout. A zero timeout
 * stays a poll, OS_TIMEOUT_INFINITE becomes INT64_MAX and a finite duration
 * saturates instead of wrapping into the past.
 */
int64_t powervr_fence_deadline(int64_t now_ns, uint64_t timeout_ns);

#endif /* POWERVR_FENCE_H */
