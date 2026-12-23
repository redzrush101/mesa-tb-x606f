/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#ifndef POWERVR_XFB_H
#define POWERVR_XFB_H

#include <stdbool.h>
#include <stdint.h>

#include "pipe/p_defines.h"
#include "pipe/p_state.h"

#include "pvr_limits.h"

struct pipe_context;
struct powervr_batch;
struct powervr_context;
struct powervr_ppp_params;
struct powervr_variant;

/* Driver-private transform feedback state (targets, counter buffer and the
 * per-draw stream-out bookkeeping). The definition lives in powervr_xfb.c.
 */
struct powervr_xfb_state;

/* Whole-primitive capture plan of one draw. start[] is relative to the
 * target's bound range; bytes[] is a multiple of the group's bytes per
 * primitive, so all groups capture the same primitive count.
 */
struct powervr_xfb_draw {
   uint64_t generated;
   uint64_t writable;
   uint64_t start[PVR_XFB_MAX_BUFFERS];
   uint64_t bytes[PVR_XFB_MAX_BUFFERS];
   uint32_t mask;
};

void powervr_xfb_init(struct pipe_context *pctx);
void powervr_xfb_fini(struct pipe_context *pctx);

/* Whether stream-out is bound and the shader writes outputs at all. */
bool powervr_xfb_active(struct powervr_context *ctx);

/* Complete primitives assembled from a vertex count for one topology.
 * Returns false for unknown topologies instead of assuming triangles.
 */
bool powervr_xfb_primitive_count(enum mesa_prim mode, uint64_t count,
                                uint64_t *out);

/* Primitive count over index runs split by primitive restart. */
bool powervr_xfb_count_restart(enum mesa_prim mode, const void *indices,
                              uint64_t count, unsigned index_size,
                              uint32_t cut, uint64_t *out);

/* Compute the capture plan of one draw (generated primitives already
 * counted). Never emits STM for a referenced but unbound group.
 */
bool powervr_xfb_plan_draw(struct powervr_context *ctx,
                          const struct powervr_variant *variant,
                          uint64_t generated,
                          struct powervr_xfb_draw *plan);

/* Whether the current plan has a programmed stream-out with capacity. */
bool powervr_xfb_active_for_draw(struct powervr_context *ctx);

/* Plan of the draw currently being emitted, or NULL. */
const struct powervr_xfb_draw *
powervr_xfb_current_plan(struct powervr_context *ctx);

/* Emit the stream-out PDS program and fill the PPP stream-out fields.
 * Registers every nonempty capture range as a GPU write first.
 */
bool powervr_xfb_emit_draw(struct powervr_batch *batch,
                          const struct powervr_xfb_draw *plan,
                          struct powervr_ppp_params *ppp);

/* Commit a successfully emitted (or deliberately skipped) draw: advances the
 * segment counters and the active XFB query from the same plan values.
 */
void powervr_xfb_commit_draw(struct powervr_context *ctx,
                            const struct powervr_xfb_draw *plan);

/* Transform feedback query delegation. */
bool powervr_xfb_query_begin(struct powervr_context *ctx,
                            unsigned type,
                            unsigned index);
void powervr_xfb_query_end(struct powervr_context *ctx);
bool powervr_xfb_query_result(struct powervr_context *ctx,
                             unsigned type,
                             union pipe_query_result *result);

#endif /* POWERVR_XFB_H */
