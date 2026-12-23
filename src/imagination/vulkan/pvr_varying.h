/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PVR_VARYING_H
#define PVR_VARYING_H

#include "pdsc/pdsc_internal.h"
#include "pds/pvr_pds.h"

struct pvr_varying_state {
   pdsc_program *p;
   unsigned num_iterations;
   struct pdsc_douti_src0 douti[PVR_MAXIMUM_ITERATIONS];
   bool has_z;
   bool has_w;
   bool has_pntc;
};

/* Bound the per-bind proof cost. More complex shaders stay generic. */
#define PVR_MAX_TEX_FASTPATH_REFS 8

struct pvr_tex_fastpath_ref {
   unsigned set, binding, element, offset;
   unsigned fixups; /* union of enum pco_tex_fixup for this pair */
};

struct pvr_tex_fastpath_checks {
   uint32_t set_mask;
   unsigned count;
   struct pvr_tex_fastpath_ref refs[PVR_MAX_TEX_FASTPATH_REFS];
};

enum pvr_native_fs_variant {
   PVR_NATIVE_FS_UNORM, /* Also used when no Dref specialization is needed. */
   PVR_NATIVE_FS_FLOAT,
   PVR_NATIVE_FS_COUNT,
};

#endif /* PVR_VARYING_H */
