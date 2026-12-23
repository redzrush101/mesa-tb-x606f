# Copyright © 2026 Yassin Rezai
# SPDX-License-Identifier: MIT

libpowervr_files = files(
  'powervr_batch.c',
  'powervr_blit.c',
  'powervr_context.c',
  'powervr_disk_cache.c',
  'powervr_draw.c',
  'powervr_fb.c',
  'powervr_fence.c',
  'powervr_format.c',
  'powervr_job.c',
  'powervr_layout.c',
  'powervr_nir.c',
  'powervr_pool.c',
  'powervr_ppp.c',
  'powervr_program.c',
  'powervr_query.c',
  'powervr_resource.c',
  'powervr_sampler.c',
  'powervr_screen.c',
  'powervr_shader.c',
  'powervr_state.c',
  'powervr_transfer.c',
  'powervr_vdm.c',
  'powervr_xfb.c',
)

libpowervr = static_library(
  'powervr',
  [libpowervr_files],
  include_directories : [
    inc_src, inc_include, inc_gallium, inc_gallium_aux, inc_gallium_drivers,
    inc_imagination, inc_powervr_compiler, inc_powervr_pdsc,
    libpowervr_pds_includes,
  ],
  c_args : [no_override_init_args],
  link_with : [
    libpowervr_drm,
    libpowervr_common,
    libpowervr_compiler,
    libpowervr_uscgen,
    libpowervr_pdsc,
    libpowervr_pdsc_precomp,
    libpowervr_pds,
  ],
  dependencies : [
    dep_csbgen, idep_nir, idep_mesautil, idep_pco_uscgen_programs_headers,
    dep_libdrm,
  ],
  gnu_symbol_visibility : 'hidden',
  pic : true,
)

driver_powervr = declare_dependency(
  compile_args : '-DGALLIUM_POWERVR',
  link_with : [
    libpowervr,
    libpowervrwinsys,
    libpowervr_drm,
    libpowervr_common,
    libpowervr_compiler,
    libpowervr_uscgen,
    libpowervr_pdsc,
    libpowervr_pdsc_precomp,
    libpowervr_pds,
  ],
  dependencies : [
    dep_csbgen, idep_nir, idep_mesautil, idep_pco_uscgen_programs_headers,
    dep_libdrm,
  ],
)

if with_tests
  subdir('tests')
endif
