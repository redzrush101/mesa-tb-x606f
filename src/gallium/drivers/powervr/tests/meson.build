# Copyright © 2026 Yassin Rezai
# SPDX-License-Identifier: MIT

powervr_test_inc = [
    '..',
    inc_src, inc_include, inc_gallium, inc_gallium_aux, inc_gallium_drivers,
    inc_imagination, inc_powervr_compiler, inc_powervr_pdsc,
    libpowervr_pds_includes,
]
powervr_test_libs = [libpowervr, libpowervr_drm, libpowervr_common, libgallium]
powervr_test_deps = [dep_csbgen, idep_nir, idep_mesautil, dep_libdrm]

powervr_pack_test = executable(
  'powervr_pack_test', 'powervr_pack_test.c',
  include_directories : powervr_test_inc,
  link_with : powervr_test_libs,
  dependencies : powervr_test_deps,
  c_args : [no_override_init_args],
)

test('powervr_pack',
     powervr_pack_test,
     suite : ['powervr'])

powervr_prepared_test = executable(
  'powervr_prepared_test', 'powervr_prepared_test.c',
  include_directories : powervr_test_inc,
  link_with : powervr_test_libs,
  dependencies : powervr_test_deps,
  c_args : [no_override_init_args],
  link_args : [
    '-Wl,--wrap=pvr_drm_info,--wrap=pvr_drm_heap,--wrap=pvr_drm_heap_size',
    '-Wl,--wrap=pvr_drm_heap_base_addr,--wrap=pvr_drm_bo_ref,--wrap=pvr_drm_bo_unref',
    '-Wl,--wrap=powervr_batch_arena_alloc,--wrap=powervr_variant_get',
  ],
)
test('powervr_prepared', powervr_prepared_test, suite : ['powervr'])
