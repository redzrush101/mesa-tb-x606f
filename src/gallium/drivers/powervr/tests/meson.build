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
    '-Wl,--wrap=powervr_batch_submit,--wrap=powervr_batch_destroy',
    '-Wl,--wrap=pvr_drm_render_submit_checked,--wrap=pvr_drm_submit_checked',
    '-Wl,--wrap=pvr_drm_fd,--wrap=drmGetCap,--wrap=drmSyncobjCreate',
    '-Wl,--wrap=drmSyncobjDestroy,--wrap=ioctl',
    '-Wl,--wrap=pvr_drm_bo_export,--wrap=drmIoctl,--wrap=drmSyncobjImportSyncFile,--wrap=poll',
  ],
)
test('powervr_prepared', powervr_prepared_test, suite : ['powervr'])
foreach case : ['einval', 'enomem', 'stuck-inbound', 'stuck-publish',
                'cpu-map', 'kms-open', 'discard-late-share', 'submit-reject']
  test('powervr_implicit_' + case, powervr_prepared_test, suite : ['powervr'],
       env : ['POWERVR_SYNC_REGRESSION=' + case])
endforeach

powervr_submit_recovery_test = executable(
  'powervr_submit_recovery_test', 'powervr_submit_recovery_test.c',
  include_directories : powervr_test_inc,
  link_with : libpowervr_drm,
  dependencies : powervr_test_deps,
  link_args : ['-Wl,--wrap=ioctl'],
)
test('powervr_submit_recovery', powervr_submit_recovery_test, suite : ['powervr'])

# The transfer mock includes powervr_transfer.c to reach its static upload
# path, so it links only the util pieces that path needs instead of the driver.
powervr_transfer_test = executable(
  'powervr_transfer_test', ['powervr_transfer_test.c', '../powervr_layout.c'],
  include_directories : powervr_test_inc,
  link_with : libgallium,
  dependencies : [idep_nir, idep_mesautil, dep_libdrm, dep_thread],
  c_args : [no_override_init_args],
  link_args : ['-Wl,--gc-sections', '-Wl,--wrap=ioctl', '-Wl,--wrap=malloc'],
)
test('powervr_transfer', powervr_transfer_test, suite : ['powervr'])

powervr_linked_cache = executable(
  'powervr_linked_cache', ['powervr_linked_cache.c', main_dispatch_h],
  include_directories : [powervr_test_inc, inc_mesa],
  link_with : [powervr_test_libs, libmesa, libglapi],
  dependencies : [powervr_test_deps, idep_libglsl],
  c_args : [no_override_init_args],
  link_args : [ld_args_build_id,
    '-Wl,--wrap=pvr_drm_info,--wrap=pvr_drm_runtime,--wrap=pvr_drm_vma_addr',
    '-Wl,--wrap=pco_process_ir_checked,--wrap=powervr_compile_artifact',
    '-Wl,--wrap=powervr_disk_load,--wrap=powervr_install_artifact,--wrap=powervr_pool_upload_usc',
    '-Wl,--wrap=disk_cache_put_nocopy',
  ],
)
test('powervr_linked_cache', powervr_linked_cache, suite : ['powervr'],
     env : ['MESA_SHADER_CACHE_DISABLE=true'])
test('powervr_shader_scratch', powervr_linked_cache, args : ['scratch'],
     suite : ['powervr'], env : ['MESA_SHADER_CACHE_DISABLE=true'])
if with_shader_cache and ld_args_build_id.length() > 0 and '-DHAVE_DL_ITERATE_PHDR' in pre_args
  test('powervr_linked_cache_restart', prog_python,
       args : [files('run-linked-cache.py'), powervr_linked_cache],
       suite : ['powervr'])
endif
