# SPDX-License-Identifier: MIT

foreach name : ['pvr-image-query', 'pvr-pipeline-cache-key', 'pvr-pipeline-cache-wire']
  exe = executable(
    name,
    name.replace('-', '_') + '_test.c',
    pvr_entrypoints[0],
    objects : libvulkan_powervr_mesa.extract_all_objects(recursive : false),
    include_directories : [include_directories('..'), pvr_icd_includes],
    link_whole : powervr_per_arch_libs,
    link_with : pvr_icd_libs,
    dependencies : pvr_icd_deps,
    c_args : pvr_flags,
  )
  test(name, exe, suite : ['imagination'])
endforeach
