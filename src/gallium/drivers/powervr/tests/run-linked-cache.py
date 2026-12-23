# Copyright © 2026 Yassin Rezai
# SPDX-License-Identifier: MIT

import os
from pathlib import Path
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory(prefix='pvr-linked-') as tmp:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('PCO_', 'MESA_SHADER_CACHE_', 'MESA_DISK_CACHE_',
                                'MESA_GLSL_CACHE_', 'MESA_FOZ_', 'NIR_'))
           and k not in ('MESA_GLSL_DISABLE_IO_OPT', 'POWERVR_VS_TEX_PROOF')}
    env.update(MESA_SHADER_CACHE_DIR=tmp, MESA_SHADER_CACHE_DISABLE='false',
               MESA_DISK_CACHE_SINGLE_FILE='false', MESA_DISK_CACHE_DATABASE='false',
               MESA_DISK_CACHE_MULTI_FILE='true',
               MESA_DISK_CACHE_COMBINE_RW_WITH_RO_FOZ='false')

    def run(mode, **extra):
        proc = subprocess.run([sys.argv[1], mode], env=env | extra,
                              stdout=subprocess.PIPE, text=True, check=False)
        print(proc.stdout, end='', flush=True)
        proc.check_returncode()
        return dict(field.split('=', 1) for field in proc.stdout.splitlines()[-1].split()[1:])

    cold = run('cold')
    root = Path(tmp) / 'mesa_shader_cache'
    if len(list(root.glob('[0-9a-f][0-9a-f]/*'))) != 2:
        sys.exit('Expected two linked objects in the configured disk cache')
    warm = run('warm', MALLOC_PERTURB_='173')
    if cold['pid'] == warm['pid'] or cold['USC'] != warm['USC']:
        sys.exit('Expected a separate process and byte-identical freshly uploaded USC')
    if int(warm['branches']) == 0:
        sys.exit('Expected an admitted relative branch')
    if run('alias')['USC'] != cold['USC']:
        sys.exit('Equivalent mapped RT formats must hit the same object')
    if run('disabled-ops')['USC'] != cold['USC']:
        sys.exit('Disabled blend equations and logic ops must hit the same object')
    for mode in ('changed', 'format', 'address', 'size', 'no-depth', 'varyings', 'retry'):
        run(mode)
    for damage in ('truncate', 'badslot'):
        run(damage)
        run('corrupt')
        run('warm')
    run('cold', PCO_COISSUE='true')
    run('warm', PCO_COISSUE='true')

    restart = Path(tmp) / 'exit'
    restart.mkdir()
    exit_cold = run('exit-cold', MESA_SHADER_CACHE_DIR=str(restart))
    if len(list((restart / 'mesa_shader_cache').glob('[0-9a-f][0-9a-f]/*'))) != 130:
        sys.exit('Normal exit without screen destruction lost queued writes')
    if run('warm', MESA_SHADER_CACHE_DIR=str(restart))['USC'] != exit_cold['USC']:
        sys.exit('Expected all native entries to hit immediately after restart')

    scratch = Path(tmp) / 'scratch'
    scratch.mkdir()
    scratch_env = dict(MESA_SHADER_CACHE_DIR=str(scratch))
    with_scratch = run('scratch-cold', **scratch_env)
    if run('scratch-warm', **scratch_env)['USC'] != with_scratch['USC']:
        sys.exit('Expected byte-identical scratch shaders after restart')

    gl = Path(tmp) / 'gl'
    gl.mkdir()
    gl_env = dict(MESA_SHADER_CACHE_DIR=str(gl), MESA_GLES_VERSION_OVERRIDE='2.0')
    run('gl-cold', **gl_env)
    run('gl-warm', **gl_env, MALLOC_PERTURB_='173')
    if len(list((gl / 'mesa_shader_cache').glob('[0-9a-f][0-9a-f]/*'))) != 2:
        sys.exit('Expected exactly one GLSL program and one native variant')

    for prefix, proof in (('tex', None),
                          ('tex-vs', 'POWERVR_VS_TEX_PROOF')):
        tex = Path(tmp) / prefix
        tex.mkdir()
        env.update(MESA_SHADER_CACHE_DIR=str(tex))
        extra = {proof: 'true'} if proof else {}
        proved = run(f'{prefix}-cold-00', **extra)['USC']
        for bits in ('00', '01', '10'):
            if run(f'{prefix}-warm-{bits}', **extra)['USC'] != proved:
                sys.exit('Expected the same proven artifact for 00, 01 and 10')
        generic = run(f'{prefix}-cold-11', **extra)['USC']
        if generic == proved or run(f'{prefix}-warm-11', **extra)['USC'] != generic:
            sys.exit('Expected a separate stable generic artifact for 11')
        if proof and run(f'{prefix}-warm-off', **{proof: 'false'})['USC'] != generic:
            sys.exit('Disabling proof must reuse only the generic artifact')
