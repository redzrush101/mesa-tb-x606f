#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run a PowerVR mock in the configured native Mesa build's toolchain."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import tempfile


# Production translation unit, test source, and extra linked sources.
TARGETS = {
    "queue": ("pvr_arch_queue.c", "pvr_queue_mock_test.c",
              ("src/vulkan/runtime/vk_sync.c", "src/vulkan/util/vk_alloc.c")),
    "dynamic-render-info": ("pvr_arch_cmd_buffer.c", "pvr_dynamic_render_info_test.c", ()),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=TARGETS, help="mock target to run")
    parser.add_argument("build", type=Path, help="native Mesa build directory")
    args = parser.parse_args()
    build = args.build.resolve()
    machines = json.loads((build / "meson-info/intro-machines.json").read_text())
    if machines["host"] != machines["build"]:
        parser.error("a native Mesa build directory is required")

    tests = Path(__file__).resolve().parent
    source = tests.parents[3]
    translation_unit, fixture, extras = TARGETS[args.target]
    production = tests.parent / translation_unit
    entries = json.loads((build / "compile_commands.json").read_text())
    entry = next((e for e in entries
                  if (Path(e["directory"]) / e["file"]).resolve() == production), None)
    if entry is None:
        parser.error(f"build does not compile {production}; check source tree and driver options")

    command = shlex.split(entry["command"])
    cwd = Path(entry["directory"]).resolve()
    output = (cwd / command[command.index("-o") + 1]).relative_to(build)
    # The real object target also generates the required driver headers.
    subprocess.run(["ninja", "-C", build, output], check=True)
    flags = command[:command.index("-MD")]  # Drop Meson's dependency/output args.
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / f"pvr-{args.target}-mock"
        subprocess.run([*flags, "-UNDEBUG", "-ffunction-sections", "-fdata-sections",
                        "-Wl,--gc-sections", "-pthread", tests / fixture,
                        *(source / path for path in extras), "-o", exe],
                       cwd=cwd, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
