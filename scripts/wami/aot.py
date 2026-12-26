"""``wami compile-aot``: WebAssembly -> WAMR AOT, using ``wamrc`` inside Docker.

WAMR has limited macOS support, so ``wamrc`` runs in a container.
"""

from __future__ import annotations

import logging
import shlex
from collections.abc import Sequence
from pathlib import Path

from .errors import ConfigError, WamiError
from .runner import Output, run

logger = logging.getLogger(__name__)

DOCKER_IMAGE = "byeongjeecmu/wamr:latest"
_WAMRC = "/workspace/wasm-micro-runtime/wamr-compiler/build/wamrc"


def docker_command(wasm: Path, aot: Path, wamrc_flags: Sequence[str]) -> list[str]:
    wasm = wasm.resolve()
    aot = aot.resolve()
    container_wasm = "/workspace/input.wasm"
    container_aot = "/workspace/output.aot"
    script = " && ".join(
        [
            shlex.join(["cp", f"/input_dir/{wasm.name}", container_wasm]),
            shlex.join([_WAMRC, "-o", container_aot, *wamrc_flags, container_wasm]),
            shlex.join(["cp", container_aot, f"/output_dir/{aot.name}"]),
        ]
    )
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{wasm.parent}:/input_dir",
        "-v",
        f"{aot.parent}:/output_dir",
        DOCKER_IMAGE,
        "/bin/bash",
        "-c",
        script,
    ]


def compile_aot(wasm: Path, aot: Path, wamrc_flags: Sequence[str]) -> Path:
    if not aot.parent.is_dir():
        raise ConfigError(f"output directory does not exist: {aot.parent}")
    logger.info("Compiling %s to AOT with wamrc %s...", wasm, shlex.join(wamrc_flags))
    run(
        docker_command(wasm, aot, wamrc_flags),
        step_name="wamrc (docker)",
        output=Output.INHERIT,
    )
    if not aot.is_file():
        raise WamiError(f"wamrc finished but {aot} was not created")
    logger.info("AOT module saved to %s", aot)
    return aot
