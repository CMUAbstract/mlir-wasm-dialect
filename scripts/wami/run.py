"""``wami run``: compile an MLIR file and execute it on a device."""

from __future__ import annotations

import logging
import secrets
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from .aot import compile_aot
from .compile import Pipeline, compile_mlir
from .devices import DEVICES, DEVICES_WITH_WAMRC_AOT, Execution
from .env import ProjectEnv
from .errors import ConfigError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunOptions:
    input_mlir: Path
    device: str
    pipeline: Pipeline
    execution: Execution = Execution()
    wamrc_flags: tuple[str, ...] = ()

    @property
    def uses_wamrc(self) -> bool:
        return self.execution.use_aot and self.device in DEVICES_WITH_WAMRC_AOT


def _validate(env: ProjectEnv, opts: RunOptions) -> None:
    if opts.device == "mcu":
        env.require_zephyrproject()
    if opts.wamrc_flags and not opts.uses_wamrc:
        raise ConfigError(
            f"unexpected arguments {shlex.join(opts.wamrc_flags)}: wamrc flags "
            "need --use-aot=true and a device in "
            f"{sorted(DEVICES_WITH_WAMRC_AOT)}"
        )


def _make_work_dir(env: ProjectEnv, stem: str) -> Path:
    work_dir = env.tmp_dir / f"tmp_{stem}_{secrets.token_hex(4)}"
    work_dir.mkdir(parents=True)
    (work_dir / "cmdargs").write_text(shlex.join(sys.argv[1:]) + "\n")
    return work_dir


def run_mlir(env: ProjectEnv, opts: RunOptions) -> int:
    """Compile and execute ``opts.input_mlir``; return the executor's exit code."""
    _validate(env, opts)
    stem = opts.input_mlir.stem
    work_dir = _make_work_dir(env, stem)
    logger.info("Working directory: %s", work_dir)

    module = compile_mlir(env, opts.input_mlir, work_dir / stem, opts.pipeline)
    if opts.uses_wamrc:
        module = compile_aot(module, work_dir / f"{stem}.aot", opts.wamrc_flags)

    logger.info("Running %s on %s...", module, opts.device)
    return DEVICES[opts.device](env, module, opts.execution)
