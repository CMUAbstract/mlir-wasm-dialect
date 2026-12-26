"""Runs a WASI command module under ``toolchain/wasi-executor`` (node:wasi)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from . import toolchain
from .env import ProjectEnv
from .runner import Captured, run_captured

# Printed on stderr by run_wasi.mjs when the guest did not exit on its own.
_EXECUTOR_REPORT = re.compile(
    r"^wasi-executor: (?P<kind>trap|invalid-module|usage): (?P<reason>.*)$",
    re.MULTILINE,
)


def executor_report(run: Captured) -> str | None:
    """``"trap: unreachable"`` and the like, when the guest did not exit."""
    found = _EXECUTOR_REPORT.search(run.stderr)
    return f"{found['kind']}: {found['reason']}" if found else None


def run_wasi_module(
    env: ProjectEnv, module: Path, *, timeout: float, preopens: Mapping[str, Path]
) -> Captured:
    """Run ``module``; ``preopens`` maps guest directories to host directories."""
    directories = [f"--dir={guest}={host}" for guest, host in preopens.items()]
    return run_captured(
        [
            toolchain.find_on_path("node"),
            env.wasi_executor,
            *directories,
            "--",
            module,
        ],
        step_name="wasi-executor",
        timeout=timeout,
    )
