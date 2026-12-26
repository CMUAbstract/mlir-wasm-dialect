"""Subprocess wrapper: the only place the package starts a process."""

from __future__ import annotations

import logging
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .errors import ToolError, ToolNotFoundError

logger = logging.getLogger(__name__)

Arg = str | Path

# Tool output is forwarded or logged, never interpreted byte-for-byte.
_DECODING = {"text": True, "encoding": "utf-8", "errors": "replace"}


class Output(Enum):
    CAPTURE_STDOUT_FORWARD_STDERR = "capture"
    INHERIT = "inherit"
    DISCARD = "discard"


@dataclass(frozen=True)
class StepResult:
    returncode: int
    stdout: str


def _argv(cmd: Sequence[Arg], step_name: str) -> list[str]:
    argv = [str(arg) for arg in cmd]
    logger.debug("%s: %s", step_name, shlex.join(argv))
    return argv


def _finish(step_name: str, returncode: int, stdout: str, check: bool) -> StepResult:
    if check and returncode != 0:
        raise ToolError(step_name, returncode)
    return StepResult(returncode=returncode, stdout=stdout)


def run(
    cmd: Sequence[Arg],
    *,
    step_name: str,
    check: bool = True,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    input: str | None = None,
    output: Output = Output.CAPTURE_STDOUT_FORWARD_STDERR,
) -> StepResult:
    """Run a subprocess and raise ToolError on non-zero exit if check=True."""
    argv = _argv(cmd, step_name)
    stdout, stderr = {
        Output.CAPTURE_STDOUT_FORWARD_STDERR: (subprocess.PIPE, None),
        Output.INHERIT: (None, None),
        Output.DISCARD: (subprocess.DEVNULL, subprocess.DEVNULL),
    }[output]
    try:
        completed = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            input=input,
            stdin=subprocess.DEVNULL if input is None else None,
            stdout=stdout,
            stderr=stderr,
            check=False,
            **_DECODING,
        )
    except FileNotFoundError as exc:
        raise ToolNotFoundError(argv[0], "searched PATH") from exc
    return _finish(step_name, completed.returncode, completed.stdout or "", check)


def run_tee(
    cmd: Sequence[Arg],
    log: Path,
    *,
    step_name: str,
    env: Mapping[str, str] | None = None,
) -> StepResult:
    """Run a subprocess, showing its stdout live while also writing it to ``log``."""
    argv = _argv(cmd, step_name)
    lines: list[str] = []
    try:
        with (
            log.open("w") as log_file,
            subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                **_DECODING,
            ) as proc,
        ):
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                lines.append(line)
    except FileNotFoundError as exc:
        raise ToolNotFoundError(argv[0], "searched PATH") from exc
    return _finish(step_name, proc.returncode, "".join(lines), check=True)
