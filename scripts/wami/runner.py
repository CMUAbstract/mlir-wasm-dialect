"""Subprocess wrapper: the only place the package starts a process."""

from __future__ import annotations

import logging
import os
import selectors
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .errors import ToolError, ToolNotFoundError

logger = logging.getLogger(__name__)

Arg = str | Path

# Tool output is forwarded or logged, never interpreted byte-for-byte.
_DECODING = {"text": True, "encoding": "utf-8", "errors": "replace"}

# A miscompiled program can print without end; only the head of a stream is
# ever reported, so the rest is drained and dropped.
_CAPTURED_STREAM_LIMIT = 64 * 1024
_PIPE_CHUNK = 64 * 1024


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


@dataclass(frozen=True)
class Captured:
    """Outcome of a process whose failure is data for the caller, not an error."""

    returncode: int | None
    stdout: str
    stderr: str
    seconds: float

    @property
    def timed_out(self) -> bool:
        return self.returncode is None

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _drain(proc: subprocess.Popen[bytes], deadline: float) -> tuple[bytes, bytes, bool]:
    """Read both pipes to EOF or the deadline; returns (stdout, stderr, timed_out)."""
    assert proc.stdout is not None and proc.stderr is not None
    stdout_head, stderr_head = bytearray(), bytearray()
    timed_out = False
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, stdout_head)
        selector.register(proc.stderr, selectors.EVENT_READ, stderr_head)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, _PIPE_CHUNK)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                head: bytearray = key.data
                head.extend(chunk[: _CAPTURED_STREAM_LIMIT - len(head)])
    return bytes(stdout_head), bytes(stderr_head), timed_out


def run_captured(
    cmd: Sequence[Arg],
    *,
    step_name: str,
    timeout: float,
) -> Captured:
    """Run a subprocess to completion or ``timeout`` seconds, keeping its output.

    Never raises for a failing or hanging tool: the exit status (``None`` after
    a timeout) and the head of both streams are returned for the caller to
    classify. The whole process group is killed on timeout.
    """
    argv = _argv(cmd, step_name)
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise ToolNotFoundError(argv[0], "searched PATH") from exc
    with proc:
        try:
            stdout, stderr, timed_out = _drain(proc, started + timeout)
            if not timed_out:
                try:
                    proc.wait(timeout=max(0.0, started + timeout - time.monotonic()))
                except subprocess.TimeoutExpired:
                    timed_out = True
        finally:
            _kill_process_group(proc)
    return Captured(
        returncode=None if timed_out else proc.returncode,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
        seconds=time.monotonic() - started,
    )
