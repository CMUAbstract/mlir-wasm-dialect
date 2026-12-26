"""Unit tests for interpreting what the WASI executor reports."""

from __future__ import annotations

import pytest
from wami.runner import Captured
from wami.wasi import executor_report

pytestmark = pytest.mark.unit


def _run(returncode: int | None, stderr: str = "") -> Captured:
    return Captured(returncode=returncode, stdout="", stderr=stderr, seconds=0.0)


def test_a_clean_exit_succeeds_without_a_report():
    run = _run(0)

    assert run.succeeded
    assert not run.timed_out
    assert executor_report(run) is None


def test_a_trap_is_reported_with_its_reason_after_guest_output():
    run = _run(134, "guest says hi\nwasi-executor: trap: unreachable\n")

    assert not run.succeeded
    assert executor_report(run) == "trap: unreachable"


def test_guest_stderr_that_merely_mentions_the_executor_is_not_a_report():
    assert executor_report(_run(1, "see wasi-executor: trap: x\n")) is None


def test_no_exit_code_means_the_run_timed_out():
    assert _run(None).timed_out
