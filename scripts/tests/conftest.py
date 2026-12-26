"""Shared fixtures for the wami tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from wami.env import ProjectEnv


@pytest.fixture
def project(tmp_path: Path) -> ProjectEnv:
    """A ProjectEnv rooted in an empty directory, with no toolchain configured."""
    return ProjectEnv(
        project_dir=tmp_path,
        mlir_dir=None,
        llvm_bin_dir=None,
        wasi_sdk_path=None,
        wasm_ld_bin=None,
        zephyrproject=None,
        has_wizard_engine=False,
    )


def make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path
