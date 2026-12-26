"""Unit tests for the checks `wami run` performs before compiling."""

from __future__ import annotations

from pathlib import Path

import pytest
from wami import run as run_module
from wami.compile import Pipeline
from wami.devices import Execution
from wami.env import ProjectEnv
from wami.errors import ConfigError
from wami.run import RunOptions, run_mlir

pytestmark = pytest.mark.unit

WAMI = Pipeline(compiler="wami")


@pytest.fixture(autouse=True)
def never_compiles(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("compiled before validating the options")

    monkeypatch.setattr(run_module, "compile_mlir", fail)


def test_mcu_needs_zephyrproject(project: ProjectEnv):
    opts = RunOptions(input_mlir=Path("prog.mlir"), device="mcu", pipeline=WAMI)

    with pytest.raises(ConfigError, match="ZEPHYRPROJECT"):
        run_mlir(project, opts)


@pytest.mark.parametrize(
    ("device", "use_aot"),
    [("local_wasmtime", True), ("local_node", False), ("local_wamr", False)],
)
def test_wamrc_flags_need_a_wamrc_device_in_aot_mode(
    project: ProjectEnv, device: str, use_aot: bool
):
    opts = RunOptions(
        input_mlir=Path("prog.mlir"),
        device=device,
        pipeline=WAMI,
        execution=Execution(use_aot=use_aot),
        wamrc_flags=("--opt-level=3",),
    )

    with pytest.raises(ConfigError, match="wamrc flags"):
        run_mlir(project, opts)
