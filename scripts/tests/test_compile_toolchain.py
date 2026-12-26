"""End-to-end compile tests; skipped unless the project and toolchain are built."""

from __future__ import annotations

from pathlib import Path

import pytest
from wami.compile import COMPILERS, Compiler, Pipeline, compile_mlir
from wami.env import ProjectEnv

pytestmark = pytest.mark.toolchain

_WASM_MAGIC = b"\x00asm"


@pytest.fixture(scope="module")
def env() -> ProjectEnv:
    env = ProjectEnv.from_environ()
    if not (env.build_bin_dir / "wasm-opt").is_file():
        pytest.skip("project is not built")
    if env.wasi_sdk_path is None:
        pytest.skip("WASI_SDK_PATH is not set")
    return env


@pytest.mark.parametrize("compiler", COMPILERS)
def test_compiles_a_small_benchmark(
    env: ProjectEnv, tmp_path: Path, compiler: Compiler
):
    wasm = compile_mlir(
        env,
        env.polybench_dir / "small" / "atax.mlir",
        tmp_path / "atax",
        Pipeline(compiler=compiler, skip_build=True),
        clean=True,
    )

    assert wasm.read_bytes().startswith(_WASM_MAGIC)
    assert list(tmp_path.iterdir()) == [wasm]
