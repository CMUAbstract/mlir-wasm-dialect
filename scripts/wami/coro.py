"""``wami coro-run``: build a coroutine MLIR program and run it on Wizard."""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import toolchain
from .env import ProjectEnv
from .runner import Output, run

logger = logging.getLogger(__name__)

CoroMode = Literal["wami", "llvm"]
CORO_MODES: tuple[CoroMode, ...] = ("wami", "llvm")

_CORO_NORMALIZE = ("--coro-verify-intrinsics", "--coro-normalize")


@dataclass(frozen=True)
class CoroRunOptions:
    input_mlir: Path
    mode: CoroMode
    invoke: str = "main"
    expect_i32: int | None = None
    quiet: bool = False
    keep_tmp: bool = False
    tmp_root: Path | None = None


def _build_wami(env: ProjectEnv, input_mlir: Path, work_dir: Path) -> Path:
    wasmstack_mlir = work_dir / "wasmstack.mlir"
    wasm = work_dir / "program.wasm"
    run(
        [
            toolchain.project_tool(env, "wasm-opt"),
            input_mlir,
            *_CORO_NORMALIZE,
            "--wami-convert-all",
            "--reconcile-unrealized-casts",
            "--coro-to-wami",
            "--convert-to-wasmstack",
            "--verify-wasmstack",
            "-o",
            wasmstack_mlir,
        ],
        step_name="wasm-opt (coro to wasmstack)",
    )
    run(
        [
            toolchain.project_tool(env, "wasm-emit"),
            wasmstack_mlir,
            "--mlir-to-wasm",
            "-o",
            wasm,
        ],
        step_name="wasm-emit",
    )
    return wasm


def _build_llvm(env: ProjectEnv, input_mlir: Path, work_dir: Path) -> Path:
    wasm_opt = toolchain.project_tool(env, "wasm-opt")
    normalized = work_dir / "norm.mlir"
    pre_llvm = work_dir / "prellvm.mlir"
    coro_llvm_mlir = work_dir / "coro.llvm.mlir"
    ll = work_dir / "llvm.ll"
    opt_ll = work_dir / "llvm.opt.ll"
    obj = work_dir / "llvm.o"
    wasm = work_dir / "program.wasm"

    run(
        [wasm_opt, input_mlir, *_CORO_NORMALIZE, "-o", normalized],
        step_name="wasm-opt (coro normalize)",
    )
    run(
        [
            toolchain.llvm_tool(env, "mlir-opt"),
            normalized,
            "--lower-affine",
            "--convert-scf-to-cf",
            "--convert-arith-to-llvm=index-bitwidth=32",
            "--convert-func-to-llvm=index-bitwidth=32",
            "--memref-expand",
            "--expand-strided-metadata",
            "--finalize-memref-to-llvm=index-bitwidth=32",
            "--convert-cf-to-llvm=index-bitwidth=32",
            "--convert-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            pre_llvm,
        ],
        step_name="mlir-opt",
    )
    run(
        [wasm_opt, pre_llvm, "--coro-to-llvm", "-o", coro_llvm_mlir],
        step_name="wasm-opt (coro to llvm)",
    )
    run(
        [
            toolchain.llvm_tool(env, "mlir-translate"),
            coro_llvm_mlir,
            "--mlir-to-llvmir",
            "-o",
            ll,
        ],
        step_name="mlir-translate",
    )
    run(
        [
            toolchain.llvm_tool(env, "opt"),
            "-passes=coro-early,coro-split,coro-elide,coro-cleanup",
            ll,
            "-o",
            opt_ll,
        ],
        step_name="opt",
    )
    run(
        [
            toolchain.llvm_tool(env, "llc"),
            "-filetype=obj",
            "-mtriple=wasm32-wasi",
            opt_ll,
            "-o",
            obj,
        ],
        step_name="llc",
    )
    # The program is freestanding, so unlike `wami compile` libc is not linked.
    run(
        [
            toolchain.wasm_ld(env),
            "--no-entry",
            "--allow-undefined",
            "--export=main",
            "--export-memory",
            "-o",
            wasm,
            obj,
        ],
        step_name="wasm-ld",
    )
    return wasm


def _run_on_wizard(env: ProjectEnv, wasm: Path, opts: CoroRunOptions) -> int:
    cmd = [sys.executable, env.wizard_runner, "--input", wasm, "--invoke", opts.invoke]
    if opts.expect_i32 is not None:
        cmd += ["--expect-i32", str(opts.expect_i32)]
    if opts.quiet:
        cmd.append("--quiet")
    return run(cmd, step_name="wizard", check=False, output=Output.INHERIT).returncode


def coro_run(env: ProjectEnv, opts: CoroRunOptions) -> int:
    """Build and run the program; return the Wizard runner's exit code."""
    env.require_wizard_engine()

    if opts.tmp_root is not None:
        opts.tmp_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="coro-run.", dir=opts.tmp_root))
    try:
        build = _build_wami if opts.mode == "wami" else _build_llvm
        wasm = build(env, opts.input_mlir, work_dir)
        return _run_on_wizard(env, wasm, opts)
    finally:
        if opts.keep_tmp:
            logger.info("Kept artifacts: %s", work_dir)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)
