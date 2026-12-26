"""``wami compile``: MLIR -> WebAssembly through the WAMI or the LLVM backend."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import pipelines, toolchain
from .env import ProjectEnv
from .errors import ConfigError
from .runner import Arg, Output, run

logger = logging.getLogger(__name__)

# strength-reduce assumes that allocations end at least one page below 2GiB.
_MAX_LINEAR_MEMORY_BYTES = 2**31 - 2**16

Compiler = Literal["wami", "llvm"]
COMPILERS: tuple[Compiler, ...] = ("wami", "llvm")


@dataclass(frozen=True)
class Pipeline:
    compiler: Compiler
    binaryen_opt_flags: tuple[str, ...] = ()
    llvm_opt_flags: tuple[str, ...] = ()
    wami_preprocess: bool = False
    skip_build: bool = False


@dataclass
class _Outputs:
    """Names the files of one compilation after the output base."""

    base: Path
    _intermediates: dict[Path, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if not self.base.name:
            raise ConfigError(f"output base has no file name: {self.base}")

    def _path(self, suffix: str) -> Path:
        return self.base.with_name(self.base.name + suffix)

    def intermediate(self, suffix: str, description: str) -> Path:
        path = self._path(suffix)
        self._intermediates[path] = description
        return path

    def remove_intermediates(self) -> None:
        for path in self._intermediates:
            path.unlink()
        self._intermediates.clear()

    def described_intermediates(self) -> list[tuple[Path, str]]:
        return list(self._intermediates.items())

    @property
    def wasm(self) -> Path:
        return self._path(".wasm")


def build_project(env: ProjectEnv) -> None:
    logger.info("Building the project...")
    run(
        ["cmake", "--build", env.build_dir],
        step_name="cmake --build",
        output=Output.INHERIT,
    )


def project_passes_command(
    env: ProjectEnv, passes: tuple[str, ...], source: Path, result: Path
) -> list[Arg]:
    return [
        toolchain.project_tool(env, "wasm-opt"),
        f"--pass-pipeline={pipelines.builtin_module(passes)}",
        source,
        "-o",
        result,
    ]


def emit_object_command(env: ProjectEnv, wasmstack_mlir: Path, obj: Path) -> list[Arg]:
    return [
        toolchain.project_tool(env, "wasm-emit"),
        wasmstack_mlir,
        "--mlir-to-wasm",
        "--relocatable",
        "-o",
        obj,
    ]


def _run_project_passes(
    env: ProjectEnv, passes: tuple[str, ...], source: Path, result: Path
) -> None:
    run(
        project_passes_command(env, passes, source, result),
        step_name="wasm-opt (MLIR passes)",
    )


def _link_with_libc(
    env: ProjectEnv, obj: Path, wasm: Path, *, extra_exports: tuple[str, ...] = ()
) -> None:
    wasi_sdk = env.require_wasi_sdk()
    wasm_ld = toolchain.wasm_ld(env)
    logger.info("Linking %s with libc using %s...", obj, wasm_ld)
    exports = ("main", "malloc", "free", "__heap_end", *extra_exports)
    run(
        [
            wasm_ld,
            "--no-entry",
            "--allow-undefined",
            "--export-memory",
            f"--max-memory={_MAX_LINEAR_MEMORY_BYTES}",
            *(f"--export={name}" for name in exports),
            "-L",
            wasi_sdk / "share" / "wasi-sysroot" / "lib" / "wasm32-wasi",
            "-lc",
            "-O3",
            "--lto-CGO3",
            "--lto-O3",
            "-o",
            wasm,
            obj,
        ],
        step_name="wasm-ld",
    )


def _wasm2wat(wasm: Path, wat: Path) -> None:
    run(["wasm2wat", wasm, "-o", wat], step_name="wasm2wat")


def _compile_wami(
    env: ProjectEnv, input_mlir: Path, outputs: _Outputs, pipeline: Pipeline
) -> Path:
    del pipeline
    wasmstack_mlir = outputs.intermediate("-wasmstack-1.mlir", "WasmStack MLIR")
    obj = outputs.intermediate("-2.o", "Relocatable object file")
    obj_wat = outputs.intermediate("-obj-3.wat", "Object file in WAT format")
    linked_wasm = outputs.intermediate(
        "-nobinaryen-4.wasm", "Linked WebAssembly before Binaryen"
    )
    linked_wat = outputs.intermediate(
        "-nobinaryen-5.wat", "Linked WebAssembly in WAT format"
    )

    logger.info("Converting %s to WasmStack...", input_mlir)
    _run_project_passes(env, pipelines.WAMI_TO_WASMSTACK, input_mlir, wasmstack_mlir)

    logger.info("Emitting relocatable object from %s...", wasmstack_mlir)
    run(emit_object_command(env, wasmstack_mlir, obj), step_name="wasm-emit")
    _wasm2wat(obj, obj_wat)
    _link_with_libc(env, obj, linked_wasm)
    _wasm2wat(linked_wasm, linked_wat)
    return linked_wasm


def _compile_llvm(
    env: ProjectEnv, input_mlir: Path, outputs: _Outputs, pipeline: Pipeline
) -> Path:
    preprocessed = outputs.intermediate(
        "-preprocessed-0.mlir", "Preprocessed MLIR after affine lowering"
    )
    llvm_mlir = outputs.intermediate("-llvm-1.mlir", "LLVM dialect MLIR")
    ll = outputs.intermediate("-2.ll", "LLVM IR")
    opt_ll = outputs.intermediate("-opt-2b.ll", "LLVM IR after opt -O3")
    obj = outputs.intermediate("-3.o", "Object file")
    obj_wat = outputs.intermediate("-obj-4.wat", "Object file in WAT format")
    linked_wasm = outputs.intermediate(
        "-nobinaryen-5.wasm", "Linked WebAssembly before Binaryen"
    )

    logger.info(
        "Preprocessing %s (%s)...",
        input_mlir,
        "full WAMI optimizations" if pipeline.wami_preprocess else "minimal lowering",
    )
    # The project's wasm-opt is used instead of mlir-opt because custom
    # passes (e.g. the affine-scalrep workaround) are registered there.
    _run_project_passes(
        env,
        pipelines.WAMI_PREPROCESS
        if pipeline.wami_preprocess
        else pipelines.LLVM_PREPROCESS,
        input_mlir,
        preprocessed,
    )

    logger.info("Converting %s to LLVM dialect...", preprocessed)
    run(
        [
            toolchain.llvm_tool(env, "mlir-opt"),
            preprocessed,
            f"--pass-pipeline={pipelines.builtin_module(pipelines.SCF_TO_LLVM_DIALECT)}",
            "-o",
            llvm_mlir,
        ],
        step_name="mlir-opt",
    )

    logger.info("Translating %s to LLVM IR...", llvm_mlir)
    run(
        [
            toolchain.llvm_tool(env, "mlir-translate"),
            llvm_mlir,
            "--mlir-to-llvmir",
            "-o",
            ll,
        ],
        step_name="mlir-translate",
    )

    logger.info("Running LLVM middle-end optimizations on %s...", ll)
    run(
        [
            toolchain.llvm_tool(env, "opt"),
            "-mtriple=wasm32-wasi",
            "-O3",
            "-S",
            ll,
            "-o",
            opt_ll,
        ],
        step_name="opt",
    )

    logger.info("Lowering %s to an object file...", opt_ll)
    run(
        [
            toolchain.llvm_tool(env, "llc"),
            *pipeline.llvm_opt_flags,
            "-filetype=obj",
            "-mtriple=wasm32-wasi",
            opt_ll,
            "-o",
            obj,
        ],
        step_name="llc",
    )
    _wasm2wat(obj, obj_wat)
    _link_with_libc(env, obj, linked_wasm, extra_exports=("__data_base",))
    return linked_wasm


_BACKENDS = {"wami": _compile_wami, "llvm": _compile_llvm}


def compile_mlir(
    env: ProjectEnv,
    input_mlir: Path,
    output_base: Path,
    pipeline: Pipeline,
    *,
    clean: bool = False,
) -> Path:
    """Compile ``input_mlir`` and return ``<output_base>.wasm``."""
    env.require_wasi_sdk()
    outputs = _Outputs(output_base)

    if pipeline.skip_build:
        logger.info("Skipping project build (--skip-build).")
    else:
        build_project(env)

    linked_wasm = _BACKENDS[pipeline.compiler](env, input_mlir, outputs, pipeline)

    if pipeline.binaryen_opt_flags:
        logger.info("Optimizing the WebAssembly output with Binaryen...")
        run(
            [
                toolchain.binaryen_wasm_opt(env),
                linked_wasm,
                *pipeline.binaryen_opt_flags,
                "-o",
                outputs.wasm,
            ],
            step_name="wasm-opt (Binaryen)",
        )
    else:
        logger.info("Skipping Binaryen optimization.")
        shutil.copy(linked_wasm, outputs.wasm)

    if clean:
        logger.info("Cleaning up intermediate files...")
        outputs.remove_intermediates()

    logger.info("Produced files:")
    for path, description in outputs.described_intermediates():
        logger.info("  - %s (%s)", path, description)
    logger.info("  - %s (Final WebAssembly output)", outputs.wasm)
    return outputs.wasm
