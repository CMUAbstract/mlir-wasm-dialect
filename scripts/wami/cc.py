"""``wami cc``: C -> WASI command module through the LLVM or the ClangIR frontend."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import pipelines, toolchain
from .compile import emit_object_command, project_passes_command
from .env import ProjectEnv
from .errors import ConfigError, ToolError, WamiError
from .runner import Arg, Captured, run_captured

logger = logging.getLogger(__name__)

Frontend = Literal["llvm", "cir"]
FRONTENDS: tuple[Frontend, ...] = ("llvm", "cir")

WASI_TRIPLE = "wasm32-wasip1"
_COMPILER_RT_TARGET_DIR = "wasip1"

# wasm-ld defaults to 64 KiB, which ordinary recursive C overflows.
STACK_SIZE_BYTES = 8 * 1024 * 1024
# wasm-ld puts the stack above the data by default, where an overflow silently
# overwrites globals; below the data it runs off the start of memory and traps.
STACK_PLACEMENT_FLAG = "--stack-first"

DEFAULT_CFLAGS: tuple[str, ...] = ("-O0",)
DEFAULT_STAGE_TIMEOUT_SECONDS = 120.0

LINK_STAGE = "wasm-ld"


@dataclass(frozen=True)
class CcOptions:
    sources: tuple[Path, ...]
    output: Path
    frontend: Frontend
    cflags: tuple[str, ...] = DEFAULT_CFLAGS
    libraries: tuple[str, ...] = ()
    stage_timeout: float = DEFAULT_STAGE_TIMEOUT_SECONDS


@dataclass(frozen=True)
class Stage:
    """One tool invocation of a compilation, successful or not."""

    name: str
    outcome: Captured


@dataclass(frozen=True)
class Compilation:
    stages: tuple[Stage, ...]
    module: Path | None

    @property
    def failed_stage(self) -> Stage | None:
        return next(
            (stage for stage in self.stages if not stage.outcome.succeeded), None
        )

    @property
    def seconds(self) -> float:
        return sum(stage.outcome.seconds for stage in self.stages)


@dataclass(frozen=True)
class _Sysroot:
    wasi_sdk: Path

    @property
    def root(self) -> Path:
        return self.wasi_sdk / "share" / "wasi-sysroot"

    @property
    def lib_dir(self) -> Path:
        return self.root / "lib" / WASI_TRIPLE

    @property
    def crt1_command(self) -> Path:
        return self.lib_dir / "crt1-command.o"

    @property
    def compiler_rt_builtins(self) -> Path:
        pattern = (
            f"lib/clang/*/lib/{_COMPILER_RT_TARGET_DIR}/libclang_rt.builtins-wasm32.a"
        )
        found = sorted(self.wasi_sdk.glob(pattern))
        if not found:
            raise ConfigError(
                f"compiler-rt builtins not found: {self.wasi_sdk}/{pattern}"
            )
        return found[-1]


class _StageFailed(Exception):
    pass


class _Stages:
    """Runs the tools of one compilation, stopping at the first that fails."""

    def __init__(self, timeout: float) -> None:
        self._timeout = timeout
        self._completed: list[Stage] = []

    def run(self, name: str, cmd: Sequence[Arg]) -> None:
        outcome = run_captured(cmd, step_name=name, timeout=self._timeout)
        self._completed.append(Stage(name, outcome))
        if not outcome.succeeded:
            raise _StageFailed

    def compilation(self, module: Path | None) -> Compilation:
        return Compilation(stages=tuple(self._completed), module=module)


def _target_flags(sysroot: _Sysroot) -> tuple[Arg, ...]:
    return (f"--target={WASI_TRIPLE}", f"--sysroot={sysroot.root}")


def _intermediate(opts: CcOptions, source: Path, suffix: str) -> Path:
    return opts.output.with_name(f"{opts.output.stem}.{source.stem}{suffix}")


def _object_via_llvm(
    env: ProjectEnv, opts: CcOptions, sysroot: _Sysroot, source: Path, stages: _Stages
) -> Path:
    obj = _intermediate(opts, source, ".o")
    stages.run(
        "clang",
        [
            toolchain.wasi_sdk_tool(env, "clang"),
            *_target_flags(sysroot),
            *opts.cflags,
            "-c",
            source,
            "-o",
            obj,
        ],
    )
    return obj


def _object_via_cir(
    env: ProjectEnv, opts: CcOptions, sysroot: _Sysroot, source: Path, stages: _Stages
) -> Path:
    cir = _intermediate(opts, source, ".cir")
    wasmstack = _intermediate(opts, source, ".wasmstack.mlir")
    obj = _intermediate(opts, source, ".o")
    stages.run(
        "clang-cir",
        [
            toolchain.cir_clang(env),
            *_target_flags(sysroot),
            *opts.cflags,
            "-fclangir",
            "-emit-cir",
            source,
            "-o",
            cir,
        ],
    )
    stages.run(
        "wasm-opt",
        project_passes_command(env, pipelines.CIR_TO_WASMSTACK, cir, wasmstack),
    )
    stages.run("wasm-emit", emit_object_command(env, wasmstack, obj))
    return obj


_ObjectBuilder = Callable[[ProjectEnv, CcOptions, _Sysroot, Path, _Stages], Path]
_OBJECT_BUILDERS: dict[Frontend, _ObjectBuilder] = {
    "llvm": _object_via_llvm,
    "cir": _object_via_cir,
}

COMPILE_STAGES: dict[Frontend, tuple[str, ...]] = {
    "llvm": ("clang",),
    "cir": ("clang-cir", "wasm-opt", "wasm-emit"),
}


def _link_command(
    wasm_ld: Path, sysroot: _Sysroot, objects: Sequence[Path], opts: CcOptions
) -> list[Arg]:
    """The link line of clang's WASI driver, plus a usable and guarded stack."""
    return [
        wasm_ld,
        "-m",
        "wasm32",
        "-L",
        sysroot.lib_dir,
        sysroot.crt1_command,
        *objects,
        *(f"-l{library}" for library in opts.libraries),
        "-lc",
        sysroot.compiler_rt_builtins,
        STACK_PLACEMENT_FLAG,
        "-z",
        f"stack-size={STACK_SIZE_BYTES}",
        "-o",
        opts.output,
    ]


def compile_c(env: ProjectEnv, opts: CcOptions) -> Compilation:
    """Compile and link ``opts.sources``; a failing tool is reported, not raised."""
    sysroot = _Sysroot(env.require_wasi_sdk())
    if not opts.sources:
        raise ConfigError("no C source files given")
    stems = [source.stem for source in opts.sources]
    if len(set(stems)) != len(stems):
        raise ConfigError(f"source files must have distinct names: {sorted(stems)}")

    build_object = _OBJECT_BUILDERS[opts.frontend]
    stages = _Stages(opts.stage_timeout)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        objects = [
            build_object(env, opts, sysroot, source, stages) for source in opts.sources
        ]
        stages.run(
            LINK_STAGE,
            _link_command(toolchain.sysroot_wasm_ld(env), sysroot, objects, opts),
        )
    except _StageFailed:
        return stages.compilation(module=None)
    return stages.compilation(module=opts.output)


def compile_c_or_raise(env: ProjectEnv, opts: CcOptions) -> Path:
    """Compile for an interactive caller: log each stage, raise on the first failure."""
    compilation = compile_c(env, opts)
    for stage in compilation.stages:
        outcome = stage.outcome
        verdict = (
            "ok"
            if outcome.succeeded
            else "timed out"
            if outcome.timed_out
            else "FAILED"
        )
        logger.info("%-10s %7.2fs  %s", stage.name, outcome.seconds, verdict)
    failed = compilation.failed_stage
    if failed is not None:
        logger.error("%s", failed.outcome.stderr.rstrip())
        if failed.outcome.returncode is None:
            raise WamiError(f"{failed.name} timed out after {opts.stage_timeout:g}s")
        raise ToolError(failed.name, failed.outcome.returncode)
    assert compilation.module is not None
    logger.info("Produced %s", compilation.module)
    return compilation.module
