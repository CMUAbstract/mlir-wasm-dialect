"""Click-based CLI for the wami package."""

from __future__ import annotations

import re
import shlex
import signal
import sys
from pathlib import Path
from typing import Any, cast

import click

from . import torture as torture_suite
from .aot import compile_aot
from .cc import (
    DEFAULT_CFLAGS,
    DEFAULT_STAGE_TIMEOUT_SECONDS,
    FRONTENDS,
    CcOptions,
    Frontend,
    compile_c_or_raise,
)
from .compile import COMPILERS, Compiler, Pipeline, compile_mlir
from .coro import CORO_MODES, CoroMode, CoroRunOptions, coro_run
from .devices import DEVICES, Execution
from .env import ProjectEnv
from .errors import ConfigError, ToolError, ToolNotFoundError, WamiError
from .log import setup_logging
from .reproduce import ALL_STEPS, STEPS, ReproduceOptions, reproduce
from .run import RunOptions, run_mlir

# Above the exit codes of the executors that `wami run` passes through.
_EXIT_CODES: list[tuple[type[Exception], int]] = [
    (ConfigError, 64),
    (ToolNotFoundError, 69),
    (ToolError, 70),
    (WamiError, 71),
    (OSError, 74),
]
_SIGTERM_EXIT_CODE = 128 + signal.SIGTERM


class WamiGroup(click.Group):
    """Reports expected failures as one line and an exit code, not a traceback."""

    def invoke(self, ctx: click.Context) -> None:
        try:
            super().invoke(ctx)
        except (WamiError, OSError) as exc:
            code = next(code for kind, code in _EXIT_CODES if isinstance(exc, kind))
            click.secho(f"Error: {exc}", fg="red", err=True)
            ctx.exit(code)


class _ShellWords(click.ParamType):
    """Flags for another tool in one string, e.g. ``"-O3 -mattr=+simd128"``."""

    name = "flags"

    def convert(self, value: str, param, ctx) -> tuple[str, ...]:
        try:
            return tuple(shlex.split(value))
        except ValueError as exc:
            self.fail(str(exc), param, ctx)


class _Regex(click.ParamType):
    name = "regex"

    def convert(self, value: str, param, ctx) -> re.Pattern[str]:
        try:
            return re.compile(value)
        except re.error as exc:
            self.fail(str(exc), param, ctx)


_existing_file = click.Path(exists=True, dir_okay=False, path_type=Path)
_existing_dir = click.Path(exists=True, file_okay=False, path_type=Path)

_frontend_option = click.option(
    "--frontend",
    type=click.Choice(FRONTENDS),
    required=True,
    help="llvm: WASI SDK clang and the LLVM backend. "
    "cir: ClangIR (clang from WAMI_CIR_CLANG, LLVM_BIN_DIR or the LLVM "
    "behind MLIR_DIR) and the WAMI backend.",
)


def _add_options(*options):
    """Compose several click option decorators into one (applied in order)."""

    def decorator(fn):
        for option in reversed(options):
            fn = option(fn)
        return fn

    return decorator


def _pipeline_options(*, default_compiler: Compiler | None):
    compiler_presence: dict[str, Any] = (
        {"required": True}
        if default_compiler is None
        else {"default": default_compiler, "show_default": True}
    )
    return _add_options(
        click.option(
            "--compiler",
            type=click.Choice(COMPILERS),
            help="Backend that lowers MLIR to WebAssembly.",
            **compiler_presence,
        ),
        click.option(
            "--binaryen-opt-flags",
            type=_ShellWords(),
            default="",
            help="Flags for Binaryen's wasm-opt, e.g. -O3. Empty skips Binaryen.",
        ),
        click.option(
            "--llvm-opt-flags",
            type=_ShellWords(),
            default="",
            help="Flags for llc (only with --compiler=llvm).",
        ),
        click.option(
            "--wami-preprocess",
            is_flag=True,
            help="Run the WAMI preprocessing passes (accumulator promotion, "
            "unrolling, reassociation) before the LLVM backend "
            "(only with --compiler=llvm).",
        ),
        click.option(
            "--skip-build", is_flag=True, help="Do not rebuild the project first."
        ),
    )


def _pipeline(
    compiler: str,
    binaryen_opt_flags: tuple[str, ...],
    llvm_opt_flags: tuple[str, ...],
    wami_preprocess: bool,
    skip_build: bool,
) -> Pipeline:
    return Pipeline(
        compiler=cast(Compiler, compiler),
        binaryen_opt_flags=binaryen_opt_flags,
        llvm_opt_flags=llvm_opt_flags,
        wami_preprocess=wami_preprocess,
        skip_build=skip_build,
    )


def _exit_on_sigterm(signum, frame) -> None:
    del signum, frame
    # Unwinds the stack so temporary directories are removed.
    sys.exit(_SIGTERM_EXIT_CODE)


@click.group(cls=WamiGroup, context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--log-level",
    type=click.Choice(
        ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], case_sensitive=False
    ),
    default="INFO",
    help="Set logging level.",
)
@click.pass_context
def main(ctx: click.Context, log_level: str) -> None:
    """wami -- compile, run and benchmark MLIR programs as WebAssembly."""
    setup_logging(log_level)
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    ctx.obj = ProjectEnv.from_environ()


@main.command("compile")
@click.option(
    "-i",
    "--input",
    "input_mlir",
    type=_existing_file,
    required=True,
    help="Input MLIR file.",
)
@click.option(
    "-o",
    "--output",
    "output_base",
    type=click.Path(path_type=Path),
    required=True,
    help="Output base name; the module is written to <base>.wasm.",
)
@_pipeline_options(default_compiler=None)
@click.option("--clean", is_flag=True, help="Remove intermediate files afterwards.")
@click.pass_obj
def compile_cmd(
    env: ProjectEnv, input_mlir: Path, output_base: Path, clean: bool, **pipeline
) -> None:
    """Compile an MLIR file to a WebAssembly module."""
    compile_mlir(env, input_mlir, output_base, _pipeline(**pipeline), clean=clean)


@main.command("compile-aot")
@click.option(
    "-i",
    "--input",
    "wasm",
    type=_existing_file,
    required=True,
    help="Input WebAssembly module.",
)
@click.option(
    "-o",
    "--output",
    "aot",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output AOT module.",
)
@click.argument("wamrc_flags", nargs=-1, type=click.UNPROCESSED)
def compile_aot_cmd(wasm: Path, aot: Path, wamrc_flags: tuple[str, ...]) -> None:
    """Compile a WebAssembly module to a WAMR AOT module.

    Runs wamrc in Docker. Flags after `--` are passed to wamrc, e.g.

        wami compile-aot -i in.wasm -o out.aot -- --opt-level=3 --target=thumbv7em
    """
    compile_aot(wasm, aot, wamrc_flags)


@main.command("run")
@click.argument("mlir_file", type=_existing_file)
@click.option(
    "--device",
    type=click.Choice(list(DEVICES)),
    default="mcu",
    show_default=True,
    help="Where to execute the compiled module.",
)
@_pipeline_options(default_compiler="wami")
@click.option(
    "--use-aot",
    type=click.BOOL,
    default=False,
    show_default=True,
    help="Execute ahead-of-time compiled code instead of interpreting.",
)
@click.option("--iterations", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--warmup", type=click.IntRange(min=0), default=0, show_default=True)
@click.option("--silent", is_flag=True, help="Discard the executor's output.")
@click.argument("wamrc_flags", nargs=-1, type=click.UNPROCESSED)
@click.pass_context
def run_cmd(
    ctx: click.Context,
    mlir_file: Path,
    device: str,
    use_aot: bool,
    iterations: int,
    warmup: int,
    silent: bool,
    wamrc_flags: tuple[str, ...],
    **pipeline,
) -> None:
    """Compile MLIR_FILE and execute it on a device.

    Flags after `--` are passed to wamrc when the device uses WAMR AOT
    (mcu, local_wamr) and --use-aot=true. Exits with the executor's exit code.
    """
    exit_code = run_mlir(
        ctx.obj,
        RunOptions(
            input_mlir=mlir_file,
            device=device,
            pipeline=_pipeline(**pipeline),
            execution=Execution(
                use_aot=use_aot,
                iterations=iterations,
                warmup=warmup,
                silent=silent,
                skip_build=pipeline["skip_build"],
            ),
            wamrc_flags=wamrc_flags,
        ),
    )
    ctx.exit(exit_code)


@main.command("coro-run")
@click.option(
    "--mode",
    type=click.Choice(CORO_MODES),
    required=True,
    help="wami: WAMI -> wasmstack -> wasm-emit. llvm: LLVM coroutine backend.",
)
@click.option(
    "--input",
    "input_mlir",
    type=_existing_file,
    required=True,
    help="Coroutine MLIR program.",
)
@click.option("--expect-i32", type=int, help="Fail unless the program returns this.")
@click.option("--invoke", default="main", show_default=True, help="Entry point.")
@click.option("--quiet", is_flag=True, help="Suppress the program's output.")
@click.option("--keep-tmp", is_flag=True, help="Keep intermediate artifacts.")
@click.option(
    "--tmp-root",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory to create the working directory in.",
)
@click.pass_context
def coro_run_cmd(
    ctx: click.Context,
    mode: str,
    input_mlir: Path,
    expect_i32: int | None,
    invoke: str,
    quiet: bool,
    keep_tmp: bool,
    tmp_root: Path | None,
) -> None:
    """Build a coroutine MLIR program and run it on Wizard.

    Needs WIZARD_ENGINE_DIR or WIZARD_WIZENG_BIN. LLVM tools for --mode llvm
    are taken from LLVM_BIN_DIR, the LLVM install behind MLIR_DIR, or PATH.
    """
    exit_code = coro_run(
        ctx.obj,
        CoroRunOptions(
            input_mlir=input_mlir,
            mode=cast(CoroMode, mode),
            invoke=invoke,
            expect_i32=expect_i32,
            quiet=quiet,
            keep_tmp=keep_tmp,
            tmp_root=tmp_root,
        ),
    )
    ctx.exit(exit_code)


@main.command("reproduce")
@click.argument("steps", nargs=-1, type=click.Choice([ALL_STEPS, *STEPS]))
@click.option("--size", default="small", show_default=True)
@click.option(
    "--device",
    type=click.Choice(list(DEVICES)),
    default="local_wasmtime",
    show_default=True,
)
@click.option("--iterations", type=click.IntRange(min=1), default=10, show_default=True)
@click.option("--warmup", type=click.IntRange(min=0), default=3, show_default=True)
@click.option("--jobs", type=click.IntRange(min=1), default=1, show_default=True)
@click.option(
    "--benchmark-filter",
    type=_Regex(),
    default=".",
    show_default=True,
    help="Regex over benchmark names.",
)
@click.option(
    "--results-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Where logs and charts are written. [default: <repo>/results]",
)
@click.pass_obj
def reproduce_cmd(
    env: ProjectEnv,
    steps: tuple[str, ...],
    size: str,
    device: str,
    iterations: int,
    warmup: int,
    jobs: int,
    benchmark_filter: re.Pattern[str],
    results_dir: Path | None,
) -> None:
    """Run the paper experiments. STEPS default to `all`.

    \b
      build            Build WAMI tools and the wasmtime executor
      correctness      Differential test of polybench/small (WAMI vs LLVM)
      perf             Measure polybench execution time (WAMI vs LLVM)
      plot             Plot the measurements of the last perf run
      stack-switching  Run stack-switching and coroutine lit tests on Wizard
      all              Everything above, in this order

    Needs MLIR_DIR and WASI_SDK_PATH, and WIZARD_ENGINE_DIR for
    stack-switching.
    """
    reproduce(
        env,
        steps or (ALL_STEPS,),
        ReproduceOptions(
            results_dir=(results_dir or env.project_dir / "results").resolve(),
            size=size,
            device=device,
            iterations=iterations,
            warmup=warmup,
            jobs=jobs,
            benchmark_filter=benchmark_filter,
        ),
    )


@main.command("cc")
@click.argument("sources", nargs=-1, required=True, type=_existing_file)
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output WASI command module; intermediates are written next to it.",
)
@_frontend_option
@click.option(
    "--cflags",
    type=_ShellWords(),
    default=shlex.join(DEFAULT_CFLAGS),
    show_default=True,
    help="Flags for the compiler frontend.",
)
@click.option(
    "-l",
    "--library",
    "libraries",
    multiple=True,
    help="Sysroot library to link before libc, e.g. -l wasi-emulated-signal.",
)
@click.option(
    "--stage-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_STAGE_TIMEOUT_SECONDS,
    show_default=True,
    help="Seconds each tool may run.",
)
@click.pass_obj
def cc_cmd(
    env: ProjectEnv,
    sources: tuple[Path, ...],
    output: Path,
    frontend: str,
    cflags: tuple[str, ...],
    libraries: tuple[str, ...],
    stage_timeout: float,
) -> None:
    """Compile C SOURCES to a WASI command module.

    Needs WASI_SDK_PATH for the sysroot, libc, compiler-rt and wasm-ld.
    """
    compile_c_or_raise(
        env,
        CcOptions(
            sources=sources,
            output=output,
            frontend=cast(Frontend, frontend),
            cflags=cflags,
            libraries=libraries,
            stage_timeout=stage_timeout,
        ),
    )


@main.command("torture")
@click.argument("suite_dir", type=_existing_dir)
@_frontend_option
@click.option("-j", "--jobs", type=click.IntRange(min=1), default=1, show_default=True)
@click.option(
    "--filter",
    "filters",
    multiple=True,
    help="Glob over test names such as 2000*, ieee/* or builtins/str*. Repeatable.",
)
@click.option(
    "--only-from",
    type=_existing_file,
    help="Rerun only the tests that did not pass in this earlier report.",
)
@click.option(
    "--baseline",
    type=_existing_file,
    help="Report whose passing tests are expected to pass; regressions are "
    "listed and counted in the exit code.",
)
@click.option(
    "--report",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where the JSON report goes. [default: <repo>/results/torture/<frontend>.json]",
)
@click.option(
    "--cflags",
    type=_ShellWords(),
    default=shlex.join(torture_suite.PLATFORM_CFLAGS),
    show_default=True,
    help="Compiler flags for every test, after -O0 -w and before the test's own.",
)
@click.option(
    "--libraries",
    type=_ShellWords(),
    default=shlex.join(torture_suite.PLATFORM_LIBRARIES),
    show_default=True,
    help="Sysroot libraries every test is linked with, before libc.",
)
@click.option(
    "--timeout",
    "run_timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=torture_suite.DEFAULT_RUN_TIMEOUT_SECONDS,
    show_default=True,
    help="Seconds a test may run (scaled by dg-timeout-factor).",
)
@click.option(
    "--compile-timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=DEFAULT_STAGE_TIMEOUT_SECONDS,
    show_default=True,
    help="Seconds each compiler or linker invocation may run.",
)
@click.option(
    "--work-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Keep every test's intermediates and module here instead of discarding them.",
)
@click.pass_context
def torture_cmd(
    ctx: click.Context,
    suite_dir: Path,
    frontend: str,
    jobs: int,
    filters: tuple[str, ...],
    only_from: Path | None,
    baseline: Path | None,
    report: Path | None,
    cflags: tuple[str, ...],
    libraries: tuple[str, ...],
    run_timeout: float,
    compile_timeout: float,
    work_dir: Path | None,
) -> None:
    """Run GCC's gcc.c-torture/execute tests in SUITE_DIR as WASI programs.

    Each test is compiled at -O0 through `wami cc` and run under
    toolchain/wasi-executor. Writes a JSON report and a summary grouped by
    failing stage and diagnostic. Exits with 1 if a test that passes in
    --baseline no longer passes.
    """
    env: ProjectEnv = ctx.obj
    regressions = torture_suite.torture(
        env,
        torture_suite.TortureOptions(
            suite_dir=suite_dir,
            frontend=cast(Frontend, frontend),
            report=report or env.results_dir / "torture" / f"{frontend}.json",
            jobs=jobs,
            filters=filters,
            only_from=only_from,
            baseline=baseline,
            cflags=cflags,
            libraries=libraries,
            run_timeout=run_timeout,
            compile_timeout=compile_timeout,
            work_dir=work_dir,
        ),
    )
    ctx.exit(1 if regressions else 0)
