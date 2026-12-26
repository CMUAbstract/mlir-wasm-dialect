"""Unit tests for command-line parsing: every spelling the callers emit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from click.testing import CliRunner
from wami import cli, torture
from wami.cc import CcOptions
from wami.compile import Pipeline
from wami.devices import Execution
from wami.errors import ConfigError, ToolNotFoundError
from wami.run import RunOptions
from wami.torture import TortureOptions

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class Compilation:
    input_mlir: Path
    output_base: Path
    pipeline: Pipeline
    clean: bool


@pytest.fixture
def mlir(tmp_path: Path) -> Path:
    path = tmp_path / "prog.mlir"
    path.write_text("")
    return path


@pytest.fixture
def compiled(monkeypatch) -> list[Compilation]:
    calls: list[Compilation] = []

    def fake_compile_mlir(env, input_mlir, output_base, pipeline, *, clean):
        calls.append(Compilation(input_mlir, output_base, pipeline, clean))

    monkeypatch.setattr(cli, "compile_mlir", fake_compile_mlir)
    return calls


@pytest.fixture
def executed(monkeypatch) -> list[RunOptions]:
    calls: list[RunOptions] = []

    def fake_run_mlir(env, opts: RunOptions) -> int:
        calls.append(opts)
        return 0

    monkeypatch.setattr(cli, "run_mlir", fake_run_mlir)
    return calls


def invoke(*args: str | Path):
    return CliRunner().invoke(cli.main, [str(arg) for arg in args])


class TestCompile:
    def test_validate_small_correctness_spelling(self, mlir, compiled):
        result = invoke(
            "compile", "-i", mlir, "-o", "out/prog-llvm", "--compiler=llvm",
            "--binaryen-opt-flags=-O2", "--llvm-opt-flags=-O3",
        )  # fmt: skip

        assert result.exit_code == 0, result.output
        assert compiled == [
            Compilation(
                input_mlir=mlir,
                output_base=Path("out/prog-llvm"),
                pipeline=Pipeline(
                    compiler="llvm",
                    binaryen_opt_flags=("-O2",),
                    llvm_opt_flags=("-O3",),
                ),
                clean=False,
            )
        ]

    def test_flag_strings_are_split_into_words(self, mlir, compiled):
        invoke(
            "compile", "-i", mlir, "-o", "o", "--compiler", "llvm",
            "--llvm-opt-flags", "-O2 -mattr=+simd128",
        )  # fmt: skip

        assert compiled[0].pipeline.llvm_opt_flags == ("-O2", "-mattr=+simd128")

    def test_empty_flag_values_mean_no_flags(self, mlir, compiled):
        invoke(
            "compile", "-i", mlir, "-o", "o", "--compiler=wami",
            "--binaryen-opt-flags=", "--llvm-opt-flags=",
        )  # fmt: skip

        assert compiled[0].pipeline == Pipeline(compiler="wami")

    def test_boolean_flags(self, mlir, compiled):
        invoke(
            "compile", "-i", mlir, "-o", "o", "--compiler=llvm",
            "--clean", "--skip-build", "--wami-preprocess",
        )  # fmt: skip

        assert compiled[0].clean
        assert compiled[0].pipeline.skip_build
        assert compiled[0].pipeline.wami_preprocess

    @pytest.mark.parametrize(
        "args",
        [
            ["-o", "o", "--compiler=wami"],
            ["-i", "{mlir}", "--compiler=wami"],
            ["-i", "{mlir}", "-o", "o"],
            ["-i", "{mlir}", "-o", "o", "--compiler=gcc"],
            ["-i", "missing.mlir", "-o", "o", "--compiler=wami"],
            ["-i", "{mlir}", "-o", "o", "--compiler=wami", "--no-such-flag"],
            ["-i", "{mlir}", "-o", "o", "--compiler=wami", "--llvm-opt-flags='"],
        ],
    )
    def test_usage_errors(self, mlir, compiled, args):
        result = invoke("compile", *(arg.format(mlir=mlir) for arg in args))

        assert result.exit_code == 2
        assert compiled == []


class TestRun:
    def test_defaults_match_the_mcu_interpreter_setup(self, mlir, executed):
        result = invoke("run", mlir)

        assert result.exit_code == 0, result.output
        assert executed == [
            RunOptions(
                input_mlir=mlir, device="mcu", pipeline=Pipeline(compiler="wami")
            )
        ]

    def test_gencmds_wasmtime_spelling(self, mlir, executed):
        invoke(
            "run", "--device=local_wasmtime", mlir, "--compiler=llvm",
            "--llvm-opt-flags=-O3", "--binaryen-opt-flags=-O4", "--use-aot=true",
            "--iterations=10", "--warmup=3", "--skip-build", "--wami-preprocess",
        )  # fmt: skip

        assert executed == [
            RunOptions(
                input_mlir=mlir,
                device="local_wasmtime",
                pipeline=Pipeline(
                    compiler="llvm",
                    binaryen_opt_flags=("-O4",),
                    llvm_opt_flags=("-O3",),
                    wami_preprocess=True,
                    skip_build=True,
                ),
                execution=Execution(
                    use_aot=True, iterations=10, warmup=3, skip_build=True
                ),
            )
        ]

    def test_gencmds_mcu_aot_spelling(self, mlir, executed):
        invoke(
            "run", "--device=mcu", mlir, "--compiler=wami",
            "--binaryen-opt-flags=-O2", "--use-aot=true", "--silent",
            "--", "--opt-level=3", "--target=thumbv7em", "--target-abi=eabihf",
            "--cpu=cortex-m4",
        )  # fmt: skip

        assert executed[0].execution == Execution(use_aot=True, silent=True)
        assert executed[0].wamrc_flags == (
            "--opt-level=3",
            "--target=thumbv7em",
            "--target-abi=eabihf",
            "--cpu=cortex-m4",
        )

    def test_use_aot_false(self, mlir, executed):
        invoke("run", mlir, "--use-aot=false")

        assert not executed[0].execution.use_aot

    @pytest.mark.parametrize(
        "args",
        [
            ["{mlir}", "--device=local"],
            ["{mlir}", "--compiler=gcc"],
            ["{mlir}", "--use-aot=maybe"],
            ["{mlir}", "--iterations=0"],
            ["{mlir}", "--warmup=-1"],
            ["{mlir}", "--no-such-flag"],
            ["missing.mlir"],
        ],
    )
    def test_usage_errors(self, mlir, executed, args):
        result = invoke("run", *(arg.format(mlir=mlir) for arg in args))

        assert result.exit_code == 2
        assert executed == []

    def test_exits_with_the_executor_exit_code(self, mlir, monkeypatch):
        monkeypatch.setattr(cli, "run_mlir", lambda env, opts: 3)

        assert invoke("run", mlir).exit_code == 3


class TestErrorExitCodes:
    @pytest.mark.parametrize(
        ("error", "exit_code"),
        [
            (ConfigError("WASI_SDK_PATH is not set"), 64),
            (ToolNotFoundError("mlir-opt", "searched PATH"), 69),
            (PermissionError("results is read-only"), 74),
        ],
    )
    def test_expected_failures_are_one_line_and_an_exit_code(
        self, mlir, monkeypatch, error, exit_code
    ):
        def fail(*args, **kwargs):
            raise error

        monkeypatch.setattr(cli, "compile_mlir", fail)

        result = invoke("compile", "-i", mlir, "-o", "o", "--compiler=wami")

        assert result.exit_code == exit_code
        assert result.output == f"Error: {error}\n"


class TestReproduce:
    def test_rejects_unknown_steps_before_running_anything(self):
        result = invoke("reproduce", "build", "benchmark")

        assert result.exit_code == 2
        assert "benchmark" in result.output

    def test_rejects_an_invalid_benchmark_filter(self):
        result = invoke("reproduce", "perf", "--benchmark-filter", "(")

        assert result.exit_code == 2
        assert "--benchmark-filter" in result.output


@pytest.fixture
def c_source(tmp_path: Path) -> Path:
    path = tmp_path / "prog.c"
    path.write_text("")
    return path


@pytest.fixture
def c_compiled(monkeypatch) -> list[CcOptions]:
    calls: list[CcOptions] = []

    def fake_compile_c_or_raise(env, opts: CcOptions) -> Path:
        calls.append(opts)
        return opts.output

    monkeypatch.setattr(cli, "compile_c_or_raise", fake_compile_c_or_raise)
    return calls


class TestCc:
    def test_defaults_compile_unoptimized_without_extra_libraries(
        self, c_source, c_compiled
    ):
        result = invoke("cc", c_source, "-o", "out/prog.wasm", "--frontend=llvm")

        assert result.exit_code == 0, result.output
        assert c_compiled == [
            CcOptions(
                sources=(c_source,),
                output=Path("out/prog.wasm"),
                frontend="llvm",
                cflags=("-O0",),
            )
        ]

    def test_several_sources_flags_and_libraries(self, c_source, c_compiled, tmp_path):
        second = tmp_path / "lib.c"
        second.write_text("")
        invoke(
            "cc", c_source, second, "-o", "p.wasm", "--frontend", "cir",
            "--cflags", "-O0 -w -DX=1", "-l", "setjmp", "-l", "wasi-emulated-mman",
            "--stage-timeout", "5",
        )  # fmt: skip

        assert c_compiled == [
            CcOptions(
                sources=(c_source, second),
                output=Path("p.wasm"),
                frontend="cir",
                cflags=("-O0", "-w", "-DX=1"),
                libraries=("setjmp", "wasi-emulated-mman"),
                stage_timeout=5.0,
            )
        ]

    @pytest.mark.parametrize(
        "args",
        [
            ["-o", "p.wasm", "--frontend=llvm"],
            ["{c}", "--frontend=llvm"],
            ["{c}", "-o", "p.wasm"],
            ["{c}", "-o", "p.wasm", "--frontend=gcc"],
            ["missing.c", "-o", "p.wasm", "--frontend=llvm"],
            ["{c}", "-o", "p.wasm", "--frontend=llvm", "--stage-timeout=0"],
        ],
    )
    def test_usage_errors(self, c_source, c_compiled, args):
        result = invoke("cc", *(arg.format(c=c_source) for arg in args))

        assert result.exit_code == 2
        assert c_compiled == []


@pytest.fixture
def tortured(monkeypatch) -> list[TortureOptions]:
    calls: list[TortureOptions] = []

    def fake_torture(env, opts: TortureOptions) -> int:
        calls.append(opts)
        return 0

    monkeypatch.setattr(torture, "torture", fake_torture)
    return calls


class TestTorture:
    def test_defaults_report_under_results_and_use_the_platform_flags(
        self, tmp_path, tortured
    ):
        result = invoke("torture", tmp_path, "--frontend=llvm")

        assert result.exit_code == 0, result.output
        [opts] = tortured
        assert opts.suite_dir == tmp_path
        assert opts.frontend == "llvm"
        assert opts.report.parts[-3:] == ("results", "torture", "llvm.json")
        assert opts.cflags == torture.PLATFORM_CFLAGS
        assert opts.libraries == torture.PLATFORM_LIBRARIES
        assert (opts.jobs, opts.filters, opts.only_from, opts.baseline) == (
            1,
            (),
            None,
            None,
        )

    def test_every_option(self, tmp_path, tortured):
        earlier = tmp_path / "earlier.json"
        earlier.write_text("{}")
        invoke(
            "torture", tmp_path, "--frontend", "cir", "-j", "3",
            "--filter", "ieee/*", "--filter", "pr9*",
            "--only-from", earlier, "--baseline", earlier,
            "--report", tmp_path / "r.json", "--cflags", "-DX", "--libraries", "",
            "--timeout", "2.5", "--compile-timeout", "30", "--work-dir", tmp_path / "w",
        )  # fmt: skip

        assert tortured == [
            TortureOptions(
                suite_dir=tmp_path,
                frontend="cir",
                report=tmp_path / "r.json",
                jobs=3,
                filters=("ieee/*", "pr9*"),
                only_from=earlier,
                baseline=earlier,
                cflags=("-DX",),
                libraries=(),
                run_timeout=2.5,
                compile_timeout=30.0,
                work_dir=tmp_path / "w",
            )
        ]

    def test_regressions_against_the_baseline_fail_the_command(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(torture, "torture", lambda env, opts: 3)

        assert invoke("torture", tmp_path, "--frontend=cir").exit_code == 1

    @pytest.mark.parametrize(
        "args",
        [
            ["--frontend=llvm"],
            ["{suite}"],
            ["{suite}/missing", "--frontend=llvm"],
            ["{suite}", "--frontend=llvm", "-j", "0"],
            ["{suite}", "--frontend=llvm", "--baseline", "missing.json"],
        ],
    )
    def test_usage_errors(self, tmp_path, tortured, args):
        result = invoke("torture", *(arg.format(suite=tmp_path) for arg in args))

        assert result.exit_code == 2
        assert tortured == []
