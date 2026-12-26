"""Unit tests for ``wami cc``: which tools run, in which order, with which flags."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from wami import cc, pipelines
from wami.cc import CcOptions
from wami.env import ProjectEnv
from wami.errors import ConfigError, ToolError, ToolNotFoundError, WamiError
from wami.runner import Captured

from .conftest import make_executable

pytestmark = pytest.mark.unit


@pytest.fixture
def sdk_project(project: ProjectEnv, tmp_path: Path) -> ProjectEnv:
    """A project with a WASI SDK, a ClangIR clang and built project tools."""
    sdk = tmp_path / "wasi-sdk"
    make_executable(sdk / "bin" / "clang")
    make_executable(sdk / "bin" / "wasm-ld")
    make_executable(
        sdk
        / "lib"
        / "clang"
        / "19"
        / "lib"
        / "wasip1"
        / "libclang_rt.builtins-wasm32.a"
    )
    make_executable(project.build_bin_dir / "wasm-opt")
    make_executable(project.build_bin_dir / "wasm-emit")
    return dataclasses.replace(
        project,
        wasi_sdk_path=sdk,
        cir_clang=make_executable(tmp_path / "cir" / "clang"),
    )


@dataclasses.dataclass
class FakeTools:
    """Stands in for ``run_captured``; the named step fails or hangs."""

    failing_step: str | None = None
    hanging_step: str | None = None
    commands: list[tuple[str, list[str]]] = dataclasses.field(default_factory=list)

    def __call__(self, cmd, *, step_name: str, timeout: float) -> Captured:
        self.commands.append((step_name, [str(arg) for arg in cmd]))
        if step_name == self.hanging_step:
            return Captured(returncode=None, stdout="", stderr="", seconds=timeout)
        if step_name == self.failing_step:
            return Captured(returncode=1, stdout="", stderr="boom\n", seconds=0.1)
        return Captured(returncode=0, stdout="", stderr="", seconds=0.1)

    @property
    def steps(self) -> list[str]:
        return [step for step, _ in self.commands]

    def command(self, step: str) -> list[str]:
        return next(cmd for name, cmd in self.commands if name == step)


@pytest.fixture
def tools(monkeypatch) -> FakeTools:
    fake = FakeTools()
    monkeypatch.setattr(cc, "run_captured", fake)
    return fake


def _options(
    tmp_path: Path, frontend: cc.Frontend, *sources: str, **overrides
) -> CcOptions:
    return CcOptions(
        sources=tuple(tmp_path / name for name in sources or ("prog.c",)),
        output=tmp_path / "out" / "prog.wasm",
        frontend=frontend,
        **overrides,
    )


class TestLlvmFrontend:
    def test_compiles_each_source_then_links(self, sdk_project, tools, tmp_path):
        compilation = cc.compile_c(
            sdk_project, _options(tmp_path, "llvm", "a.c", "b.c")
        )

        assert tools.steps == ["clang", "clang", "wasm-ld"]
        assert compilation.module == tmp_path / "out" / "prog.wasm"
        assert compilation.failed_stage is None

    def test_clang_targets_wasi_with_the_sdk_sysroot_and_the_given_flags(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "llvm", cflags=("-O0", "-w")))
        command = tools.command("clang")
        sdk = sdk_project.wasi_sdk_path

        assert command[0] == str(sdk / "bin" / "clang")
        assert "--target=wasm32-wasip1" in command
        assert f"--sysroot={sdk / 'share' / 'wasi-sysroot'}" in command
        assert command[-6:] == [
            "-O0", "-w", "-c", str(tmp_path / "prog.c"),
            "-o", str(tmp_path / "out" / "prog.prog.o"),
        ]  # fmt: skip


class TestCirFrontend:
    def test_runs_the_four_named_stages_in_order(self, sdk_project, tools, tmp_path):
        compilation = cc.compile_c(sdk_project, _options(tmp_path, "cir"))

        assert tools.steps == ["clang-cir", "wasm-opt", "wasm-emit", "wasm-ld"]
        assert [stage.name for stage in compilation.stages] == tools.steps
        assert compilation.module is not None

    def test_stage_names_match_what_reports_group_by(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))

        assert tuple(tools.steps) == (*cc.COMPILE_STAGES["cir"], cc.LINK_STAGE)

    def test_clang_emits_cir_with_the_configured_clang(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))
        command = tools.command("clang-cir")

        assert command[0] == str(sdk_project.cir_clang)
        assert {"-fclangir", "-emit-cir", "--target=wasm32-wasip1"} <= set(command)

    def test_wasm_opt_runs_the_cir_pipeline(self, sdk_project, tools, tmp_path):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))
        rendered = pipelines.builtin_module(pipelines.CIR_TO_WASMSTACK)

        assert f"--pass-pipeline={rendered}" in tools.command("wasm-opt")

    def test_wasm_emit_produces_a_relocatable_object(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))

        assert {"--mlir-to-wasm", "--relocatable"} <= set(tools.command("wasm-emit"))

    def test_intermediates_chain_from_stage_to_stage(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))
        out = tmp_path / "out"

        assert tools.command("clang-cir")[-1] == str(out / "prog.prog.cir")
        assert str(out / "prog.prog.cir") in tools.command("wasm-opt")
        assert tools.command("wasm-opt")[-1] == str(out / "prog.prog.wasmstack.mlir")
        assert str(out / "prog.prog.wasmstack.mlir") in tools.command("wasm-emit")
        assert str(out / "prog.prog.o") in tools.command("wasm-ld")

    def test_missing_cir_clang_is_reported_before_anything_runs(
        self, sdk_project, tools, tmp_path
    ):
        env = dataclasses.replace(sdk_project, cir_clang=None)

        with pytest.raises(ToolNotFoundError, match="WAMI_CIR_CLANG"):
            cc.compile_c(env, _options(tmp_path, "cir"))
        assert tools.steps == []


class TestLink:
    @pytest.mark.parametrize("frontend", cc.FRONTENDS)
    def test_link_line_is_the_same_for_every_frontend(
        self, sdk_project, tools, tmp_path, frontend
    ):
        cc.compile_c(
            sdk_project,
            _options(tmp_path, frontend, libraries=("setjmp", "wasi-emulated-mman")),
        )
        sdk = sdk_project.wasi_sdk_path
        lib_dir = sdk / "share" / "wasi-sysroot" / "lib" / "wasm32-wasip1"
        out = tmp_path / "out"

        assert tools.command("wasm-ld") == [
            str(sdk / "bin" / "wasm-ld"),
            "-m", "wasm32",
            "-L", str(lib_dir),
            str(lib_dir / "crt1-command.o"),
            str(out / "prog.prog.o"),
            "-lsetjmp", "-lwasi-emulated-mman",
            "-lc",
            str(sdk / "lib" / "clang" / "19" / "lib" / "wasip1" / "libclang_rt.builtins-wasm32.a"),
            "--stack-first",
            "-z", "stack-size=8388608",
            "-o", str(out / "prog.wasm"),
        ]  # fmt: skip

    @pytest.mark.parametrize("frontend", cc.FRONTENDS)
    def test_undefined_symbols_stay_link_errors(
        self, sdk_project, tools, tmp_path, frontend
    ):
        cc.compile_c(sdk_project, _options(tmp_path, frontend))

        assert "--allow-undefined" not in tools.command("wasm-ld")

    @pytest.mark.parametrize("frontend", cc.FRONTENDS)
    def test_crt1_provides_the_entry_point_and_the_exports(
        self, sdk_project, tools, tmp_path, frontend
    ):
        cc.compile_c(sdk_project, _options(tmp_path, frontend))
        command = tools.command("wasm-ld")

        assert "--no-entry" not in command
        assert not [arg for arg in command if arg.startswith("--export")]

    def test_stack_overflow_runs_off_memory_instead_of_into_the_data(
        self, sdk_project, tools, tmp_path
    ):
        cc.compile_c(sdk_project, _options(tmp_path, "cir"))

        assert "--stack-first" in tools.command("wasm-ld")


class TestFailures:
    def test_a_failing_stage_stops_the_compilation_and_keeps_its_stderr(
        self, sdk_project, tools, tmp_path
    ):
        tools.failing_step = "wasm-opt"
        compilation = cc.compile_c(sdk_project, _options(tmp_path, "cir"))

        assert tools.steps == ["clang-cir", "wasm-opt"]
        assert compilation.module is None
        assert compilation.failed_stage is not None
        assert compilation.failed_stage.name == "wasm-opt"
        assert compilation.failed_stage.outcome.stderr == "boom\n"

    def test_a_hanging_stage_is_a_timed_out_stage(self, sdk_project, tools, tmp_path):
        tools.hanging_step = "clang"
        compilation = cc.compile_c(sdk_project, _options(tmp_path, "llvm"))

        assert compilation.failed_stage is not None
        assert compilation.failed_stage.outcome.timed_out

    def test_interactive_compile_raises_the_failing_stage(
        self, sdk_project, tools, tmp_path
    ):
        tools.failing_step = "wasm-ld"

        with pytest.raises(ToolError, match="wasm-ld failed"):
            cc.compile_c_or_raise(sdk_project, _options(tmp_path, "llvm"))

    def test_interactive_compile_raises_on_timeout(self, sdk_project, tools, tmp_path):
        tools.hanging_step = "clang"

        with pytest.raises(WamiError, match="clang timed out"):
            cc.compile_c_or_raise(sdk_project, _options(tmp_path, "llvm"))

    def test_interactive_compile_returns_the_module(self, sdk_project, tools, tmp_path):
        module = cc.compile_c_or_raise(sdk_project, _options(tmp_path, "llvm"))

        assert module == tmp_path / "out" / "prog.wasm"


class TestConfiguration:
    def test_needs_the_wasi_sdk(self, project, tools, tmp_path):
        with pytest.raises(ConfigError, match="WASI_SDK_PATH"):
            cc.compile_c(project, _options(tmp_path, "llvm"))

    def test_sources_sharing_a_name_would_overwrite_each_other(
        self, sdk_project, tools, tmp_path
    ):
        with pytest.raises(ConfigError, match="distinct names"):
            cc.compile_c(sdk_project, _options(tmp_path, "llvm", "a/x.c", "b/x.c"))

    def test_sdk_without_compiler_rt_is_a_configuration_error(
        self, sdk_project, tools, tmp_path
    ):
        sdk = sdk_project.wasi_sdk_path
        (sdk / "lib/clang/19/lib/wasip1/libclang_rt.builtins-wasm32.a").unlink()

        with pytest.raises(ConfigError, match="compiler-rt builtins not found"):
            cc.compile_c(sdk_project, _options(tmp_path, "llvm"))
