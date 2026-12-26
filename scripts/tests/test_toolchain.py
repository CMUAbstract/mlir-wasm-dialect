"""Unit tests for toolchain resolution."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest
from wami import toolchain
from wami.env import ProjectEnv
from wami.errors import ToolNotFoundError

from .conftest import make_executable

pytestmark = pytest.mark.unit


class TestBinaryenWasmOpt:
    def test_skips_the_project_tool_of_the_same_name(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        make_executable(project.build_bin_dir / "wasm-opt")
        binaryen = make_executable(tmp_path / "binaryen" / "wasm-opt")
        monkeypatch.setenv(
            "PATH", os.pathsep.join([str(project.build_bin_dir), str(binaryen.parent)])
        )

        assert toolchain.binaryen_wasm_opt(project) == binaryen

    def test_fails_when_only_the_project_tool_is_on_path(
        self, project: ProjectEnv, monkeypatch
    ):
        make_executable(project.build_bin_dir / "wasm-opt")
        monkeypatch.setenv("PATH", str(project.build_bin_dir))

        with pytest.raises(ToolNotFoundError):
            toolchain.binaryen_wasm_opt(project)


class TestLlvmTool:
    def test_prefers_llvm_bin_dir_over_mlir_dir_install_and_path(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        explicit = make_executable(tmp_path / "explicit" / "opt")
        make_executable(tmp_path / "install" / "bin" / "opt")
        on_path = make_executable(tmp_path / "path" / "opt")
        monkeypatch.setenv("PATH", str(on_path.parent))
        env = dataclasses.replace(
            project,
            llvm_bin_dir=explicit.parent,
            mlir_dir=tmp_path / "install" / "lib" / "cmake" / "mlir",
        )

        assert toolchain.llvm_tool(env, "opt") == explicit

    def test_uses_the_llvm_install_behind_mlir_dir(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        installed = make_executable(tmp_path / "install" / "bin" / "opt")
        monkeypatch.setenv("PATH", "")
        env = dataclasses.replace(
            project, mlir_dir=tmp_path / "install" / "lib" / "cmake" / "mlir"
        )

        assert toolchain.llvm_tool(env, "opt") == installed

    def test_missing_tool_names_where_it_looked(self, project: ProjectEnv, monkeypatch):
        monkeypatch.setenv("PATH", "")

        with pytest.raises(ToolNotFoundError, match="mlir-opt"):
            toolchain.llvm_tool(project, "mlir-opt")


class TestWasmLd:
    def test_explicit_binary_wins(self, project: ProjectEnv, tmp_path: Path):
        explicit = make_executable(tmp_path / "custom-wasm-ld")
        env = dataclasses.replace(project, wasm_ld_bin=explicit)

        assert toolchain.wasm_ld(env) == explicit

    def test_falls_back_to_wasi_sdk(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        bundled = make_executable(tmp_path / "wasi-sdk" / "bin" / "wasm-ld")
        monkeypatch.setenv("PATH", "")
        env = dataclasses.replace(project, wasi_sdk_path=tmp_path / "wasi-sdk")

        assert toolchain.wasm_ld(env) == bundled

    def test_explicit_binary_must_exist(self, project: ProjectEnv, tmp_path: Path):
        env = dataclasses.replace(project, wasm_ld_bin=tmp_path / "missing")

        with pytest.raises(ToolNotFoundError, match="WASM_LD_BIN"):
            toolchain.wasm_ld(env)


class TestSysrootWasmLd:
    def test_uses_the_wasi_sdk_linker_even_when_another_is_on_path(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        bundled = make_executable(tmp_path / "wasi-sdk" / "bin" / "wasm-ld")
        on_path = make_executable(tmp_path / "path" / "wasm-ld")
        monkeypatch.setenv("PATH", str(on_path.parent))
        env = dataclasses.replace(project, wasi_sdk_path=tmp_path / "wasi-sdk")

        assert toolchain.sysroot_wasm_ld(env) == bundled

    def test_explicit_binary_wins(self, project: ProjectEnv, tmp_path: Path):
        make_executable(tmp_path / "wasi-sdk" / "bin" / "wasm-ld")
        explicit = make_executable(tmp_path / "custom-wasm-ld")
        env = dataclasses.replace(
            project, wasi_sdk_path=tmp_path / "wasi-sdk", wasm_ld_bin=explicit
        )

        assert toolchain.sysroot_wasm_ld(env) == explicit

    def test_sdk_without_a_linker_names_where_it_looked(
        self, project: ProjectEnv, tmp_path: Path
    ):
        env = dataclasses.replace(project, wasi_sdk_path=tmp_path / "wasi-sdk")

        with pytest.raises(ToolNotFoundError, match="wasi-sdk/bin/wasm-ld"):
            toolchain.sysroot_wasm_ld(env)


class TestCirClang:
    def test_explicit_binary_wins_over_the_llvm_install(
        self, project: ProjectEnv, tmp_path: Path
    ):
        explicit = make_executable(tmp_path / "cir-build" / "clang")
        make_executable(tmp_path / "install" / "bin" / "clang")
        env = dataclasses.replace(
            project,
            cir_clang=explicit,
            mlir_dir=tmp_path / "install" / "lib" / "cmake" / "mlir",
        )

        assert toolchain.cir_clang(env) == explicit

    def test_uses_the_llvm_install_behind_mlir_dir(
        self, project: ProjectEnv, tmp_path: Path
    ):
        installed = make_executable(tmp_path / "install" / "bin" / "clang")
        env = dataclasses.replace(
            project, mlir_dir=tmp_path / "install" / "lib" / "cmake" / "mlir"
        )

        assert toolchain.cir_clang(env) == installed

    def test_a_clang_on_path_is_not_assumed_to_support_clangir(
        self, project: ProjectEnv, tmp_path: Path, monkeypatch
    ):
        on_path = make_executable(tmp_path / "path" / "clang")
        monkeypatch.setenv("PATH", str(on_path.parent))

        with pytest.raises(ToolNotFoundError, match="WAMI_CIR_CLANG"):
            toolchain.cir_clang(project)

    def test_explicit_binary_must_exist(self, project: ProjectEnv, tmp_path: Path):
        env = dataclasses.replace(project, cir_clang=tmp_path / "missing")

        with pytest.raises(ToolNotFoundError, match="WAMI_CIR_CLANG"):
            toolchain.cir_clang(env)


def test_project_tool_requires_a_build(project: ProjectEnv):
    with pytest.raises(ToolNotFoundError, match="build the project first"):
        toolchain.project_tool(project, "wasm-emit")
