"""Project environment: repository paths and the environment variables in use."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError


_THIS_FILE_IN_PROJECT = Path("scripts") / "wami" / "env.py"
_PROJECT_DIR = Path(__file__).resolve().parents[len(_THIS_FILE_IN_PROJECT.parts) - 1]


def _path_from_environ(name: str) -> Path | None:
    value = os.environ.get(name, "")
    return Path(value) if value else None


@dataclass(frozen=True)
class ProjectEnv:
    project_dir: Path
    mlir_dir: Path | None
    llvm_bin_dir: Path | None
    wasi_sdk_path: Path | None
    wasm_ld_bin: Path | None
    zephyrproject: Path | None
    has_wizard_engine: bool
    cir_clang: Path | None = None

    @classmethod
    def from_environ(cls) -> ProjectEnv:
        return cls(
            project_dir=_PROJECT_DIR,
            mlir_dir=_path_from_environ("MLIR_DIR"),
            llvm_bin_dir=_path_from_environ("LLVM_BIN_DIR"),
            wasi_sdk_path=_path_from_environ("WASI_SDK_PATH"),
            wasm_ld_bin=_path_from_environ("WASM_LD_BIN"),
            zephyrproject=_path_from_environ("ZEPHYRPROJECT"),
            has_wizard_engine=bool(
                os.environ.get("WIZARD_ENGINE_DIR")
                or os.environ.get("WIZARD_WIZENG_BIN")
            ),
            cir_clang=_path_from_environ("WAMI_CIR_CLANG"),
        )

    @property
    def build_dir(self) -> Path:
        return self.project_dir / "build"

    @property
    def build_bin_dir(self) -> Path:
        return self.build_dir / "bin"

    @property
    def toolchain_dir(self) -> Path:
        return self.project_dir / "toolchain"

    @property
    def wasmtime_executor_dir(self) -> Path:
        return self.toolchain_dir / "wasmtime-executor"

    @property
    def wasi_executor(self) -> Path:
        return self.toolchain_dir / "wasi-executor" / "run_wasi.mjs"

    @property
    def polybench_dir(self) -> Path:
        return self.project_dir / "benchmark" / "polybench"

    @property
    def tmp_dir(self) -> Path:
        return self.project_dir / "tmp"

    @property
    def results_dir(self) -> Path:
        return self.project_dir / "results"

    @property
    def wizard_runner(self) -> Path:
        return (
            self.project_dir
            / "test"
            / "integration"
            / "stack-switching"
            / "run_wizard_bin.py"
        )

    @property
    def llvm_bin_dirs(self) -> tuple[Path, ...]:
        """Directories searched for LLVM tools before PATH, most specific first."""
        dirs = []
        if self.llvm_bin_dir:
            dirs.append(self.llvm_bin_dir)
        if self.mlir_dir:
            dirs.append(self._llvm_install_dir(self.mlir_dir) / "bin")
        return tuple(dirs)

    @staticmethod
    def _llvm_install_dir(mlir_dir: Path) -> Path:
        cmake_package_dir_in_install = Path("lib") / "cmake" / "mlir"
        install_dir = mlir_dir
        for _ in cmake_package_dir_in_install.parts:
            install_dir = install_dir.parent
        return install_dir

    def require_wasi_sdk(self) -> Path:
        if self.wasi_sdk_path is None:
            raise ConfigError(
                "environment variable WASI_SDK_PATH is not set "
                "(needed for linking libc)"
            )
        return self.wasi_sdk_path

    def require_mlir_dir(self) -> Path:
        if self.mlir_dir is None:
            raise ConfigError(
                "environment variable MLIR_DIR is not set "
                "(must point to <llvm-install>/lib/cmake/mlir)"
            )
        return self.mlir_dir

    def require_zephyrproject(self) -> Path:
        if self.zephyrproject is None:
            raise ConfigError(
                "environment variable ZEPHYRPROJECT is not set "
                "(required for --device=mcu)"
            )
        return self.zephyrproject

    def require_wizard_engine(self) -> None:
        if not self.has_wizard_engine:
            raise ConfigError(
                "set WIZARD_ENGINE_DIR (or WIZARD_WIZENG_BIN) to a built wizard-engine"
            )
