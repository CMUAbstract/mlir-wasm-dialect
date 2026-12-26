"""Toolchain resolution: where each external binary comes from."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from .env import ProjectEnv
from .errors import ToolNotFoundError


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def _find_in_dirs_then_path(name: str, dirs: Sequence[Path]) -> Path:
    for directory in dirs:
        candidate = directory / name
        if _is_executable(candidate):
            return candidate
    found = shutil.which(name)
    if found is None:
        searched = ", ".join([*(str(d) for d in dirs), "PATH"])
        raise ToolNotFoundError(name, f"searched {searched}")
    return Path(found)


def find_on_path(name: str) -> Path:
    return _find_in_dirs_then_path(name, ())


def project_tool(env: ProjectEnv, name: str) -> Path:
    """A tool built by this project (the MLIR-based ``wasm-opt``, ``wasm-emit``)."""
    path = env.build_bin_dir / name
    if not _is_executable(path):
        raise ToolNotFoundError(name, f"expected at {path}; build the project first")
    return path


def llvm_tool(env: ProjectEnv, name: str) -> Path:
    """An LLVM tool from LLVM_BIN_DIR, the LLVM install behind MLIR_DIR, or PATH."""
    return _find_in_dirs_then_path(name, env.llvm_bin_dirs)


def wasm_ld(env: ProjectEnv) -> Path:
    if env.wasm_ld_bin is not None:
        found = shutil.which(env.wasm_ld_bin)
        if found is None:
            raise ToolNotFoundError("wasm-ld", f"WASM_LD_BIN={env.wasm_ld_bin}")
        return Path(found)
    try:
        return _find_in_dirs_then_path("wasm-ld", env.llvm_bin_dirs)
    except ToolNotFoundError:
        if env.wasi_sdk_path is not None:
            bundled = env.wasi_sdk_path / "bin" / "wasm-ld"
            if _is_executable(bundled):
                return bundled
        raise


def wasi_sdk_tool(env: ProjectEnv, name: str) -> Path:
    """A tool shipped inside the WASI SDK, matching the sysroot it links against."""
    path = env.require_wasi_sdk() / "bin" / name
    if not _is_executable(path):
        raise ToolNotFoundError(name, f"expected at {path}")
    return path


def sysroot_wasm_ld(env: ProjectEnv) -> Path:
    """The linker for programs linked against the WASI SDK's libc and crt1.

    Unlike :func:`wasm_ld`, PATH is not consulted: an older system ``wasm-ld``
    must not link objects and archives built by the SDK's newer LLVM.
    """
    if env.wasm_ld_bin is not None:
        return wasm_ld(env)
    return wasi_sdk_tool(env, "wasm-ld")


def cir_clang(env: ProjectEnv) -> Path:
    """A clang built with ClangIR: WAMI_CIR_CLANG, else LLVM_BIN_DIR / MLIR_DIR.

    PATH is not searched because a stock ``clang`` there accepts neither
    ``-fclangir`` nor ``-emit-cir``.
    """
    if env.cir_clang is not None:
        found = shutil.which(env.cir_clang)
        if found is None:
            raise ToolNotFoundError(
                "clang (ClangIR)", f"WAMI_CIR_CLANG={env.cir_clang}"
            )
        return Path(found)
    for directory in env.llvm_bin_dirs:
        candidate = directory / "clang"
        if _is_executable(candidate):
            return candidate
    searched = ", ".join(["WAMI_CIR_CLANG", *(str(d) for d in env.llvm_bin_dirs)])
    raise ToolNotFoundError("clang (ClangIR)", f"searched {searched}")


def binaryen_wasm_opt(env: ProjectEnv) -> Path:
    """Binaryen's ``wasm-opt``, which shares its name with this project's tool."""
    path_dirs = os.environ.get("PATH", "").split(os.pathsep)
    project_bin = env.build_bin_dir.resolve()
    for directory in path_dirs:
        candidate = Path(directory) / "wasm-opt"
        if not directory or not _is_executable(candidate):
            continue
        if candidate.resolve().parent == project_bin:
            continue
        return candidate
    raise ToolNotFoundError(
        "wasm-opt (Binaryen)", f"searched PATH, ignoring {project_bin}"
    )
