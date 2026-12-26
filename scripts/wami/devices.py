"""Executors that ``wami run`` can hand a compiled module to."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .env import ProjectEnv
from .runner import Output, run

logger = logging.getLogger(__name__)

MCU_BOARD = "apollo4p_blue_kxr_evb"
_HEADER_BYTES_PER_LINE = 12


@dataclass(frozen=True)
class Execution:
    use_aot: bool = False
    iterations: int = 1
    warmup: int = 0
    silent: bool = False
    skip_build: bool = False

    @property
    def output(self) -> Output:
        return Output.DISCARD if self.silent else Output.INHERIT


Device = Callable[[ProjectEnv, Path, Execution], int]


def embed_wasm_header(module: Path, header: Path) -> None:
    """Write ``module`` as a C array, in the format of ``xxd -i -n wasm_file``."""
    data = module.read_bytes()
    rows = [
        "  "
        + ", ".join(f"0x{byte:02x}" for byte in data[i : i + _HEADER_BYTES_PER_LINE])
        for i in range(0, len(data), _HEADER_BYTES_PER_LINE)
    ]
    header.write_text(
        "unsigned char wasm_file[] = {\n"
        + ",\n".join(rows)
        + "\n};\n"
        + f"unsigned int wasm_file_len = {len(data)};\n"
    )


def _benchmark_args(module: Path, execution: Execution) -> list[str]:
    return [
        "--quiet",
        "--iterations",
        str(execution.iterations),
        "--warmup",
        str(execution.warmup),
        "--input",
        str(module.resolve()),
    ]


def run_local_wasmtime(env: ProjectEnv, module: Path, execution: Execution) -> int:
    executor_dir = env.wasmtime_executor_dir
    if execution.skip_build:
        launcher = [executor_dir / "target" / "release" / "run_wasm_bin"]
    else:
        launcher = ["cargo", "+nightly", "run", "--release", "--"]
    mode = "aot" if execution.use_aot else "interpreter"
    return run(
        [*launcher, "--mode", mode, *_benchmark_args(module, execution)],
        step_name="wasmtime-executor",
        cwd=executor_dir,
        check=False,
        output=execution.output,
    ).returncode


def run_local_node(env: ProjectEnv, module: Path, execution: Execution) -> int:
    return run(
        [
            "node",
            env.toolchain_dir / "node-executor" / "run_wasm.mjs",
            *_benchmark_args(module, execution),
        ],
        step_name="node-executor",
        check=False,
        output=execution.output,
    ).returncode


def run_local_wamr(env: ProjectEnv, module: Path, execution: Execution) -> int:
    executor_dir = env.toolchain_dir / "local-executor"
    embed_wasm_header(module, executor_dir / "src" / "wasm.h")
    run(
        [
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            f"-DBENCH_WARMUP={execution.warmup}",
            f"-DBENCH_ITERATIONS={execution.iterations}",
        ],
        step_name="local-executor configure",
        cwd=executor_dir,
        output=execution.output,
    )
    run(
        ["cmake", "--build", "build"],
        step_name="local-executor build",
        cwd=executor_dir,
        output=execution.output,
    )
    return run(
        [executor_dir / "build" / "app"],
        step_name="local-executor",
        cwd=executor_dir,
        check=False,
        output=execution.output,
    ).returncode


def _zephyr_environ(zephyrproject: Path) -> dict[str, str]:
    venv = zephyrproject / ".venv"
    environ = dict(os.environ)
    environ["VIRTUAL_ENV"] = str(venv)
    environ["PATH"] = f"{venv / 'bin'}{os.pathsep}{environ.get('PATH', '')}"
    environ.pop("PYTHONHOME", None)
    return environ


def run_mcu(env: ProjectEnv, module: Path, execution: Execution) -> int:
    environ = _zephyr_environ(env.require_zephyrproject())
    executor_dir = env.toolchain_dir / "mcu-wasm-executor"
    embed_wasm_header(module, executor_dir / "src" / "wasm.h")
    run(
        ["west", "build", ".", "-b", MCU_BOARD, "-p"],
        step_name="west build",
        cwd=executor_dir,
        env=environ,
        output=execution.output,
    )
    run(
        ["west", "flash"],
        step_name="west flash",
        cwd=executor_dir,
        env=environ,
        output=execution.output,
    )
    logger.info("Binary successfully flashed and executed on the device.")
    return 0


DEVICES: dict[str, Device] = {
    "local_wasmtime": run_local_wasmtime,
    "local_node": run_local_node,
    "local_wamr": run_local_wamr,
    "mcu": run_mcu,
}

DEVICES_WITH_WAMRC_AOT = frozenset({"local_wamr", "mcu"})
