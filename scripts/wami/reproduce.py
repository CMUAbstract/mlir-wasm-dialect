"""``wami reproduce``: run the paper experiments step by step."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from . import toolchain
from .compile import build_project
from .env import ProjectEnv
from .errors import ConfigError
from .runner import Output, run, run_tee

logger = logging.getLogger(__name__)

BINARYEN_OPT_LEVELS = (0, 2, 4)
LLVM_OPT_LEVEL = 3


@dataclass(frozen=True)
class ReproduceOptions:
    results_dir: Path
    size: str = "small"
    device: str = "local_wasmtime"
    iterations: int = 10
    warmup: int = 3
    jobs: int = 1
    benchmark_filter: re.Pattern[str] = re.compile(".")

    @property
    def perf_log(self) -> Path:
        return self.results_dir / "perf.jsonl"


def build(env: ProjectEnv, opts: ReproduceOptions) -> None:
    del opts
    run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            env.project_dir,
            "-B",
            env.build_dir,
            f"-DMLIR_DIR={env.require_mlir_dir()}",
            f"-DLLVM_EXTERNAL_LIT={toolchain.find_on_path('lit')}",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        step_name="cmake configure",
        output=Output.INHERIT,
    )
    build_project(env)
    run(
        ["cargo", "+nightly", "build", "--quiet", "--release"],
        step_name="cargo build (wasmtime-executor)",
        cwd=env.wasmtime_executor_dir,
        output=Output.INHERIT,
    )


def correctness(env: ProjectEnv, opts: ReproduceOptions) -> None:
    run_tee(
        [
            sys.executable,
            env.polybench_dir / "validate_small_correctness.py",
            "--filter",
            opts.benchmark_filter.pattern,
        ],
        opts.results_dir / "correctness.log",
        step_name="correctness",
    )


def select_perf_rows(rows: Iterable[dict], opts: ReproduceOptions) -> list[dict]:
    return [
        row
        for row in rows
        if row["device"] == opts.device
        and row["size"] == opts.size
        and opts.benchmark_filter.search(row["tag"])
        and row["binaryen_opt_level"] in BINARYEN_OPT_LEVELS
        and (row["compiler"] == "wami" or row["llvm_opt_level"] == LLVM_OPT_LEVEL)
    ]


def perf(env: ProjectEnv, opts: ReproduceOptions) -> None:
    polybench = env.polybench_dir
    generated = run(
        [
            sys.executable,
            polybench / "gencmds.py",
            "--skip-build",
            f"--iterations={opts.iterations}",
            f"--warmup={opts.warmup}",
        ],
        step_name="gencmds",
        cwd=polybench,
    )
    rows = select_perf_rows(map(json.loads, generated.stdout.splitlines()), opts)
    logger.info("Measuring %d benchmark configurations...", len(rows))

    opts.perf_log.unlink(missing_ok=True)
    run(
        [
            sys.executable,
            polybench / "runcmds.py",
            "--silent",
            "--jobs",
            str(opts.jobs),
            "--output",
            opts.perf_log,
        ],
        step_name="runcmds",
        cwd=polybench,
        input="".join(json.dumps(row) + "\n" for row in rows),
        output=Output.INHERIT,
    )
    run_tee(
        [sys.executable, polybench / "parse_log.py", opts.perf_log],
        opts.results_dir / "perf.tsv",
        step_name="parse_log",
    )


def plot(env: ProjectEnv, opts: ReproduceOptions) -> None:
    if importlib.util.find_spec("matplotlib") is None:
        raise ConfigError(
            "matplotlib is not installed; run with `uv run --extra plot wami ...`"
        )
    if not opts.perf_log.is_file():
        raise ConfigError(f"{opts.perf_log} not found; run the perf step first")
    environ = {**os.environ, "MPLBACKEND": "Agg"}
    for level in BINARYEN_OPT_LEVELS:
        for mode in ("interpreter", "aot"):
            chart = opts.results_dir / f"perf-{mode}-binaryen-O{level}.png"
            run(
                [
                    sys.executable,
                    env.polybench_dir / "plot_bar_chart.py",
                    opts.perf_log,
                    *(["--aot"] if mode == "aot" else []),
                    "--binaryen-opt-level",
                    str(level),
                    "--normalize",
                    "-o",
                    chart,
                ],
                step_name=f"plot {chart.name}",
                env=environ,
            )
            logger.info("%s", chart)


def stack_switching(env: ProjectEnv, opts: ReproduceOptions) -> None:
    env.require_wizard_engine()
    lit_tests = env.build_dir / "test" / "integration"
    run_tee(
        ["lit", "-v", lit_tests / "stack-switching", lit_tests / "coro"],
        opts.results_dir / "stack-switching.log",
        step_name="lit (stack-switching, coro)",
        env={**os.environ, "RUN_WIZARD_STACK_SWITCHING": "1"},
    )


Step = Callable[[ProjectEnv, ReproduceOptions], None]

STEPS: dict[str, Step] = {
    "build": build,
    "correctness": correctness,
    "perf": perf,
    "plot": plot,
    "stack-switching": stack_switching,
}
ALL_STEPS = "all"


def reproduce(
    env: ProjectEnv, step_names: Iterable[str], opts: ReproduceOptions
) -> None:
    env.require_mlir_dir()
    env.require_wasi_sdk()
    opts.results_dir.mkdir(parents=True, exist_ok=True)
    for name in step_names:
        for step in STEPS.values() if name == ALL_STEPS else [STEPS[name]]:
            step(env, opts)
