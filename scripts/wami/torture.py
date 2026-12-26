"""``wami torture``: run GCC's gcc.c-torture/execute suite through ``wami cc``."""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal

from . import toolchain
from .cc import (
    COMPILE_STAGES,
    DEFAULT_STAGE_TIMEOUT_SECONDS,
    LINK_STAGE,
    CcOptions,
    Frontend,
    Stage,
    compile_c,
)
from .dejagnu import ParsedDirectives, flags_for_clang, parse_directives, tcl_words
from .env import ProjectEnv
from .errors import ConfigError
from .runner import Captured
from .wasi import executor_report, run_wasi_module

logger = logging.getLogger(__name__)

Status = Literal["pass", "compile-fail", "link-fail", "run-fail", "timeout", "skipped"]
STATUSES: tuple[Status, ...] = (
    "pass",
    "compile-fail",
    "link-fail",
    "run-fail",
    "timeout",
    "skipped",
)
_NOT_WORTH_RERUNNING: frozenset[Status] = frozenset({"pass", "skipped"})

RUN_STAGE = "run"

# execute.exp compiles everything with -w; the suite is run at a single
# optimization level because it validates the frontend, not an optimizer.
# The C dialect is pinned to the one the suite passes most tests in, so that
# two clang versions with different defaults build the same programs; the
# diagnostics are those that newer clang versions turned into errors.
BASE_CFLAGS: tuple[str, ...] = (
    "-O0",
    "-w",
    "-std=gnu17",
    "-Wno-error=incompatible-pointer-types",
    "-Wno-error=return-mismatch",
    "-Wno-error=parentheses",
)

# What the suite needs beyond bare wasm32-wasi: wasi-libc's opt-in mmap
# emulation (a macro at compile time, a library at link time), and
# setjmp/longjmp, which clang lowers to WebAssembly exception handling.
PLATFORM_CFLAGS: tuple[str, ...] = (
    "-D_WASI_EMULATED_MMAN",
    "-mllvm",
    "-wasm-enable-sjlj",
)
PLATFORM_LIBRARIES: tuple[str, ...] = ("wasi-emulated-mman", "setjmp")

# ieee.exp: DEFAULT_IEEE_CFLAGS, plus what it adds for targets without signals.
_IEEE_FLAGS: tuple[str, ...] = ("-fno-inline", "-DSIGNAL_SUPPRESS")
# builtins.exp: additional_flags.
_BUILTINS_FLAGS: tuple[str, ...] = (
    "-fno-tree-dse",
    "-fno-tree-loop-distribute-patterns",
    "-fno-tracer",
    "-fno-ipa-ra",
    "-fno-inline-functions",
)
_BUILTINS_LIB_SUFFIX = "-lib"
_BUILTINS_MAIN = Path("lib") / "main.c"
_X_ADDITIONAL_FLAGS = re.compile(r"^\s*set additional_flags\s+(.*)$", re.MULTILINE)
_X_REQUIRED_TARGET = re.compile(r"!\s*\[check_effective_target_(\w+)\]")

GUEST_SCRATCH_DIR = "/tmp"
DEFAULT_RUN_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class TortureCase:
    name: str
    sources: tuple[Path, ...]
    suite_flags: tuple[str, ...] = ()
    suite_conditions: tuple[str, ...] = ()


def _builtins_case(directory: Path, source: Path) -> TortureCase:
    flags = list(_BUILTINS_FLAGS)
    conditions: list[str] = []
    tcl = source.with_suffix(".x")
    if tcl.is_file():
        text = tcl.read_text(errors="replace")
        for found in _X_ADDITIONAL_FLAGS.finditer(text):
            flags.extend(flag for word in tcl_words(found[1]) for flag in word.split())
        conditions.extend(
            f"dg-require-effective-target {{{target}}}"
            for target in _X_REQUIRED_TARGET.findall(text)
        )
    return TortureCase(
        name=f"{directory.name}/{source.stem}",
        sources=(
            source,
            source.with_name(f"{source.stem}{_BUILTINS_LIB_SUFFIX}.c"),
            directory / _BUILTINS_MAIN,
        ),
        suite_flags=tuple(flags),
        suite_conditions=tuple(conditions),
    )


def discover(suite_dir: Path) -> tuple[TortureCase, ...]:
    """The tests execute.exp, ieee/ieee.exp and builtins/builtins.exp would run."""
    top_level = [
        TortureCase(name=source.stem, sources=(source,))
        for source in sorted(suite_dir.glob("*.c"))
    ]
    ieee = [
        TortureCase(
            name=f"ieee/{source.stem}", sources=(source,), suite_flags=_IEEE_FLAGS
        )
        for source in sorted((suite_dir / "ieee").glob("*.c"))
    ]
    builtins_dir = suite_dir / "builtins"
    builtins = [
        _builtins_case(builtins_dir, source)
        for source in sorted(builtins_dir.glob("*.c"))
        if not source.stem.endswith(_BUILTINS_LIB_SUFFIX)
    ]
    return (*top_level, *ieee, *builtins)


def select(
    cases: Sequence[TortureCase], filters: Sequence[str], only: frozenset[str] | None
) -> tuple[TortureCase, ...]:
    return tuple(
        case
        for case in cases
        if (not filters or any(fnmatchcase(case.name, glob) for glob in filters))
        and (only is None or case.name in only)
    )


@dataclass(frozen=True)
class CaseResult:
    name: str
    status: Status
    stage: str | None
    diagnostic: str | None
    seconds: float
    conditions: tuple[str, ...] = ()


_NOISE = re.compile(r"^\s*(\d+ (error|warning)s? generated\.|\d+ \||\|)|^\s*$")
_SEVERE = re.compile(
    r"\b(error|fatal error|LLVM ERROR|Assertion|UNREACHABLE|NYI|not yet implemented"
    r"|Stack dump|Segmentation fault)\b"
)
_LOCATION_PREFIX = re.compile(r"^\S*?:\d+(:\d+)?: ")
_TOOL_PATH_PREFIX = re.compile(r"^\S*/(?=[\w.+-]+: )")


def _without_location(line: str) -> str:
    return _TOOL_PATH_PREFIX.sub("", _LOCATION_PREFIX.sub("", line.strip()))


def first_diagnostic(stderr: str) -> str | None:
    """The line of a tool's stderr that best says what went wrong."""
    lines = [line for line in stderr.splitlines() if not _NOISE.search(line)]
    severe = next((line for line in lines if _SEVERE.search(line)), None)
    chosen = severe if severe is not None else next(iter(lines), None)
    return None if chosen is None else _without_location(chosen)


_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`")
_PATH = re.compile(r"(?<![\w.])/?(?:[\w.+-]+/)+[\w.+-]+")
_NUMBER = re.compile(r"(?<![\w.])(0x[0-9a-fA-F]+|\d+)")


def normalize_diagnostic(diagnostic: str) -> str:
    """Erase names, paths and numbers so equal causes group together."""
    text = _QUOTED.sub("'_'", diagnostic)
    text = _PATH.sub("<path>", text)
    return _NUMBER.sub("N", text)


def _status_of_failed_stage(stage: Stage) -> Status:
    if stage.outcome.timed_out:
        return "timeout"
    return "link-fail" if stage.name == LINK_STAGE else "compile-fail"


def _timeout_diagnostic(seconds: float) -> str:
    return f"no result within {seconds:g}s"


def _run_diagnostic(run: Captured) -> str:
    return executor_report(run) or f"exit code {run.returncode}"


@dataclass(frozen=True)
class TortureOptions:
    suite_dir: Path
    frontend: Frontend
    report: Path
    jobs: int = 1
    filters: tuple[str, ...] = ()
    only_from: Path | None = None
    baseline: Path | None = None
    cflags: tuple[str, ...] = PLATFORM_CFLAGS
    libraries: tuple[str, ...] = PLATFORM_LIBRARIES
    run_timeout: float = DEFAULT_RUN_TIMEOUT_SECONDS
    compile_timeout: float = DEFAULT_STAGE_TIMEOUT_SECONDS
    work_dir: Path | None = None


def cflags_for(
    case: TortureCase, directives: ParsedDirectives, opts: TortureOptions
) -> tuple[str, ...]:
    return (
        *BASE_CFLAGS,
        *opts.cflags,
        *flags_for_clang(case.suite_flags),
        *flags_for_clang(directives.options),
    )


def _run_case(
    env: ProjectEnv, case: TortureCase, opts: TortureOptions, work_root: Path
) -> CaseResult:
    directives = parse_directives(case.sources[0].read_text(errors="replace"))
    cflags = cflags_for(case, directives, opts)
    conditions = (*case.suite_conditions, *directives.conditions)

    def result(
        status: Status, stage: str | None, diagnostic: str | None, seconds: float
    ) -> CaseResult:
        return CaseResult(case.name, status, stage, diagnostic, seconds, conditions)

    skip_reason = directives.skip_reason(cflags)
    if skip_reason is not None:
        return result("skipped", None, skip_reason, 0.0)

    work_dir = work_root / case.name
    scratch_dir = work_dir / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    compilation = compile_c(
        env,
        CcOptions(
            sources=case.sources,
            output=work_dir / "test.wasm",
            frontend=opts.frontend,
            cflags=cflags,
            libraries=opts.libraries,
            stage_timeout=opts.compile_timeout,
        ),
    )
    seconds = compilation.seconds
    failed = compilation.failed_stage
    if failed is not None:
        diagnostic = (
            _timeout_diagnostic(opts.compile_timeout)
            if failed.outcome.timed_out
            else first_diagnostic(failed.outcome.stderr)
        )
        return result(_status_of_failed_stage(failed), failed.name, diagnostic, seconds)

    assert compilation.module is not None
    run_timeout = opts.run_timeout * directives.timeout_factor
    run = run_wasi_module(
        env,
        compilation.module,
        timeout=run_timeout,
        preopens={GUEST_SCRATCH_DIR: scratch_dir},
    )
    seconds += run.seconds
    if run.timed_out:
        return result("timeout", RUN_STAGE, _timeout_diagnostic(run_timeout), seconds)
    if not run.succeeded:
        return result("run-fail", RUN_STAGE, _run_diagnostic(run), seconds)
    return result("pass", None, None, seconds)


@dataclass(frozen=True)
class BaselineComparison:
    """How the tests of a run fare, among those a baseline run passed."""

    expected_to_pass: int
    passing: int
    regressions: tuple[CaseResult, ...]


def compare_with_baseline(
    results: Sequence[CaseResult], baseline_statuses: Mapping[str, str]
) -> BaselineComparison:
    expected = [
        result for result in results if baseline_statuses.get(result.name) == "pass"
    ]
    regressions = tuple(result for result in expected if result.status != "pass")
    return BaselineComparison(
        expected_to_pass=len(expected),
        passing=len(expected) - len(regressions),
        regressions=regressions,
    )


def status_counts(results: Iterable[CaseResult]) -> dict[Status, int]:
    counts = Counter(result.status for result in results)
    return {status: counts[status] for status in STATUSES}


@dataclass(frozen=True)
class FailureGroup:
    stage: str
    diagnostic: str
    tests: tuple[str, ...]


def failure_groups(results: Iterable[CaseResult]) -> tuple[FailureGroup, ...]:
    """Failures sharing a stage and a normalized diagnostic, largest group first."""
    grouped: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for result in results:
        if result.stage is None:
            continue
        diagnostic = normalize_diagnostic(result.diagnostic or "(no output)")
        grouped[result.stage, diagnostic].append(result.name)
    groups = [
        FailureGroup(stage, diagnostic, tuple(tests))
        for (stage, diagnostic), tests in grouped.items()
    ]
    return tuple(sorted(groups, key=lambda g: (g.stage, -len(g.tests), g.diagnostic)))


_EXAMPLES_PER_GROUP = 4


def _stage_order(frontend: Frontend) -> tuple[str, ...]:
    return (*COMPILE_STAGES[frontend], LINK_STAGE, RUN_STAGE)


def render_summary(
    results: Sequence[CaseResult],
    frontend: Frontend,
    comparison: BaselineComparison | None = None,
) -> str:
    counts = status_counts(results)
    lines = [f"c-torture via --frontend {frontend}: {len(results)} tests", ""]
    lines += [f"  {status:<13}{count:>6}" for status, count in counts.items()]

    groups = failure_groups(results)
    for stage in _stage_order(frontend):
        of_stage = [group for group in groups if group.stage == stage]
        if not of_stage:
            continue
        total = sum(len(group.tests) for group in of_stage)
        lines += ["", f"{stage}: {total} failing"]
        for group in of_stage:
            examples = ", ".join(group.tests[:_EXAMPLES_PER_GROUP])
            more = "" if len(group.tests) <= _EXAMPLES_PER_GROUP else ", ..."
            lines.append(f"  {len(group.tests):>5}  {group.diagnostic}")
            lines.append(f"         {examples}{more}")

    if comparison is not None:
        lines += [
            "",
            f"baseline: {comparison.passing} of {comparison.expected_to_pass} "
            f"expected passes pass, {len(comparison.regressions)} regressions",
        ]
        lines += [
            f"  REGRESSION {result.name}: {result.status} "
            f"[{result.stage}] {result.diagnostic}"
            for result in comparison.regressions
        ]
    return "\n".join(lines) + "\n"


def report_document(
    opts: TortureOptions,
    results: Sequence[CaseResult],
    comparison: BaselineComparison | None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "suite": str(opts.suite_dir),
        "frontend": opts.frontend,
        "cflags": [*BASE_CFLAGS, *opts.cflags],
        "libraries": list(opts.libraries),
        "run_timeout": opts.run_timeout,
        "summary": status_counts(results),
        "tests": [asdict(result) for result in results],
    }
    if comparison is not None:
        document["baseline"] = {
            "report": str(opts.baseline),
            "expected_to_pass": comparison.expected_to_pass,
            "passing": comparison.passing,
            "regressions": [result.name for result in comparison.regressions],
        }
    return document


def statuses_in_report(report: Path) -> dict[str, str]:
    try:
        tests = json.loads(report.read_text())["tests"]
        return {test["name"]: test["status"] for test in tests}
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ConfigError(f"{report} is not a wami torture report") from exc


def failures_in_report(report: Path) -> frozenset[str]:
    return frozenset(
        name
        for name, status in statuses_in_report(report).items()
        if status not in _NOT_WORTH_RERUNNING
    )


def summary_path(report: Path) -> Path:
    return report.with_suffix(".summary.txt")


def _require_tools(env: ProjectEnv, frontend: Frontend) -> None:
    """Fail before the first test rather than once per test."""
    toolchain.find_on_path("node")
    toolchain.sysroot_wasm_ld(env)
    if frontend == "cir":
        toolchain.cir_clang(env)
        toolchain.project_tool(env, "wasm-opt")
        toolchain.project_tool(env, "wasm-emit")
    else:
        toolchain.wasi_sdk_tool(env, "clang")


def _run_all(
    env: ProjectEnv, cases: Sequence[TortureCase], opts: TortureOptions, work_root: Path
) -> list[CaseResult]:
    results: list[CaseResult] = []
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        for result in pool.map(
            lambda case: _run_case(env, case, opts, work_root), cases
        ):
            results.append(result)
            if result.status not in _NOT_WORTH_RERUNNING:
                logger.info(
                    "%-12s %s [%s] %s",
                    result.status,
                    result.name,
                    result.stage,
                    result.diagnostic,
                )
            if len(results) % 100 == 0:
                logger.info("... %d of %d tests done", len(results), len(cases))
    return results


def torture(env: ProjectEnv, opts: TortureOptions) -> int:
    """Run the suite, write the report; return the number of regressions."""
    env.require_wasi_sdk()
    _require_tools(env, opts.frontend)
    only = None if opts.only_from is None else failures_in_report(opts.only_from)
    baseline_statuses = (
        None if opts.baseline is None else statuses_in_report(opts.baseline)
    )
    cases = select(discover(opts.suite_dir), opts.filters, only)
    if not cases:
        raise ConfigError(f"no tests selected in {opts.suite_dir}")
    logger.info(
        "Running %d tests through --frontend %s with %d jobs...",
        len(cases),
        opts.frontend,
        opts.jobs,
    )

    opts.report.parent.mkdir(parents=True, exist_ok=True)
    if opts.work_dir is not None:
        opts.work_dir.mkdir(parents=True, exist_ok=True)
        results = _run_all(env, cases, opts, opts.work_dir)
    else:
        work_root = Path(tempfile.mkdtemp(prefix="work-", dir=opts.report.parent))
        try:
            results = _run_all(env, cases, opts, work_root)
        finally:
            shutil.rmtree(work_root, ignore_errors=True)

    comparison = (
        None
        if baseline_statuses is None
        else compare_with_baseline(results, baseline_statuses)
    )
    summary = render_summary(results, opts.frontend, comparison)
    opts.report.write_text(
        json.dumps(report_document(opts, results, comparison), indent=1) + "\n"
    )
    summary_path(opts.report).write_text(summary)
    print(summary, end="")
    logger.info("Report: %s", opts.report)
    return 0 if comparison is None else len(comparison.regressions)
