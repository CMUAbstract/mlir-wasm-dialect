"""Unit tests for torture-suite discovery, diagnostics and report aggregation."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

import pytest
from wami import torture
from wami.cc import CcOptions, Compilation, Stage
from wami.dejagnu import parse_directives
from wami.errors import ConfigError
from wami.runner import Captured
from wami.torture import CaseResult, TortureCase, TortureOptions

pytestmark = pytest.mark.unit


def _write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@pytest.fixture
def suite(tmp_path: Path) -> Path:
    root = tmp_path / "execute"
    _write(root / "b.c")
    _write(root / "a.c")
    _write(root / "helper.h")
    _write(root / "execute.exp")
    _write(root / "ieee" / "inf-1.c")
    _write(root / "ieee" / "ieee.exp")
    _write(root / "builtins" / "abs-1.c")
    _write(root / "builtins" / "abs-1-lib.c")
    _write(root / "builtins" / "abs-1.x", "set additional_flags -fno-builtin-abs\n")
    _write(root / "builtins" / "uabs-1.c")
    _write(root / "builtins" / "uabs-1-lib.c")
    _write(
        root / "builtins" / "uabs-1.x",
        'set additional_flags "-fno-builtin-uabs -std=c2y"\nreturn 0\n',
    )
    _write(root / "builtins" / "memcpy-chk.c")
    _write(root / "builtins" / "memcpy-chk-lib.c")
    _write(
        root / "builtins" / "memcpy-chk.x",
        "if { ! [check_effective_target_nonlocal_goto] } {\n    return 1\n}\n",
    )
    _write(root / "builtins" / "lib" / "main.c")
    _write(root / "builtins" / "lib" / "strlen.c")
    return root


def _options(suite_dir: Path, **overrides) -> TortureOptions:
    return TortureOptions(
        suite_dir=suite_dir,
        frontend="llvm",
        report=suite_dir / "report.json",
        **overrides,
    )


def _result(name: str, status: torture.Status = "pass", **fields) -> CaseResult:
    defaults = {"stage": None, "diagnostic": None, "seconds": 0.0}
    return CaseResult(name=name, status=status, **{**defaults, **fields})


class TestDiscover:
    def test_names_tests_by_directory_and_stem_in_sorted_order(self, suite):
        assert [case.name for case in torture.discover(suite)] == [
            "a",
            "b",
            "ieee/inf-1",
            "builtins/abs-1",
            "builtins/memcpy-chk",
            "builtins/uabs-1",
        ]

    def test_top_level_tests_are_single_files_without_suite_flags(self, suite):
        case = torture.discover(suite)[0]

        assert case == TortureCase(name="a", sources=(suite / "a.c",))

    def test_ieee_tests_get_the_flags_of_ieee_exp(self, suite):
        case = next(c for c in torture.discover(suite) if c.name == "ieee/inf-1")

        assert case.suite_flags == ("-fno-inline", "-DSIGNAL_SUPPRESS")

    def test_builtins_tests_link_their_lib_and_the_shared_main(self, suite):
        case = next(c for c in torture.discover(suite) if c.name == "builtins/abs-1")

        assert case.sources == (
            suite / "builtins" / "abs-1.c",
            suite / "builtins" / "abs-1-lib.c",
            suite / "builtins" / "lib" / "main.c",
        )

    def test_builtins_x_file_adds_flags(self, suite):
        cases = {case.name: case for case in torture.discover(suite)}

        assert cases["builtins/abs-1"].suite_flags[-1] == "-fno-builtin-abs"
        assert cases["builtins/uabs-1"].suite_flags[-2:] == (
            "-fno-builtin-uabs",
            "-std=c2y",
        )

    def test_builtins_x_file_requirements_are_recorded(self, suite):
        cases = {case.name: case for case in torture.discover(suite)}

        assert cases["builtins/memcpy-chk"].suite_conditions == (
            "dg-require-effective-target {nonlocal_goto}",
        )
        assert cases["builtins/abs-1"].suite_conditions == ()


class TestSelect:
    def test_no_filter_selects_everything(self, suite):
        cases = torture.discover(suite)

        assert torture.select(cases, (), None) == cases

    def test_any_matching_glob_selects(self, suite):
        selected = torture.select(torture.discover(suite), ("ieee/*", "a"), None)

        assert [case.name for case in selected] == ["a", "ieee/inf-1"]

    def test_only_restricts_to_named_tests_within_the_filter(self, suite):
        selected = torture.select(
            torture.discover(suite), ("builtins/*",), frozenset({"a", "builtins/abs-1"})
        )

        assert [case.name for case in selected] == ["builtins/abs-1"]


class TestCflags:
    def test_later_flags_win_so_order_is_base_harness_suite_test(self, suite):
        case = TortureCase("ieee/x", (suite / "a.c",), ("-fno-inline", "-fno-ipa-ra"))
        directives = parse_directives('/* { dg-options "-O2 -std=gnu89" } */')

        assert torture.cflags_for(
            case, directives, _options(suite, cflags=("-DH",))
        ) == (
            *torture.BASE_CFLAGS,
            "-DH",
            "-fno-inline",
            "-std=gnu89",
        )


def _captured(returncode: int | None, stderr: str = "") -> Captured:
    return Captured(returncode=returncode, stdout="", stderr=stderr, seconds=1.5)


class TestRunCase:
    """How the outcomes of the tools and the program become a status."""

    run_timeout: float

    @pytest.fixture
    def run_case(self, project, tmp_path, monkeypatch):
        def run_case(
            stages: tuple[Stage, ...] = (Stage("clang", _captured(0)),),
            run: Captured | None = None,
            source: str = "int main(void) { return 0; }",
        ) -> CaseResult:
            def fake_compile(env, opts: CcOptions) -> Compilation:
                succeeded = all(stage.outcome.succeeded for stage in stages)
                return Compilation(stages, opts.output if succeeded else None)

            def fake_run(env, module, *, timeout, preopens) -> Captured:
                assert run is not None, "a program that was not built is run"
                self.run_timeout = timeout
                return run

            monkeypatch.setattr(torture, "compile_c", fake_compile)
            monkeypatch.setattr(torture, "run_wasi_module", fake_run)
            case = TortureCase("t", (_write(tmp_path / "t.c", source),))
            opts = _options(tmp_path, run_timeout=10.0, compile_timeout=120.0)
            return torture._run_case(project, case, opts, tmp_path / "work")

        return run_case

    def test_a_program_that_exits_with_zero_passes(self, run_case):
        assert run_case(run=_captured(0)) == _result("t", seconds=3.0)

    @pytest.mark.parametrize(
        ("run", "status", "diagnostic"),
        [
            (_captured(3), "run-fail", "exit code 3"),
            (
                _captured(134, "wasi-executor: trap: unreachable\n"),
                "run-fail",
                "trap: unreachable",
            ),
            (_captured(None), "timeout", "no result within 10s"),
        ],
    )
    def test_a_program_that_does_not(self, run_case, run, status, diagnostic):
        assert run_case(run=run) == _result(
            "t", status, stage="run", diagnostic=diagnostic, seconds=3.0
        )

    @pytest.mark.parametrize(
        ("stage", "outcome", "status", "diagnostic"),
        [
            (
                "clang",
                _captured(1, "t.c:1:1: error: no\n"),
                "compile-fail",
                "error: no",
            ),
            ("wasm-opt", _captured(-11), "compile-fail", None),
            (
                "wasm-ld",
                _captured(1, "wasm-ld: error: undefined symbol: f\n"),
                "link-fail",
                "wasm-ld: error: undefined symbol: f",
            ),
            ("clang", _captured(None), "timeout", "no result within 120s"),
            ("wasm-ld", _captured(None), "timeout", "no result within 120s"),
        ],
    )
    def test_a_failing_tool_is_the_stage_that_failed(
        self, run_case, stage, outcome, status, diagnostic
    ):
        assert run_case(stages=(Stage(stage, outcome),)) == _result(
            "t", status, stage=stage, diagnostic=diagnostic, seconds=1.5
        )

    def test_a_test_for_another_target_is_skipped_without_building_it(self, run_case):
        result = run_case(
            stages=(), source='/* { dg-skip-if "" { ! { i?86-*-* x86_64-*-* } } } */'
        )

        assert (result.status, result.stage, result.seconds) == ("skipped", None, 0.0)
        assert result.conditions

    def test_the_timeout_factor_of_the_test_scales_the_run_only(self, run_case):
        result = run_case(run=_captured(None), source="/* { dg-timeout-factor 4 } */")

        assert self.run_timeout == 40.0
        assert result.diagnostic == "no result within 40s"


class TestFirstDiagnostic:
    def test_prefers_the_first_error_over_earlier_context(self):
        stderr = (
            "In file included from /s/t.c:1:\n"
            "/sysroot/include/setjmp.h:13:2: error: Setjmp support requires EH\n"
            "   13 | #error Setjmp\n"
            "1 error generated.\n"
        )

        assert torture.first_diagnostic(stderr) == "error: Setjmp support requires EH"

    def test_strips_the_source_location_and_the_tool_directory(self):
        assert (
            torture.first_diagnostic(
                "/opt/sdk/bin/wasm-ld: error: t.o: undefined symbol: f\n"
            )
            == "wasm-ld: error: t.o: undefined symbol: f"
        )
        assert (
            torture.first_diagnostic(
                "t.c:3:7: error: use of undeclared identifier 'x'\n"
            )
            == "error: use of undeclared identifier 'x'"
        )

    def test_a_crash_is_described_by_its_fatal_line(self):
        stderr = (
            "LLVM ERROR: LEB is outside Varint32 range\n"
            "PLEASE submit a bug report\nStack dump:\n"
        )

        assert (
            torture.first_diagnostic(stderr)
            == "LLVM ERROR: LEB is outside Varint32 range"
        )

    def test_falls_back_to_the_first_line_with_content(self):
        assert torture.first_diagnostic("\n\nsomething odd\nmore\n") == "something odd"

    def test_silence_has_no_diagnostic(self):
        assert torture.first_diagnostic("\n") is None


class TestNormalizeDiagnostic:
    def test_quoted_names_collapse(self):
        assert torture.normalize_diagnostic(
            "error: use of unknown builtin '__builtin_exit'"
        ) == torture.normalize_diagnostic(
            "error: use of unknown builtin '__builtin_puts'"
        )

    def test_paths_and_numbers_collapse(self):
        assert (
            torture.normalize_diagnostic(
                "wasm-ld: error: /tmp/work-1/a/test.a.o: undefined symbol: tmpnam"
            )
            == "wasm-ld: error: <path>: undefined symbol: tmpnam"
        )
        assert torture.normalize_diagnostic("exit code 3") == "exit code N"

    def test_different_causes_stay_apart(self):
        assert torture.normalize_diagnostic(
            "trap: unreachable"
        ) != torture.normalize_diagnostic("trap: memory access out of bounds")


class TestAggregation:
    RESULTS = (
        _result("a"),
        _result("b", "compile-fail", stage="clang", diagnostic="error: unknown 'x'"),
        _result("c", "compile-fail", stage="clang", diagnostic="error: unknown 'y'"),
        _result("d", "compile-fail", stage="clang", diagnostic="error: nested"),
        _result("e", "run-fail", stage="run", diagnostic="trap: unreachable"),
        _result("f", "timeout", stage="run", diagnostic="no result within 10s"),
        _result("g", "skipped", diagnostic="dg-skip-if {} {*-*-*}"),
    )

    def test_status_counts_list_every_status_in_a_fixed_order(self):
        counts = torture.status_counts(self.RESULTS)

        assert list(counts) == list(torture.STATUSES)
        assert counts == {
            "pass": 1,
            "compile-fail": 3,
            "link-fail": 0,
            "run-fail": 1,
            "timeout": 1,
            "skipped": 1,
        }

    def test_failures_group_by_stage_and_normalized_diagnostic(self):
        groups = torture.failure_groups(self.RESULTS)

        assert [(g.stage, g.diagnostic, g.tests) for g in groups] == [
            ("clang", "error: unknown '_'", ("b", "c")),
            ("clang", "error: nested", ("d",)),
            ("run", "no result within Ns", ("f",)),
            ("run", "trap: unreachable", ("e",)),
        ]

    def test_passes_and_skips_are_not_failure_groups(self):
        assert torture.failure_groups([_result("a"), _result("g", "skipped")]) == ()

    def test_summary_shows_counts_groups_and_examples(self):
        summary = torture.render_summary(self.RESULTS, "llvm")

        assert "7 tests" in summary
        assert "compile-fail      3" in summary
        assert "clang: 3 failing" in summary
        assert "      2  error: unknown '_'\n         b, c\n" in summary
        assert summary.index("clang: 3 failing") < summary.index("run: 2 failing")

    def test_summary_orders_stages_as_the_frontend_runs_them(self):
        results = [
            _result("a", "link-fail", stage="wasm-ld", diagnostic="x"),
            _result("b", "compile-fail", stage="wasm-emit", diagnostic="x"),
            _result("c", "compile-fail", stage="wasm-opt", diagnostic="x"),
            _result("d", "compile-fail", stage="clang-cir", diagnostic="x"),
        ]
        summary = torture.render_summary(results, "cir")

        positions = [
            summary.index(f"{stage}: 1 failing")
            for stage in ("clang-cir", "wasm-opt", "wasm-emit", "wasm-ld")
        ]
        assert positions == sorted(positions)


class TestBaseline:
    BASELINE = {"a": "pass", "b": "pass", "c": "compile-fail", "z": "pass"}

    def test_expected_passes_are_the_baseline_passes_among_the_tests_run(self):
        comparison = torture.compare_with_baseline(
            [_result("a"), _result("b"), _result("c")], self.BASELINE
        )

        assert comparison.expected_to_pass == 2
        assert comparison.passing == 2
        assert comparison.regressions == ()
        assert comparison.absent == ("z",)

    def test_a_test_the_baseline_never_saw_is_not_expected_to_pass(self):
        new = _result("new", "run-fail", stage="run")

        assert torture.compare_with_baseline([new], self.BASELINE).expected_to_pass == 0

    def test_an_expected_pass_that_fails_is_a_regression(self):
        broken = _result("b", "run-fail", stage="run", diagnostic="trap: unreachable")
        comparison = torture.compare_with_baseline(
            [_result("a"), broken], self.BASELINE
        )

        assert comparison.regressions == (broken,)
        assert comparison.passing == 1

    def test_failing_where_the_baseline_fails_is_not_a_regression(self):
        still_failing = _result("c", "compile-fail", stage="clang-cir")

        assert (
            torture.compare_with_baseline([still_failing], self.BASELINE).regressions
            == ()
        )

    def test_summary_lists_regressions(self):
        broken = _result("b", "run-fail", stage="run", diagnostic="trap: unreachable")
        comparison = torture.compare_with_baseline(
            [_result("a"), broken], self.BASELINE
        )
        summary = torture.render_summary([_result("a"), broken], "cir", comparison)

        assert "baseline: 1 of 2 expected passes pass, 1 regressions" in summary
        assert "REGRESSION b: run-fail [run] trap: unreachable" in summary
        assert "2 baseline tests not in this run: c, z" in summary


def _git(directory: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    return subprocess.run(
        ["git", "-C", directory, *identity, *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
class TestSuiteCommit:
    @pytest.fixture
    def commit(self, suite: Path) -> str:
        _git(suite.parent, "init", "-q")
        _git(suite.parent, "add", "execute")
        _git(suite.parent, "commit", "-q", "-m", "suite", "--no-gpg-sign")
        return _git(suite.parent, "rev-parse", "HEAD")

    def test_a_directory_of_a_checkout_has_its_commit(self, suite, commit):
        assert torture.suite_commit(suite) == commit
        assert torture.suite_commit(suite.parent) == commit

    def test_an_untracked_directory_in_a_checkout_has_none(self, suite, commit):
        assert torture.suite_commit(_write(suite / "new" / "x.c").parent) is None

    def test_a_directory_outside_of_git_has_none(self, suite):
        assert torture.suite_commit(suite) is None


class TestRequireComparable:
    @pytest.fixture
    def baseline_of(self, tmp_path):
        def baseline_of(opts: TortureOptions, commit: str | None) -> torture.Baseline:
            document = torture.report_document(opts, commit, [_result("a")], None)
            return torture.read_baseline(
                _write(tmp_path / "base.json", json.dumps(document))
            )

        return baseline_of

    def test_the_same_build_at_the_same_commit_may_lie_elsewhere(
        self, suite, tmp_path, baseline_of, caplog
    ):
        baseline = baseline_of(_options(tmp_path), "cf1")

        with caplog.at_level(logging.WARNING):
            torture.require_comparable(baseline, _options(suite), "cf1")
        assert caplog.messages == []

    def test_another_commit_is_refused(self, suite, baseline_of):
        baseline = baseline_of(_options(suite), "cf1")

        with pytest.raises(ConfigError, match="another suite commit: cf1, not cf2"):
            torture.require_comparable(baseline, _options(suite), "cf2")

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"cflags": ("-DX",)}, "another --cflags"),
            ({"libraries": ("m",)}, "another --libraries"),
        ],
    )
    def test_other_build_options_are_refused(
        self, suite, baseline_of, overrides, message
    ):
        baseline = baseline_of(_options(suite), "cf1")

        with pytest.raises(ConfigError, match=message):
            torture.require_comparable(baseline, _options(suite, **overrides), "cf1")

    def test_another_path_of_an_unknown_commit_is_a_warning(
        self, suite, tmp_path, baseline_of, caplog
    ):
        baseline = baseline_of(_options(tmp_path), None)

        with caplog.at_level(logging.WARNING):
            torture.require_comparable(baseline, _options(suite), "cf1")
        assert "may hold other tests" in caplog.text

    def test_a_report_without_build_options_is_a_configuration_error(self, tmp_path):
        report = _write(tmp_path / "x.json", '{"tests": []}')

        with pytest.raises(ConfigError, match="how its tests were built"):
            torture.read_baseline(report)


class TestReport:
    def test_document_round_trips_through_the_readers(self, suite, tmp_path):
        results = [
            _result("a"),
            _result("b", "run-fail", stage="run", diagnostic="exit code 1"),
            _result("c", "skipped", diagnostic="dg-skip-if {} {*-*-*}"),
            _result("d", "timeout", stage="run"),
        ]
        report = tmp_path / "report.json"
        report.write_text(
            json.dumps(torture.report_document(_options(suite), None, results, None))
        )

        assert torture.statuses_in_report(report) == {
            "a": "pass",
            "b": "run-fail",
            "c": "skipped",
            "d": "timeout",
        }
        assert torture.failures_in_report(report) == {"b", "d"}

    def test_document_records_how_the_suite_was_built(self, suite):
        document = torture.report_document(
            _options(suite, cflags=("-DX",), libraries=("setjmp",)),
            "cf12239e",
            [_result("a")],
            None,
        )

        assert document["frontend"] == "llvm"
        assert document["suite"] == str(suite)
        assert document["suite_commit"] == "cf12239e"
        assert document["cflags"] == [*torture.BASE_CFLAGS, "-DX"]
        assert document["libraries"] == ["setjmp"]
        assert document["summary"] == torture.status_counts([_result("a")])

    def test_document_carries_the_baseline_comparison(self, suite, tmp_path):
        broken = _result("b", "run-fail", stage="run")
        comparison = torture.compare_with_baseline([broken], {"b": "pass", "z": "pass"})
        document = torture.report_document(
            _options(suite, baseline=tmp_path / "base.json"),
            None,
            [broken],
            comparison,
        )

        assert document["baseline"] == {
            "report": str(tmp_path / "base.json"),
            "expected_to_pass": 1,
            "passing": 0,
            "regressions": ["b"],
            "absent": ["z"],
        }

    def test_a_file_that_is_not_a_report_is_a_configuration_error(self, tmp_path):
        not_a_report = _write(tmp_path / "x.json", '{"results": []}')

        with pytest.raises(ConfigError, match="not a wami torture report"):
            torture.statuses_in_report(not_a_report)

    def test_summary_is_written_next_to_the_report(self):
        assert torture.summary_path(Path("results/torture/llvm.json")) == Path(
            "results/torture/llvm.summary.txt"
        )
