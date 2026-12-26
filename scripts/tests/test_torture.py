"""Unit tests for torture-suite discovery, diagnostics and report aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from wami import torture
from wami.dejagnu import parse_directives
from wami.errors import ConfigError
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
            json.dumps(torture.report_document(_options(suite), results, None))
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
            [_result("a")],
            None,
        )

        assert document["frontend"] == "llvm"
        assert document["cflags"] == [*torture.BASE_CFLAGS, "-DX"]
        assert document["libraries"] == ["setjmp"]
        assert document["summary"] == torture.status_counts([_result("a")])

    def test_document_carries_the_baseline_comparison(self, suite, tmp_path):
        broken = _result("b", "run-fail", stage="run")
        comparison = torture.compare_with_baseline([broken], {"b": "pass", "z": "pass"})
        document = torture.report_document(
            _options(suite, baseline=tmp_path / "base.json"), [broken], comparison
        )

        assert document["baseline"] == {
            "report": str(tmp_path / "base.json"),
            "expected_to_pass": 1,
            "passing": 0,
            "regressions": ["b"],
        }

    def test_a_file_that_is_not_a_report_is_a_configuration_error(self, tmp_path):
        not_a_report = _write(tmp_path / "x.json", '{"results": []}')

        with pytest.raises(ConfigError, match="not a wami torture report"):
            torture.statuses_in_report(not_a_report)

    def test_summary_is_written_next_to_the_report(self):
        assert torture.summary_path(Path("results/torture/llvm.json")) == Path(
            "results/torture/llvm.summary.txt"
        )
