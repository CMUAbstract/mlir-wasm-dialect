"""Unit tests for the DejaGnu directive subset used by the torture suite."""

from __future__ import annotations

import pytest
from wami.dejagnu import (
    Directive,
    directives_in,
    flags_for_clang,
    parse_directives,
    selector_holds,
    tcl_words,
)

pytestmark = pytest.mark.unit


class TestTclWords:
    def test_quotes_and_braces_group_words_and_are_removed(self):
        assert tcl_words('"requires io" { avr-*-* } bare') == (
            "requires io",
            "avr-*-*",
            "bare",
        )

    def test_braces_nest(self):
        assert tcl_words("{ target { ! { a b } } } tail") == (
            "target { ! { a b } }",
            "tail",
        )

    def test_unterminated_groups_extend_to_the_end(self):
        assert tcl_words('"open') == ("open",)


class TestSelector:
    @pytest.mark.parametrize(
        ("selector", "expected"),
        [
            ("", True),
            ("*-*-*", True),
            ("wasm32-*-*", True),
            ("avr-*-*", False),
            ('"avr-*-*"', False),
            ("i?86-*-* x86_64-*-*", False),
            ("! { i?86-*-* x86_64-*-* }", True),
            ("target int128", True),
            ("target { ! signal }", True),
            ("freestanding", False),
            ("target { { i?86-*-* x86_64-*-* } && ia32 }", False),
            ("int32plus && int128", True),
            ("avr-*-* || int32plus", True),
        ],
    )
    def test_known_targets_decide(self, selector, expected):
        assert selector_holds(selector) is expected

    @pytest.mark.parametrize(
        "selector",
        ["trampolines", "! size20plus", "int32plus && fpic", "avr-*-* || fpic"],
    )
    def test_unknown_keywords_leave_the_answer_open(self, selector):
        assert selector_holds(selector) is None

    def test_a_known_operand_can_settle_an_expression_with_unknowns(self):
        assert selector_holds("fpic && avr-*-*") is False
        assert selector_holds("fpic || *-*-*") is True

    def test_facts_are_injectable(self):
        assert selector_holds("! trampolines", {"trampolines": False}) is True


class TestFlagsForClang:
    def test_keeps_feature_define_standard_and_warning_flags(self):
        flags = ("-fwrapv", "-DX=1", "-std=gnu89", "-Wno-psabi", "-fno-builtin-abs")

        assert flags_for_clang(flags) == flags

    def test_drops_optimization_levels_machine_and_linker_flags(self):
        assert flags_for_clang(("-O2", "-Og", "-msse2", "-Wl,-u,_printf_float")) == ()

    def test_drops_gcc_only_optimizer_switches(self):
        assert flags_for_clang(("-fno-tree-dse", "-fno-ipa-ra", "-fno-inline")) == (
            "-fno-inline",
        )

    def test_permissive_becomes_the_diagnostics_it_downgrades(self):
        translated = flags_for_clang(("-fpermissive",))

        assert "-fpermissive" not in translated
        assert "-Wno-error=implicit-function-declaration" in translated
        assert all(flag.startswith("-Wno-error=") for flag in translated)


class TestParseDirectives:
    def test_a_file_without_directives_asks_for_nothing(self):
        directives = parse_directives("int main(void) { return 0; }\n")

        assert directives.options == ()
        assert directives.timeout_factor == 1.0
        assert directives.conditions == ()
        assert directives.skip_reason(("-O0",)) is None

    def test_additional_options_accumulate(self):
        source = """
        /* { dg-additional-options "-std=gnu89" } */
        /* { dg-additional-options "-fwrapv -fno-inline" } */
        """

        assert parse_directives(source).options == (
            "-std=gnu89",
            "-fwrapv",
            "-fno-inline",
        )

    def test_dg_options_replaces_what_came_before(self):
        source = """
        /* { dg-additional-options "-fwrapv" } */
        /* { dg-options "-fgnu89-inline" } */
        """

        assert parse_directives(source).options == ("-fgnu89-inline",)

    def test_braced_option_lists_are_unquoted(self):
        assert parse_directives('/* { dg-options { "-fwrapv" } } */').options == (
            "-fwrapv",
        )

    def test_options_for_other_targets_are_ignored(self):
        source = """
        /* { dg-options "-mno-mmx" { target { x86_64-*-* i?86-*-* } } } */
        /* { dg-additional-options "-fpic" { target fpic } } */
        """

        assert parse_directives(source).options == ()

    def test_options_for_a_matching_target_apply(self):
        source = '/* { dg-additional-options "-DSIGNAL_SUPPRESS" { target { ! signal } } } */'

        assert parse_directives(source).options == ("-DSIGNAL_SUPPRESS",)

    def test_timeout_factor(self):
        assert parse_directives("/* { dg-timeout-factor 4 } */").timeout_factor == 4.0

    def test_conditions_are_recorded_verbatim_even_when_undecidable(self):
        source = """
        /* { dg-require-effective-target trampolines } */
        /* { dg-skip-if "requires io" { freestanding } }  */
        /* { dg-xfail-run-if "can cause stack underflow" { amdgcn-*-* } } */
        """
        directives = parse_directives(source)

        assert directives.conditions == (
            "dg-require-effective-target {trampolines}",
            "dg-skip-if {requires io} {freestanding}",
            "dg-xfail-run-if {can cause stack underflow} {amdgcn-*-*}",
        )
        assert directives.skip_reason(("-O0",)) is None

    def test_directives_spanning_comment_lines_are_found(self):
        source = """/* { dg-do run }
           { dg-skip-if "AVR doubles are floats" { avr-*-* } } */"""

        assert [d.name for d in directives_in(source)] == ["dg-do", "dg-skip-if"]


class TestSkipReason:
    def test_skip_if_for_everything_but_x86_skips(self):
        directives = parse_directives(
            '/* { dg-skip-if "" { ! { i?86-*-* x86_64-*-* } } } */'
        )

        assert directives.skip_reason(("-O0",)) == (
            "dg-skip-if {} {! { i?86-*-* x86_64-*-* }}"
        )

    def test_skip_if_limited_to_flags_that_are_not_in_use(self):
        directives = parse_directives(
            '/* { dg-skip-if "requires higher optimization" { *-*-* } "-O1" "" } */'
        )

        assert directives.skip_reason(("-O0", "-w")) is None
        assert directives.skip_reason(("-O1",)) is not None

    def test_skip_if_excluded_flag_keeps_the_test(self):
        directives = parse_directives(
            '/* { dg-skip-if "memory tight" { *-*-* } { "*" } { "-Os" } } */'
        )

        assert directives.skip_reason(("-O0",)) is not None
        assert directives.skip_reason(("-Os",)) is None

    def test_requirement_known_to_be_missing_skips(self):
        directives = parse_directives("/* { dg-require-effective-target signal } */")

        assert directives.skip_reason(()) == "dg-require-effective-target {signal}"

    def test_run_restricted_to_an_absent_target_skips(self):
        absent = parse_directives("/* { dg-do run { target ia32 } } */")
        present = parse_directives("/* { dg-do run { target int128 } } */")

        assert absent.skip_reason(()) == "dg-do {run} {target ia32}"
        assert present.skip_reason(()) is None


def test_directive_renders_with_tcl_grouping():
    assert str(Directive("dg-skip-if", ("a b", "c"))) == "dg-skip-if {a b} {c}"
