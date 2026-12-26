"""The subset of DejaGnu ``dg-`` directives that gcc.c-torture/execute relies on."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

# What GCC's testsuite would call the platform `wami cc` targets.
TARGET_TRIPLE = "wasm32-unknown-wasi"

# Effective-target keywords whose answer on wasm32-wasi is certain. A keyword
# missing here is unknown, and an unknown never skips a test or adds a flag:
# such tests run and their outcome speaks for itself.
EFFECTIVE_TARGETS: Mapping[str, bool] = {
    "int32": True,
    "int32plus": True,
    "int128": True,
    "longlong64": True,
    "double64": True,
    "double64plus": True,
    "stdint_types": True,
    "c99_runtime": True,
    "freestanding": False,
    "signal": False,
    "ia32": False,
    "sse2_runtime": False,
    "newlib_nano_io": False,
}

# Accepted by GCC only; clang rejects each with "unknown argument".
_GCC_ONLY_F_FLAGS = frozenset(
    {
        "-fno-dce",
        "-fno-early-inlining",
        "-fno-ipa-ra",
        "-fno-ira-share-spill-slots",
        "-fno-tree-bit-ccp",
        "-fno-tree-ccp",
        "-fno-tree-coalesce-vars",
        "-fno-tree-dominator-opts",
        "-fno-tree-dse",
        "-fno-tree-loop-distribute-patterns",
        "-foptimize-strlen",
        "-ftree-loop-distribution",
    }
)
# GCC's -fpermissive turns these C errors back into warnings; clang accepts the
# flag but gives it no effect, so each diagnostic is downgraded by name.
_CLANG_SPELLING: Mapping[str, tuple[str, ...]] = {
    "-fpermissive": (
        "-Wno-error=implicit-function-declaration",
        "-Wno-error=implicit-int",
        "-Wno-error=int-conversion",
        "-Wno-error=incompatible-pointer-types",
        "-Wno-error=return-mismatch",
    ),
}
_PASSED_THROUGH_PREFIXES = ("-D", "-U", "-std=", "-f", "-W")
_DRIVER_PASSTHROUGH_PREFIXES = ("-Wl,", "-Wa,", "-Wp,")

_DIRECTIVE_START = re.compile(r"\{\s*(dg-[a-z-]+)")
_SELECTOR_TOKEN = re.compile(r"\{|\}|!|&&|\|\||\"[^\"]*\"|[^\s{}!&|\"]+")
_SELECTOR_KEYWORDS = ("target", "xfail")


def flags_for_clang(flags: Sequence[str]) -> tuple[str, ...]:
    """Keep the ``-f``/``-D``/``-std``/``-W`` flags that clang understands.

    Optimization levels are dropped because the suite is compiled at one
    level chosen by the harness; ``-m`` flags address other architectures.
    """
    return tuple(
        spelling
        for flag in flags
        if flag.startswith(_PASSED_THROUGH_PREFIXES)
        and not flag.startswith(_DRIVER_PASSTHROUGH_PREFIXES)
        and flag not in _GCC_ONLY_F_FLAGS
        for spelling in _CLANG_SPELLING.get(flag, (flag,))
    )


def _closing_brace(text: str, opening: int) -> int:
    depth = 0
    for position in range(opening, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return position
    return len(text)


def tcl_words(text: str) -> tuple[str, ...]:
    """Split like Tcl does: quotes and balanced braces group, and are removed."""
    words: list[str] = []
    position = 0
    while position < len(text):
        char = text[position]
        if char.isspace():
            position += 1
        elif char == "{":
            end = _closing_brace(text, position)
            words.append(text[position + 1 : end].strip())
            position = end + 1
        elif char == '"':
            end = text.find('"', position + 1)
            end = len(text) if end < 0 else end
            words.append(text[position + 1 : end])
            position = end + 1
        else:
            end = position
            while end < len(text) and not text[end].isspace():
                end += 1
            words.append(text[position:end])
            position = end
    return tuple(words)


def _is_target_triple_pattern(word: str) -> bool:
    return word.count("-") >= 2


def _negation(value: bool | None) -> bool | None:
    return None if value is None else not value


def _conjunction(values: Sequence[bool | None]) -> bool | None:
    if any(value is False for value in values):
        return False
    return None if any(value is None for value in values) else True


def _disjunction(values: Sequence[bool | None]) -> bool | None:
    if any(value is True for value in values):
        return True
    return None if any(value is None for value in values) else False


class _SelectorParser:
    """Recursive descent over ``! a && { b || c-*-* d-*-* }``; juxtaposition is OR."""

    def __init__(self, tokens: Sequence[str], facts: Mapping[str, bool]) -> None:
        self._tokens = list(tokens)
        self._position = 0
        self._facts = facts

    def _peek(self) -> str | None:
        return (
            self._tokens[self._position] if self._position < len(self._tokens) else None
        )

    def _take(self) -> str:
        token = self._tokens[self._position]
        self._position += 1
        return token

    def alternatives(self) -> bool | None:
        values = [self._conjunction()]
        while self._peek() not in (None, "}"):
            if self._peek() == "||":
                self._take()
            values.append(self._conjunction())
        return _disjunction(values)

    def _conjunction(self) -> bool | None:
        values = [self._operand()]
        while self._peek() == "&&":
            self._take()
            values.append(self._operand())
        return _conjunction(values)

    def _operand(self) -> bool | None:
        if self._peek() is None:
            return None
        token = self._take()
        if token == "!":
            return _negation(self._operand())
        if token == "{":
            value = self.alternatives()
            if self._peek() == "}":
                self._take()
            return value
        word = token.strip('"')
        if _is_target_triple_pattern(word):
            return fnmatchcase(TARGET_TRIPLE, word)
        return self._facts.get(word)


def selector_holds(
    selector: str, facts: Mapping[str, bool] = EFFECTIVE_TARGETS
) -> bool | None:
    """Evaluate a target selector; ``None`` when it hinges on an unknown keyword."""
    tokens = _SELECTOR_TOKEN.findall(selector)
    if tokens and tokens[0] in _SELECTOR_KEYWORDS:
        tokens = tokens[1:]
    if not tokens:
        return True
    return _SelectorParser(tokens, facts).alternatives()


@dataclass(frozen=True)
class Directive:
    name: str
    arguments: tuple[str, ...]

    def __str__(self) -> str:
        return " ".join([self.name, *(f"{{{arg}}}" for arg in self.arguments)])


def directives_in(source: str) -> Iterator[Directive]:
    for start in _DIRECTIVE_START.finditer(source):
        end = _closing_brace(source, start.start())
        yield Directive(start[1], tcl_words(source[start.end() : end]))


def _argument(directive: Directive, index: int) -> str:
    return directive.arguments[index] if index < len(directive.arguments) else ""


def _flag_patterns(directive: Directive, index: int) -> tuple[str, ...]:
    return tcl_words(_argument(directive, index))


def _any_flag_matches(patterns: Sequence[str], flags: Sequence[str]) -> bool:
    return any(fnmatchcase(flag, pattern) for pattern in patterns for flag in flags)


def _skip_if_applies(directive: Directive, flags: Sequence[str]) -> bool:
    """``dg-skip-if comment selector [include-flags [exclude-flags]]``."""
    if selector_holds(_argument(directive, 1)) is not True:
        return False
    include = _flag_patterns(directive, 2) if len(directive.arguments) > 2 else ("*",)
    exclude = _flag_patterns(directive, 3)
    return _any_flag_matches(include, flags) and not _any_flag_matches(exclude, flags)


@dataclass(frozen=True)
class ParsedDirectives:
    """What a test's ``dg-`` comments ask of the harness.

    ``conditions`` holds every skip / require / xfail directive verbatim, for
    the report; ``skip_candidates`` the ones this module can evaluate.
    """

    options: tuple[str, ...] = ()
    timeout_factor: float = 1.0
    conditions: tuple[str, ...] = ()
    skip_candidates: tuple[Directive, ...] = ()

    def skip_reason(self, flags: Sequence[str]) -> str | None:
        """Why the test does not apply to the target when built with ``flags``."""
        for directive in self.skip_candidates:
            if directive.name == "dg-skip-if":
                if _skip_if_applies(directive, flags):
                    return str(directive)
            elif directive.name == "dg-do":
                if selector_holds(_argument(directive, 1)) is False:
                    return str(directive)
            elif EFFECTIVE_TARGETS.get(_argument(directive, 0)) is False:
                return str(directive)
        return None


_OPTION_DIRECTIVES = ("dg-options", "dg-additional-options")
_SKIP_DIRECTIVES = ("dg-skip-if", "dg-do", "dg-require-effective-target")
_RECORDED_PREFIXES = ("dg-skip-if", "dg-require-", "dg-xfail-")


def parse_directives(source: str) -> ParsedDirectives:
    options: list[str] = []
    timeout_factor = 1.0
    conditions: list[str] = []
    skip_candidates: list[Directive] = []

    for directive in directives_in(source):
        if directive.name in _OPTION_DIRECTIVES:
            if selector_holds(_argument(directive, 1)) is not True:
                continue
            if directive.name == "dg-options":
                options.clear()
            options.extend(tcl_words(_argument(directive, 0)))
        elif directive.name == "dg-timeout-factor":
            timeout_factor = float(_argument(directive, 0))
        if directive.name in _SKIP_DIRECTIVES:
            skip_candidates.append(directive)
        if directive.name.startswith(_RECORDED_PREFIXES):
            conditions.append(str(directive))

    return ParsedDirectives(
        options=tuple(options),
        timeout_factor=timeout_factor,
        conditions=tuple(conditions),
        skip_candidates=tuple(skip_candidates),
    )
