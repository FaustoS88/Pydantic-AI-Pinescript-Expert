"""Offline rules for a whole Pine Script v6 script: a first filter, not a compiler.

They catch a missing or repeated declaration, strategy calls outside a strategy,
output calls inside a local block, unbalanced brackets, and argument names that
the function does not take, read from pine_signatures.json, and names of older
versions that v6 does not have. Nothing goes on the network.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# function -> the names of its arguments, from the Pine Script v6 Reference Manual
SIGNATURES: dict[str, frozenset[str]] = {
    name: frozenset(params)
    for name, params in json.loads(
        Path(__file__).with_name("pine_signatures.json").read_text(encoding="utf-8")
    ).items()
}

DECLARATION = re.compile(r"^[ \t]*(indicator|strategy|library|study)[ \t]*\(")
STRATEGY_CALL = re.compile(r"\bstrategy[ \t]*\.[ \t]*\w+[ \t]*\(")
LOCAL_OUTPUT = re.compile(
    r"^[ \t]+(plot|plotshape|plotchar|plotcandle|plotbar|plotarrow"
    r"|hline|fill|bgcolor|barcolor)[ \t]*\("
)
# a dotted name without a bracket matches too: it is read once, not again from each part
CALL_START = re.compile(
    r"\b([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)(?:(?:[ \t]*<([^<>()]*)>)?[ \t]*(\())?"
)
KEYWORD_ARG = re.compile(r"\b([a-zA-Z_]\w*)[ \t]*=(?![=>])")
GENERIC = re.compile(r"^(?P<base>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)<(?P<args>[^<>]*)>$")
IMPORT = re.compile(
    r"^[ \t]*import[ \t]+[^\s/]+/([A-Za-z_]\w*)/\d+[ \t]*(?:as[ \t]+([A-Za-z_]\w*))?",
    re.MULTILINE,
)
BRACKETS = {"(": ")", "[": "]", "{": "}"}
# v4 calls that Pine Script v6 does not have: the code of the rule and the replacement to suggest
REMOVED_CALLS = {
    "study": ("PL010", "indicator()"),
    "security": ("PL011", "request.security()"),
    "tostring": ("PL012", "str.tostring()"),
    "iff": ("PL013", "the ternary operator"),
}
# v4 names that moved into a namespace, such as sma() to ta.sma(); max() and min() went to math.
# range() is left out: in a script of today it is a loop written as in Python, not ta.range()
RENAMED_CALLS = {
    name.partition(".")[2]: name
    for namespace in ("ticker", "request", "ta", "math")
    for name in SIGNATURES
    if name.startswith(f"{namespace}.") and name not in ("ticker.new", "ta.range")
} | {"tickerid": "ticker.new", "tonumber": "str.tonumber"}
DEFINITION = re.compile(r"^(?:(?:export|method)[ \t]+)*([A-Za-z_]\w*)[ \t]*\(", re.MULTILINE)
ARROW = re.compile(r"[ \t\n]*=>")
# a one-line string can go on in the indented lines that follow, up to its closing quote
WRAPPED = {quote: re.compile(rf"(?:\n[ \t][^{quote}\n]*)+{quote}") for quote in "\"'"}


@dataclass(frozen=True)
class Finding:
    """One error in a script, with its rule code."""

    message: str
    line: int
    column: int
    code: str


def _clean(source: str) -> list[str]:
    """Blank out comments and string literals, keeping every line and column in place."""
    out: list[str] = []
    quote = ""
    wrapped_to = 0  # up to here the string is known to go on
    i = 0
    while i < len(source):
        char = source[i]
        if char == "\n":
            # a one-line string ends with its line unless it is wrapped, a triple-quoted one goes on
            if len(quote) == 1 and i >= wrapped_to:
                if wrapped := WRAPPED[quote].match(source, i):
                    wrapped_to = wrapped.end()
                else:
                    quote = ""
            out.append(char)
        elif quote:
            if char == "\\" and source[i + 1 : i + 2] not in ("", "\n"):
                out.append("  ")
                i += 2
                continue
            if source.startswith(quote, i):
                out.append(" " * len(quote))
                i += len(quote)
                quote = ""
                continue
            out.append(" ")
        elif char in "\"'":
            quote = char * 3 if source.startswith(char * 3, i) else char
            out.append(" " * len(quote))
            i += len(quote)
            continue
        elif source.startswith("//", i):
            end = source.find("\n", i)
            end = len(source) if end == -1 else end
            out.append(" " * (end - i))
            i = end
            continue
        else:
            out.append(char)
        i += 1
    return "".join(out).splitlines()


def _calls(line: str):
    """Yield (name, column, [(keyword, column), ...]) for each call that closes on this line."""
    names = {match.end(): match for match in CALL_START.finditer(line) if match.group(3)}
    opened: list[tuple[str, int, list[tuple[str, int]]] | None] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char in BRACKETS:
            match = names.get(index + 1)
            call = None
            if match:
                base, generic = match.group(1), match.group(2)
                name = f"{base}<{generic}>" if generic is not None else base
                call = (name, match.start(1) + 1, [])
            opened.append(call)
        elif char in BRACKETS.values():
            if opened and (call := opened.pop()):
                yield call
        elif opened and opened[-1] and (match := KEYWORD_ARG.match(line, index)):
            opened[-1][2].append((match.group(1), index + 1))
            index = match.end()
            continue
        index += 1


def _imported(source: str) -> set[str]:
    """The namespaces the script binds with its import statements."""
    return {alias or library for library, alias in IMPORT.findall(source)}


def _defined(text: str) -> set[str]:
    """The functions the script defines itself, whose names can be the ones of older versions."""
    starts = {match.end() - 1: match.group(1) for match in DEFINITION.finditer(text)}
    names: set[str] = set()
    opened: list[int] = []
    for index, char in enumerate(text):
        if char in BRACKETS:
            opened.append(index)
        elif char in BRACKETS.values() and opened:
            name = starts.get(opened.pop())
            if name and ARROW.match(text, index + 1):
                names.add(name)
    return names


def _after_a_dot(lines: list[str], number: int, column: int) -> bool:
    """Whether the name at this place belongs to the value before it, which can end a line above."""
    line, end = lines[number - 1], column - 1
    while True:
        while end and line[end - 1] in " \t":
            end -= 1
        if end or number == 1:
            break
        number -= 1
        line = lines[number - 1]
        end = len(line)
    if not end or line[end - 1] != ".":
        return False
    # the dot of a number such as 1. is not one
    start = end - 1
    while start and line[start - 1] in "0123456789":
        start -= 1
    return start == end - 1 or line[start - 1 : start].isalpha() or line[start - 1 : start] == "_"


def _signature(name: str) -> frozenset[str] | None:
    """The argument names of a call, reading a generic entry by its key."""
    entry = SIGNATURES.get(name)
    if entry is not None or "<" not in name:
        return entry
    match = GENERIC.match(name)
    if match is None:
        return None
    count = match.group("args").count(",") + 1
    return SIGNATURES.get(f"{match.group('base')}<{','.join(['type'] * count)}>")


def _unbalanced(lines: list[str]) -> Finding | None:
    stack: list[tuple[str, int, int]] = []
    for number, line in enumerate(lines, start=1):
        for column, char in enumerate(line, start=1):
            if char in BRACKETS:
                stack.append((char, number, column))
            elif char in BRACKETS.values():
                if not stack:
                    return Finding(f"unexpected closing '{char}'", number, column, "PL005")
                opened, open_line, open_column = stack.pop()
                if BRACKETS[opened] != char:
                    return Finding(
                        f"'{opened}' opened at {open_line}:{open_column} is closed by '{char}'",
                        number,
                        column,
                        "PL005",
                    )
    if stack:
        opened, open_line, open_column = stack[-1]
        return Finding(
            f"'{opened}' at {open_line}:{open_column} is never closed",
            open_line,
            open_column,
            "PL005",
        )
    return None


def check(source: str) -> list[Finding]:
    """The errors the offline rules find in a whole script, by line and column."""
    errors: list[Finding] = []
    lines = _clean(source)

    # constants and imports may come before the declaration, so any line can hold it
    declarations = [
        (number, match.group(1))
        for number, line in enumerate(lines, start=1)
        if (match := DECLARATION.match(line))
    ]
    if not declarations:
        first = next((number for number, line in enumerate(lines, start=1) if line.strip()), 1)
        errors.append(
            Finding(
                "no declaration statement: a script needs indicator(), strategy() or library()",
                first,
                1,
                "PL001",
            )
        )
    else:
        if len(declarations) > 1:
            extra = ", ".join(f"{name}() at line {number}" for number, name in declarations[1:])
            errors.append(
                Finding(
                    f"only one declaration statement is allowed, found {extra}",
                    declarations[1][0],
                    1,
                    "PL002",
                )
            )
        # study() is the v4 name of indicator(), so it counts as an indicator declaration
        kind = "indicator" if declarations[0][1] == "study" else declarations[0][1]
        if kind != "strategy":
            for number, line in enumerate(lines, start=1):
                if match := STRATEGY_CALL.search(line):
                    errors.append(
                        Finding(
                            "strategy calls need a strategy() declaration, "
                            f"this script declares {kind}()",
                            number,
                            match.start() + 1,
                            "PL004",
                        )
                    )

    depth = 0
    for number, line in enumerate(lines, start=1):
        # a line inside open brackets goes on with the statement above, not in a local block
        if depth == 0 and (match := LOCAL_OUTPUT.match(line)):
            errors.append(
                Finding(
                    f"'{match.group(1)}' cannot be used inside a local block; "
                    "Pine only accepts output calls at the global scope",
                    number,
                    len(line) - len(line.lstrip()) + 1,
                    "PL007",
                )
            )
        opened = sum(map(line.count, BRACKETS)) - sum(map(line.count, BRACKETS.values()))
        depth = max(0, depth + opened)

    text = "\n".join(lines)
    aliases = _imported(text)
    own = aliases | _defined(text)
    for number, line in enumerate(lines, start=1):
        for function, name_at, keywords in _calls(line):
            # a call on an imported library is not in the table, even under a built-in name
            if "." in function and function.split(".", 1)[0] in aliases:
                continue
            old = REMOVED_CALLS.get(function)
            if old is None and function in RENAMED_CALLS:
                old = ("PL015", f"{RENAMED_CALLS[function]}()")
            # after a dot it is a method, as in prices.copy().max()
            if old and function not in own and not _after_a_dot(lines, number, name_at):
                code, replacement = old
                errors.append(
                    Finding(
                        f"{function}() is not a Pine Script v6 function; use {replacement}",
                        number,
                        name_at,
                        code,
                    )
                )
            accepted = _signature(function)
            if accepted is None:
                continue
            shown = function if len(function) <= 80 else f"{function[:79]}…"
            for name, column in keywords:
                if name in accepted:
                    continue
                if name == "transp":
                    errors.append(
                        Finding(
                            f'"{shown}" has no transp parameter in Pine Script v6; '
                            "use color.new() to set the transparency",
                            number,
                            column,
                            "PL014",
                        )
                    )
                    continue
                message = (
                    f'"{shown}" has no argument named "{name}"'
                    if accepted
                    else f'"{shown}" takes no keyword argument'
                )
                errors.append(Finding(message, number, column, "PL009"))

    if bracket := _unbalanced(lines):
        errors.append(bracket)

    errors.sort(key=lambda finding: (finding.line, finding.column))
    return errors
