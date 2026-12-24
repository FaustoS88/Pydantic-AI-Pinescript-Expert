"""Tests for the offline rules, on the table of argument names the project ships."""

from __future__ import annotations

import time

import pytest

from pinescript_expert.pine_rules import SIGNATURES, Finding, check

STRATEGY = """//@version=6
strategy("s", overlay=true)
if ta.crossover(close, ta.sma(close, 20))
    strategy.entry("L", strategy.long)
"""


def codes(source: str) -> list[str]:
    return [finding.code for finding in check(source)]


def pl009(source: str) -> list[Finding]:
    return [finding for finding in check(source) if finding.code == "PL009"]


class TestDeclaration:
    def test_a_valid_strategy_has_no_errors(self) -> None:
        assert check(STRATEGY) == []

    def test_a_missing_declaration_points_at_the_first_statement(self) -> None:
        [finding] = check("//@version=6\n\nplot(close)\n")
        assert (finding.code, finding.line) == ("PL001", 3)

    @pytest.mark.parametrize(
        "before",
        ['const string TITLE = "A"', "import acme/tools/1 as tools"],
        ids=["constant", "import"],
    )
    def test_a_line_before_the_declaration_is_accepted(self, before: str) -> None:
        assert check(f'//@version=6\n{before}\nindicator("i")\nplot(close)\n') == []

    def test_two_declarations(self) -> None:
        assert "PL002" in codes('//@version=6\nindicator("i")\nstrategy("s")\nplot(close)\n')

    def test_a_strategy_call_in_an_indicator(self) -> None:
        source = (
            '//@version=6\nindicator("i")\nif close > open\n'
            '    strategy.entry("L", strategy.long)\n'
        )
        assert "PL004" in codes(source)


class TestBlocks:
    def test_an_unclosed_parenthesis(self) -> None:
        assert "PL005" in codes('//@version=6\nindicator("i")\nplot(close\n')

    def test_commented_out_code_is_ignored(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n// strategy.entry("L", strategy.long)\nplot(close)\n'
        )
        assert check(source) == []

    def test_string_literals_are_ignored(self) -> None:
        assert check('//@version=6\nindicator("plot( strategy.entry(")\nplot(close)\n') == []

    def test_an_escaped_quote_does_not_end_the_string(self) -> None:
        assert check('//@version=6\nindicator("A \\" (")\nplot(close)\n') == []

    def test_a_triple_quoted_string_spans_its_lines(self) -> None:
        source = '//@version=6\nindicator("i")\nstring s = """\n(\n"""\nplot(close)\n'
        assert check(source) == []
        assert codes(source + "plot(close\n") == ["PL005"]

    def test_plot_is_allowed_in_a_library(self) -> None:
        source = '//@version=6\nlibrary("l")\nexport f(float x) => x * 2\nplot(close)\n'
        assert check(source) == []

    def test_an_output_call_inside_a_local_block(self) -> None:
        [finding] = check('//@version=6\nindicator("i")\nif close > open\n    plotshape(true)\n')
        assert (finding.code, finding.line) == ("PL007", 4)

    def test_an_output_call_at_global_scope_is_fine(self) -> None:
        assert check('//@version=6\nindicator("i")\nplotshape(true)\n') == []

    def test_output_calls_wrapped_inside_brackets_are_not_in_a_local_block(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n'
            "fill(\n    plot(high),\n    plot(low),\n    color=color.new(color.blue, 90)\n)\n"
        )
        assert check(source) == []

    def test_a_wrapped_call_is_not_a_local_block(self) -> None:
        assert check('//@version=6\nindicator("i")\nplot(close,\n     color=color.red)\n') == []


class TestArgumentNames:
    def test_an_accepted_name_is_left_alone(self) -> None:
        assert pl009('//@version=6\nindicator("i")\nplot(close, color=color.red)\n') == []

    def test_a_wrong_name_is_reported_at_its_column(self) -> None:
        [finding] = pl009('//@version=6\nindicator("i")\nplot(close, colr=color.red)\n')
        assert (finding.line, finding.column) == (3, 13)
        assert finding.message == '"plot" has no argument named "colr"'

    def test_a_name_from_another_function_is_reported(self) -> None:
        assert len(pl009('//@version=6\nindicator("i")\nplot(close, length=20)\n')) == 1

    def test_a_keyword_inside_a_nested_call_belongs_to_the_inner_function(self) -> None:
        source = '//@version=6\nindicator("i")\nplot(ta.sma(close, length=20), color=color.red)\n'
        assert pl009(source) == []

    def test_a_wrong_name_in_a_nested_call_is_reported(self) -> None:
        source = '//@version=6\nindicator("i")\nplot(ta.sma(close, lenght=20), color=color.red)\n'
        [finding] = pl009(source)
        assert finding.column == 20
        assert finding.message == '"ta.sma" has no argument named "lenght"'

    def test_a_comparison_is_not_a_keyword_argument(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n'
            "plot(close, color=close == open ? color.red : color.blue)\n"
        )
        assert pl009(source) == []

    def test_a_string_literal_is_not_a_keyword_argument(self) -> None:
        assert pl009('//@version=6\nindicator("i")\nplot(close, title="rsi=70")\n') == []

    def test_a_function_that_takes_no_keyword_argument(self) -> None:
        assert pl009('//@version=6\nindicator("i")\nmath.max(close)\n') == []
        [finding] = pl009('//@version=6\nindicator("i")\nmath.max(foo=close)\n')
        assert finding.message == '"math.max" takes no keyword argument'

    def test_a_function_outside_the_table_is_left_alone(self) -> None:
        assert pl009('//@version=6\nindicator("i")\nfoo(bar=1)\n') == []

    def test_a_generic_constructor_reads_its_generic_entry(self) -> None:
        [finding] = pl009('//@version=6\nindicator("i")\narray.new<int>(sizes=2)\n')
        assert finding.message == '"array.new<int>" has no argument named "sizes"'
        source = '//@version=6\nindicator("i")\narray.new<int>(size=2, initial_value=0)\n'
        assert pl009(source) == []

    def test_a_call_on_an_imported_alias_is_left_alone(self) -> None:
        call = "ta.sma(close, lenght=20)\n"
        assert pl009(f'//@version=6\nindicator("i")\nimport acme/tools/1 as ta\n{call}') == []
        assert len(pl009(f'//@version=6\nindicator("i")\n{call}')) == 1

    def test_an_import_without_an_alias_binds_the_library_name(self) -> None:
        source = '//@version=6\nindicator("i")\nimport acme/ta/1\nta.sma(close, lenght=20)\n'
        assert pl009(source) == []


class TestShippedTable:
    def test_the_module_carries_the_table(self) -> None:
        assert len(SIGNATURES) == 475
        assert "color" in SIGNATURES["plot"]
        assert SIGNATURES["math.max"] == frozenset()


class TestRemovedNames:
    def test_study_is_flagged_on_the_declaration_line(self) -> None:
        [finding] = check('//@version=6\nstudy("i")\nplot(close)\n')
        assert (finding.code, finding.line, finding.column) == ("PL010", 2, 1)

    @pytest.mark.parametrize(
        ("old_call", "code"),
        [
            ('plot(security(syminfo.tickerid, "D", close))', "PL011"),
            ("label.new(bar_index, high, tostring(close))", "PL012"),
            ("plot(iff(close > open, 1, 0))", "PL013"),
            ("plot(close, color=color.red, transp=80)", "PL014"),
        ],
        ids=["security", "tostring", "iff", "transp"],
    )
    def test_a_removed_name_is_reported_on_its_line(self, old_call: str, code: str) -> None:
        source = f'//@version=6\nindicator("i")\n{old_call}\n'
        [finding] = check(source)
        assert (finding.code, finding.line) == (code, 3)

    @pytest.mark.parametrize(
        "v6_body",
        [
            'indicator("i")\nplot(request.security(syminfo.tickerid, "D", close))',
            'indicator("i")\nlabel.new(bar_index, high, str.tostring(close))',
            'indicator("i")\nplot(close > open ? 1 : 0)',
            'indicator("i")\nplot(close, color=color.new(color.red, 80))',
            'indicator("i")\nplot(close, color=color.new(color=color.red, transp=80))',
            'indicator("i")\nsym = input.symbol("AAPL")\nplot(close)',
        ],
        ids=[
            "request.security",
            "str.tostring",
            "ternary",
            "color.new",
            "color.new transp",
            "input.symbol",
        ],
    )
    def test_a_valid_v6_form_is_left_alone(self, v6_body: str) -> None:
        assert check(f"//@version=6\n{v6_body}\n") == []

    @pytest.mark.parametrize(
        ("v4_call", "v6_name"),
        [
            ("sma(close, 14)", "ta.sma()"),
            ("crossover(close, open) ? 1 : 0", "ta.crossover()"),
            ("max(close, open)", "math.max()"),
            ("abs(close - open)", "math.abs()"),
            ('financial("NASDAQ:AAPL", "EPS", "FQ")', "request.financial()"),
            ("heikinashi(syminfo.tickerid)", "ticker.heikinashi()"),
            ('tickerid("NASDAQ", "AAPL")', "ticker.new()"),
            ('tonumber("1")', "str.tonumber()"),
        ],
    )
    def test_a_v4_name_is_reported_with_its_namespace(self, v4_call: str, v6_name: str) -> None:
        [finding] = check(f'//@version=6\nindicator("i")\nx = {v4_call}\n')
        assert (finding.code, finding.line, finding.column) == ("PL015", 3, 5)
        assert finding.message.endswith(f"use {v6_name}")

    @pytest.mark.parametrize(
        "body",
        [
            "sma(float x, int n = math.max(1, 2)) =>\n    ta.sma(x, n)\nplot(sma(close, 14))",
            "sma(float x,\n     int n) => ta.sma(x, n)\nplot(sma(close, 14))",
            "sma(float x, int n)\n  => ta.sma(x, n)\nplot(sma(close, 14))",
            "export max(float a, float b) => a > b ? a : b\nplot(max(close, open))",
            "method max(array<float> a) => a.get(0)\nplot(max(array.from(1.0)))",
            "iff(bool a, float b, float c) => a ? b : c\nplot(iff(close > open, 1, 0))",
            "prices = array.from(1.0, 2.0)\nplot(prices.copy().max())",
            "prices = array.from(1.0, 2.0)\nplot(prices.copy().\n\n     max())",
            "x = ta.\n  sma(close, 14)\nplot(x)",
            "ma1 = array.from(1.0)\ny = ma1.\n  max()\nplot(y)",
            'string tip = "The average\n  range (high - low)\n  and sma (14)"\nplot(close)',
            "for i in range(0, 10)\n    log.info(str.tostring(i))",
            "plot(nz(close[1]) + (na(close) ? 0 : 1))",
        ],
        ids=[
            "own",
            "two lines",
            "arrow below",
            "export",
            "own method",
            "removed name",
            "method",
            "dot above",
            "wrapped name",
            "name with a digit",
            "wrapped string",
            "loop",
            "built in",
        ],
    )
    def test_a_name_that_the_script_can_use_is_left_alone(self, body: str) -> None:
        assert check(f'//@version=6\nindicator("i")\n{body}\n') == []

    def test_an_import_inside_a_string_does_not_hide_a_call(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n'
            'x = """a\nimport a/sma/1 as sma\n"""\nplot(sma(close, 14))\n'
        )
        assert [(finding.code, finding.line) for finding in check(source)] == [("PL015", 6)]

    def test_a_string_without_a_closing_quote_ends_with_its_line(self) -> None:
        source = (
            '//@version=6\nindicator("i")\nx = "open\n    y = sma(close, 14)\nz = ema(close, 9)\n'
        )
        assert [finding.line for finding in check(source)] == [4, 5]

    def test_the_dot_of_a_number_is_not_a_method(self) -> None:
        source = '//@version=6\nindicator("i")\nx = 1.\nsma(close, 14)\n'
        source += "a = array.from(1.0)\ny = a.\n  max()\n"
        assert [finding.line for finding in check(source)] == [4]

    def test_a_case_of_a_switch_defines_nothing(self) -> None:
        source = (
            '//@version=6\nindicator("i")\nx = switch\n'
            "    crossover(close, open) => 1\n    => 0\nplot(x)\n"
        )
        assert [(finding.code, finding.line) for finding in check(source)] == [("PL015", 4)]

    def test_a_transp_argument_of_a_function_outside_the_table_is_left_alone(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n'
            "f(float x, int transp) => x + transp\n"
            "plot(f(close, 10))\n"
        )
        assert check(source) == []

    def test_removed_names_inside_comments_and_strings_are_ignored(self) -> None:
        source = (
            '//@version=6\nindicator("i")\n'
            '// study("x") security() tostring() iff() transp=80\n'
            'string s = "security() tostring() iff() transp=80"\n'
            "plot(close)\n"
        )
        assert check(source) == []


class TestLongLines:
    @pytest.mark.parametrize(
        "line",
        [
            "a." * 30_000,
            "ta.sma(" * 8_500,
            "f(" * 20_000 + ")" * 20_000,
            "f()=>sma(x)\n" * 5_000,
            "x='\n " * 12_000,
            "x='" + "\n        y=1" * 5_000,
            "x='" + "\n " * 29_000 + "'",
            "x=" + " " * 30_000 + "+sma(a)" * 4_000,
        ],
        ids=[
            "dotted name",
            "open calls",
            "nested calls",
            "definitions",
            "open strings",
            "open string",
            "long string",
            "spaces",
        ],
    )
    def test_a_line_of_sixty_thousand_characters_takes_seconds_at_most(self, line: str) -> None:
        started = time.perf_counter()
        check(line)
        assert time.perf_counter() - started < 3

    def test_a_very_long_name_is_shortened_in_the_message(self) -> None:
        [finding] = pl009(f'indicator("i")\nx = array.new<{"a" * 5_000}>(foo=1)\n')
        assert finding.message.startswith('"array.new<aaa') and len(finding.message) < 120

    def test_keywords_belong_to_the_call_that_holds_them(self) -> None:
        source = 'indicator("i")\nplot(ta.sma(close, foo=1), [bar=2], baz=3)\n'
        assert [(f.column, f.message) for f in pl009(source)] == [
            (20, '"ta.sma" has no argument named "foo"'),
            (37, '"plot" has no argument named "baz"'),
        ]
