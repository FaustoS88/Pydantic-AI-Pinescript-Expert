"""Offline check of the Pine scripts in an answer, and their repair."""

from __future__ import annotations

import logging
import re
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.messages import ModelRequest, RetryFeedbackPart, RetryInfo

from pinescript_expert.pine_rules import check

logger = logging.getLogger(__name__)

# a fence only opens or closes at the start of its own line, so backticks in a Pine string stay code
CLOSING_FENCE = re.compile(r"[ \t]*`{3,}[ \t\r]*")
# a whole v6 script has both; a block missing either is a snippet
VERSION = re.compile(r"^[^\S\n]*//\s*@version\s*=\s*6\b", re.M)
DECLARATION = re.compile(r"^[^\S\n]*(indicator|strategy|library|study)\s*\(", re.M)


def _code_blocks(answer: str) -> Iterator[str]:
    """Yield the contents of each closed fence, including the original line endings."""
    body: list[str] | None = None
    for line in answer.split("\n"):
        if body is None:
            if line.lstrip(" \t").startswith("```"):
                body = []
        elif CLOSING_FENCE.fullmatch(line):
            yield "".join(body)
            body = None
        else:
            body.append(line + "\n")


def script_errors(answer: str) -> list[str] | None:
    """The errors in the answer's scripts, or None when it has no whole v6 script."""
    scripts = [
        textwrap.dedent(block)
        for block in _code_blocks(answer)
        if VERSION.search(block) and DECLARATION.search(block)
    ]
    if not scripts:
        return None
    return [f"line {error.line}: {error.message}" for script in scripts for error in check(script)]


def status_line(answer: str) -> str | None:
    """The line the chat shows under a checked answer."""
    errors = script_errors(answer)
    if errors is None:
        return None
    return (
        f"Basic check still finds errors: {'; '.join(errors)}"
        if errors
        else "Basic check: no errors found"
    )


@dataclass
class Repair(AbstractCapability[Any]):
    """Ask the model once to correct an answer whose scripts have errors.

    When that run fails or brings no whole script, the first answer stays.
    """

    on_status: Callable[[str], None] | None = None

    async def wrap_run(
        self, ctx: RunContext[Any], *, handler: WrapRunHandler
    ) -> AgentRunResult[Any]:
        result = await handler()
        errors = script_errors(result.output)
        if not errors:
            return result

        logger.info("Basic check found errors: %s", "; ".join(errors))
        if self.on_status:
            self.on_status("Basic check found errors, fixing the code...")
        feedback = RetryFeedbackPart(
            content="A check of the Pine script in your answer found these errors:\n"
            + "\n".join(errors)
            + "\n\nThe user has not seen that answer. Answer the question again in full, "
            "with the whole corrected script, and do not mention this check.",
            retry=RetryInfo(cause="model_retry"),
        )
        try:
            # a run without this capability, so a repair does not start another one
            repaired = await ctx.agent.run(
                deps=ctx.deps,
                model=ctx.model,
                message_history=[*result.all_messages(), ModelRequest(parts=[feedback])],
            )
        except Exception as e:
            logger.error("The repair failed, the first answer stays: %s", e)
            return result
        if script_errors(repaired.output) is None:
            logger.warning("The repair has no whole script, the first answer stays")
            return result
        return repaired
