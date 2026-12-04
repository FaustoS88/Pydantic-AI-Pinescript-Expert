"""Offline check of the Pine scripts in an answer, and their repair, when pinelint is installed."""

from __future__ import annotations

import logging
import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapRunHandler
from pydantic_ai.messages import ModelRequest, RetryFeedbackPart, RetryInfo

try:
    from pinelint import check_source
except ImportError:
    check_source = None

logger = logging.getLogger(__name__)

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
# a whole v6 script has both; a block without them is a snippet
VERSION = re.compile(r"^\s*//\s*@version\s*=\s*6\b", re.M)
DECLARATION = re.compile(r"^\s*(indicator|strategy|library)\s*\(", re.M)


def script_errors(answer: str) -> list[str] | None:
    """The errors in the answer's scripts, or None when there is nothing to check or no pinelint."""
    scripts = [
        textwrap.dedent(block)
        for block in CODE_BLOCK.findall(answer)
        if VERSION.search(block) and DECLARATION.search(block)
    ]
    if check_source is None or not scripts:
        return None
    return [
        f"line {error.line}: {error.message}"
        for script in scripts
        for error in check_source(script, offline=True).errors
        # PL001 is left out: it also rejects a constant before the declaration, and that compiles
        if error.code != "PL001"
    ]


def status_line(answer: str) -> str | None:
    """The line the chat shows under a checked answer."""
    errors = script_errors(answer)
    if errors is None:
        return None
    return f"Validation still not OK: {'; '.join(errors)}" if errors else "Validation OK"


@dataclass
class Repair(AbstractCapability[Any]):
    """Ask the model once to correct an answer whose scripts have errors.

    When that run fails or brings no answer, the first answer stays.
    """

    on_status: Callable[[str], None] | None = None

    async def wrap_run(
        self, ctx: RunContext[Any], *, handler: WrapRunHandler
    ) -> AgentRunResult[Any]:
        result = await handler()
        errors = script_errors(result.output)
        if not errors:
            return result

        logger.info("Validation not OK: %s", "; ".join(errors))
        if self.on_status:
            self.on_status("Validation not OK, fixing the code...")
        feedback = RetryFeedbackPart(
            content="A check of the Pine script in your answer found these errors:\n"
            + "\n".join(errors)
            + "\n\nThe user has not seen that answer. Answer the question again in full, "
            "with the whole corrected script, and do not mention this check.",
            retry=RetryInfo(cause="model_retry"),
        )
        try:
            # a run without this capability, so a repair does not start another one
            return await ctx.agent.run(
                deps=ctx.deps,
                model=ctx.model,
                message_history=[*result.all_messages(), ModelRequest(parts=[feedback])],
            )
        except Exception as e:
            logger.error("The repair failed, the first answer stays: %s", e)
            return result
