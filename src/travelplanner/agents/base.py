"""The tool-calling loop shared by the worker agents.

Each worker is a small ReAct loop: the model calls tools, sees compact results, and ends by calling its
typed ``submit_*`` tool. The submit arguments are validated with Pydantic; a validation error goes back
to the model as a tool message so it can correct itself. If the step budget runs out, one final call
forces the submit tool.
"""

from __future__ import annotations

import time
from typing import TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ValidationError

from travelplanner.context import RunContext
from travelplanner.tools.common import compact

T = TypeVar("T", bound=BaseModel)


def submit_tool(name: str, schema: type[BaseModel], description: str) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda **_: "submitted", name=name, args_schema=schema, description=description
    )


async def ainvoke_logged(ctx: RunContext, agent: str, runnable, messages: list[BaseMessage]) -> AIMessage:
    t = time.perf_counter()
    msg = await runnable.ainvoke(messages)
    ctx.record_llm(agent, msg, (time.perf_counter() - t) * 1000)
    return msg


async def run_tool_agent(
    *,
    ctx: RunContext,
    agent: str,
    llm,
    tools: list[BaseTool],
    submit: StructuredTool,
    schema: type[T],
    system: str,
    user: str,
    max_steps: int,
) -> T:
    messages: list[BaseMessage] = [SystemMessage(system), HumanMessage(user)]
    bound = llm.bind_tools([*tools, submit])
    by_name = {t.name: t for t in tools}
    for _ in range(max_steps):
        ai = await ainvoke_logged(ctx, agent, bound, messages)
        messages.append(ai)
        if not ai.tool_calls:
            messages.append(HumanMessage(f"Use the tools, then call {submit.name} with your final selection."))
            continue
        for tc in ai.tool_calls:
            if tc["name"] == submit.name:
                try:
                    return schema(**tc["args"])
                except ValidationError as exc:
                    messages.append(
                        ToolMessage(
                            compact({"error": f"invalid submission: {exc.errors()[:3]}"}), tool_call_id=tc["id"]
                        )
                    )
                    continue
            tool = by_name.get(tc["name"])
            if tool is None:
                out = compact({"error": f"unknown tool {tc['name']}"})
            else:
                try:
                    out = await tool.ainvoke(tc["args"])
                except Exception as exc:  # tool failures are reported to the model, not raised
                    out = compact({"error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            messages.append(ToolMessage(out if isinstance(out, str) else compact(out), tool_call_id=tc["id"]))
    ctx.emit(agent, "info", "forced_submit", detail="step budget reached")
    forced = llm.bind_tools([submit], tool_choice=submit.name)
    ai = await ainvoke_logged(ctx, agent, forced, [*messages, HumanMessage(f"Call {submit.name} now.")])
    return schema(**ai.tool_calls[0]["args"])
