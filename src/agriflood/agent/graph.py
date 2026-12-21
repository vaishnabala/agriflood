"""A small LangGraph loop: model -> tools -> model, with a step limit and a tool-call log."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

log = logging.getLogger("agriflood.agent")

SYSTEM = """You answer questions about flood impact for two events only:
godavari_2022 (Godavari, July 2022) and assam_2022 (Assam, June 2022).
Rules:
- Every number must come from a tool result of this conversation. Never estimate or recall one.
- Name the source and give the numbers you used. Areas are in hectares (ha).
- These are SAR-threshold estimates, not field-verified; say so when giving areas.
- If the question is outside flood and crop impact for these events, say you cannot answer it.
- If a tool returns no rows, say there is no data. Do not guess."""


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int


def build_agent(
    model: Any, tools: list[BaseTool], *, max_steps: int = 6, tool_timeout_s: float = 30.0
) -> Any:
    """``model`` is any LangChain chat model with ``bind_tools``."""
    by_name = {t.name: t for t in tools}
    bound = model.bind_tools(tools)

    async def think(state: State) -> dict[str, Any]:
        reply = await bound.ainvoke([SystemMessage(SYSTEM), *state["messages"]])
        return {"messages": [reply], "steps": state["steps"] + 1}

    async def act(state: State) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        results = []
        for call in last.tool_calls:
            log.info("tool call %s %s", call["name"], call["args"])
            try:
                if call["name"] not in by_name:
                    raise ValueError(f"unknown tool {call['name']!r}")
                content = await asyncio.wait_for(
                    by_name[call["name"]].ainvoke(call["args"]), tool_timeout_s
                )
            except Exception as exc:  # the model sees the error and may correct itself
                content = f"ERROR {type(exc).__name__}: {exc}"
                log.warning("tool error %s", content)
            results.append(
                ToolMessage(content=str(content), tool_call_id=call["id"], name=call["name"])
            )
        return {"messages": results}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state["steps"] < max_steps:
            return "act"
        return END

    graph = StateGraph(State)
    graph.add_node("think", think)
    graph.add_node("act", act)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", route, ["act", END])
    graph.add_edge("act", "think")
    return graph.compile()


async def ask(agent: Any, question: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
    """Run one question. Returns the answer text and the tool calls that were made."""
    state = await asyncio.wait_for(
        agent.ainvoke({"messages": [HumanMessage(question)], "steps": 0}), timeout_s
    )
    messages = state["messages"]
    calls = [c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    last = messages[-1]
    answer = str(last.content)
    if isinstance(last, AIMessage) and last.tool_calls:
        answer = "I stopped after the step limit without a complete answer."
    return {
        "answer": answer,
        "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls],
    }
