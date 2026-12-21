import asyncio
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from agriflood.agent.evals import Case, score
from agriflood.agent.graph import ask, build_agent
from agriflood.agent.tools import make_tools


class Scripted:
    """Stands in for the LLM: returns the given replies in order."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = replies

    def bind_tools(self, tools: Any) -> "Scripted":
        return self

    async def ainvoke(self, messages: Any) -> AIMessage:
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        # a real model makes a new message each time; add_messages replaces equal ids
        return reply.model_copy(update={"id": None})


def _call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "1"}])


async def _echo(x: int) -> str:
    """Echo."""
    return f"got {x}"


ECHO = StructuredTool.from_function(coroutine=_echo, name="echo", description="Echo.")


def test_tool_result_reaches_the_model_and_is_logged() -> None:
    agent = build_agent(Scripted([_call("echo", x=2), AIMessage(content="two")]), [ECHO])
    out = asyncio.run(ask(agent, "q"))
    assert out == {"answer": "two", "tool_calls": [{"name": "echo", "args": {"x": 2}}]}


def test_step_limit_stops_a_looping_model() -> None:
    agent = build_agent(Scripted([_call("echo", x=1)]), [ECHO], max_steps=3)
    out = asyncio.run(ask(agent, "q"))
    assert "step limit" in out["answer"] and len(out["tool_calls"]) == 3


def test_unknown_tool_is_reported_not_raised() -> None:
    agent = build_agent(Scripted([_call("drop_table"), AIMessage(content="no")]), [ECHO])
    assert asyncio.run(ask(agent, "q"))["answer"] == "no"


def test_new_analysis_needs_confirmation() -> None:
    tools = {t.name: t for t in make_tools(engine=None)}  # type: ignore[arg-type]
    aoi = '{"type":"Polygon","coordinates":[[[80,17],[80.1,17],[80.1,17.1],[80,17]]]}'
    args = {
        "event": "godavari_2022", "start_date": "2022-07-12", "end_date": "2022-07-20",
        "aoi_geojson": aoi,
    }  # fmt: skip
    out = asyncio.run(tools["run_new_analysis"].ainvoke(args))
    assert "did not confirm" in out


def test_only_the_listed_tools_exist() -> None:
    names = {t.name for t in make_tools(engine=None)}  # type: ignore[arg-type]
    assert names == {
        "list_events", "region_impact", "top_affected_regions", "compare_events",
        "get_map_layer_url", "run_new_analysis",
    }  # fmt: skip


def test_scoring() -> None:
    case = Case("q", "region_impact", numbers=(1234.0,), words=("Alpha",))
    out = {"answer": "Alpha lost 1,230 ha", "tool_calls": [{"name": "region_impact"}]}
    assert score(case, out) == {"question": "q", "tool_ok": True, "answer_ok": True}
    refused = score(Case("q", None), {"answer": "I cannot answer that.", "tool_calls": []})
    assert refused["answer_ok"] and refused["tool_ok"]
