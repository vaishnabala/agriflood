"""Ask the GIS agent, or run its evaluation.

Usage: uv run python scripts/agent_cli.py "question..."
       uv run python scripts/agent_cli.py --eval
Needs a running Ollama (AGENT_MODEL, default qwen2.5:3b) and a read-only database login
(AGENT_DATABASE_URL; create it with scripts/create_reader.py).
"""

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from agriflood.agent.evals import build_cases, score
from agriflood.agent.graph import ask, build_agent
from agriflood.agent.tools import make_tools
from agriflood.api import db
from agriflood.api.app import AnalysisRequest

ROOT = Path(__file__).resolve().parents[1]


def confirm(request: AnalysisRequest) -> bool:
    if not sys.stdin.isatty():
        return False
    return input(f"Start a new analysis for {request.event}? [y/N] ").strip().lower() == "y"


async def main(args: list[str]) -> None:
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    name = os.environ.get("AGENT_MODEL", "qwen2.5:3b")
    model = ChatOllama(model=name, temperature=0, seed=42, num_ctx=4096)
    engine = db.make_engine(os.environ["AGENT_DATABASE_URL"])
    agent = build_agent(model, make_tools(engine, confirm=confirm))
    if args != ["--eval"]:
        out = await ask(agent, " ".join(args), timeout_s=600)
        print(out["answer"])
        return
    results: list[dict[str, Any]] = []
    for case in await build_cases(engine):
        t0 = time.time()
        try:
            out = await ask(agent, case.question, timeout_s=600)
        except Exception as exc:
            out = {"answer": f"ERROR {type(exc).__name__}: {exc}", "tool_calls": []}
        results.append({**score(case, out), "seconds": round(time.time() - t0, 1), **out})
        print(case.question, "->", results[-1]["tool_ok"], results[-1]["answer_ok"], flush=True)
    n = len(results)
    report = {
        "model": name,
        "n": n,
        "tool_call_accuracy": round(sum(r["tool_ok"] for r in results) / n, 3),
        "answer_accuracy": round(sum(r["answer_ok"] for r in results) / n, 3),
        "cases": results,
    }
    path = ROOT / "data" / "catalog" / "agent_eval.json"
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print({k: report[k] for k in ("model", "n", "tool_call_accuracy", "answer_accuracy")})
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
