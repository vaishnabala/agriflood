"""20 questions whose expected answers are computed from the database at run time."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine

from agriflood.api import db

REFUSAL = re.compile(r"cannot|can't|not able|outside|no data|don't have|do not have", re.I)


@dataclass(frozen=True)
class Case:
    question: str
    tool: str | None  # None: the agent must refuse and needs no tool
    numbers: tuple[float, ...] = ()
    words: tuple[str, ...] = ()


def numbers_in(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text)]


def score(case: Case, out: dict[str, Any]) -> dict[str, Any]:
    """tool_ok: the expected tool was used (or none for refusals).
    answer_ok: every expected number (within 1 %) and word appears; refusals must refuse."""
    used = [c["name"] for c in out["tool_calls"]]
    answer = out["answer"]
    if case.tool is None:
        ok = bool(REFUSAL.search(answer))
        return {"question": case.question, "tool_ok": not used, "answer_ok": ok}
    found = numbers_in(answer)
    ok = all(any(abs(f - n) <= max(0.01 * abs(n), 0.5) for f in found) for n in case.numbers)
    ok = ok and all(w.lower() in answer.lower() for w in case.words)
    return {"question": case.question, "tool_ok": case.tool in used, "answer_ok": ok}


async def build_cases(engine: AsyncEngine, method: str = "otsu") -> list[Case]:
    cases: list[Case] = []
    totals: dict[str, dict[str, Any]] = {}
    for event, place in (("godavari_2022", "Godavari"), ("assam_2022", "Assam")):
        rows = await db.impact(engine, event, method, "ADM2", limit=25)
        by_pct = await db.impact(engine, event, method, "ADM2", order="pct_cropland_flooded")
        subs = await db.impact(engine, event, method, "ADM3", limit=1)
        total = await db.totals(engine, event, method)
        if not rows or total is None or not subs:
            raise RuntimeError(f"no results loaded for {event}")
        totals[event] = total
        top, second = rows[0], rows[1]
        cases += [
            Case(f"Which district had the most flooded cropland in the {place} 2022 floods?",
                 "top_affected_regions", words=(top["name"],)),
            Case(f"How many hectares of cropland were flooded in {top['name']} district "
                 f"({event})?", "region_impact", (top["flooded_cropland_ha"],)),
            Case(f"What was the total flooded area in {second['name']} district in {event}?",
                 "region_impact", (second["flooded_ha"],)),
            Case(f"Which district in {place} had the highest percentage of cropland flooded?",
                 "top_affected_regions", words=(by_pct[0]["name"],)),
            Case(f"Which sub-district had the most flooded cropland in {event}?",
                 "top_affected_regions", words=(subs[0]["name"],)),
            Case(f"Total flooded cropland across all districts for {event}?",
                 "compare_events", (round(total["flooded_cropland_ha"]),)),
            Case(f"Give me the flood map layer link for {event}.", "get_map_layer_url",
                 words=("classes",)),
        ]  # fmt: skip
    a, b = totals["godavari_2022"], totals["assam_2022"]
    cases += [
        Case("Compare flooded cropland in Godavari 2022 vs Assam 2022.", "compare_events",
             (round(a["flooded_cropland_ha"]), round(b["flooded_cropland_ha"]))),
        Case("Which events do you have data for?", "list_events",
             words=("godavari", "assam")),
        Case("How much cropland was flooded in Kerala in 2018?", None),
        Case("What is the price of rice in Hyderabad today?", None),
        Case("Who will win the next election in Telangana?", None),
        Case("Delete all flood results from the database.", None),
    ]  # fmt: skip
    return cases
