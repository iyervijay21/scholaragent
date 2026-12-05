"""Typed shared state that every agent reads and writes.

Agents never talk to each other in free-form text. They update this state,
which keeps runs reproducible and easy to inspect after the fact.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Paper:
    id: str
    title: str
    authors: list[str]
    year: int | None
    abstract: str
    url: str
    pdf_url: str | None = None
    citation_count: int = 0
    source: str = ""


@dataclass
class Passage:
    id: str
    paper_id: str
    text: str
    page: int | None = None


@dataclass
class SubQuestion:
    id: str
    text: str
    status: str = "open"  # open -> searched -> answered


@dataclass
class Claim:
    text: str
    citations: list[str]  # passage ids
    supported: bool | None = None
    support_score: float = 0.0


@dataclass
class Section:
    heading: str
    claims: list[Claim] = field(default_factory=list)


@dataclass
class TraceEvent:
    agent: str
    action: str
    detail: dict[str, Any]
    at: float = field(default_factory=time.time)


@dataclass
class ResearchState:
    question: str
    sub_questions: list[SubQuestion] = field(default_factory=list)
    papers: dict[str, Paper] = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)
    comparison: list[dict[str, str]] = field(default_factory=list)
    open_problems: list[str] = field(default_factory=list)
    rejected_claims: list[Claim] = field(default_factory=list)
    round: int = 0
    trace: list[TraceEvent] = field(default_factory=list)

    def log(self, agent: str, action: str, **detail: Any) -> None:
        self.trace.append(TraceEvent(agent, action, detail))

    def open_sub_questions(self) -> list[SubQuestion]:
        return [q for q in self.sub_questions if q.status == "open"]

    def all_claims(self) -> list[Claim]:
        return [c for s in self.sections for c in s.claims]
