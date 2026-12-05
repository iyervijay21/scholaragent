"""Runs the team: plan → search → read → write → verify, looping until every claim is supported."""
from __future__ import annotations

from .agents import Planner, Reader, Searcher, Verifier, Writer
from .llm import LLM
from .state import ResearchState
from .store import VectorStore
from .tools import Tools


async def run_research(question: str, llm: LLM, tools: Tools, max_rounds: int = 3,
                       full_text: bool = True, llm_judge: bool = False,
                       store: VectorStore | None = None) -> tuple[ResearchState, VectorStore]:
    state = ResearchState(question=question)
    store = store or VectorStore()
    planner, writer = Planner(llm), Writer(llm, store)
    searcher, reader = Searcher(tools), Reader(tools, store, full_text=full_text)
    verifier = Verifier(store, llm=llm if llm_judge else None)

    for state.round in range(1, max_rounds + 1):
        planner.plan(state)
        papers = await searcher.search(state)
        await reader.read(state, papers)
        state.rejected_claims.clear()
        writer.write(state)
        rejected = verifier.verify(state)
        if not rejected and not state.rejected_claims:
            state.log("orchestrator", "done", round=state.round)
            break
        state.log("orchestrator", "replan", round=state.round, unsupported=len(state.rejected_claims))
    return state, store
