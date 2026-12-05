"""The five agents. Each one reads and updates the shared ResearchState."""
from __future__ import annotations

import json
import math

from .llm import LLM
from .skills import list_skills, load_skill
from .state import Claim, Paper, Passage, ResearchState, Section, SubQuestion
from .store import VectorStore, chunk_text, tokenize
from .tools import Tools


class Planner:
    """Splits the question into sub-questions; re-plans around rejected claims."""

    SYSTEM = (
        "You are the planner agent of a research team. Break a research question into 2-5 focused, "
        "searchable sub-questions that together answer it. "
        'Return {"sub_questions": ["...", "..."]}.'
    )

    def __init__(self, llm: LLM):
        self.llm = llm

    def plan(self, state: ResearchState) -> None:
        if state.rejected_claims:
            user = (
                f"Research question: {state.question}\n"
                "These statements could not be backed by evidence. Write 1-3 new sub-questions that would find "
                "evidence for them, or for the gaps they point at:\n"
                + "\n".join(f"- {c.text}" for c in state.rejected_claims[-5:])
            )
        else:
            user = f"Research question: {state.question}"
        reply = self.llm.complete_json(self.SYSTEM, user)
        existing = {q.text.lower() for q in state.sub_questions}
        added = []
        for text in reply.get("sub_questions", [])[:5]:
            if text and text.lower() not in existing:
                sq = SubQuestion(id=f"q{len(state.sub_questions) + 1}", text=text)
                state.sub_questions.append(sq)
                added.append(sq.text)
        state.log("planner", "plan", round=state.round, sub_questions=added)


class Searcher:
    """Finds papers for open sub-questions, then follows the citation graph."""

    def __init__(self, tools: Tools, per_query: int = 5, follow_references: int = 2, max_papers: int = 25):
        self.tools = tools
        self.per_query = per_query
        self.follow_references = follow_references
        self.max_papers = max_papers

    @staticmethod
    def _score(paper: dict, query: str) -> float:
        overlap = len(set(tokenize(query)) & set(tokenize(paper["title"] + " " + paper.get("abstract", ""))))
        return overlap + 0.3 * math.log1p(paper.get("citation_count") or 0)

    async def search(self, state: ResearchState) -> list[Paper]:
        new_papers: list[Paper] = []
        for sq in state.open_sub_questions():
            try:
                hits = await self.tools.search_papers(sq.text, self.per_query)
            except Exception as exc:
                state.log("searcher", "search_failed", sub_question=sq.id, error=str(exc))
                continue
            hits.sort(key=lambda p: self._score(p, sq.text), reverse=True)
            # Citation graph: the strongest hit's most-cited references are often the foundational papers.
            if hits and self.follow_references:
                try:
                    hits += await self.tools.get_references(hits[0]["id"], self.follow_references)
                except Exception as exc:
                    state.log("searcher", "references_failed", paper=hits[0]["id"], error=str(exc))
            for raw in hits:
                if raw["id"] in state.papers or len(state.papers) >= self.max_papers:
                    continue
                paper = Paper(**{k: raw.get(k) for k in Paper.__dataclass_fields__ if k in raw})
                paper.authors = paper.authors or []
                paper.abstract = paper.abstract or ""
                state.papers[paper.id] = paper
                new_papers.append(paper)
            sq.status = "searched"
        state.log("searcher", "search", found=[p.id for p in new_papers])
        return new_papers


class Reader:
    """Turns papers into evidence passages with page references."""

    def __init__(self, tools: Tools, store: VectorStore, full_text: bool = True):
        self.tools = tools
        self.store = store
        self.full_text = full_text

    async def read(self, state: ResearchState, papers: list[Paper]) -> None:
        for paper in papers:
            pages: list[dict] = []
            if self.full_text and paper.pdf_url:
                try:
                    pages = await self.tools.fetch_full_text(paper.pdf_url)
                except Exception as exc:
                    state.log("reader", "pdf_failed", paper=paper.id, error=str(exc))
            if not pages:  # fall back to title + abstract so the paper still counts as evidence
                pages = [{"page": None, "text": f"{paper.title}. {paper.abstract}"}]
            count = 0
            for page in pages:
                for chunk in chunk_text(page["text"]):
                    self.store.add(Passage(id=f"p{len(self.store) + 1}", paper_id=paper.id, text=chunk, page=page["page"]))
                    count += 1
            state.log("reader", "read", paper=paper.id, passages=count, full_text=pages[0]["page"] is not None)


class Writer:
    """Drafts the review with the skill that fits the question."""

    SYSTEM = (
        "You are the writer agent of a research team. You write strictly from the evidence passages "
        "you are given and cite them by id.\n\nFollow this skill:\n\n{skill}"
    )

    def __init__(self, llm: LLM, store: VectorStore, evidence_per_question: int = 6):
        self.llm = llm
        self.store = store
        self.k = evidence_per_question

    @staticmethod
    def choose_skill(question: str) -> str:
        q = f" {question.lower()} "
        comparing = any(w in q for w in (" vs ", " versus ", " compare", " comparison", " better than", "trade-off"))
        names = {name for name, _ in list_skills()}
        return "method-comparison" if comparing and "method-comparison" in names else "literature-review"

    def write(self, state: ResearchState) -> None:
        skill = load_skill(self.choose_skill(state.question))
        blocks = []
        for sq in state.sub_questions:
            evidence = self.store.search(sq.text, k=self.k)
            lines = [f"[{p.id}] ({state.papers[p.paper_id].title}) {p.text}" for p, _ in evidence]
            blocks.append(f"## Sub-question: {sq.text}\n" + ("\n".join(lines) or "(no evidence found)"))
            sq.status = "answered"
        user = f"Research question: {state.question}\n\nEvidence:\n\n" + "\n\n".join(blocks)
        reply = self.llm.complete_json(self.SYSTEM.format(skill=skill.instructions), user)

        sections = []
        for raw in reply.get("sections", []):
            claims = [
                Claim(text=c["text"].strip(), citations=[i for i in c.get("citations", []) if isinstance(i, str)])
                for c in raw.get("claims", []) if c.get("text")
            ]
            uncited = [c for c in claims if not c.citations]
            state.rejected_claims.extend(uncited)
            sections.append(Section(raw.get("heading", "Findings"), [c for c in claims if c.citations]))
        state.sections = sections
        state.comparison = reply.get("comparison", []) or []
        state.open_problems = reply.get("open_problems", []) or []
        state.log("writer", "write", skill=skill.name, sections=len(sections),
                  claims=sum(len(s.claims) for s in sections))


class Verifier:
    """Checks every claim against the passages it cites and removes the ones it cannot trace.

    Support = share of the claim's content words found in the best cited passage.
    An optional LLM judge gives a second opinion on claims that pass the lexical check.
    """

    JUDGE = (
        "You are the verifier agent of a research team. Decide whether the passage supports the claim. "
        'Return {"supported": true|false, "reason": "..."}.'
    )

    def __init__(self, store: VectorStore, threshold: float = 0.5, llm: LLM | None = None):
        self.store = store
        self.threshold = threshold
        self.llm = llm

    def support(self, claim: Claim) -> tuple[float, Passage | None]:
        words = set(tokenize(claim.text))
        best, best_passage = 0.0, None
        for pid in claim.citations:
            passage = self.store.get(pid)
            if passage is None:
                continue
            score = len(words & set(tokenize(passage.text))) / max(1, len(words))
            if score > best:
                best, best_passage = score, passage
        return best, best_passage

    def verify(self, state: ResearchState) -> list[Claim]:
        rejected = []
        for section in state.sections:
            kept = []
            for claim in section.claims:
                score, passage = self.support(claim)
                ok = passage is not None and score >= self.threshold
                if ok and self.llm is not None:
                    verdict = self.llm.complete_json(self.JUDGE, json.dumps({"claim": claim.text, "passage": passage.text}))
                    ok = bool(verdict.get("supported"))
                claim.supported, claim.support_score = ok, round(score, 2)
                (kept if ok else rejected).append(claim)
            section.claims = kept
        state.sections = [s for s in state.sections if s.claims]
        state.rejected_claims.extend(rejected)
        state.log("verifier", "verify", kept=len(state.all_claims()), rejected=[c.text for c in rejected])
        return rejected
