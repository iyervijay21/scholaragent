"""Render a finished ResearchState as Markdown, LaTeX + BibTeX, or a JSON trace."""
from __future__ import annotations

import json
import re
from dataclasses import asdict

from .state import ResearchState
from .store import VectorStore


def _cited_papers(state: ResearchState, store: VectorStore) -> list[str]:
    order: list[str] = []
    for claim in state.all_claims():
        for pid in claim.citations:
            passage = store.get(pid)
            if passage and passage.paper_id not in order:
                order.append(passage.paper_id)
    return order


def to_markdown(state: ResearchState, store: VectorStore) -> str:
    papers = _cited_papers(state, store)
    number = {pid: i + 1 for i, pid in enumerate(papers)}
    out = [f"# {state.question}", ""]
    for section in state.sections:
        out += [f"## {section.heading}", ""]
        for claim in section.claims:
            refs = sorted({number[store.get(c).paper_id] for c in claim.citations if store.get(c)})
            out.append(f"- {claim.text} " + "".join(f"[{n}]" for n in refs))
        out.append("")
    if state.comparison:
        out += ["## Method comparison", "", "| Method | Idea | Strength | Weakness |", "|---|---|---|---|"]
        out += [f"| {r.get('method', '')} | {r.get('idea', '')} | {r.get('strength', '')} | {r.get('weakness', '')} |"
                for r in state.comparison]
        out.append("")
    if state.open_problems:
        out += ["## Open problems", ""] + [f"- {p}" for p in state.open_problems] + [""]
    out += ["## References", ""]
    for pid in papers:
        p = state.papers[pid]
        authors = ", ".join(p.authors[:3]) + (" et al." if len(p.authors) > 3 else "")
        out.append(f"{number[pid]}. {authors} ({p.year or 'n.d.'}). *{p.title}*. {p.url}")
    return "\n".join(out).rstrip() + "\n"


def _bib_key(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", paper_id)


def _tex(text: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", text)


def to_latex(state: ResearchState, store: VectorStore) -> tuple[str, str]:
    """Return (body.tex, references.bib)."""
    body = [f"\\section*{{{_tex(state.question)}}}"]
    for section in state.sections:
        body.append(f"\\subsection*{{{_tex(section.heading)}}}")
        for claim in section.claims:
            keys = sorted({_bib_key(store.get(c).paper_id) for c in claim.citations if store.get(c)})
            body.append(f"{_tex(claim.text)}~\\cite{{{','.join(keys)}}}")
    bib = []
    for pid in _cited_papers(state, store):
        p = state.papers[pid]
        bib.append(
            f"@misc{{{_bib_key(pid)},\n  title = {{{p.title}}},\n  author = {{{' and '.join(p.authors) or 'Unknown'}}},\n"
            f"  year = {{{p.year or ''}}},\n  url = {{{p.url}}}\n}}"
        )
    return "\n\n".join(body) + "\n", "\n\n".join(bib) + "\n"


def to_trace_json(state: ResearchState) -> str:
    return json.dumps([asdict(e) for e in state.trace], indent=2, default=str)
