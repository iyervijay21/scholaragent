"""Command line: scholaragent "your research question" [--latex] [--out DIR]."""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .export import to_latex, to_markdown, to_trace_json
from .llm import OpenAICompatibleLLM
from .orchestrator import run_research
from .tools import MCPTools


async def _main(args: argparse.Namespace) -> None:
    llm = OpenAICompatibleLLM(model=args.model, base_url=args.base_url)
    async with MCPTools() as tools:
        state, store = await run_research(
            args.question, llm, tools, max_rounds=args.rounds,
            full_text=not args.abstracts_only, llm_judge=args.llm_judge,
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "review.md").write_text(to_markdown(state, store), encoding="utf-8")
    (out / "trace.json").write_text(to_trace_json(state), encoding="utf-8")
    if args.latex:
        body, bib = to_latex(state, store)
        (out / "review.tex").write_text(body, encoding="utf-8")
        (out / "references.bib").write_text(bib, encoding="utf-8")
    claims = state.all_claims()
    print(f"Wrote {out / 'review.md'}: {len(claims)} verified claims from {len(state.papers)} papers "
          f"in {state.round} round(s).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent research assistant")
    parser.add_argument("question")
    parser.add_argument("--out", default="output")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--latex", action="store_true", help="also write review.tex and references.bib")
    parser.add_argument("--abstracts-only", action="store_true", help="skip PDF download, read abstracts only")
    parser.add_argument("--llm-judge", action="store_true", help="ask the LLM to double-check each claim")
    parser.add_argument("--model", default=None, help="defaults to $LLM_MODEL")
    parser.add_argument("--base-url", default=None, help="defaults to $LLM_BASE_URL")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
