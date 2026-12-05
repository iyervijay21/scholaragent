"""MCP server exposing the paper tools.

Run it on its own (`scholaragent-mcp`) to use the tools from any MCP client,
such as an IDE or chat assistant. ScholarAgent's agents connect to it the same way.
"""
from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from . import sources

mcp = FastMCP("scholaragent-papers")


@mcp.tool()
def search_papers(query: str, limit: int = 5) -> str:
    """Search arXiv and Semantic Scholar. Returns a JSON list of papers (id, title, authors, year, abstract, pdf_url, citation_count)."""
    papers: dict[str, dict] = {}
    for search in (sources.search_semantic_scholar, sources.search_arxiv):
        try:
            for paper in search(query, limit):
                papers.setdefault(paper["id"], paper)
        except Exception as exc:  # one source being down must not sink the search
            papers.setdefault(f"error:{search.__name__}", {"error": str(exc)})
    return json.dumps([p for k, p in papers.items() if not k.startswith("error:")])


@mcp.tool()
def get_references(paper_id: str, limit: int = 5) -> str:
    """Follow the citation graph: the most-cited papers that `paper_id` references, as a JSON list."""
    return json.dumps(sources.get_references(paper_id, limit))


@mcp.tool()
def fetch_full_text(pdf_url: str, max_pages: int = 30) -> str:
    """Download a paper PDF and return its text as a JSON list of {page, text}."""
    return json.dumps(sources.fetch_full_text(pdf_url, max_pages))


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
