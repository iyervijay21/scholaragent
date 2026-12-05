"""Paper sources: arXiv, Semantic Scholar and PDF full text.

Plain functions returning plain dicts, so they can be served over MCP
(see mcp_server.py) or called directly.
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from typing import Any

import httpx

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,authors,year,abstract,citationCount,externalIds,openAccessPdf,url"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
USER_AGENT = "scholaragent/0.1 (research assistant)"


def _client() -> httpx.Client:
    return httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": USER_AGENT})


def parse_arxiv_feed(xml_text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("a:entry", ATOM):
        arxiv_url = (entry.findtext("a:id", default="", namespaces=ATOM) or "").strip()
        arxiv_id = arxiv_url.rsplit("/abs/", 1)[-1]
        pdf_url = next(
            (link.get("href") for link in entry.findall("a:link", ATOM) if link.get("title") == "pdf"),
            None,
        )
        published = entry.findtext("a:published", default="", namespaces=ATOM)
        papers.append({
            "id": f"arxiv:{arxiv_id}",
            "title": " ".join((entry.findtext("a:title", default="", namespaces=ATOM) or "").split()),
            "authors": [a.findtext("a:name", default="", namespaces=ATOM) for a in entry.findall("a:author", ATOM)],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "abstract": " ".join((entry.findtext("a:summary", default="", namespaces=ATOM) or "").split()),
            "url": arxiv_url,
            "pdf_url": pdf_url,
            "citation_count": 0,
            "source": "arxiv",
        })
    return papers


def search_arxiv(query: str, limit: int = 5) -> list[dict[str, Any]]:
    with _client() as client:
        response = client.get(ARXIV_API, params={
            "search_query": f"all:{query}", "start": 0, "max_results": limit, "sortBy": "relevance",
        })
        response.raise_for_status()
        return parse_arxiv_feed(response.text)


def _from_s2(item: dict[str, Any]) -> dict[str, Any]:
    ids = item.get("externalIds") or {}
    pdf = (item.get("openAccessPdf") or {}).get("url")
    return {
        "id": f"arxiv:{ids['ArXiv']}" if ids.get("ArXiv") else f"s2:{item.get('paperId')}",
        "title": item.get("title") or "",
        "authors": [a.get("name", "") for a in item.get("authors") or []],
        "year": item.get("year"),
        "abstract": item.get("abstract") or "",
        "url": item.get("url") or "",
        "pdf_url": pdf or (f"https://arxiv.org/pdf/{ids['ArXiv']}" if ids.get("ArXiv") else None),
        "citation_count": item.get("citationCount") or 0,
        "source": "semantic_scholar",
        "s2_id": item.get("paperId"),
    }


def search_semantic_scholar(query: str, limit: int = 5) -> list[dict[str, Any]]:
    with _client() as client:
        response = client.get(f"{S2_API}/paper/search", params={"query": query, "limit": limit, "fields": S2_FIELDS})
        response.raise_for_status()
        return [_from_s2(item) for item in response.json().get("data", [])]


def get_references(paper_id: str, limit: int = 5) -> list[dict[str, Any]]:
    """Papers cited by `paper_id` (arXiv id like 'arxiv:2106.09685' or 's2:<id>'), most cited first."""
    s2_id = paper_id.removeprefix("s2:").replace("arxiv:", "arXiv:")
    with _client() as client:
        response = client.get(f"{S2_API}/paper/{s2_id}/references", params={"limit": 50, "fields": S2_FIELDS})
        if response.status_code == 404:
            return []
        response.raise_for_status()
        refs = [_from_s2(r["citedPaper"]) for r in response.json().get("data", []) if r.get("citedPaper", {}).get("title")]
    refs.sort(key=lambda p: p["citation_count"], reverse=True)
    return refs[:limit]


def extract_pdf_pages(pdf_bytes: bytes, max_pages: int = 30) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    return [(page.extract_text() or "") for page in reader.pages[:max_pages]]


def fetch_full_text(pdf_url: str, max_pages: int = 30) -> list[dict[str, Any]]:
    """Download a PDF and return its text page by page: [{"page": 1, "text": ...}, ...]."""
    with _client() as client:
        response = client.get(pdf_url)
        response.raise_for_status()
    pages = extract_pdf_pages(response.content, max_pages=max_pages)
    return [{"page": i + 1, "text": text} for i, text in enumerate(pages) if text.strip()]
