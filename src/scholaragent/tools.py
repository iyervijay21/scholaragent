"""How agents reach their tools.

`MCPTools` talks to the MCP server over stdio, exactly like any other MCP
client. `FakeTools` serves canned data for tests and offline demos.
"""
from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from typing import Any, Protocol


class Tools(Protocol):
    async def search_papers(self, query: str, limit: int = 5) -> list[dict[str, Any]]: ...
    async def get_references(self, paper_id: str, limit: int = 5) -> list[dict[str, Any]]: ...
    async def fetch_full_text(self, pdf_url: str) -> list[dict[str, Any]]: ...


class MCPTools:
    """Connects to scholaragent's MCP server (or any server with the same tools)."""

    def __init__(self, command: str | None = None, args: list[str] | None = None):
        self.command = command or sys.executable
        self.args = args if args is not None else ["-m", "scholaragent.mcp_server"]
        self._stack: AsyncExitStack | None = None
        self.session = None
        self.calls: list[str] = []

    async def __aenter__(self) -> "MCPTools":
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(
            stdio_client(StdioServerParameters(command=self.command, args=self.args))
        )
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack:
            await self._stack.aclose()

    async def list_tools(self) -> list[str]:
        result = await self.session.list_tools()
        return [tool.name for tool in result.tools]

    async def _call(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append(name)
        result = await self.session.call_tool(name, arguments)
        if result.isError:
            raise RuntimeError(f"Tool {name} failed: {result.content}")
        return json.loads(result.content[0].text)

    async def search_papers(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        return await self._call("search_papers", {"query": query, "limit": limit})

    async def get_references(self, paper_id: str, limit: int = 5) -> list[dict[str, Any]]:
        return await self._call("get_references", {"paper_id": paper_id, "limit": limit})

    async def fetch_full_text(self, pdf_url: str) -> list[dict[str, Any]]:
        return await self._call("fetch_full_text", {"pdf_url": pdf_url})


class FakeTools:
    """In-memory tools: papers keyed by id, with optional references and page texts."""

    def __init__(self, papers: list[dict[str, Any]], references: dict[str, list[str]] | None = None,
                 full_texts: dict[str, list[str]] | None = None):
        self.papers = {p["id"]: p for p in papers}
        self.references = references or {}
        self.full_texts = full_texts or {}
        self.calls: list[str] = []

    async def search_papers(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        self.calls.append("search_papers")
        words = {w for w in query.lower().split() if len(w) > 3}
        hits = [p for p in self.papers.values()
                if words & set((p["title"] + " " + p["abstract"]).lower().split())]
        return hits[:limit]

    async def get_references(self, paper_id: str, limit: int = 5) -> list[dict[str, Any]]:
        self.calls.append("get_references")
        return [self.papers[i] for i in self.references.get(paper_id, [])][:limit]

    async def fetch_full_text(self, pdf_url: str) -> list[dict[str, Any]]:
        self.calls.append("fetch_full_text")
        pages = self.full_texts.get(pdf_url)
        if pages is None:
            raise RuntimeError("PDF not available")
        return [{"page": i + 1, "text": t} for i, t in enumerate(pages)]
