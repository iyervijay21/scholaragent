
from scholaragent.tools import MCPTools


async def test_mcp_server_exposes_tools():
    async with MCPTools() as tools:
        assert sorted(await tools.list_tools()) == ["fetch_full_text", "get_references", "search_papers"]
