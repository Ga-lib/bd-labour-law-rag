"""MCP server for the Labour Act.

Local (stdio):  uv run python -m rag.mcp_server
The same server is also mounted at /mcp by the web app (see rag.api.mcp_http).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from rag.pipeline import RAGPipeline
from rag.tools import LawTools, SearchResult, SectionResult

INSTRUCTIONS = (
    "Look up the Bangladesh Labour Act, 2006 (English, as amended up to 2018). "
    "Use search_labour_law to find relevant sections, then get_section to read one in full. "
    "Cite section numbers. Later amendments are not included."
)
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)


def build_server(tools: Callable[[], LawTools], lock: threading.Lock | None = None) -> MCPServer:
    """`tools` is called on first use, so the server starts before any model is loaded.
    `lock` serialises access: the embedded vector store is not built for concurrency."""
    lock = lock or threading.Lock()
    server = MCPServer("bd-labour-law", instructions=INSTRUCTIONS, version="0.1.0")

    @server.tool(annotations=READ_ONLY)
    def search_labour_law(
        query: Annotated[
            str,
            Field(min_length=3, max_length=500, description="A question or keywords in English."),
        ],
    ) -> SearchResult:
        """Search the Bangladesh Labour Act, 2006. Returns the most relevant passages with
        their section numbers and source text."""
        with lock:
            return tools().search(query)

    @server.tool(annotations=READ_ONLY)
    def get_section(
        number: Annotated[
            str,
            Field(min_length=1, max_length=20, description='For example "108" or "Schedule 1".'),
        ],
    ) -> SectionResult:
        """Read the full text of one section or Schedule of the Bangladesh Labour Act, 2006."""
        with lock:
            found = tools().section(number)
        if found is None:
            raise ToolError(
                f'No section "{number}". Use a number such as "27" or "3A", or "Schedule 1". '
                "Sections 253-262 were repealed."
            )
        return found

    return server


@lru_cache
def _local_tools() -> LawTools:
    return LawTools.from_pipeline(RAGPipeline.from_settings(with_llm=False))


def main() -> None:
    try:
        build_server(_local_tools).run("stdio")
    finally:
        if _local_tools.cache_info().currsize:  # close the index before Python shuts down
            _local_tools().retriever.store.client.close()


if __name__ == "__main__":
    main()
