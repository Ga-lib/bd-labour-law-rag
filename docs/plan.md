# Plan: MCP server

Goal: let any MCP client search the Labour Act and read a section, using the existing `src/rag` code.

## Steps

1. **Tools** (`src/rag/tools.py`, `src/rag/mcp_server.py`)
   - `search_labour_law(query)`: the existing hybrid retriever; returns section numbers and source text.
   - `get_section(number)`: the parsed `sections.jsonl`; returns the full text of one section or Schedule.
   - No LLM call, so no API key is needed.
2. **SDK and transport**: official Python MCP SDK (`mcp` 2.x), stdio first.
3. **Test with a real client** (`scripts/mcp_smoke.py`, the SDK's `Client`) on the real Act, in GitHub Actions.
4. **Remote HTTP**: `/mcp` on the existing app, only if the Docker image stays within 512 MB under load.
   Input limits (query length, section format, request body size) and rate limits.
5. **Evaluation**: 4 new questions (46 to 50), references checked against the section text, full rerun.
6. **README**: what it does, how to connect, one real example.

## Done when

- `ruff check .` and `pytest` pass.
- Both tools answer correctly through a real MCP client.
- Changes are pushed and CI is green.
