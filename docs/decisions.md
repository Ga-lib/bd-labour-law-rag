# Decisions

## MCP server (December 2026)

- **Official Python SDK, `mcp>=2.4,<3`.** The upper bound guards against the next breaking major version.
- **Lookups only, no LLM.** The tools return the Act's own text; the calling model writes the answer.
  No API key is needed and no Groq quota is spent.
- **`search_labour_law` reuses the production retriever**, so local and remote follow `USE_RERANKER`.
- **`get_section` reads `sections.jsonl`**, not chunks, so a long section comes back whole and without overlaps.
- **Stdio first**, then Streamable HTTP at `/mcp` on the existing web app rather than a second service.
  The index is loaded once and shared with `/ask`.
- **HTTP is kept because it fits.** The Docker image under `--memory=512m` with no swap peaked at
  about 344 MiB (360,427,520 bytes) serving both tools and `/ask`, with no out-of-memory kill.
- **Stateless JSON responses**, so no per-session memory builds up on the free server.
- **Limits:** query 3-500 characters, section reference up to 20 characters and a strict pattern,
  request body 16 KB, 30 requests a minute per client, 2,000 a day, Host and Origin checks.
