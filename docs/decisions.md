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

## Chapter scope in retrieval (December 2026)

- **Problem:** §232 says which companies Chapter XV covers, but the other sections only say "every company to
  which this Chapter applies". §232 shares few words with the question, so it was never retrieved.
- **Rule:** if the best hit's chapter has a section titled "Application of the Chapter" (§232 and §274), that
  section takes the last of the `top_k` places. It never replaces the best hit or a section the user named.
- **Why not query rewriting:** that adds an LLM call to every question, and the MCP tools use no LLM.
- **Checked** on the real Act: every in-scope question kept its expected section, with and without the reranker.
  On 11 extra questions about these chapters, Hit@5 went from 0.909 to 1.000 (0.727 to 0.909 without the reranker).
- **Cost:** questions about these two chapters lose their fifth passage. The fixed-window baseline is unchanged.

## Resumable evaluation (December 2026)

- **Each answer is saved as it is scored** to `eval/.partial.jsonl` and kept in the Actions cache, so a run stopped by
  the daily limit continues instead of starting over.
- **Saved answers are reused only for identical code and questions** (the cache key hashes both), and a finished run
  clears them, so results never mix versions.
