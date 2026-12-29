# Known issues

- The corpus is the Act as amended up to 2018. Later amendments are missing.
- The embedded Qdrant index can be opened by one process at a time. A second local MCP client, or
  the web app running from the same folder, fails on its first search.
- The first local search downloads the reranker model and can take a while.
- The public server runs without the reranker, so its ranking can differ from a local run.
- The free server sleeps when idle; the first call after that takes about a minute.
- `/mcp` has no authentication. It is read-only public text.
- Rate limits are held in memory (reset on restart). The client address comes from
  `X-Forwarded-For`, which a caller can fake; only the daily cap limits such a caller, and using it up
  blocks everyone until it frees.
- Three evaluation answers are only partly complete. Details are in the README error analysis.
- The Groq free plan allows 100 requests a day for the answer model, and a full evaluation needs 50. CI runs and the
  live demo use the same allowance, so two evaluations in one day can stop part-way and leave the demo unable to answer.
