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
- Two evaluation answers are marked partly complete (README error analysis). Answers can include more detail than asked.
- The answer rules were written after seeing evaluation failures, so scores on new questions may be lower.
- Scores move by a few hundredths between runs of the same code, because answers and verdicts vary.
- The Groq free plan allows 100 requests a day for the answer model, and a full evaluation needs 50. Every project on
  the same Groq account, CI and the live demo share it. A stopped evaluation keeps its answers, so starting it again
  continues from there. While the limit is used up, the live demo cannot answer (the MCP tools are not affected).
