# Progress

## MCP server

- [x] `search_labour_law` and `get_section`, stdio
- [x] Tested with the SDK client on the real Act
- [x] Streamable HTTP at `/mcp`, memory measured under 512 MB
- [x] 4 new evaluation questions (q47-q50), references written from the section text
- [x] README
- [x] Full evaluation rerun on 50 questions: correctness 0.955, faithfulness 0.977, cites expected section 0.977, out-of-scope refusals 6/6
- [x] Live `/mcp` endpoint checked with the SDK client after the Render redeploy

## Chapter scope rule

- [x] Retrieval rule and tests
- [x] Compared with the old behaviour on the real Act
- [x] Live `/mcp` returns §232 and §274 for questions about who is covered
- [x] Evaluation saves each answer and resumes after the daily limit
- [ ] Full evaluation rerun: two attempts stopped on the daily request limit (after 39 and 40 questions); the §232
  question was answered correctly both times
