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
- [x] Full evaluation rerun (50 questions): correctness 0.920, faithfulness 0.960, context recall 0.997, cites expected
  section 1.000, out-of-scope refusals 6/6. The §232 question is answered correctly

## Answer rules

- [x] One sentence per situation, exclusions named, medium reasoning effort
- [x] §19 answer checked four times on the real Act
- [x] Full evaluation rerun with the new rules (50 questions, resumed after the daily limit): correctness 0.977,
  faithfulness 1.000, context recall 1.000, cites expected section 1.000, out-of-scope refusals 6/6
