# bd-labour-law-rag

Grounded question answering over the **Bangladesh Labour Act, 2006**. Every answer cites the exact section it comes from, such as `§27(3)`.

> 🚧 Work in progress. Architecture diagram, setup guide and evaluation results will be added as milestones land.

## Planned features
- Structure-aware chunking by Chapter → Section → Sub-section
- Hybrid retrieval: dense embeddings + BM25, fused with Reciprocal Rank Fusion, then reranked
- Answers with section-level citations, and a refusal when the Act does not cover the question
- Automated evaluation: faithfulness, context precision and context recall (RAGAS) plus a hand-labelled question set

## Quick start
```bash
uv sync --group dev
cp .env.example .env   # add your free Groq key
uv run pytest
```

## License
MIT
