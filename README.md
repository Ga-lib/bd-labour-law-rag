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

uv run python scripts/download_data.py           # source PDF, SHA-256 verified
uv run python -m rag.ingest
# pages=144 chapters=21 sections=355 schedules=5
# structure  chunks= 467  words: median=143 max=331
# fixed      chunks= 331  words: median=250 max=250
uv run python -m rag.index                       # embed + BM25 (downloads models once)
uv run python -m rag.ask "How many days notice must a permanent worker give to resign?"
uv run python -m rag.ask --retrieve-only --mode bm25 "gratuity"
uv run uvicorn rag.api.app:app                   # POST /ask {"question": "..."}
```

## License
MIT
