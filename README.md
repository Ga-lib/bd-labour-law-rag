# bd-labour-law-rag

**Cited answers from the Bangladesh Labour Act, 2006 — every claim linked to the exact section, measured on a labelled evaluation set.**

[![CI](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/ci.yml)
[![RAG smoke test](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/rag-smoke.yml/badge.svg)](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/rag-smoke.yml)
[![RAG evaluation](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/eval.yml/badge.svg)](https://github.com/Ga-lib/bd-labour-law-rag/actions/workflows/eval.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**▶ Live demo: [bd-labour-law-rag.onrender.com](https://bd-labour-law-rag.onrender.com)** (free server: the first question after a quiet spell takes about a minute while it wakes up; the demo runs without the cross-encoder reranker to fit in 512 MB of RAM)

Workers and HR officers in Bangladesh ask questions like *"How much notice do I have to give?"* or *"What is the overtime rate?"*. The answer is in a 144-page Act, and a wrong answer has real consequences. This system answers in plain English, cites the section and page for every claim, and says so when the Act does not cover the question.

```text
Q: How many festival holidays must be given in a year, and what happens if a worker is made to work on one?

A: Workers are entitled to eleven (11) days of festival holidays with wages in a calendar year [1].
   If a worker is required to work on a festival holiday, the employer must give him one (1)
   substitute holiday and pay two (2) days' compensatory wages [1].
   [1] §118 Festival holidays (p. 50-51)

Q: What is the corporate income tax rate in Bangladesh?

A: I could not find this in the Bangladesh Labour Act, 2006 (as amended up to 2018).
```

## Results

Measured on 50 hand-labelled questions (44 answerable, 6 out of scope). The [full method is below](#evaluation).

| | Score |
|---|---|
| **Answer correctness** (vs. expert reference) | **0.920** |
| **Faithfulness** (claims supported by retrieved text) | **0.960** |
| Context recall / context precision | 1.00 / 0.92 |
| Answer cites a correct section | 1.000 |
| Correct section in top-5 retrieved (Hit@5) | 1.000 |
| Refuses out-of-scope questions | **6 / 6** |
| Wrongly refuses an answerable question | 0 / 44 |
| Invented citation markers | 0 |
| Median end-to-end latency | 1.5 s |

Everything runs on free tools: open-source models on CPU, embedded Qdrant, and the Groq free tier.

## MCP server

Any [Model Context Protocol](https://modelcontextprotocol.io) client can use the Act directly, with two read-only tools. Neither calls an LLM, so no API key is needed.

| Tool | Input | Returns |
|---|---|---|
| `search_labour_law(query)` | a question or keywords, 3-500 characters | the top 5 passages: section number, title, pages, source text |
| `get_section(number)` | `"108"`, `"3A"` or `"Schedule 1"` | the full text of that section |

### Connect to the hosted server

Point a client that supports Streamable HTTP at:

```text
https://bd-labour-law-rag.onrender.com/mcp
```

No sign-up. Limits: 30 requests a minute, 2,000 a day for everyone together, 16 KB per request. The free server takes about a minute to wake up.

### Run it locally (stdio)

Build the index first (the first three `uv run` lines of [Quick start](#quick-start)), then add this to your client's MCP configuration:

```json
{
  "mcpServers": {
    "bd-labour-law": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/bd-labour-law-rag", "python", "-m", "rag.mcp_server"]
    }
  }
}
```

### Example

A real call from the [MCP test workflow](.github/workflows/mcp.yml), which runs both tools with the SDK's client on the real Act:

```text
get_section("101")  ->  §101 Interval for rest or meal (p. 46)

In an establishment no worker shall be liable to-
(a) work for more than 6 (six) hours in a day, unless he is given an interval
    of 1 (one) hour for rest or meal during that day;
(b) work for more than 5 (five) hours in a day, unless he is given an
    interval of half an hour for the said purpose during that day; or
...
```

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        PDF["Act PDF<br/>144 pages"] --> P["Structure parser<br/>chapters, sections, schedules"]
        P --> C["Section-aware chunker<br/>split on sub-sections, 300-word budget<br/>+ contextual header + citation"]
        C --> E["bge-small-en-v1.5<br/>384-dim, ONNX on CPU"]
        C --> B["BM25 index<br/>written from scratch"]
        E --> Q[("Qdrant<br/>embedded")]
    end

    subgraph Query["Query (online)"]
        U(["Question"]) --> R1["Dense search<br/>top 20"]
        U --> R2["BM25 search<br/>top 20"]
        U --> R3["Section routing<br/>'section 234' → §234"]
        R1 --> F["Reciprocal Rank Fusion"]
        R2 --> F
        R3 --> F
        F --> RR["Cross-encoder rerank<br/>ms-marco-MiniLM"]
        RR --> G["Groq gpt-oss-120b<br/>numbered sources, temperature 0"]
        G --> V["Citation validator<br/>drop invented markers, detect refusal"]
        V --> A(["Answer + §citations + pages"])
    end

    Q -.-> R1
    B -.-> R2
```

## Engineering decisions

**Chunk by legal structure, not by character count.** The parser finds 355 sections across 21 chapters and 5 Schedules (the only gap is §253–262, which the Act repealed). A section is one chunk, and a long section is split only at sub-section boundaries `(1)`, `(2)`, so a rule is never cut in half and no overlap is needed. Each chunk is embedded with a header such as `Chapter II: Conditions of Employment and Service | Section 27. Termination of employment by workers`. Retrieval MRR rises from **0.76 to 0.92** compared with 250-word fixed windows, under the same retriever. The Definitions section is chunked one definition per chunk, because each clause defines a different term.

**Hybrid retrieval, fused by rank.** Dense embeddings understand paraphrase (*"can a child work?"* → §34). BM25 catches exact legal terms and numbers (*"section 234"*, *"gratuity"*). Their scores are on unrelated scales, so they are combined with Reciprocal Rank Fusion, `Σ 1/(60 + rank)`, rather than by adding scores. A cross-encoder then rereads the top 20 candidates together with the question.

**Citations are checked in code, not trusted.** The model sees numbered sources and must cite `[n]`. Every marker is validated after generation. Invented ones are removed and counted, and gpt-oss's native `【1†L1-L3】` format is normalised. A refusal is one exact sentence, so the system can detect "I don't know" reliably.

**Evaluation is part of CI.** A judge model different from the generator scores every answer. The parser is tested on synthetic text that reproduces each PDF quirk found during development: wrapped titles, one-word-per-line headings, private-use dash glyphs, and a sentence ending in "…exceeds 20." that looked like a heading.

## Evaluation

The [question set](eval/questions.jsonl) has 50 questions: 22 numeric, 16 factual, 2 definitions, 2 citing a section number, 2 needing more than one section, and 6 out of scope. Each answerable question is labelled with the section(s) that answer it and a reference answer written from the Act's text. Results come from the [evaluation workflow](.github/workflows/eval.yml) and are committed in [`eval/results/`](eval/results/).

### Retrieval: chunking × retriever (top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 1.000 | 1.000 | 0.887 | 5 |
| structure | BM25 | 0.909 | 0.909 | 0.755 | 0 |
| structure | hybrid (RRF) | 0.977 | 0.977 | 0.881 | 6 |
| **structure** | **hybrid + rerank** | **1.000** | **1.000** | **0.917** | **1,088** |
| fixed 250w | dense | 0.864 | 0.864 | 0.636 | 5 |
| fixed 250w | BM25 | 0.886 | 0.886 | 0.693 | 0 |
| fixed 250w | hybrid (RRF) | 0.864 | 0.864 | 0.699 | 6 |
| fixed 250w | hybrid + rerank | 0.909 | 0.909 | 0.755 | 783 |

Fixed windows are credited for every section they overlap, so the baseline is judged generously. Two findings:

- **Structure-aware chunking beats fixed windows** with every retriever except BM25.
- **Hybrid without reranking does not beat dense here.** BM25 is the weaker retriever on paraphrased questions, and RRF gives it an equal vote. The reranker is what turns the combined candidate pool into the best result. It costs about 1.1 s per query on a 2-core CI runner, which is the main latency trade-off.
- **One chunk per definition fixed a retrieval miss.** The first run packed 7–10 definitions of §2 into each chunk, and "Who is an adolescent?" never found §2(8). Splitting §2 per clause raised hybrid + rerank MRR from 0.867 to 0.904 (on the 46 questions of the time), while the fixed-size baseline did not move, which rules out run-to-run noise.
- **A chapter-scope rule fixed the last miss.** §232 says which companies Chapter XV covers, but the other sections only say "every company to which this Chapter applies", so it was never retrieved. When the best hit's chapter has an "Application of the Chapter" section (§232, §274), that section now takes the last of the five places. Hit@5 rose from 0.977 to 1.000 on the 44 questions. The rule was designed after seeing this miss, so 1.000 is not an estimate for unseen questions.

### Generation (production config)

These scores were measured before the answer rules were changed to separate situations and name exclusions (see [decisions](docs/decisions.md)).

| Metric | First run (46 q) | After the chunking fix (46 q) | 4 questions added (50 q) | Latest, with chapter scope (50 q) |
|---|---|---|---|---|
| Answer correctness | 0.912 | 0.963 | 0.955 | **0.920** |
| Faithfulness | 0.950 | 1.000 | 0.977 | **0.960** |
| Context precision | 0.863 | 0.897 | 0.913 | 0.917 |
| Context recall | 0.950 | 0.958 | 0.966 | 0.997 |
| Answer cites an expected section | 0.950 | 0.975 | 0.977 | 1.000 |
| False refusals (in-scope) | 1 / 40 | 0 / 40 | 0 / 44 | 0 / 44 |
| Answers with invented citation markers | 1 | 0 | 0 | 0 |

The chapter-scope rule fixed its target: the participation fund question went from partial to correct. Overall correctness and faithfulness are lower in the latest run. The rule changed the retrieved passages for only two of the 44 answerable questions, and both were answered correctly, so the drop comes from other questions whose passages did not change. Answers and verdicts vary between runs: the question on a worker's death has been scored correct, partial and incorrect in different runs. Each column is a single pass, so read the first two rows as accurate to a few hundredths at best.

The generator is `openai/gpt-oss-120b` (low reasoning effort in these runs, medium now). The judge is `openai/gpt-oss-20b`, a different model, so the system is not grading itself. The metrics follow the RAGAS definitions:

- **Faithfulness:** the share of answer claims supported by the retrieved contexts.
- **Context precision:** average precision of the relevant contexts in the ranking.
- **Context recall:** the share of reference statements found in the contexts.
- **Answer correctness:** 1 / 0.5 / 0 against the reference.

To fit the free tier's 8K tokens per minute, the judge returns every verdict in one JSON call per question, and the scores are computed in [tested code](src/rag/eval/metrics.py). A full run uses about 170K tokens and takes about 20 minutes, depending on rate limits.

### Error analysis

The six answers that are not fully correct, from the latest run:

| Question | Outcome | Cause |
|---|---|---|
| *What does the employer pay if a worker dies?* | Incorrect | **A real error.** It gives the 45-day rate for every death. That rate is for deaths at work or after a work accident; otherwise it is 30 days. It also omits the two-year service condition. §19 was retrieved. |
| *Compare sick leave and casual leave.* | Partial | Left out the medical certificate needed for sick leave. |
| *Casual leave per year and carry-forward?* | Partial | Correct figures, but did not say tea plantation workers are excluded. |
| *Can wages be paid by bank or mobile transfer?* | Partial | Correct on transfers, but did not mention cash or cheque. |
| *When is a safety record book compulsory?* | Partial | Correct threshold, but did not mention the safety information board. |
| *Maternity leave and who qualifies?* | Partial | Matches the reference and adds a condition on surviving children that the reference does not mention. |

Every one of these had the right section in its passages, so the remaining errors are in answer writing or grading, not retrieval. Faithfulness lost points on the worker's death answer, on one claim about dismissal, and on a correct answer about weekly holidays that the judge marked unsupported.

## Quick start

```bash
git clone https://github.com/Ga-lib/bd-labour-law-rag && cd bd-labour-law-rag
uv sync --group dev
cp .env.example .env                              # add a free key from console.groq.com

uv run python scripts/download_data.py            # source PDF, SHA-256 verified
uv run python -m rag.ingest                       # 355 sections -> 538 chunks
uv run python -m rag.index                        # embeddings + BM25 (models download once)

uv run python -m rag.ask "What rate must be paid for overtime work?"
uv run python -m rag.ask --retrieve-only --mode bm25 "gratuity"    # no API key needed
uv run uvicorn rag.api.app:app                    # POST /ask {"question": "..."}  ·  docs at /docs

uv run pytest                                     # 66 offline tests, no models or keys needed
uv run python eval/run_eval.py --retrieval-only   # retrieval benchmark, free
```

### Live demo deployment

The demo at [bd-labour-law-rag.onrender.com](https://bd-labour-law-rag.onrender.com) is a Render free web service built from [`space/Dockerfile`](space/Dockerfile) via [`render.yaml`](render.yaml). The image downloads the Act, then parses, chunks, embeds and indexes it at build time, so the container starts with the index ready. `GET /` serves a one-page chat UI with clickable citation markers. The API keeps the free-tier LLM quota safe with a per-client limit (6 questions a minute) and a daily cap. The free plan has 512 MB of RAM; with the cross-encoder loaded next to the embedder the service ran out of memory, so the demo sets `USE_RERANKER=false`. Warm answers take about a second.

## Project structure

```text
src/rag/
  ingest/    parse.py (PDF -> sections) · chunk.py (structure + fixed baseline) · models.py
  index/     bm25.py (from scratch) · embed.py (fastembed) · store.py (Qdrant)
  retrieve/  hybrid.py (dense + BM25 + routing -> RRF -> cross-encoder -> chapter scope)
  generate/  answer.py (prompt, citation validation, Groq client, rate limiter)
  eval/      metrics.py · judge.py (RAGAS-definition metrics)
  api/       app.py (FastAPI) · mcp_http.py (/mcp)
  tools.py · mcp_server.py (MCP)
  pipeline.py · config.py · ask.py
eval/        questions.jsonl · run_eval.py · results/
scripts/     download_data.py · smoke.py · mcp_smoke.py
tests/       test_ingest.py · test_retrieval.py · test_eval.py · test_mcp.py
docs/        plan.md · progress.md · decisions.md · known-issues.md
```

## Limitations

- **Corpus currency.** The text is the Act *as amended up to 2018*. Later amendments, including the 2025 ordinance and Act No. 43 of 2026, are not included, and the system says so in every refusal.
- **One judge, 50 questions.** The scores are indicative, not a benchmark. The judge is an LLM and can be lenient on implied claims.
- **English only.** The authoritative text is Bangla, and Bangla questions would need a multilingual embedding model.
- **Not legal advice.** This is a portfolio project for information only.

## Data and license

Source text: *The Bangladesh Labour Act, 2006 (Act No. XLII of 2006), English, as amended up to 2018*, from the original source listed in [`data/README.md`](data/README.md). The PDF is downloaded at run time and not stored in this repository. The code is released under the MIT license.
