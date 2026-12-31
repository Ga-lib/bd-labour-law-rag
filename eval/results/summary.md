## Retrieval (44 in-scope questions, top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 1.000 | 1.000 | 0.887 | 5.4 |
| structure | bm25 | 0.909 | 0.909 | 0.755 | 0.5 |
| structure | hybrid | 0.977 | 0.977 | 0.881 | 6.0 |
| structure | hybrid+rerank | 1.000 | 1.000 | 0.917 | 1088.5 |
| fixed | dense | 0.864 | 0.864 | 0.636 | 5.4 |
| fixed | bm25 | 0.886 | 0.886 | 0.693 | 0.4 |
| fixed | hybrid | 0.864 | 0.864 | 0.699 | 5.6 |
| fixed | hybrid+rerank | 0.909 | 0.909 | 0.755 | 782.7 |

## Generation (structure + hybrid + rerank, generator `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`)

| Metric | Score |
|---|---|
| Faithfulness | 0.96 |
| Context precision | 0.917 |
| Context recall | 0.997 |
| Answer correctness | 0.92 |
| Cites an expected section | 1.0 |
| Refuses out-of-scope (6 q) | 1.0 |
| False refusals (in-scope) | 0.0 |
| Answers with invented citation markers | 0 |
| Median end-to-end latency (s) | 1.46 |

Judged 44/44 in-scope answers. Token usage: {"generator": {"calls": 50, "prompt_tokens": 66058, "completion_tokens": 4430}, "judge": {"calls": 44, "prompt_tokens": 65055, "completion_tokens": 39491}}
