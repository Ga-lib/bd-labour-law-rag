## Retrieval (40 in-scope questions, top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 0.925 | 0.925 | 0.820 | 7.0 |
| structure | bm25 | 0.825 | 0.825 | 0.688 | 1.0 |
| structure | hybrid | 0.900 | 0.900 | 0.827 | 8.1 |
| structure | hybrid+rerank | 0.950 | 0.950 | 0.867 | 1479.4 |
| fixed | dense | 0.850 | 0.850 | 0.629 | 7.1 |
| fixed | bm25 | 0.875 | 0.875 | 0.675 | 0.8 |
| fixed | hybrid | 0.850 | 0.850 | 0.669 | 8.5 |
| fixed | hybrid+rerank | 0.900 | 0.900 | 0.747 | 1273.0 |

## Generation (structure + hybrid + rerank, generator `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`)

| Metric | Score |
|---|---|
| Faithfulness | 0.95 |
| Context precision | 0.863 |
| Context recall | 0.95 |
| Answer correctness | 0.912 |
| Cites an expected section | 0.95 |
| Refuses out-of-scope (6 q) | 1.0 |
| False refusals (in-scope) | 0.025 |
| Answers with invented citation markers | 1 |
| Median end-to-end latency (s) | 2.04 |

Judged 40/40 in-scope answers. Token usage: {"generator": {"calls": 46, "prompt_tokens": 63351, "completion_tokens": 3935}, "judge": {"calls": 40, "prompt_tokens": 61144, "completion_tokens": 35930}}
