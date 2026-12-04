## Retrieval (40 in-scope questions, top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 0.975 | 0.975 | 0.871 | 6.4 |
| structure | bm25 | 0.875 | 0.875 | 0.726 | 0.5 |
| structure | hybrid | 0.950 | 0.950 | 0.865 | 7.1 |
| structure | hybrid+rerank | 0.975 | 0.975 | 0.904 | 1125.1 |
| fixed | dense | 0.850 | 0.850 | 0.629 | 6.4 |
| fixed | bm25 | 0.875 | 0.875 | 0.675 | 0.4 |
| fixed | hybrid | 0.850 | 0.850 | 0.669 | 6.9 |
| fixed | hybrid+rerank | 0.900 | 0.900 | 0.747 | 821.0 |

## Generation (structure + hybrid + rerank, generator `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`)

| Metric | Score |
|---|---|
| Faithfulness | 1.0 |
| Context precision | 0.897 |
| Context recall | 0.958 |
| Answer correctness | 0.963 |
| Cites an expected section | 0.975 |
| Refuses out-of-scope (6 q) | 1.0 |
| False refusals (in-scope) | 0.0 |
| Answers with invented citation markers | 0 |
| Median end-to-end latency (s) | 1.68 |

Judged 40/40 in-scope answers. Token usage: {"generator": {"calls": 46, "prompt_tokens": 60446, "completion_tokens": 4176}, "judge": {"calls": 40, "prompt_tokens": 58801, "completion_tokens": 35955}}
