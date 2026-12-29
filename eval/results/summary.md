## Retrieval (44 in-scope questions, top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 0.977 | 0.977 | 0.883 | 6.3 |
| structure | bm25 | 0.886 | 0.886 | 0.751 | 0.5 |
| structure | hybrid | 0.955 | 0.955 | 0.877 | 6.7 |
| structure | hybrid+rerank | 0.977 | 0.977 | 0.913 | 1111.0 |
| fixed | dense | 0.864 | 0.864 | 0.636 | 6.3 |
| fixed | bm25 | 0.886 | 0.886 | 0.693 | 0.4 |
| fixed | hybrid | 0.864 | 0.864 | 0.699 | 6.4 |
| fixed | hybrid+rerank | 0.909 | 0.909 | 0.755 | 793.7 |

## Generation (structure + hybrid + rerank, generator `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`)

| Metric | Score |
|---|---|
| Faithfulness | 0.977 |
| Context precision | 0.913 |
| Context recall | 0.966 |
| Answer correctness | 0.955 |
| Cites an expected section | 0.977 |
| Refuses out-of-scope (6 q) | 1.0 |
| False refusals (in-scope) | 0.0 |
| Answers with invented citation markers | 0 |
| Median end-to-end latency (s) | 1.46 |

Judged 44/44 in-scope answers. Token usage: {"generator": {"calls": 50, "prompt_tokens": 66097, "completion_tokens": 4310}, "judge": {"calls": 44, "prompt_tokens": 64924, "completion_tokens": 35999}}
