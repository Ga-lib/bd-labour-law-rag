## Retrieval (44 in-scope questions, top-5)

| Chunking | Retriever | Hit@5 | Recall@5 | MRR | ms/query |
|---|---|---|---|---|---|
| structure | dense | 1.000 | 1.000 | 0.887 | 7.2 |
| structure | bm25 | 0.909 | 0.909 | 0.755 | 0.8 |
| structure | hybrid | 0.977 | 0.977 | 0.881 | 7.0 |
| structure | hybrid+rerank | 1.000 | 1.000 | 0.917 | 1239.9 |
| fixed | dense | 0.864 | 0.864 | 0.636 | 6.3 |
| fixed | bm25 | 0.886 | 0.886 | 0.693 | 0.6 |
| fixed | hybrid | 0.864 | 0.864 | 0.699 | 6.7 |
| fixed | hybrid+rerank | 0.909 | 0.909 | 0.755 | 1080.3 |

## Generation (structure + hybrid + rerank, generator `openai/gpt-oss-120b`, judge `openai/gpt-oss-20b`)

| Metric | Score |
|---|---|
| Faithfulness | 1.0 |
| Context precision | 0.911 |
| Context recall | 1.0 |
| Answer correctness | 0.977 |
| Cites an expected section | 1.0 |
| Refuses out-of-scope (6 q) | 1.0 |
| False refusals (in-scope) | 0.0 |
| Answers with invented citation markers | 0 |
| Median end-to-end latency (s) | 1.87 |

Judged 44/44 in-scope answers. Token usage: {"generator": {"calls": 50, "prompt_tokens": 79558, "completion_tokens": 15727}, "judge": {"calls": 44, "prompt_tokens": 66204, "completion_tokens": 39011}}
