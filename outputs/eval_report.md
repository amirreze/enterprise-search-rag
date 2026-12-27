# NovaCloud RAG Evaluation

- Questions: 14
- Retrieved context: top 3 chunks
- Hit@3 / Recall@3: fraction of questions whose expected document appears in the top three chunks (one relevant document per answerable question; unanswerable cases score 0).
- MRR: mean reciprocal rank of the first chunk from the expected document; unanswerable cases score 0.
- Citation Accuracy: answerable cases count as correct when at least one citation names the expected document; unanswerable cases count as correct when no citation is returned.
- Abstention Accuracy: fraction of cases where the generator abstained exactly for the unanswerable questions.
- Avg Latency: retrieval plus answer-generation wall time per question, including API spacing.

| Retriever | Hit@3 | Recall@3 | MRR | Citation Accuracy | Abstention Accuracy | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.857 | 0.857 | 0.786 | 1.000 | 1.000 | 4.98 |
| vector | 0.857 | 0.857 | 0.857 | 1.000 | 1.000 | 10.14 |
| hybrid | 0.857 | 0.857 | 0.821 | 1.000 | 1.000 | 5.62 |

Detailed per-question answers, citations, and rankings are in `results.json`.
