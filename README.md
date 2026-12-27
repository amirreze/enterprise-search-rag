# NovaCloud Enterprise Search / RAG Pipeline

A compact retrieval-augmented generation prototype for searching fictional NovaCloud company policies and product documentation. It compares keyword, semantic, and hybrid retrieval, then asks Gemini to answer only from retrieved passages with validated citations or a clear abstention.

## Architecture

```text
Markdown / text documents
          |
       Chunker
          |
   +------+------+
   |      |      |
 BM25  Vector  Hybrid (reciprocal rank fusion)
          |      |
          +------+
             |
 Grounded Gemini Generator
             |
 Pydantic answer, citations, or abstention
```

The chunker loads `.md` and `.txt` files from `data/docs/` and attaches a document ID and chunk ID to every passage. BM25 ranks keyword matches, Vector ranks Gemini embeddings by cosine similarity, and Hybrid combines their rankings with reciprocal rank fusion. The Gemini generator (`gemini-3.5-flash-lite`) is instructed to use retrieved context only; its Pydantic response includes the answer, source citations, and a grounded flag. When context is insufficient, it returns: “I don't have enough information in the provided documents.”

Gemini calls are spaced by five seconds, with retries for transient 429 and 503 responses. The evaluation set in `data/eval_questions.json` contains 14 questions, including two deliberately unanswerable cases.

## Evaluation

Results from `outputs/eval_report.md`:

| Retriever | Hit@3 | Recall@3 | MRR | Citation Accuracy | Abstention Accuracy | Avg Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.857 | 0.857 | 0.786 | 1.000 | 1.000 | 4.98 |
| vector | 0.857 | 0.857 | 0.857 | 1.000 | 1.000 | 10.14 |
| hybrid | 0.857 | 0.857 | 0.821 | 1.000 | 1.000 | 5.62 |

Hit@3 and Recall@3 count whether the expected document appears among the top three retrieved chunks. The two out-of-scope questions are counted as misses, so the maximum score on this dataset is 12/14, or 0.857.

### Engineering takeaways

- **Vector** achieved the strongest ranking quality, with MRR 0.857, at the highest average latency of 10.14 seconds.
- **BM25** had the lowest average latency at 4.98 seconds, with MRR 0.786.
- **Hybrid** balanced ranking and latency: MRR 0.821 at 5.62 seconds.
- All three approaches reached 100% citation accuracy and 100% abstention accuracy on this 14-question evaluation. With only two unanswerable examples, these results are an initial benchmark rather than broad evidence of production performance.

## Setup and run

Python 3.15.2 was used for the measured run. Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate it with `source venv/bin/activate` instead. Create `.env` from `.env.example` only if you do not already have a `.env` file, then set `GEMINI_API_KEY` in it. Do not commit `.env`.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python run_eval.py --run
```

The evaluation writes detailed per-question results to `outputs/results.json` and a summary table to `outputs/eval_report.md`. Runtime depends on API latency and rate-limit spacing.