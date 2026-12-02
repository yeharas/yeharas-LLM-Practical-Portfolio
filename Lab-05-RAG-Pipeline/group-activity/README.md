# Lab 05 Group Activity — Group 1: Hybrid Retrieval and Reranking

**Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval  
**Course:** PUSL 3205 — Large Language Models and Generative AI  
**Full Analysis:** [`Technical_Report.md`](Technical_Report.md)  

---

## Folder Contents

| File / Folder | Purpose |
| :--- | :--- |
| [`hybrid_rag.py`](hybrid_rag.py) | Core `HybridRAGAssistant` (`ChromaDB` cosine dense search + `BM25Okapi` sparse search + RRF + CPU `CrossEncoder` reranking) |
| [`app.py`](app.py) | Streamlit web application with sidebar toggle for *Hybrid + Reranking (Group 1)*, *Hybrid RRF*, and *Baseline RAG (Dense Only)* |
| [`evaluate_rag.py`](evaluate_rag.py) | Reproducible multi-run benchmark script (`L2 vs Cosine` ablation, `Recall@1/3/5`, `MRR`, word-boundary facts, `LLM-as-a-Judge`, abstention, latency) |
| [`eval_dataset.json`](eval_dataset.json) | 24-query evaluation dataset (`Q01–Q20` answerable across 5 university PDFs + `Q21–Q24` unanswerable abstention queries) |
| [`Technical_Report.md`](Technical_Report.md) | Technical report covering architecture, methodology, verified quantitative comparisons, and limitations |
| [`results/`](results/) | `architecture_diagram.png`, `benchmark_comparison.png`, `benchmark_summary.csv`, `benchmark_summary.json`, `distance_ablation.csv`, `per_query_results.csv` |

*(Shared university PDFs and the ChromaDB vector store reside in [`../data/`](../data/) and `../chroma_db/`, and Python dependencies are listed in [`../../requirements.txt`](../../requirements.txt).)*

---

## Quick Run

From `Lab-05-RAG-Pipeline/group-activity/`:

```powershell
pip install -r ../../requirements.txt
python evaluate_rag.py
streamlit run app.py
```
