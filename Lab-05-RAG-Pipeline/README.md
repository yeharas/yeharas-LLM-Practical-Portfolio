# Lab 05 — RAG Architecture & Group 1 Hybrid Retrieval + Reranking

**Course:** PUSL3205 — Large Language Models and Generative AI  
**Author:** Alahapperuma Senarathna (`10967067`)  
**Individual Baseline Notebook:** [`notebooks/Lab5_RAG_University_Assistant.ipynb`](notebooks/Lab5_RAG_University_Assistant.ipynb)  
**Group 1 Activity Folder:** [`group-activity/`](group-activity/) ([`app.py`](group-activity/app.py) · [`hybrid_rag.py`](group-activity/hybrid_rag.py) · [`evaluate_rag.py`](group-activity/evaluate_rag.py))  
**Technical Report:** [`group-activity/Technical_Report.md`](group-activity/Technical_Report.md)  

---

## 1. Objective

This laboratory session covers two progressive stages of building a **University Knowledge Assistant**:
1. **Individual Lab (Baseline Naive RAG):** Set up a local Python 3.12 + Ollama + ChromaDB + Streamlit RAG pipeline capable of ingesting multiple university PDFs, indexing chunks with `qwen3-embedding:0.6b`, answering grounded questions with `llama3.2:3b` citations, and supporting on-demand user PDF uploads.
2. **Group 1 Activity (Hybrid Retrieval and Reranking):** Upgrade the baseline RAG system into an intelligent **Hybrid Retrieval + Reciprocal Rank Fusion (RRF) + Cross-Encoder Reranking** architecture inside [`group-activity/`](group-activity/), and rigorously benchmark **Recall@5, Recall@1, MRR, Answer Correctness, Abstention Accuracy, and Latency** against Naive Dense RAG.

---

## 2. System Architecture & Deliverables

### Architecture Overview (Baseline vs. Group 1 Enhanced RAG)

![Architecture Diagram](group-activity/results/architecture_diagram.png)

### Group 1 Deliverables Checklist

| Deliverable | Artifact in Repository |
| :--- | :--- |
| **Working enhanced RAG application** | [`group-activity/app.py`](group-activity/app.py) & [`group-activity/hybrid_rag.py`](group-activity/hybrid_rag.py) (Streamlit UI with live mode toggle) |
| **Proposed architecture diagram** | [`group-activity/results/architecture_diagram.png`](group-activity/results/architecture_diagram.png) |
| **Source code & setup instructions** | [`../requirements.txt`](../requirements.txt) & Setup section below |
| **Evaluation dataset (24 queries, 5 PDFs)** | [`group-activity/eval_dataset.json`](group-activity/eval_dataset.json) & [`data/`](data/) |
| **Experimental comparison results** | [`group-activity/results/benchmark_summary.csv`](group-activity/results/benchmark_summary.csv), [`group-activity/results/per_query_results.csv`](group-activity/results/per_query_results.csv), [`group-activity/results/distance_ablation.csv`](group-activity/results/distance_ablation.csv), [`group-activity/results/benchmark_comparison.png`](group-activity/results/benchmark_comparison.png) |
| **Technical report** | [`group-activity/Technical_Report.md`](group-activity/Technical_Report.md) |
| **Live demonstration** | `streamlit run group-activity/app.py` |

---

## 3. Part A — Individual Lab Implementation (Baseline RAG)

Implemented in [`notebooks/Lab5_RAG_University_Assistant.ipynb`](notebooks/Lab5_RAG_University_Assistant.ipynb):
- **Environment & Ollama Check:** Verified `llama3.2:3b` and `qwen3-embedding:0.6b` on `http://localhost:11434` and ChromaDB `1.5.9`.
- **Ingestion Pipeline (`PyMuPDF` + `RecursiveCharacterTextSplitter`):** Parsed PDFs page-by-page (`chunk_size=1000`, `chunk_overlap=150`) with MD5 content hashes (`<file_hash>-<idx>`) to prevent duplicate indexing.
- **Grounded Generation & Streamlit UI:** Built the dark-themed **University Knowledge Assistant** with multi-PDF uploads, file filtering, top-$k$ slider, and per-chunk distance citations.

### Individual Lab Screenshots

| Ollama & Models Check (`01_Checking_Ollama_and_models.png`) | PDF Ingestion (`02_Ingestion_Output.png`) |
| :---: | :---: |
| ![Ollama Check](screenshots/01_Checking_Ollama_and_models.png) | ![Ingestion](screenshots/02_Ingestion_Output.png) |

| Retrieval Test (`03_Test_Retrievel.png`) | Augmentation & Generation (`04_Augmentation_and_Generatioin.png`) |
| :---: | :---: |
| ![Retrieval Test](screenshots/03_Test_Retrievel.png) | ![Augmentation & Generation](screenshots/04_Augmentation_and_Generatioin.png) |

| Streamlit Launch (`05_Runing_Streamlit_app.png`) | Multi-PDF Answer & Citations (`06_Answer_with_Sources.png`) |
| :---: | :---: |
| ![Streamlit Launch](screenshots/05_Runing_Streamlit_app.png) | ![Answer with Sources](screenshots/06_Answer_with_Sources.png) |

| Out-of-Scope Refusal (`07_Refusal.png`) | On-Demand PDF Upload (`08_Upload.png`) |
| :---: | :---: |
| ![Refusal Check](screenshots/07_Refusal.png) | ![PDF Upload](screenshots/08_Upload.png) |

---

## 4. Part B — Group 1: Hybrid Retrieval and Reranking

Implemented inside [`group-activity/`](group-activity/) ([`hybrid_rag.py`](group-activity/hybrid_rag.py), [`app.py`](group-activity/app.py), [`evaluate_rag.py`](group-activity/evaluate_rag.py)):

1. **Dense Vector Retrieval (Cosine Space):** Queries `ChromaDB` (`hnsw:space = cosine`, `qwen3-embedding:0.6b`) for the top-15 semantic matches.
2. **Sparse Lexical Retrieval (`BM25Okapi`):** Indexes chunks with custom tokenization preserving alphanumeric module codes (e.g., `CS305.3`, `SE309.3`, `CN406.3`, `PUSL3123`), excludes non-matching zero-score chunks (`score <= 0`), and retrieves up to top-15 keyword matches.
3. **Reciprocal Rank Fusion (RRF):** Merges both candidate pools via $\text{RRF}(d) = \sum_{m} \frac{1}{60 + \text{rank}_m(d)}$.
4. **Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`):** Scores `(query, chunk)` pairs jointly on CPU (~0.50 s overhead, keeping GPU VRAM free for Ollama) and selects the top-5 chunks for `llama3.2:3b`.

### Experimental Results (24 Queries: 20 Answerable + 4 Unanswerable, 3 Generation Runs/Query)

Tested across **5 real university PDFs** (`169` total chunks: `UGC_Computing_Awards_Handbook.pdf`, `Lab sheet 5.pdf`, `Lab sheet 6.pdf`, `ai-ml coursework.pdf`, `Handbook-of-Final-Year-Research-Project.pdf`):

| Approach | Recall@1 | Recall@3 | Recall@5 | MRR | Fact Correctness | LLM-Judge Correctness | Abstention (`Q21–Q24`) | Avg Retrieval Latency | Avg Total Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dense Cosine)** | 70.0% | 95.0% | **100%** | 0.8208 | 88.9% | 85.8% | **100%** | 0.084 s | **0.760 s** |
| **Hybrid RRF (BM25 + Dense)** | 85.0% | **100%** | **100%** | 0.9250 | **91.7%** | **93.3%** | **100%** | **0.065 s** | 0.841 s |
| **Hybrid + Rerank (Group 1)** | **90.0%** | **100%** | **100%** | **0.9417** | 88.3% | 88.3% | **100%** | 0.563 s | 1.287 s |

![Benchmark Comparison](group-activity/results/benchmark_comparison.png)

### Key Observations
- **Higher Rank Precision (`MRR` +14.7%):** Dense-only retrieval ranked exact module queries below #1 (`SE309.3` at #3, `CN406.3` at #2, `CS406.3` at #4, `PUSL3123` at #3). On this 24-query benchmark, Hybrid + Reranking promoted **18/20 answerable queries (`90.0%`)** directly to **Rank #1** (`MRR = 0.9417`).
- **Best Accuracy/Speed Sweet Spot (`Hybrid RRF`):** Combining strict `BM25` (`score > 0`) + Cosine Dense via RRF achieved **91.7% word-boundary fact correctness** and **93.3% LLM-Judge correctness** with **0.065 s** retrieval latency (`0.841 s` total) across 3 averaged generation runs.
- **L2 vs. Cosine Ablation & Abstention:** An explicit ChromaDB distance ablation ([`group-activity/results/distance_ablation.csv`](group-activity/results/distance_ablation.csv)) confirmed identical retrieval metrics between `l2` and `cosine` for unit-normalized `qwen3-embedding:0.6b` embeddings, and all three cosine configurations achieved **100% abstention accuracy** on `Q21`–`Q24`. See [`group-activity/Technical_Report.md`](group-activity/Technical_Report.md) for verified per-query diagnostics and limitations.

---

## 5. Setup & Running Instructions

1. **Pull required Ollama models:**
   ```powershell
   ollama pull llama3.2:3b
   ollama pull qwen3-embedding:0.6b
   ```
2. **Install Python dependencies:**
   ```powershell
   pip install -r requirements.txt
   cd Lab-05-RAG-Pipeline
   ```
3. **Run the Group 1 Evaluation Benchmark:**
   ```powershell
   python group-activity/evaluate_rag.py
   ```
4. **Launch the Live Streamlit Demonstration:**
   ```powershell
   streamlit run group-activity/app.py
   ```
   Use the sidebar **Retrieval architecture** radio toggle to compare *Baseline RAG (Dense Only)*, *Hybrid RRF*, and *Hybrid + Reranking (Group 1)* live.
