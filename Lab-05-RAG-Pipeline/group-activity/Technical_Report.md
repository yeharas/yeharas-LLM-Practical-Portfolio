# Technical Report — Group 1: Hybrid Retrieval and Reranking for a University Knowledge Assistant

**Module:** PUSL 3205 — Large Language Models and Generative AI  
**Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval (Group 1)  
**Corpus Evaluated:** 5 University PDFs (`169` total text chunks)  
**Models Used:** `llama3.2:3b` (Ollama LLM + deterministic judge), `qwen3-embedding:0.6b` (Ollama Embeddings), `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU Reranker)

---

## 1. Background & Limitations of Baseline Naive RAG

The baseline university RAG assistant (`Lab 5`) uses fixed-size character chunking (`1000` characters, `150` overlap), dense vector embeddings (`qwen3-embedding:0.6b`), ChromaDB similarity search, and single-stage top-$k$ (`k=5`) retrieval before prompting `llama3.2:3b`. While effective for broad semantic questions, dense retrieval exhibits concrete weaknesses on university handbooks and technical lab sheets:

1. **Exact Code & Identifier Dilution:** Dense embeddings map module codes such as `SE309.3`, `CN406.3`, `CS406.3`, and `PUSL3123` into similar "computing module" regions of embedding space, causing relevant pages to drop to ranks 2–4 instead of rank 1 (`Recall@1 = 70.0%` on our benchmark).
2. **Tabular Multi-Column Spread:** Degree handbooks repeat similar module structures across specializations (*Computer Science*, *Software Engineering*, *Computer Networks*), causing generic semantic queries to rank adjacent specialization pages above the exact target page.
3. **Top-$k$ Noise Without Reranking:** Bi-encoder retrieval encodes queries and chunks independently without token-level cross-attention between exact query qualifiers and candidate passages.

---

## 2. Proposed Architecture (Hybrid Retrieval + Cross-Encoder Reranking)

Implemented in [`hybrid_rag.py`](hybrid_rag.py), [`app.py`](app.py), and [`evaluate_rag.py`](evaluate_rag.py), the Group 1 system replaces single-stage dense lookup with a three-stage pipeline:

![Proposed Architecture Diagram](results/architecture_diagram.png)

### 2.1 Dual-Path Candidate Generation (`top_n = 15` each)
- **Dense Vector Retriever (ChromaDB + Cosine Distance):** Explicitly configures ChromaDB with `collection_metadata={"hnsw:space": "cosine"}` and embeds text using `qwen3-embedding:0.6b` to retrieve the top-15 semantically similar chunks.
- **Sparse Lexical Retriever (`BM25Okapi`):** Indexes all chunks from the vector store using a domain-aware regex tokenizer (`[a-z0-9]+(?:[.\-][a-z0-9]+)*`) so dotted module codes (`cs305.3`, `se309.3`), hyphenated datasets (`cifar-10`), and CLI flags (`-p`) remain intact as atomic lexical tokens. Zero-score chunks (`scores[idx] <= 0`) are excluded before ranking so non-matching chunks never receive artificial BM25 ranks or Reciprocal Rank Fusion contributions.

### 2.2 Reciprocal Rank Fusion (RRF)
Candidate lists from dense search ($R_d$) and non-zero BM25 search ($R_s$) are merged without fragile score normalization via Reciprocal Rank Fusion:

$$\text{RRF}(c) = \sum_{r \in \{R_d, R_s\}} \frac{1}{k_{\text{RRF}} + \text{rank}_r(c)}, \quad k_{\text{RRF}} = 60$$

The top-12 fused candidates are forwarded either directly to generation (`hybrid_rrf`, taking the top 5) or to the cross-encoder reranker (`hybrid_rerank`).

### 2.3 Cross-Encoder Reranking & GPU Resource Management
- **Joint Query–Chunk Scoring:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each `(query, chunk)` pair jointly and returns the top-5 passages to `llama3.2:3b` (`temperature = 0.1`).
- **CPU Offloading Rationale:** The Cross-Encoder runs explicitly on `device="cpu"` so Ollama retains full GPU VRAM for `llama3.2:3b` and `qwen3-embedding:0.6b` without CUDA contention, trading a bounded CPU overhead (~0.5 s) for improved top-1 ranking.

### 2.4 System Implementation & Reproducibility Note (`_ensure_ipv4_socket`)
- On Windows hosts with partial IPv6 routing, `requests`/`urllib3` connections to `huggingface.co` (when loading or checking the SentenceTransformers Cross-Encoder) can stall waiting for IPv6 timeouts.
- [`hybrid_rag.py`](hybrid_rag.py) provides `_ensure_ipv4_socket()`, which wraps `socket.getaddrinfo` process-wide to force `AF_INET` (IPv4) only when no local cached Cross-Encoder snapshot is loaded offline. For fully offline reproducible runs once cached, running with `HF_HUB_OFFLINE=1` bypasses network resolution altogether.

---

## 3. Experimental Setup & Evaluation Methodology

### 3.1 Multi-PDF Knowledge Base & Evaluation Dataset
The indexed corpus spans **5 real university PDFs** (`169` chunks total at `CHUNK_SIZE = 1000`, `CHUNK_OVERLAP = 150`):
1. `UGC_Computing_Awards_Handbook.pdf`
2. `Lab sheet 5.pdf`
3. `Lab sheet 6.pdf`
4. `ai-ml coursework.pdf`
5. `Handbook-of-Final-Year-Research-Project.pdf`

[`eval_dataset.json`](eval_dataset.json) contains **24 evaluation queries**:
- **20 answerable queries (`Q01`–`Q20`):** Spanning exact module codes (`Q01`–`Q06`, `Q16`), policy/footnotes (`Q07`), technical CLI commands and stack details (`Q08`–`Q11`, `Q17`), multi-document concepts (`Q12`), semantic overviews (`Q13`–`Q15`, `Q18`), and project formatting/printing rules (`Q19`–`Q20`).
- **4 unanswerable / out-of-scope queries (`Q21`–`Q24`):** Tuition fees in LKR, lab Wi-Fi password, 2018 FIFA World Cup winner, and campus cafeteria Friday lunch menu, used to measure **abstention accuracy**.

### 3.2 Reproducible Metrics & Multi-Run Protocol
[`evaluate_rag.py`](evaluate_rag.py) persists **all** retrieval, generation, and latency metrics directly to [`results/benchmark_summary.csv`](results/benchmark_summary.csv), [`results/benchmark_summary.json`](results/benchmark_summary.json), [`results/per_query_results.csv`](results/per_query_results.csv), and [`results/distance_ablation.csv`](results/distance_ablation.csv):
- **Retrieval (20 answerable queries, page-level match):** `Recall@1`, `Recall@3`, `Recall@5`, and `MRR` (Mean Reciprocal Rank).
- **Multi-Run Generation (`NUM_GEN_RUNS = 3` per query):** Each query executes 3 independent `llama3.2:3b` generation passes (`temperature = 0.1`) to reduce single-run variance.
- **Word-Boundary Fact Correctness:** Regex word-boundary checks (`\b...\b`) over `required_facts` avoid false positives from bare digits or partial substrings.
- **LLM-as-a-Judge (`llm_judge_correctness`):** `llama3.2:3b` at `temperature = 0.0` scores each generated answer against the reference answer on a 3-point scale (`1.0` Correct, `0.5` Partial, `0.0` Incorrect/Abstained), reporting mean and standard deviation across the 3 runs.
- **Abstention Accuracy:** Regex check on `Q21`–`Q24` verifying that the model explicitly refuses unsupported answers rather than hallucinating.

---

## 4. Quantitative Results & Analysis

### 4.1 Extra Experiment: ChromaDB Distance Metric Ablation (`L2` vs. `Cosine`)
Comparing ChromaDB's default Euclidean (`l2`) space against explicit `cosine` space (`hnsw:space`) on the Baseline Dense retriever across all 20 answerable queries ([`results/distance_ablation.csv`](results/distance_ablation.csv)):

| ChromaDB Space | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Retrieval Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`l2` (Default)** | 70.0% | 95.0% | 100% | 0.8208 | 0.062 s |
| **`cosine` (Configured)** | 70.0% | 95.0% | 100% | 0.8208 | 0.057 s |

Retrieval rankings are identical because `qwen3-embedding:0.6b` outputs $L_2$-normalized vectors: for unit vectors, squared Euclidean distance satisfies $\|u - v\|_2^2 = 2 - 2\cos(u, v)$, which is a strictly monotonic transformation of cosine distance ($1 - \cos(u, v)$). Setting `hnsw:space: cosine` aligns the vector store explicitly with standard cosine similarity semantics while preserving identical retrieval quality.

### 4.2 End-to-End Architecture Benchmark (24 Queries, 3 Generation Runs/Query)

| Approach | Recall@1 | Recall@3 | Recall@5 | MRR | Fact Correctness | LLM-Judge Correctness | Abstention Acc. (`Q21–Q24`) | Avg Retrieval Latency | Avg Gen Latency | Avg Total Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dense Cosine)** | 70.0% | 95.0% | **100%** | 0.8208 | 88.9% | 85.8% | **100%** | 0.084 s | **0.676 s** | **0.760 s** |
| **Hybrid RRF (BM25 + Dense)** | 85.0% | **100%** | **100%** | 0.9250 | **91.7%** | **93.3%** | **100%** | **0.065 s** | 0.776 s | 0.841 s |
| **Hybrid + Rerank (Group 1)** | **90.0%** | **100%** | **100%** | **0.9417** | 88.3% | 88.3% | **100%** | 0.563 s | 0.724 s | 1.287 s |

![Benchmark Comparison](results/benchmark_comparison.png)

### 4.3 Key Findings & Per-Query Inspection

1. **Hybrid Retrieval Consistently Promotes Exact Module Codes to Rank #1:**
   Because `Recall@5` saturates at `100%` on this 5-PDF corpus, **`Recall@1` and `MRR` separate the three architectures**. On exact-identifier queries where dense baseline missed Rank #1, lexical fusion and reranking moved targets upward ([`results/per_query_results.csv`](results/per_query_results.csv)):
   - `Q02` (`SE309.3`): Baseline rank `3` $\rightarrow$ Hybrid RRF rank `1`, Hybrid + Rerank rank `1`.
   - `Q03` (`CN406.3`): Baseline rank `2` $\rightarrow$ Hybrid RRF rank `1`, Hybrid + Rerank rank `1`.
   - `Q05` (`CS406.3`): Baseline rank `4` $\rightarrow$ Hybrid RRF rank `2`, Hybrid + Rerank rank `1`.
   - `Q16` (`PUSL3123`): Baseline rank `3` $\rightarrow$ Hybrid RRF rank `1`, Hybrid + Rerank rank `1`.
   Taken together, the observed gains (`70.0%` $\rightarrow$ `90.0%` `Recall@1`; `0.8208` $\rightarrow$ `0.9417` `MRR`) **suggest** that BM25 exact token matching combined with cross-encoder reranking substantially sharpens top-1 precision for university module queries, though the 18/20 vs. 14/20 sample difference is too small to establish statistical significance by itself.

2. **Verified Root Cause of `Q06` (`CS302.3`) & `Q07` (Internship Policy) Behavior:**
   - **Why `baseline_dense` and `hybrid_rerank` failed `Q06` while `hybrid_rrf` succeeded:** In [`results/per_query_results.csv`](results/per_query_results.csv), `Q06` asks for `CS302.3` in Computer Science Year 03 (expected page `p.13`). All three approaches achieved `first_relevant_rank = 2` (`p.16`, `p.13` in top 2). However, `baseline_dense` and `hybrid_rerank` both produced `llm_judge_mean = 0.00` (`std = 0.00`) across all 3 passes (abstained with *"I could not find the information about the module CS302.3"*), whereas `hybrid_rrf` scored `1.00` (`std = 0.00`). Inspection confirms that `p.13` splits across `1000`-character chunks such that a page-level hit on `p.13` can retrieve the half of `p.13` that omits the `CS302.3` row, whereas `hybrid_rrf`'s top-5 pool (`p.16 | p.13 | p.7 | p.10 | p.16`) surfaced a `p.7` chunk explicitly listing `CS302.3 Cryptography (Elective)`.
   - **Partial Credit on `Q07`:** On `Q07` (Internship GPA & Level 3 credit policy, expected `p.8`), all three methods retrieved `p.8` at ranks `2–3` and scored `llm_judge_mean = 0.50` (`std = 0.00`): every system correctly stated that the internship does not contribute to GPA calculation, while `hybrid_rrf` and `hybrid_rerank` omitted the Level 3 credit contribution clause (`fact_correctness_mean = 0.6667` vs. `0.8889` for baseline).

3. **Why Hybrid RRF Scored Highest on Answer Correctness (`93.3%` Judge) Despite Lower `MRR` Than Reranking:**
   On the 3-run average, `Hybrid RRF` outperformed `Hybrid + Rerank` in both `Fact Correctness` (`91.7%` vs. `88.3%`) and `LLM-Judge Correctness` (`93.3%` vs. `88.3%`) while remaining faster (`0.065 s` retrieval vs. `0.563 s`). With a 3B generator (`llama3.2:3b`), `Hybrid RRF` preserved complementary top-5 chunks (`p.7` alongside `p.13`/`p.16` for `Q06`), whereas the general-domain web Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) occasionally reordered multi-column handbook chunks in a way that displaced the exact module-table chunk (`Q06`) or increased partial omissions (`Q05`, `Q07`).

4. **Strict Grounded Abstention (`100%` Across All Approaches):**
   All three cosine-indexed configurations refused all 4 out-of-scope questions (`Q21`–`Q24`) cleanly across all 3 generation runs (`abstention_mean = 1.0`, `std = 0.0`), demonstrating that the strict prompt-grounding instruction holds without hallucination even when dense or lexical search returns top-5 unrelated handbook pages.

---

## 5. Limitations & Future Work

1. **Small Author-Written Evaluation Set:** The benchmark uses 20 answerable and 4 unanswerable queries authored alongside the corpus. While multi-run evaluation (`NUM_GEN_RUNS = 3`) stabilizes generation variance (`std = 0.0` on most queries), differences such as 18/20 vs. 14/20 `Recall@1` hits should be interpreted as directional evidence rather than a statistically powered proof.
2. **Page-Level Ground Truth & `Recall@5` Saturation:** At `169` chunks across 5 PDFs, all three methods reach `Recall@5 = 100%`, leaving `Recall@1` and `MRR` to discriminate methods. Furthermore, page-level labeling (`pdf:page`) counts a retrieved chunk as relevant even when a 1000-character page split omits the specific table row (`Q06`). Future evaluation should use **chunk-ID-level ground truth** and a larger corpus (20+ documents).
3. **LLM-as-a-Judge Bias/Capacity:** Using `llama3.2:3b` as the judge avoids external API dependencies and keeps everything local, but a 3B judge can occasionally apply rigid phrasing rules (e.g., `Q14` scored `0.5` across all three systems despite all systems matching all `required_facts = 1.0`). Cross-checking with larger judges or reference frameworks such as **RAGAS** is recommended for production audits.
4. **Domain Shift in Off-the-Shelf Cross-Encoder:** `ms-marco-MiniLM-L-6-v2` is trained on natural web passages rather than PDF table layouts; fine-tuning a lightweight reranker on academic QA pairs or pairing hybrid retrieval with **section-aware / table-preserving chunking** (Group 2) would resolve split-table edge cases like `Q06`.
5. **Latency–Precision Trade-Off:** CPU cross-encoder reranking adds ~`0.498 s` (`0.563 s` vs. `0.065 s` retrieval) over RRF alone. **Hybrid RRF** offers the strongest accuracy-per-second profile for interactive local deployment, while **Hybrid + Reranking** is preferable when top-1 citation precision (`90.0%` `Recall@1`) is prioritized.

---

## 6. Interactive Demonstration

The upgraded Streamlit application ([`app.py`](app.py)) exposes a live sidebar **Retrieval architecture** toggle allowing side-by-side testing of *Hybrid + Reranking (Group 1)*, *Hybrid RRF (No Reranker)*, and *Baseline RAG (Dense Only)* with per-query retrieval latency and citation source attribution over uploaded or pre-indexed university PDFs.
