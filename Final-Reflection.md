# Final Course Reflection: Large Language Models & Generative AI

**Course:** PUSL 3205 — Large Language Models and Generative AI  
**Author:** Alahapperuma Senarathna
**ID No:** 10967067
---

## Executive Summary

This portfolio represents an intensive, end-to-end practical exploration of Natural Language Processing (NLP), Transformer Architectures, and Generative AI systems. Over the course of six hands-on laboratory modules, the curriculum advanced systematically: starting from classical bag-of-words text classifiers, progressing through building decoder-only transformers from scratch, parameter-efficient fine-tuning (PEFT), and hybrid Retrieval-Augmented Generation (RAG), culminating in autonomous tool-using AI agents.

---

## Lab-by-Lab Syntheses & Technical Insights

```
Classical NLP (BoW / TF-IDF)
        │  [Limits: Disregards word order, syntax, and discourse connectives]
        ▼
Transformer Foundations (Self-Attention & Scaled Dot-Product)
        │  [Causal decoder trained on TinyStories from scratch]
        ▼
Domain Adaptation (PEFT & Instruction Fine-Tuning)
        │  [Adapting base models with LoRA without catastrophic forgetting]
        ▼
Knowledge Grounding (Hybrid Retrieval-Augmented Generation)
        │  [Mitigating hallucinations with dense vector + BM25 sparse search]
        ▼
Compound AI Systems (Autonomous Agents with Tool Use & Memory)
           [Multi-step ReAct loops, deterministic external tools, persistent state]
```

### 1. Classical Machine Learning vs. Dense Contextual Representations (Lab 1)
* **Core Takeaway:** Classical linear models (Logistic Regression, Support Vector Machines) combined with TF-IDF form strong, computationally inexpensive baselines (achieving $83.33\%$ accuracy on sentiment classification).
* **Fundamental Limitation:** As demonstrated with *"The battery life is decent, but the screen quality is not very good"*, bag-of-words and shallow n-grams fail on adversative discourse structures (e.g., `"but"` clauses) and multi-token negation distances. This established the necessity of deep sequential attention mechanisms.

### 2. Generative AI in Practical Problem Spaces (Lab 2)
* **Core Takeaway:** Transitioning from passive text generation to using LLMs as architectural partners. In **TaskMate AI (Group 5)**, we demonstrated how LLMs can act as product-development partners to solve everyday student time management and deadline clustering by parsing syllabus documents into structured milestones and crunch-week alerts.

### 3. Transformer Mechanics from Scratch (Lab 3)
* **Core Takeaway:** Implementing Scaled Dot-Product Attention, Multi-Head Attention, Positional Encodings, and Causal Masking demystified the transformer architecture.
* **Key Math & Dynamics:**
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
  Training a compact transformer on the **TinyStories** dataset demonstrated how syntactic coherence and basic storytelling emerge even within parameter-constrained models through autoregressive next-token prediction.

### 4. Parameter-Efficient Fine-Tuning (PEFT / LoRA) (Lab 4)
* **Core Takeaway:** Full fine-tuning of billions of parameters is computationally prohibitive and prone to catastrophic forgetting.
* **Technical Breakthrough:** Low-Rank Adaptation (LoRA) injects trainable rank decomposition matrices into frozen attention projections:
  $$W = W_0 + \Delta W = W_0 + B \cdot A, \quad \text{where } B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}, r \ll \min(d, k)$$
  This reduced trainable parameters by $>95\%$ while achieving specialized instruction-following capabilities.

### 5. Knowledge Grounding with Hybrid RAG (Lab 5)
* **Core Takeaway:** Parametric memory is static and prone to hallucinations. Retrieval-Augmented Generation decouples knowledge storage from reasoning capabilities.
* **Architecture & Results:** Combining Cosine dense vector embeddings (ChromaDB + `qwen3-embedding:0.6b`) with sparse lexical search (`BM25Okapi`), Reciprocal Rank Fusion (RRF), and CPU Cross-Encoder reranking across 5 university PDFs (`169` chunks) raised `Recall@1` from `70.0%` to `90.0%` and `MRR` from `0.8208` to `0.9417`, while Hybrid RRF achieved `93.3%` LLM-Judge correctness and `100%` abstention on out-of-scope queries.

### 6. Autonomous Agents & Tool Use (Lab 6 — AI Agents)
* **Core Takeaway:** Modern AI systems are shifting from standalone generative models to **Compound AI Systems**.
* **Implementation:** Built four progressive tool-calling agents ([`Lab-06-AI-Agents/`](Lab-06-AI-Agents/)) using `llama3.2:3b`: Windows desktop automation (Calculator, Notepad, file search/create, system info), grounded three-layer memory (short-term history, SQLite `student_memory.db` with `_is_grounded()` hallucination filtering, and working memory), Lab 5 RAG integration (`university_docs`), and Google Calendar OAuth2 scheduling.

---

## Overarching Reflection & The Future of AI Engineering

Working through these practical assignments revealed that the true challenge in modern AI engineering is not merely training large models, but **engineering reliable systems around them**:
1. **Determinism vs. Probabilism:** Leveraging LLMs for fuzzy reasoning, language comprehension, and routing, while strictly offloading arithmetic, deterministic database lookups, and state persistence to proven software tools.
2. **Evaluation-Driven Development:** Subjective prompt tweaking is fragile. Systematic evaluation using quantitative metrics (F1-score, Loss curves, BLEU/ROUGE, Retrieval MRR, Tool Execution Success Rate) is essential for production deployment.
3. **Compound AI Architectures:** The most resilient enterprise AI applications will be hybrid architectures combining fine-tuned small models, hybrid retrieval caches, and autonomous agentic workflows.

---  

## Academic Integrity & Generative AI Declaration

Generative AI tools were used in an assistive capacity in line with the PUSL3205 assessment brief (A2 – Planning & Structuring, A4 – Research Assistance, A5 – Language Refinement, and A8 – Technical Guidance & Debugging Support). All code, experiments, and observations were tested, verified, and documented individually.

---

*This portfolio serves as both an academic milestone and a foundational codebase for building production-grade Generative AI applications.*

