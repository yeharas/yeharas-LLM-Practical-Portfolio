# LLM Practical Portfolio

PUSL3205 Large Language Models and Generative AI, practical portfolio of Alahapperuma Senarathna (`10967067`).

This repository holds my work from all six lab sessions, in order. They start with a sentiment classifier built from word counts, move through a Transformer written from scratch and LoRA fine-tuning, and end with a Hybrid RAG pipeline and an AI agent using desktop tools, SQLite memory, RAG search, and Google Calendar.

What I took from the module as a whole is in [Final-Reflection.md](Final-Reflection.md).

## Labs Sheets

| Lab | What I did | Main tools | Result |
| :--- | :--- | :--- | :--- |
| [01 Machine learning](Lab-01-Machine-Learning/) | Cleaned 3,000 review sentences, converted them to Bag-of-Words / TF-IDF features, and trained sentiment classifiers | pandas, NLTK, scikit-learn | **83.33% accuracy** with TF-IDF + Logistic Regression; analyzed why BoW fails on negation and sarcasm |
| [02 LLMs in everyday life](Lab-02-LLM-Everyday-Life/) | Used LLMs as a product-development partner for Group 5, The Busy Student | Prompt Engineering, Claude AI, UI Mockups | **TaskMate AI**, an academic workload and crunch-radar assistant with deadline extraction and milestone breakdowns |
| [03 Tiny Transformer](Lab-03-Tiny-Transformer/) | Built causal self-attention, multi-head attention, and positional encodings from scratch and trained on TinyStories | PyTorch, Gradio | Working decoder-only Transformer trained to generate short stories |
| [04 Fine-tuning](Lab-04-Fine-Tune/) | Fine-tuned an open-weights LLM using LoRA on instruction data | HuggingFace, PEFT/LoRA, TRL, bitsandbytes | Adapted **0.20%** of total weights while keeping VRAM usage manageable on consumer hardware |
| [05 RAG pipeline](Lab-05-RAG-Pipeline/) | Built a local multi-PDF assistant and implemented Group 1 Hybrid Retrieval (BM25 + Cosine Dense + RRF + Cross-Encoder Reranking) | Ollama, ChromaDB, rank-bm25, SentenceTransformers, Streamlit | **0.9417 MRR**, **90.0% Recall@1**, **100% Recall@5**, **93.3% LLM-Judge** (Hybrid RRF), and **100%** abstention on unanswerable queries |
| [06 AI agents](Lab-06-AI-Agents/) | Built standalone tool-calling agents across Parts A–D with Windows GUI tools, grounded SQLite memory, Lab 5 RAG, and Google Calendar | Ollama (`llama3.2:3b`), LangChain, SQLite, PyAutoGUI, Google Calendar API | Calls the right desktop, memory, RAG, and calendar tools; recalls grounded facts across restarts |

## Repository layout

```text
LLM-Practical-Portfolio/
├── README.md
├── Final-Reflection.md
├── requirements.txt
├── pyrefly.toml
├── Lab-01-Machine-Learning/
│   ├── README.md
│   ├── notebook/
│   └── screenshots/
├── Lab-02-LLM-Everyday-Life/
│   ├── README.md
│   ├── group-activity/
│   └── screenshots/
├── Lab-03-Tiny-Transformer/
│   ├── README.md
│   ├── notebooks/
│   └── results/
├── Lab-04-Fine-Tune/
│   ├── README.md
│   ├── notebooks/
│   └── screenshots/
├── Lab-05-RAG-Pipeline/
│   ├── README.md
│   ├── requirements.txt
│   ├── notebooks/
│   ├── group-activity/
│   └── screenshots/
└── Lab-06-AI-Agents/
    ├── README.md
    ├── requirements.txt
    ├── part_a_calculator_agent.py
    ├── part_a_multi_tool_agent.py
    ├── part_b_memory_agent.py
    ├── part_c_rag_agent.py
    ├── part_d_calendar_agent.py
    └── screenshots/
```

## Running the code

- Labs 1, 3, 5, and 6 ran on Windows 11 with **Python 3.12**.
- Labs 5 and 6 require [Ollama](https://ollama.com) running locally with `llama3.2:3b` and `qwen3-embedding:0.6b` pulled.
- General dependencies for all labs (pinned versions) are in [`requirements.txt`](requirements.txt): `pip install -r requirements.txt`.
- Lab-specific dependencies for Labs 5 and 6 are also listed in [`Lab-05-RAG-Pipeline/requirements.txt`](Lab-05-RAG-Pipeline/requirements.txt) and [`Lab-06-AI-Agents/requirements.txt`](Lab-06-AI-Agents/requirements.txt).
- Specific run commands for each lab are in that folder's `README.md`.

## Not in this repository

- `credentials.json`, `client_secret*.json`, and `token.json` for Google Calendar (Lab 6), kept private via `.gitignore`.
- `student_memory.db` (Lab 6), created locally when running the memory agent.
- `chroma_db/` and `data/` (Lab 5), rebuilt locally from PDFs.
- `.venv/` and `__pycache__/`.
