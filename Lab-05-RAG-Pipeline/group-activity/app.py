"""University Knowledge Assistant — Group 1 Hybrid Retrieval & Reranking Streamlit App."""

import time
from pathlib import Path

import streamlit as st

from hybrid_rag import EMBED_MODEL, LLM_MODEL, RERANK_MODEL, HybridRAGAssistant

BASE_DIR = Path(__file__).resolve().parent
LAB_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else LAB_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db" if (BASE_DIR / "chroma_db").exists() else LAB_DIR / "chroma_db"
TOP_K = 5

MODE_LABELS = {
    "Hybrid + Reranking (Group 1)": "hybrid_rerank",
    "Hybrid RRF (No Reranker)": "hybrid_rrf",
    "Baseline RAG (Dense Only)": "dense",
}

st.set_page_config(page_title="University Knowledge Assistant", page_icon="🎓")


@st.cache_resource
def get_assistant() -> HybridRAGAssistant:
    assistant = HybridRAGAssistant(data_dir=DATA_DIR, db_dir=DB_DIR)
    assistant.ingest_folder()
    # Pre-warm CrossEncoder once so queries are fast during live demo
    assistant.get_reranker()
    return assistant


assistant = get_assistant()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Add documents")
    uploads = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
    if st.button("Add to knowledge base"):
        if not uploads:
            st.warning("Please upload at least one PDF file first.")
        else:
            with st.spinner("Reading, chunking and embedding..."):
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                for f in uploads:
                    data = f.getvalue()
                    (DATA_DIR / f.name).write_bytes(data)
                    st.info(assistant.ingest_pdf_bytes(data, f.name))

    st.divider()
    mode_label = st.radio(
        "Retrieval architecture",
        list(MODE_LABELS.keys()),
        index=0,
        help="Switch between Baseline Dense RAG and Group 1 Hybrid (BM25 + Dense + RRF + CrossEncoder).",
    )
    retrieval_mode = MODE_LABELS[mode_label]

    docs_in_db = assistant.list_documents()
    selected = []
    k = TOP_K
    if docs_in_db:
        st.divider()
        st.caption(f"Loaded documents ({len(docs_in_db)}):")
        for name, n in docs_in_db.items():
            st.caption(f"• {name} ({n} chunks)")
        selected = st.multiselect("Filter files (optional)", list(docs_in_db))
        k = st.slider("Chunks to retrieve (top-k)", 2, 10, TOP_K)

# ---------------- Main Chat Area ----------------
st.title("University Knowledge Assistant")
if retrieval_mode == "hybrid_rerank":
    st.caption(
        f"Group 1 Hybrid RAG: {LLM_MODEL} + {EMBED_MODEL} + BM25 + RRF + {RERANK_MODEL.split('/')[-1]}"
    )
elif retrieval_mode == "hybrid_rrf":
    st.caption(f"Hybrid RRF RAG: {LLM_MODEL} + {EMBED_MODEL} + BM25 + RRF")
else:
    st.caption(f"Baseline Dense RAG: {LLM_MODEL} + {EMBED_MODEL} + ChromaDB")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        for src in msg.get("sources", []):
            with st.expander(src["label"]):
                st.write(src["content"])

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not docs_in_db:
            answer = "Please add at least one PDF first."
            sources = []
            meta_line = ""
            st.markdown(answer)
        else:
            t0 = time.perf_counter()
            with st.spinner("Searching and reranking documents..."):
                hits = assistant.retrieve(
                    question, mode=retrieval_mode, k=k, only_sources=selected
                )
            t_ret = time.perf_counter() - t0

            t1 = time.perf_counter()
            answer = st.write_stream(assistant.stream_answer(question, hits))
            t_gen = time.perf_counter() - t1

            meta_line = (
                f"Mode: {mode_label} | Retrieval: {t_ret:.2f}s | Generation: {t_gen:.2f}s | "
                f"Total: {t_ret + t_gen:.2f}s"
            )
            st.caption(meta_line)

            sources = []
            for h in hits:
                if retrieval_mode == "dense":
                    score_str = f"distance {h.dense_distance:.3f}"
                elif retrieval_mode == "hybrid_rrf":
                    score_str = (
                        f"RRF {h.rrf_score:.4f} | dense #{h.dense_rank or '-'}, BM25 #{h.bm25_rank or '-'}"
                    )
                else:
                    score_str = (
                        f"rerank {h.rerank_score:.3f} | RRF {h.rrf_score:.4f} | "
                        f"dense #{h.dense_rank or '-'}, BM25 #{h.bm25_rank or '-'}"
                    )
                label = f"Source: {h.source}, page {h.page} ({score_str})"
                sources.append({"label": label, "content": h.content})
                with st.expander(label):
                    st.write(h.content)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "meta": meta_line, "sources": sources}
    )
