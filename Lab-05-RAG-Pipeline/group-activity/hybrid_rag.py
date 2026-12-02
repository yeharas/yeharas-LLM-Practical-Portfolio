"""Core Baseline & Group 1 Hybrid RAG (BM25 + Dense Vector + RRF + Cross-Encoder Reranking)."""

from __future__ import annotations

import hashlib
import os
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import pymupdf
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# Default stack configuration matching PUSL3205 Lab 5
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
COLLECTION_NAME = "university_docs"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RRF_K = 60


def _ensure_ipv4_socket() -> None:
    """Fallback monkey-patch forcing IPv4 DNS resolution when IPv6 stalls HF Hub downloads.

    Note: This mutates `socket.getaddrinfo` process-wide and is invoked only as a fallback
    when loading the CrossEncoder from local cache fails (see Technical Report Section 2.4).
    """
    if getattr(socket, "_ipv4_patched", False):
        return
    orig_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        return orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)

    socket.getaddrinfo = _ipv4_getaddrinfo
    socket._ipv4_patched = True


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text while preserving dotted academic module codes (e.g., cs305.3)."""
    lowered = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "." in tok:
            tokens.extend(part for part in tok.split(".") if part)
    return tokens


@dataclass
class RetrievedChunk:
    """Single retrieved chunk with provenance and scoring metadata across stages."""

    chunk_id: str
    content: str
    source: str
    page: int
    dense_rank: Optional[int] = None
    dense_distance: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


def build_chroma_filter(only_sources: Optional[Iterable[str]]) -> Optional[dict]:
    """Create a ChromaDB metadata filter for one or multiple PDF filenames."""
    if not only_sources:
        return None
    sources = list(only_sources)
    if len(sources) == 1:
        return {"source": sources[0]}
    return {"source": {"$in": sources}}


class HybridRAGAssistant:
    """Unified RAG engine supporting Baseline Dense RAG and Group 1 Hybrid + Rerank RAG."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        db_dir: str | Path = "chroma_db",
        collection_name: str = COLLECTION_NAME,
        distance_metric: str = "cosine",
        llm_model: str = LLM_MODEL,
        embed_model: str = EMBED_MODEL,
        rerank_model: str = RERANK_MODEL,
        ollama_url: str = OLLAMA_URL,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir = str(db_dir)
        self.collection_name = collection_name
        self.distance_metric = distance_metric
        self.ollama_url = ollama_url
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.rerank_model_name = rerank_model

        self.embeddings = OllamaEmbeddings(model=embed_model, base_url=ollama_url)
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.db_dir,
            collection_metadata={"hnsw:space": self.distance_metric},
        )
        self.llm = ChatOllama(model=llm_model, base_url=ollama_url, temperature=0.1)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a university knowledge assistant. Answer the user's question using ONLY "
                "the context below. If the answer is not in the context, say you could not find "
                "it in the provided documents - do not invent information. "
                "Cite sources like [file name, p.X]. Be concise and use lists where helpful.\n\n"
                "Context:\n{context}",
            ),
            ("human", "{question}"),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

        # Lazy-loaded CrossEncoder and cached BM25 corpus state
        self._reranker = None
        self._bm25_index: Optional[BM25Okapi] = None
        self._bm25_docs: List[dict] = []
        self._bm25_cached_count: int = -1

    def get_reranker(self):
        """Load the CrossEncoder reranker on CPU from local cache (keeps GPU VRAM free for Ollama)."""
        if self._reranker is not None:
            return self._reranker
        from sentence_transformers import CrossEncoder

        try:
            self._reranker = CrossEncoder(
                self.rerank_model_name, device="cpu", local_files_only=True
            )
        except Exception:
            _ensure_ipv4_socket()
            self._reranker = CrossEncoder(self.rerank_model_name, device="cpu")
        return self._reranker

    # ------------------------------------------------------------------
    # PDF Ingestion & Corpus Management
    # ------------------------------------------------------------------
    @staticmethod
    def file_hash(data: bytes) -> str:
        return hashlib.md5(data).hexdigest()[:12]

    @staticmethod
    def pdf_bytes_to_pages(data: bytes, name: str, fhash: str) -> List[Document]:
        pages: List[Document] = []
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            for i, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    pages.append(
                        Document(
                            page_content=text,
                            metadata={"source": name, "page": i, "file_hash": fhash},
                        )
                    )
        return pages

    def is_ingested(self, fhash: str) -> bool:
        return len(self.vectorstore.get(where={"file_hash": fhash}, limit=1)["ids"]) > 0

    def ingest_pdf_bytes(self, data: bytes, name: str) -> str:
        fhash = self.file_hash(data)
        if self.is_ingested(fhash):
            return f"SKIPPED  {name} (already ingested)"
        pages = self.pdf_bytes_to_pages(data, name, fhash)
        if not pages:
            return f"WARNING  {name}: no extractable text (scanned PDF?)"
        chunks = self.splitter.split_documents(pages)
        ids = [f"{fhash}-{i}" for i in range(len(chunks))]
        self.vectorstore.add_documents(chunks, ids=ids)
        self._bm25_cached_count = -1  # invalidate BM25 cache
        return f"INGESTED {name}: {len(pages)} pages -> {len(chunks)} chunks"

    def ingest_folder(self, folder: Optional[Path] = None) -> List[str]:
        target = Path(folder) if folder else self.data_dir
        pdfs = sorted(target.glob("*.pdf"))
        if not pdfs:
            return [f"No PDFs found in {target}"]
        return [self.ingest_pdf_bytes(p.read_bytes(), p.name) for p in pdfs]

    def list_documents(self) -> dict[str, int]:
        metas = self.vectorstore.get(include=["metadatas"])["metadatas"]
        counts: dict[str, int] = {}
        for m in metas:
            src = m["source"]
            counts[src] = counts.get(src, 0) + 1
        return counts

    def _ensure_bm25(self) -> None:
        """Build or refresh BM25Okapi over all chunks currently stored in ChromaDB."""
        total = self.vectorstore._collection.count()
        if self._bm25_index is not None and self._bm25_cached_count == total:
            return
        payload = self.vectorstore.get(include=["documents", "metadatas"])
        ids = payload.get("ids", [])
        docs = payload.get("documents", [])
        metas = payload.get("metadatas", [])
        self._bm25_docs = [
            {
                "id": cid,
                "content": text,
                "source": meta.get("source", "unknown"),
                "page": int(meta.get("page", 0)),
            }
            for cid, text, meta in zip(ids, docs, metas)
        ]
        tokenized = [tokenize_for_bm25(d["content"]) for d in self._bm25_docs]
        self._bm25_index = BM25Okapi(tokenized) if tokenized else None
        self._bm25_cached_count = total

    # ------------------------------------------------------------------
    # Retrievers: Baseline Dense vs. BM25 + RRF + CrossEncoder Reranking
    # ------------------------------------------------------------------
    def retrieve_dense(
        self, query: str, k: int = 5, only_sources: Optional[Iterable[str]] = None
    ) -> List[RetrievedChunk]:
        """Baseline Naive RAG: dense vector top-k similarity search via ChromaDB."""
        hits = self.vectorstore.similarity_search_with_score(
            query, k=k, filter=build_chroma_filter(only_sources)
        )
        results: List[RetrievedChunk] = []
        for rank, (doc, distance) in enumerate(hits, start=1):
            cid = getattr(doc, "id", None) or f"{doc.metadata.get('file_hash','')}-{doc.metadata.get('page',0)}-{hash(doc.page_content)}"
            results.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    content=doc.page_content,
                    source=str(doc.metadata.get("source", "unknown")),
                    page=int(doc.metadata.get("page", 0)),
                    dense_rank=rank,
                    dense_distance=float(distance),
                )
            )
        return results

    def retrieve_bm25(
        self, query: str, k: int = 15, only_sources: Optional[Iterable[str]] = None
    ) -> List[RetrievedChunk]:
        """Sparse lexical retrieval using BM25Okapi over stored document chunks."""
        self._ensure_bm25()
        if self._bm25_index is None or not self._bm25_docs:
            return []

        allowed = set(only_sources) if only_sources else None
        scores = self._bm25_index.get_scores(tokenize_for_bm25(query))
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)

        results: List[RetrievedChunk] = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                continue  # ignore zero-overlap chunks so they do not get artificial BM25/RRF ranks
            item = self._bm25_docs[idx]
            if allowed and item["source"] not in allowed:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=item["id"],
                    content=item["content"],
                    source=item["source"],
                    page=item["page"],
                    bm25_rank=len(results) + 1,
                    bm25_score=float(scores[idx]),
                )
            )
            if len(results) >= k:
                break
        return results

    def retrieve_hybrid(
        self,
        query: str,
        k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = RRF_K,
        use_reranker: bool = True,
        only_sources: Optional[Iterable[str]] = None,
    ) -> List[RetrievedChunk]:
        """Group 1 pipeline: Dense + BM25 -> Reciprocal Rank Fusion -> CrossEncoder Reranking."""
        # Fetch dense candidates (Chroma stores exact ids in collection; retrieve with ids via collection or key by (source,page,content))
        dense_raw = self.vectorstore.similarity_search_with_score(
            query, k=candidate_k, filter=build_chroma_filter(only_sources)
        )
        bm25_hits = self.retrieve_bm25(query, k=candidate_k, only_sources=only_sources)

        merged: dict[tuple[str, int, str], RetrievedChunk] = {}

        for rank, (doc, dist) in enumerate(dense_raw, start=1):
            src = str(doc.metadata.get("source", "unknown"))
            pg = int(doc.metadata.get("page", 0))
            key = (src, pg, doc.page_content)
            cid = getattr(doc, "id", None) or f"{src}:{pg}:{rank}"
            chunk = merged.get(key)
            if chunk is None:
                chunk = RetrievedChunk(chunk_id=str(cid), content=doc.page_content, source=src, page=pg)
                merged[key] = chunk
            chunk.dense_rank = rank
            chunk.dense_distance = float(dist)
            chunk.rrf_score += 1.0 / (rrf_k + rank)

        for hit in bm25_hits:
            key = (hit.source, hit.page, hit.content)
            chunk = merged.get(key)
            if chunk is None:
                chunk = RetrievedChunk(
                    chunk_id=hit.chunk_id,
                    content=hit.content,
                    source=hit.source,
                    page=hit.page,
                )
                merged[key] = chunk
            else:
                chunk.chunk_id = hit.chunk_id
            chunk.bm25_rank = hit.bm25_rank
            chunk.bm25_score = hit.bm25_score
            if hit.bm25_rank is not None:
                chunk.rrf_score += 1.0 / (rrf_k + hit.bm25_rank)

        fused = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)
        pool = fused[:candidate_k]

        if use_reranker and pool:
            reranker = self.get_reranker()
            pairs = [(query, c.content) for c in pool]
            scores = reranker.predict(pairs)
            for chunk, score in zip(pool, scores):
                chunk.rerank_score = float(score)
            pool.sort(key=lambda c: (c.rerank_score is not None, c.rerank_score or 0.0), reverse=True)

        return pool[:k]

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        k: int = 5,
        only_sources: Optional[Iterable[str]] = None,
    ) -> List[RetrievedChunk]:
        """Dispatch retrieval by mode: 'dense' (baseline), 'hybrid_rrf', or 'hybrid_rerank'."""
        if mode == "dense":
            return self.retrieve_dense(query, k=k, only_sources=only_sources)
        if mode == "hybrid_rrf":
            return self.retrieve_hybrid(query, k=k, use_reranker=False, only_sources=only_sources)
        return self.retrieve_hybrid(query, k=k, use_reranker=True, only_sources=only_sources)

    @staticmethod
    def format_context(hits: List[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source {i}: {h.source}, p.{h.page}]\n{h.content}" for i, h in enumerate(hits, start=1)
        )

    def generate_from_hits(self, question: str, hits: List[RetrievedChunk]) -> tuple[str, float]:
        """Generate grounded LLM response from retrieved chunks and measure generation latency."""
        if not hits:
            return "No documents in the knowledge base yet. Add a PDF first.", 0.0
        t1 = time.perf_counter()
        answer = self.chain.invoke({"context": self.format_context(hits), "question": question})
        t_gen = time.perf_counter() - t1
        return answer.strip(), t_gen

    def ask(
        self,
        question: str,
        mode: str = "hybrid_rerank",
        k: int = 5,
        only_sources: Optional[Iterable[str]] = None,
    ) -> dict:
        t0 = time.perf_counter()
        hits = self.retrieve(question, mode=mode, k=k, only_sources=only_sources)
        t_ret = time.perf_counter() - t0
        answer, t_gen = self.generate_from_hits(question, hits)
        return {
            "answer": answer,
            "hits": hits,
            "retrieval_time": t_ret,
            "generation_time": t_gen,
            "total_time": t_ret + t_gen,
        }

    def stream_answer(self, question: str, hits: List[RetrievedChunk]):
        """Stream LLM tokens given pre-retrieved chunks (used by Streamlit UI)."""
        return self.chain.stream({"context": self.format_context(hits), "question": question})
