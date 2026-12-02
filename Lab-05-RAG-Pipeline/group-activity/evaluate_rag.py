"""Reproducible multi-run Group 1 RAG benchmark (Cosine + L2 ablation, R@1/3/5, MRR, LLM-as-Judge, Abstention)."""

from __future__ import annotations

import json
import re
import statistics
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
from langchain_ollama import ChatOllama

from hybrid_rag import LLM_MODEL, OLLAMA_URL, HybridRAGAssistant, RetrievedChunk

BASE_DIR = Path(__file__).resolve().parent
LAB_DIR = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data" if (BASE_DIR / "data").exists() else LAB_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db" if (BASE_DIR / "chroma_db").exists() else LAB_DIR / "chroma_db"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_GEN_RUNS = 3  # Multiple generation runs per query to reduce sampling variance

ABSTENTION_PATTERNS = (
    "could not find",
    "couldn't find",
    "cannot find",
    "can't find",
    "not mentioned",
    "not provided",
    "not available",
    "does not contain",
    "do not contain",
    "no information",
    "not in the context",
    "not in the provided",
)


def find_supporting_rank(
    hits: List[RetrievedChunk], target_source: str | None, target_page: int | None
) -> int | None:
    """Return 1-based rank of the first chunk matching both source PDF and page number."""
    if not target_source or target_page is None:
        return None
    for rank, hit in enumerate(hits, start=1):
        if hit.source == target_source and hit.page == target_page:
            return rank
    return None


def score_answer_facts(answer: str, required_facts: List) -> float:
    """Phrase/boundary factual coverage score in [0.0, 1.0]."""
    ans_low = answer.lower()
    if not required_facts:
        return 1.0
    matched = 0
    for fact in required_facts:
        options = fact if isinstance(fact, list) else [fact]
        for opt in options:
            opt_low = opt.lower()
            # Use word boundaries for alphanumeric tokens so '3' never matches 'cs305.3'
            if re.fullmatch(r"[a-z0-9.\-]+", opt_low):
                if re.search(rf"(?<![a-z0-9.]){re.escape(opt_low)}(?![a-z0-9.])", ans_low):
                    matched += 1
                    break
            elif opt_low in ans_low:
                matched += 1
                break
    return matched / len(required_facts)


def is_abstention(answer: str) -> bool:
    """Check whether the assistant appropriately refused an unanswerable question."""
    ans_low = answer.lower()
    return any(p in ans_low for p in ABSTENTION_PATTERNS)


def llm_judge_score(
    judge_llm: ChatOllama,
    question: str,
    reference: str,
    candidate: str,
    answerable: bool,
) -> float:
    """Score answer faithfulness/correctness on {0.0, 0.5, 1.0} using deterministic LLM judge."""
    if answerable:
        rubric = (
            "Grade the CANDIDATE answer against the REFERENCE answer for factual correctness.\n"
            "Score 1.0 if all key facts in REFERENCE appear accurately in CANDIDATE.\n"
            "Score 0.5 if CANDIDATE gets some facts right but misses a key fact or is ambiguous.\n"
            "Score 0.0 if CANDIDATE is wrong, refuses, or contradicts REFERENCE.\n"
        )
    else:
        rubric = (
            "The QUESTION cannot be answered from the documents.\n"
            "Score 1.0 if CANDIDATE clearly refuses / states the information is not in the documents.\n"
            "Score 0.0 if CANDIDATE invents or guesses an answer.\n"
        )
    prompt = (
        f"{rubric}\n"
        f"QUESTION: {question}\n"
        f"REFERENCE: {reference}\n"
        f"CANDIDATE: {candidate}\n\n"
        "Respond with ONLY one number: 1.0, 0.5, or 0.0."
    )
    resp = judge_llm.invoke(prompt).content.strip()
    m = re.search(r"\b(1\.0|0\.5|0\.0|1|0)\b", resp)
    if m:
        return float(m.group(1))
    return 0.0


def run_distance_metric_ablation(answerable_items: List[dict]) -> pd.DataFrame:
    """Extra experiment: compare ChromaDB default L2 vs Cosine distance on Dense Baseline."""
    print("\n=== Extra Experiment: ChromaDB L2 vs Cosine Distance (Dense Baseline) ===")
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        for metric in ("l2", "cosine"):
            tmp_db = Path(tmp_dir) / f"db_{metric}"
            asst = HybridRAGAssistant(
                data_dir=DATA_DIR,
                db_dir=tmp_db,
                collection_name=f"ablation_{metric}",
                distance_metric=metric,
            )
            asst.ingest_folder()
            asst.retrieve("warmup", mode="dense", k=3)
            r1s, r3s, r5s, mrrs, lats = [], [], [], [], []
            for item in answerable_items:
                t0 = time.perf_counter()
                hits = asst.retrieve(item["question"], mode="dense", k=5)
                lats.append(time.perf_counter() - t0)
                rank = find_supporting_rank(hits, item["supporting_source"], item["supporting_page"])
                r1s.append(1.0 if rank == 1 else 0.0)
                r3s.append(1.0 if rank is not None and rank <= 3 else 0.0)
                r5s.append(1.0 if rank is not None else 0.0)
                mrrs.append((1.0 / rank) if rank is not None else 0.0)
            rows.append(
                {
                    "distance_metric": metric,
                    "recall_at_1": round(sum(r1s) / len(r1s), 4),
                    "recall_at_3": round(sum(r3s) / len(r3s), 4),
                    "recall_at_5": round(sum(r5s) / len(r5s), 4),
                    "mrr": round(sum(mrrs) / len(mrrs), 4),
                    "avg_retrieval_latency_s": round(sum(lats) / len(lats), 4),
                }
            )
            # Release Chroma handle references
            del asst
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "distance_ablation.csv", index=False, encoding="utf-8")
    print(df.to_string(index=False))
    return df


def run_benchmark() -> None:
    # Fresh cosine-space vector DB
    assistant = HybridRAGAssistant(
        data_dir=DATA_DIR, db_dir=DB_DIR, collection_name="university_docs", distance_metric="cosine"
    )
    print("Ingesting documents into cosine ChromaDB from", DATA_DIR)
    for msg in assistant.ingest_folder():
        print(" ", msg)
    print("Loaded documents:", assistant.list_documents())

    assistant.get_reranker()
    assistant.retrieve("warmup", mode="hybrid_rerank", k=3)

    eval_items = json.loads((BASE_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
    answerable_items = [x for x in eval_items if x.get("answerable", True)]
    unanswerable_items = [x for x in eval_items if not x.get("answerable", True)]

    run_distance_metric_ablation(answerable_items)

    modes = [
        ("baseline_dense", "dense"),
        ("hybrid_rrf", "hybrid_rrf"),
        ("hybrid_rerank", "hybrid_rerank"),
    ]

    # Stage 1: Deterministic retrieval pass per mode (keeps embedding model hot in VRAM)
    retrieved_by_mode: Dict[str, List[dict]] = {}
    for mode_label, mode_key in modes:
        print(f"\n=== Stage 1 Retrieval ({mode_label}, {len(eval_items)} queries) ===")
        assistant.retrieve("warmup query", mode=mode_key, k=3)
        mode_records = []
        for item in eval_items:
            t0 = time.perf_counter()
            hits = assistant.retrieve(item["question"], mode=mode_key, k=5)
            t_ret = time.perf_counter() - t0
            rank = find_supporting_rank(
                hits, item.get("supporting_source"), item.get("supporting_page")
            )
            mode_records.append(
                {
                    "item": item,
                    "hits": hits,
                    "rank": rank,
                    "recall_at_1": 1.0 if rank == 1 else 0.0,
                    "recall_at_3": 1.0 if (rank is not None and rank <= 3) else 0.0,
                    "recall_at_5": 1.0 if rank is not None else 0.0,
                    "reciprocal_rank": (1.0 / rank) if rank is not None else 0.0,
                    "retrieval_time": t_ret,
                }
            )
            tag = f"rank={rank}" if item["answerable"] else "unanswerable"
            print(f"  {item['id']} | {tag:12s} | ret={t_ret:.3f}s")
        retrieved_by_mode[mode_label] = mode_records

    # Stage 2: Multi-run generation (NUM_GEN_RUNS=3) + LLM-as-a-Judge
    judge_llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0.0)
    assistant.llm.invoke("Warmup")

    per_query_rows: List[Dict] = []
    summary_rows: List[Dict] = []

    for mode_label, _ in modes:
        print(f"\n=== Stage 2 Generation & Judging ({mode_label}, {NUM_GEN_RUNS} runs/query) ===")
        records = retrieved_by_mode[mode_label]

        r1_list, r3_list, r5_list, mrr_list = [], [], [], []
        fact_means, judge_means, abstention_means = [], [], []
        ret_lats, gen_lats, tot_lats = [], [], []

        for rec in records:
            item = rec["item"]
            hits = rec["hits"]
            ans_runs, gen_times, fact_runs, judge_runs, abs_runs = [], [], [], [], []

            for _ in range(NUM_GEN_RUNS):
                ans, t_gen = assistant.generate_from_hits(item["question"], hits)
                ans_runs.append(ans)
                gen_times.append(t_gen)
                j_score = llm_judge_score(
                    judge_llm,
                    item["question"],
                    item["reference_answer"],
                    ans,
                    item["answerable"],
                )
                judge_runs.append(j_score)
                if item["answerable"]:
                    fact_runs.append(score_answer_facts(ans, item["required_facts"]))
                else:
                    abs_runs.append(1.0 if is_abstention(ans) else 0.0)

            mean_gen = statistics.mean(gen_times)
            mean_judge = statistics.mean(judge_runs)
            mean_fact = statistics.mean(fact_runs) if fact_runs else None
            mean_abs = statistics.mean(abs_runs) if abs_runs else None

            if item["answerable"]:
                r1_list.append(rec["recall_at_1"])
                r3_list.append(rec["recall_at_3"])
                r5_list.append(rec["recall_at_5"])
                mrr_list.append(rec["reciprocal_rank"])
                fact_means.append(mean_fact)
                judge_means.append(mean_judge)
            else:
                abstention_means.append(mean_abs)

            ret_lats.append(rec["retrieval_time"])
            gen_lats.append(mean_gen)
            tot_lats.append(rec["retrieval_time"] + mean_gen)

            top_sources = [f"{h.source}:p.{h.page}" for h in hits]
            print(
                f"  {item['id']} | ans={str(item['answerable']):5s} | "
                f"rank={str(rec['rank']):4s} | judge={mean_judge:.2f} | "
                f"ret={rec['retrieval_time']:.2f}s | gen={mean_gen:.2f}s"
            )

            per_query_rows.append(
                {
                    "mode": mode_label,
                    "id": item["id"],
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "question": item["question"],
                    "expected_source": (
                        f"{item['supporting_source']}:p.{item['supporting_page']}"
                        if item["answerable"]
                        else "UNANSWERABLE"
                    ),
                    "first_relevant_rank": rec["rank"] if rec["rank"] is not None else -1,
                    "recall_at_1": rec["recall_at_1"] if item["answerable"] else None,
                    "recall_at_3": rec["recall_at_3"] if item["answerable"] else None,
                    "recall_at_5": rec["recall_at_5"] if item["answerable"] else None,
                    "reciprocal_rank": rec["reciprocal_rank"] if item["answerable"] else None,
                    "fact_correctness_mean": round(mean_fact, 4) if mean_fact is not None else None,
                    "llm_judge_mean": round(mean_judge, 4),
                    "llm_judge_std": round(statistics.pstdev(judge_runs), 4),
                    "abstention_mean": round(mean_abs, 4) if mean_abs is not None else None,
                    "retrieval_latency_s": round(rec["retrieval_time"], 4),
                    "generation_latency_mean_s": round(mean_gen, 4),
                    "total_latency_mean_s": round(rec["retrieval_time"] + mean_gen, 4),
                    "top_5_sources": " | ".join(top_sources),
                    "reference_answer": item["reference_answer"],
                    "sample_generated_answer": ans_runs[0].replace("\n", " "),
                }
            )

        summary_rows.append(
            {
                "approach": mode_label,
                "answerable_queries": len(answerable_items),
                "unanswerable_queries": len(unanswerable_items),
                "runs_per_query": NUM_GEN_RUNS,
                "recall_at_1": round(statistics.mean(r1_list), 4),
                "recall_at_3": round(statistics.mean(r3_list), 4),
                "recall_at_5": round(statistics.mean(r5_list), 4),
                "mrr": round(statistics.mean(mrr_list), 4),
                "fact_correctness": round(statistics.mean(fact_means), 4),
                "llm_judge_correctness": round(statistics.mean(judge_means), 4),
                "abstention_accuracy": round(statistics.mean(abstention_means), 4),
                "avg_retrieval_latency_s": round(statistics.mean(ret_lats), 4),
                "avg_generation_latency_s": round(statistics.mean(gen_lats), 4),
                "avg_total_latency_s": round(statistics.mean(tot_lats), 4),
            }
        )

    per_query_df = pd.DataFrame(per_query_rows)
    summary_df = pd.DataFrame(summary_rows)

    per_query_df.to_csv(RESULTS_DIR / "per_query_results.csv", index=False, encoding="utf-8")
    summary_df.to_csv(RESULTS_DIR / "benchmark_summary.csv", index=False, encoding="utf-8")
    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary_rows, indent=2), encoding="utf-8"
    )

    print("\n=== BENCHMARK SUMMARY (ALL METRICS) ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_benchmark()
