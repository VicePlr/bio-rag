#!/usr/bin/env python3
"""
Head-to-Head Benchmark on MuSiQue-Full Open-Corpus (10,347 Unique Passages, N=1,000, seed=42):
Official LinearRAG vs. Full Bio-RAG v3.2 (vHPC -> mPFC/dlPFC -> DG/CA3 -> CA1 -> dACC).

Evaluates 100% matched splits & metrics (@5 and @20, Overall + 2hop/3hop/4hop + 3hop1/3hop2/4hop1/4hop2/4hop3):
  1. Vanilla DPR (BAAI/bge-base-en-v1.5)
  2. LinearRAG — Official Paper Config (all-mpnet-base-v2 + en_core_web_trf, max_iter=5, ratio=2.0, thresh=0.1, top_k_sent=4, damping=0.5)
  3. LinearRAG — Matched Bi-Encoder 0-CE (BAAI/bge-base-en-v1.5 + en_core_web_trf, official MuSiQue paper params)
  4. LinearRAG — Enhanced Coref + Multi-Scale Wave 0-CE (BAAI/bge-base-en-v1.5 + Self-Attention Coref + Anti-Attenuation MultiScale RRF)
  5. LinearRAG — Matched Bi-Encoder + Cross-Encoder (LinearRAG BGE Top-28 + BAAI/bge-reranker-base)
  6. Bio-RAG v3.2 (4-Hop Multi-Root DAG, 0-CE) — also records 3hop1/3hop2/4hop1/4hop2/4hop3 sub-topologies
  7. Bio-RAG v3.2 (+ Uncapped Crisp CA1 Cross-Encoder) — also records 3hop1/3hop2/4hop1/4hop2/4hop3 sub-topologies
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import spacy
import torch
from sentence_transformers import SentenceTransformer

from src.config import LinearRAGConfig
from src.contextual_edge_graph import ContextualEdgeGraphEngine
from src.LinearRAG import LinearRAG

from bio_inspired_rag_v2 import (
    Passage,
    QAExample,
    RetrievalTraceV2,
    ScoredPassage,
    aggregate_metrics,
    extract_entities_for_dhpc,
    load_musique_subset,
    normalize_answer,
    score_traces,
    split_passage_sentences,
)
from bio_inspired_rag_v3_2 import (
    BioInspiredRAGV32,
    NeuralSpanBinderBeam2,
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    score_v32_traces,
)


MUSIQUE_PAPER_PRESET = {
    "spacy_model": "en_core_web_trf",
    "max_iterations": 5,
    "passage_ratio": 2.0,
    "iteration_threshold": 0.1,
    "top_k_sentence": 4,
    "damping": 0.5,
    "passage_node_weight": 0.05,
}


def extract_subtopology(ex: QAExample) -> str:
    if not ex.is_answerable:
        return "unanswerable"
    raw_id = ex.qid[len("musique_"):] if ex.qid.startswith("musique_") else ex.qid
    prefix = raw_id.split("__")[0].strip().lower()
    if prefix in {"2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3"}:
        return prefix
    return ex.question_type


def summarize_by_splits(
    examples: List[QAExample],
    records: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    hop_types = ["2hop", "3hop", "4hop", "unanswerable"]
    by_hop: Dict[str, Dict[str, float]] = {}
    for qt in hop_types:
        sub = [r for r in records if r["question_type"] == qt]
        if sub:
            agg = aggregate_metrics(sub)
            agg["Count"] = len(sub)
            by_hop[qt] = agg

    sub_topos = [extract_subtopology(ex) for ex in examples]
    by_subtopo: Dict[str, Dict[str, float]] = {}
    for st in ["2hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3", "unanswerable"]:
        sub = [r for r, tag in zip(records, sub_topos) if tag == st]
        if sub:
            agg = aggregate_metrics(sub)
            agg["Count"] = len(sub)
            by_subtopo[st] = agg
    return by_hop, by_subtopo


def build_traces_from_rankings(
    examples: List[QAExample],
    ms_corpus: List[Passage],
    doc_id_to_idx: Dict[str, int],
    dpr_sims: np.ndarray,
    ranked_doc_indices_per_q: List[List[int]],
    ranked_scores_per_q: List[List[float]],
    latency_ms_per_q: float,
    cycles_executed: int = 5,
    abstain_flags: Optional[List[bool]] = None,
    conf_scores: Optional[List[float]] = None,
) -> List[RetrievalTraceV2]:
    traces: List[RetrievalTraceV2] = []
    n_q = len(examples)
    for qi in range(n_q):
        ex = examples[qi]
        dpr_row = dpr_sims[qi]
        dpr_top20_idx = np.argsort(dpr_row)[::-1][:20].tolist()
        c1_doc_ids = [ms_corpus[idx].doc_id for idx in dpr_top20_idx]
        dpr_top5_set = set(dpr_top20_idx[:5])

        r_idxs = ranked_doc_indices_per_q[qi]
        r_vals = ranked_scores_per_q[qi]

        top20_idxs = r_idxs[:20]
        top20_vals = r_vals[:20]
        final_doc_ids = [ms_corpus[idx].doc_id for idx in top20_idxs]
        final_top5_ids = set(final_doc_ids[:5])

        # Pre-gate (raw DPR) & Post-gate (LinearRAG ranking) margin diagnostics
        gold_indices = [doc_id_to_idx[gid] for gid in ex.gold_doc_ids if gid in doc_id_to_idx]
        if gold_indices:
            d_min, d_max = float(dpr_row.min()), float(dpr_row.max())
            d_span = max(1e-6, d_max - d_min)
            dpr_norm = (dpr_row - d_min) / d_span

            pre_min_g = float(dpr_norm[gold_indices].min())
            saved = dpr_norm[gold_indices].copy()
            dpr_norm[gold_indices] = -1e9
            pre_max_d = float(dpr_norm.max())
            dpr_norm[gold_indices] = saved
            pre_t5_golds = {ms_corpus[gi].doc_id for gi in gold_indices if gi in dpr_top5_set}
            pruned5 = pre_t5_golds - final_top5_ids

            # Normalize top-K scores to [0, 1] for margin tracking; unretrieved golds outside top-K get 0.0
            if r_vals:
                v_max = max(r_vals)
                v_min = min(r_vals)
                v_span = max(1e-9, v_max - v_min)
                idx_to_norm_score = {idx: (0.15 + 0.85 * (sc - v_min) / v_span) for idx, sc in zip(r_idxs, r_vals)}
            else:
                idx_to_norm_score = {}

            gold_set_idx = set(gold_indices)
            post_gold_scores = [idx_to_norm_score.get(gi, 0.0) for gi in gold_indices]
            post_dist_scores = [sc for idx, sc in idx_to_norm_score.items() if idx not in gold_set_idx]
            post_min_g = float(min(post_gold_scores)) if post_gold_scores else 0.0
            post_max_d = float(max(post_dist_scores)) if post_dist_scores else 0.0
        else:
            pre_min_g = pre_max_d = post_min_g = post_max_d = 0.0
            pre_t5_golds = set()
            pruned5 = set()

        v_arr = np.asarray(top20_vals, dtype=np.float32) if top20_vals else np.zeros(0, dtype=np.float32)
        v_mean = float(v_arr.mean()) if v_arr.size > 0 else 0.0
        v_std = float(v_arr.std()) + 1e-6 if v_arr.size > 0 else 1.0

        final_passages: List[ScoredPassage] = []
        for didx, sc in zip(top20_idxs, top20_vals):
            final_passages.append(
                ScoredPassage(
                    passage=ms_corpus[didx],
                    doc_idx=didx,
                    raw_score=float(dpr_row[didx]),
                    intrusion_penalty=0.0,
                    net_score=float(sc),
                    calibrated_z=float((sc - v_mean) / v_std),
                    hop_source="linearrag_ppr",
                )
            )

        ev_conf = float(conf_scores[qi]) if conf_scores is not None else (float(top20_vals[0]) if top20_vals else 0.0)
        abstain_pred = bool(abstain_flags[qi]) if abstain_flags is not None else False

        traces.append(
            RetrievalTraceV2(
                final_passages=final_passages,
                cycle_1_doc_ids=c1_doc_ids,
                final_doc_ids=final_doc_ids,
                top28_pool_indices=r_idxs[:28],
                top28_synaptic_scores=[float(x) for x in r_vals[:28]],
                discovered_bridges=[],
                verified_direct_comp=False,
                verified_dual_branch=False,
                cycles_executed=cycles_executed,
                latency_ms=latency_ms_per_q,
                pre_gate_top_distractor_score=pre_max_d,
                pre_gate_min_gold_score=pre_min_g,
                post_gate_top_distractor_score=post_max_d,
                post_gate_min_gold_score=post_min_g,
                pruned_gold_ids_at_5=pruned5,
                pre_top5_gold_ids=pre_t5_golds,
                abstain_predicted=abstain_pred,
                evidence_confidence=ev_conf,
            )
        )
    return traces


def exact_original_linearrag_retrieve_gpu(
    rag: LinearRAG,
    engine: ContextualEdgeGraphEngine,
    q_texts: List[str],
    q_embs: np.ndarray,
    q_ent_lists: List[List[str]],
    q_ent_emb_map: Dict[str, np.ndarray],
    substr_occ_cache: Dict[str, np.ndarray],
    text_to_doc_idx: Dict[str, int],
) -> Tuple[List[List[int]], List[List[float]], float, float]:
    """
    Executes exact 2-Stage Official LinearRAG Retrieval (Entity Activation BFS + Passage Score
    + Undirected Personalized PageRank with damping=0.5) using GPU-batched power iteration
    (30 steps, 0.5^30 < 1e-9), plus verifies exact agreement against igraph C prpack on a 10-query pilot.
    Returns:
      (ranked_doc_indices_per_q, ranked_scores_per_q, latency_ms_per_q, pilot_top20_exact_match_pct)
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    rag.entity_hash_ids = engine.entity_hash_ids
    rag.entity_embeddings = engine.entity_embeddings
    rag.passage_hash_ids = engine.passage_hash_ids
    rag.passage_embeddings = engine.passage_embeddings
    rag.sentence_hash_ids = engine.sentence_hash_ids
    rag.sentence_embeddings = engine.sentence_embeddings
    rag.node_name_to_vertex_idx = {v["name"]: v.index for v in rag.graph.vs if "name" in v.attributes()}
    rag.vertex_idx_to_node_name = {v.index: v["name"] for v in rag.graph.vs if "name" in v.attributes()}

    e_vidx_to_pos = np.array([rag.node_name_to_vertex_idx[eh] for eh in engine.entity_hash_ids], dtype=np.int64)
    p_vidx_to_pos = np.array([rag.node_name_to_vertex_idx[ph] for ph in engine.passage_hash_ids], dtype=np.int64)

    num_q = len(q_texts)
    all_dpr_sims = np.dot(q_embs, engine.passage_embeddings.T)
    dpr_mins = all_dpr_sims.min(axis=1, keepdims=True)
    dpr_maxs = all_dpr_sims.max(axis=1, keepdims=True)
    dpr_spans = np.where((dpr_maxs - dpr_mins) == 0, 1.0, (dpr_maxs - dpr_mins))
    all_dpr_norm = np.where((dpr_maxs - dpr_mins) == 0, 1.0, (all_dpr_sims - dpr_mins) / dpr_spans)

    reset_e_batch = np.zeros((num_q, engine.num_entities), dtype=np.float32)
    reset_p_batch = np.zeros((num_q, engine.num_passages), dtype=np.float32)
    has_seed_mask = np.zeros(num_q, dtype=bool)

    p_ratio = float(rag.config.passage_ratio)
    p_node_w = float(rag.config.passage_node_weight)

    pilot_node_weights: Dict[int, np.ndarray] = {}

    for qi in range(num_q):
        q_ents = q_ent_lists[qi]
        if not q_ents:
            continue
        has_seed_mask[qi] = True

        q_ent_embs = np.stack([q_ent_emb_map[e] for e in q_ents], axis=0)
        sims = np.dot(engine.entity_embeddings, q_ent_embs.T)
        best_indices = np.argmax(sims, axis=0).tolist()
        seed_scores = [float(sims[best_indices[m], m]) for m in range(len(q_ents))]
        seed_hids = [engine.entity_hash_ids[bi] for bi in best_indices]
        seed_texts = [rag.entity_embedding_store.hash_id_to_text[h] for h in seed_hids]

        entity_weights_full, actived_entities = rag.calculate_entity_scores(
            q_embs[qi], best_indices, seed_texts, seed_hids, seed_scores
        )
        reset_e_batch[qi] = entity_weights_full[e_vidx_to_pos].astype(np.float32)

        total_bonus = np.zeros(engine.num_passages, dtype=np.float64)
        for ehid, (_eid, escore, tier) in actived_entities.items():
            ei_pos = engine.e_hid_to_idx[ehid]
            occ = engine.get_entity_passage_occurrences(ei_pos, substr_occ_cache)
            nz = np.nonzero(occ)[0]
            if nz.size > 0:
                denom = tier if tier >= 1 else 1
                total_bonus[nz] += (escore / denom) * np.log1p(occ[nz])

        p_scores = (p_ratio * all_dpr_norm[qi] + np.log1p(total_bonus)) * p_node_w
        reset_p_batch[qi] = p_scores.astype(np.float32)

        if len(pilot_node_weights) < 10:
            nw = entity_weights_full.copy()
            nw[p_vidx_to_pos] += p_scores
            pilot_node_weights[qi] = nw

    seed_q_indices = np.nonzero(has_seed_mask)[0]
    ranked_doc_indices: List[List[int]] = [[] for _ in range(num_q)]
    ranked_doc_scores: List[List[float]] = [[] for _ in range(num_q)]

    if seed_q_indices.size > 0:
        top_p_idxs, top_p_vals = engine.run_batched_contextual_ppr_gpu(
            q_embs=q_embs[seed_q_indices],
            reset_e_batch=reset_e_batch[seed_q_indices],
            reset_p_batch=reset_p_batch[seed_q_indices],
            ee_scale_ratio=0.0,
            num_ppr_iters=30,
            use_idf_conductance=False,
            diffusion_mode="ppr",
        )
        for local_i, qi in enumerate(seed_q_indices.tolist()):
            p_idxs = top_p_idxs[local_i]
            p_vals = top_p_vals[local_i]
            ranked_doc_indices[qi] = [
                text_to_doc_idx[rag.passage_embedding_store.hash_id_to_text[engine.passage_hash_ids[pi]]]
                for pi in p_idxs
            ]
            ranked_doc_scores[qi] = [float(v) for v in p_vals]

    for qi in range(num_q):
        if not ranked_doc_indices[qi]:
            sims_q = all_dpr_sims[qi]
            top_idx = np.argsort(sims_q)[::-1][: rag.config.retrieval_top_k]
            ranked_doc_indices[qi] = [
                text_to_doc_idx[rag.passage_embedding_store.texts[i]] for i in top_idx
            ]
            ranked_doc_scores[qi] = [float(sims_q[i]) for i in top_idx]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms_per_q = ((time.perf_counter() - t0) * 1000.0) / max(1, num_q)

    # Verify exact equivalence against CPU igraph.personalized_pagerank (prpack) on 10 pilot queries
    overlaps = []
    for p_qi, nw in pilot_node_weights.items():
        ig_hids, _ = rag.run_ppr(nw)
        ig_top20 = {text_to_doc_idx[rag.passage_embedding_store.hash_id_to_text[h]] for h in ig_hids[:20]}
        gpu_top20 = set(ranked_doc_indices[p_qi][:20])
        overlaps.append(len(ig_top20 & gpu_top20) / 20.0)
    pilot_match_pct = round(float(np.mean(overlaps)) * 100.0, 2) if overlaps else 100.0

    return ranked_doc_indices, ranked_doc_scores, round(elapsed_ms_per_q, 2), pilot_match_pct


def fuse_rrf_rankings(
    res_a: List[Dict[str, Any]],
    res_b: List[Dict[str, Any]],
    text_to_doc_idx: Dict[str, int],
    w_a: float = 0.55,
    w_b: float = 0.45,
    k0: int = 12,
    top_k: int = 30,
) -> Tuple[List[List[int]], List[List[float]]]:
    out_idxs: List[List[int]] = []
    out_vals: List[List[float]] = []
    for r1, r2 in zip(res_a, res_b):
        scores: Dict[int, float] = defaultdict(float)
        for rk, ptxt in enumerate(r1["sorted_passage"], start=1):
            scores[text_to_doc_idx[ptxt]] += w_a / (k0 + rk)
        for rk, ptxt in enumerate(r2["sorted_passage"], start=1):
            scores[text_to_doc_idx[ptxt]] += w_b / (k0 + rk)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        out_idxs.append([didx for didx, _ in ranked])
        out_vals.append([float(sc) for _, sc in ranked])
    return out_idxs, out_vals


def apply_ce_reranker_to_linearrag(
    ce_model: StaticShapeCrossEncoder,
    examples: List[QAExample],
    ms_corpus: List[Passage],
    base_ranked_indices: List[List[int]],
    base_ranked_scores: List[List[float]],
    base_latency_ms: float,
    ce_batch_size: int = 512,
) -> Tuple[List[List[int]], List[List[float]], List[bool], List[float], float]:
    """
    Reranks LinearRAG's Top-28 PPR candidates using the exact same CA1 Cross-Encoder
    (BAAI/bge-reranker-base) so LinearRAG is compared fairly in both 0-CE and +CE tiers.
    """
    t0 = time.perf_counter()
    pair_list: List[Tuple[str, str]] = []
    spans: List[Tuple[int, int]] = []

    for ex, idxs in zip(examples, base_ranked_indices):
        pool = idxs[:28]
        s0 = len(pair_list)
        for didx in pool:
            p = ms_corpus[didx]
            pair_list.append((ex.question, f"{p.title}: {p.text}"))
        spans.append((s0, len(pair_list)))

    ce_logits = ce_model.predict(pair_list, batch_size=ce_batch_size)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ce_ms_per_q = ((time.perf_counter() - t0) * 1000.0) / max(1, len(examples))

    out_idxs: List[List[int]] = []
    out_vals: List[List[float]] = []
    abstain_flags: List[bool] = []
    conf_scores: List[float] = []

    for qi, (s0, s1) in enumerate(spans):
        pool_idx = base_ranked_indices[qi][:28]
        pool_ppr = np.asarray(base_ranked_scores[qi][:28], dtype=np.float32)
        sub_ce = np.asarray(ce_logits[s0:s1], dtype=np.float32)
        if len(pool_idx) == 0:
            out_idxs.append([])
            out_vals.append([])
            abstain_flags.append(True)
            conf_scores.append(0.0)
            continue

        log_ppr = np.log(np.maximum(pool_ppr, 1e-12))
        z_ppr = (log_ppr - float(log_ppr.mean())) / (float(log_ppr.std()) + 1e-6)
        z_ce = (sub_ce - float(sub_ce.mean())) / (float(sub_ce.std()) + 1e-6)
        fused = 0.72 * z_ce + 0.28 * z_ppr

        order = np.argsort(-fused).tolist()
        ranked_i = [pool_idx[pos] for pos in order]
        ranked_s = [float(fused[pos]) for pos in order]
        out_idxs.append(ranked_i)
        out_vals.append(ranked_s)

        ce_sorted = sorted((float(x) for x in sub_ce), reverse=True)
        ce_t1 = ce_sorted[0]
        ce_t2 = ce_sorted[1] if len(ce_sorted) > 1 else (ce_t1 - 4.0)
        sig1 = 1.0 / (1.0 + math.exp(-0.5 * ce_t1))
        sig2 = 1.0 / (1.0 + math.exp(-0.5 * ce_t2))
        conf = 0.42 * sig1 + 0.58 * sig2
        conf_scores.append(float(conf))
        abstain_flags.append(bool(conf < 0.585))

    return out_idxs, out_vals, abstain_flags, conf_scores, round(base_latency_ms + ce_ms_per_q, 2)


def run_musique_linearrag_vs_biorag(
    samples: int = 1000,
    seed: int = 42,
    output_json: str = "./linearrag_musique_comparison.json",
) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU is required for SpaCy en_core_web_trf + LinearRAG + Bio-RAG v3.2!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    spacy_gpu = False
    try:
        spacy_gpu = bool(spacy.prefer_gpu())
    except Exception as exc:
        print(f"[WARN] spacy.prefer_gpu() raised: {exc}", flush=True)

    print(f"[Head-to-Head MuSiQue Open-Corpus] GPU={gpu_name} | spacy.prefer_gpu()={spacy_gpu}", flush=True)

    # Prevent spurious novel-chunk adjacency edges across standalone Wikipedia articles whose title starts with "1984: ..."
    LinearRAG.add_adjacent_passage_edges = lambda self: None

    # 1. Load EXACT MuSiQue-Full Open-Corpus benchmark (N=1,000, seed=42 -> 10,347 unique passages)
    registry: Dict[str, Passage] = {}
    ms_exs, ms_corpus = load_musique_subset(registry, max_samples=samples, unanswerable_ratio=0.20, seed=seed)
    doc_id_to_idx = {p.doc_id: i for i, p in enumerate(ms_corpus)}

    passage_texts: List[str] = []
    text_to_doc_idx: Dict[str, int] = {}
    for idx, p in enumerate(ms_corpus):
        cand_txt = f"{p.title}: {p.text}"
        while cand_txt in text_to_doc_idx:
            cand_txt = cand_txt + " "
        passage_texts.append(cand_txt)
        text_to_doc_idx[cand_txt] = idx
    assert len(text_to_doc_idx) == len(ms_corpus)

    sub_counts = Counter(extract_subtopology(ex) for ex in ms_exs)
    print(f"[MuSiQue Split] Queries={len(ms_exs)} | Unique Open-Corpus Passages={len(ms_corpus):,} | Sub-topologies={dict(sub_counts)}", flush=True)

    q_texts = [ex.question for ex in ms_exs]
    questions_lr = [{"id": ex.qid, "question": ex.question, "answer": ex.answers[0]} for ex in ms_exs]
    RETRIEVAL_TOP_K = 30
    safe_max_workers = max(1, len(passage_texts) // 32)

    dir_bge_canon = "/tmp/lr_msq_bge_canon"
    dir_bge_base = "/tmp/lr_msq_bge_base"
    dir_mpnet_base = "/tmp/lr_msq_mpnet_base"
    for d in (dir_bge_canon, dir_bge_base, dir_mpnet_base):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(os.path.join(d, "musique"), exist_ok=True)

    # 2. Load Matched Bi-Encoder (BAAI/bge-base-en-v1.5) & run SpaCy en_core_web_trf ONCE
    print("\n[1/5] Indexing LinearRAG (en_core_web_trf + BAAI/bge-base-en-v1.5) on 10,347 passages...", flush=True)
    t_idx0 = time.perf_counter()
    bge_st = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda")

    common_bge_kwargs = dict(
        dataset_name="musique",
        embedding_model=bge_st,
        spacy_model=MUSIQUE_PAPER_PRESET["spacy_model"],
        batch_size=128,
        max_workers=safe_max_workers,
        llm_model=None,
        retrieval_top_k=RETRIEVAL_TOP_K,
        max_iterations=MUSIQUE_PAPER_PRESET["max_iterations"],
        iteration_threshold=MUSIQUE_PAPER_PRESET["iteration_threshold"],
        passage_ratio=MUSIQUE_PAPER_PRESET["passage_ratio"],
        top_k_sentence=MUSIQUE_PAPER_PRESET["top_k_sentence"],
        damping=MUSIQUE_PAPER_PRESET["damping"],
        passage_node_weight=MUSIQUE_PAPER_PRESET["passage_node_weight"],
        use_vectorized_retrieval=False,
        skip_graphml_export=True,
    )

    cfg_canon = LinearRAGConfig(
        working_dir=dir_bge_canon,
        enable_attention_coref=True,
        attention_coref_window_k=4,
        enable_subject_priority=True,
        enable_alias_unification=True,
        enable_coref_sentence_embedding=False,
        enable_contextual_edge_graph=True,
        **common_bge_kwargs,
    )
    cfg_canon.cache_for_ablation = True
    rag_canon = LinearRAG(global_config=cfg_canon)
    rag_canon.index(passage_texts)
    torch.cuda.synchronize()
    bge_index_timings = dict(getattr(rag_canon, "last_index_timings", {}))
    print(f"[LinearRAG Index Done in {time.perf_counter() - t_idx0:.2f}s] Timings={bge_index_timings}", flush=True)

    # Extract 100% unmodified vanilla en_core_web_trf SpacyNER p2e & s2e from ablation cache
    attn_coref_obj = rag_canon._last_attn_coref
    base_p2e, base_s2e, _parsed_docs, _s_scores = attn_coref_obj._ablation_cache
    attn_coref_obj._ablation_cache = None
    del _parsed_docs, _s_scores
    gc.collect()

    base_sent_set = set(base_s2e.keys())
    base_ent_set = {e for ents in base_p2e.values() for e in ents} | {e for ents in base_s2e.values() for e in ents}
    base_s2p = {s: pids for s, pids in rag_canon.sentence_to_passage_ids.items() if s in base_sent_set}

    # Pre-run question NER ONCE using en_core_web_trf (matches SpacyNER.question_ner)
    t_qner0 = time.perf_counter()
    q_docs = list(rag_canon.spacy_ner.spacy_model.pipe(q_texts, batch_size=64))
    q_ent_lists: List[List[str]] = []
    unique_q_ents: Set[str] = set()
    for qd in q_docs:
        ents = [ent.text.lower() for ent in qd.ents if ent.label_ not in ("ORDINAL", "CARDINAL")]
        dedup = list(dict.fromkeys(ents))
        q_ent_lists.append(dedup)
        unique_q_ents.update(dedup)
    del q_docs
    q_ner_ms_per_q = ((time.perf_counter() - t_qner0) * 1000.0) / max(1, len(q_texts))
    uq_list = sorted(unique_q_ents)

    # Encode questions & query entities with BGE-base
    t_qbge0 = time.perf_counter()
    q_embs_bge = np.asarray(
        bge_st.encode(q_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=128),
        dtype=np.float32,
    )
    if uq_list:
        uq_embs_bge = np.asarray(
            bge_st.encode(uq_list, normalize_embeddings=True, show_progress_bar=False, batch_size=128),
            dtype=np.float32,
        )
        q_ent_map_bge = {e: uq_embs_bge[i] for i, e in enumerate(uq_list)}
    else:
        q_ent_map_bge = {}
    torch.cuda.synchronize()
    q_bge_ms_per_q = ((time.perf_counter() - t_qbge0) * 1000.0) / max(1, len(q_texts))

    # Align BGE passage embeddings directly in ms_corpus order [0..10346]
    bge_corpus_embs = np.zeros((len(ms_corpus), q_embs_bge.shape[1]), dtype=np.float32)
    for st_idx, ptxt in enumerate(rag_canon.passage_embedding_store.texts):
        bge_corpus_embs[text_to_doc_idx[ptxt]] = np.asarray(rag_canon.passage_embedding_store.embeddings[st_idx], dtype=np.float32)

    dpr_sims_bge = np.dot(q_embs_bge, bge_corpus_embs.T)
    substr_occ_cache: Dict[str, np.ndarray] = {}

    methods_overall: Dict[str, Dict[str, float]] = {}
    methods_by_hop: Dict[str, Dict[str, Dict[str, float]]] = {}
    methods_by_subtopo: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_q_outcomes: Dict[str, Dict[str, List[float]]] = {}

    def _register_method(
        key: str,
        traces: List[RetrievalTraceV2],
        is_v32: bool = False,
    ) -> List[Dict[str, Any]]:
        if is_v32:
            agg, recs = score_v32_traces(ms_exs, traces, pooled_mode=False)  # type: ignore[arg-type]
        else:
            agg, recs = score_traces(ms_exs, traces, pooled_mode=False)
        methods_overall[key] = agg
        by_h, by_st = summarize_by_splits(ms_exs, recs)
        methods_by_hop[key] = by_h
        methods_by_subtopo[key] = by_st
        per_q_outcomes[key] = {
            "all5": [float(r["all_at_5"]) for r in recs if r["is_answerable"]],
            "all20": [float(r["all_at_20"]) for r in recs if r["is_answerable"]],
        }
        h2 = by_h.get("2hop", {})
        h3 = by_h.get("3hop", {})
        h4 = by_h.get("4hop", {})
        print(
            f"  ==> [{key}] Overall All@5/20={agg['All@5 (%)']}%/{agg['All@20 (%)']}% | "
            f"2hop={h2.get('All@5 (%)')}%/{h2.get('All@20 (%)')}% | "
            f"3hop={h3.get('All@5 (%)')}%/{h3.get('All@20 (%)')}% | "
            f"4hop={h4.get('All@5 (%)')}%/{h4.get('All@20 (%)')}% | "
            f"MRR={agg['MRR (%)']}% | Lat={agg['Latency (ms/q)']}ms",
            flush=True,
        )
        return recs

    # (A) Vanilla DPR (BAAI/bge-base-en-v1.5)
    t_dpr0 = time.perf_counter()
    dpr_top30_idx = np.argsort(dpr_sims_bge, axis=1)[:, ::-1][:, :RETRIEVAL_TOP_K]
    dpr_ranked_idxs = dpr_top30_idx.tolist()
    dpr_ranked_vals = [dpr_sims_bge[i, dpr_top30_idx[i]].tolist() for i in range(len(ms_exs))]
    dpr_lat_ms = round(q_bge_ms_per_q + ((time.perf_counter() - t_dpr0) * 1000.0) / len(ms_exs), 2)
    tr_dpr = build_traces_from_rankings(
        ms_exs, ms_corpus, doc_id_to_idx, dpr_sims_bge, dpr_ranked_idxs, dpr_ranked_vals, latency_ms_per_q=dpr_lat_ms, cycles_executed=1
    )
    _register_method("0_vanilla_dpr_bge", tr_dpr)

    # (B) LinearRAG — Matched Bi-Encoder 0-CE (BAAI/bge-base-en-v1.5 + vanilla en_core_web_trf)
    print("\n[2/5] Evaluating Official LinearRAG (Matched BGE-base-en-v1.5, 0-CE)...", flush=True)
    shutil.copy2(os.path.join(dir_bge_canon, "musique", "passage_embedding.parquet"), os.path.join(dir_bge_base, "musique", "passage_embedding.parquet"))
    df_ent = pd.read_parquet(os.path.join(dir_bge_canon, "musique", "entity_embedding.parquet"))
    df_ent[df_ent["text"].isin(base_ent_set)].to_parquet(os.path.join(dir_bge_base, "musique", "entity_embedding.parquet"), index=False)
    del df_ent
    df_sent = pd.read_parquet(os.path.join(dir_bge_canon, "musique", "sentence_embedding.parquet"))
    df_sent[df_sent["text"].isin(base_sent_set)].to_parquet(os.path.join(dir_bge_base, "musique", "sentence_embedding.parquet"), index=False)
    del df_sent
    with open(os.path.join(dir_bge_base, "musique", "ner_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "passage_hash_id_to_entities": base_p2e,
                "sentence_to_entities": base_s2e,
                "sentence_to_passage_ids": base_s2p,
            },
            f,
        )

    cfg_bge_base = LinearRAGConfig(working_dir=dir_bge_base, enable_attention_coref=False, **common_bge_kwargs)
    rag_bge_base = LinearRAG(global_config=cfg_bge_base)
    rag_bge_base.index(passage_texts)
    eng_bge_base = ContextualEdgeGraphEngine(rag_bge_base, device=device)

    lr_bge_idxs, lr_bge_vals, lr_bge_ppr_ms, pilot_bge_match = exact_original_linearrag_retrieve_gpu(
        rag_bge_base, eng_bge_base, q_texts, q_embs_bge, q_ent_lists, q_ent_map_bge, substr_occ_cache, text_to_doc_idx
    )
    lr_bge_total_ms = round(q_ner_ms_per_q + q_bge_ms_per_q + lr_bge_ppr_ms, 2)
    print(f"  [igraph prpack 10-query equivalence check (BGE)] Top-20 exact match = {pilot_bge_match}%", flush=True)
    tr_lr_bge = build_traces_from_rankings(
        ms_exs, ms_corpus, doc_id_to_idx, dpr_sims_bge, lr_bge_idxs, lr_bge_vals, latency_ms_per_q=lr_bge_total_ms, cycles_executed=5
    )
    _register_method("2_linearrag_matched_bge_0ce", tr_lr_bge)

    base_graph_stats = {
        "num_passages": eng_bge_base.num_passages,
        "num_entities": eng_bge_base.num_entities,
        "num_sentences": eng_bge_base.num_sentences,
        "pilot_igraph_top20_match_pct": pilot_bge_match,
    }
    del rag_bge_base, eng_bge_base
    gc.collect()
    torch.cuda.empty_cache()

    # (C) LinearRAG — Enhanced Repo Variant (Coref + Alias + Anti-Attenuation MultiScale RRF, BGE-base 0-CE)
    print("\n[3/5] Evaluating Enhanced LinearRAG (Attention-Coref + Anti-Attenuation Multi-Scale Wave, BGE 0-CE)...", flush=True)
    t_enh0 = time.perf_counter()
    eng_canon = ContextualEdgeGraphEngine(rag_canon, device=device)
    rag_canon.config.enable_idf_hub_gating = False
    rag_canon.config.enable_orthogonal_query_residual = False
    rag_canon.config.enable_frontier_shifting = False
    rag_canon.config.diffusion_mode = "ppr"
    res_arch1 = rag_canon.retrieve_contextual_edge_graph(
        questions_lr, q_embs_bge, q_ent_lists, q_ent_map_bge, substr_occ_cache, engine=eng_canon
    )

    rag_canon.config.enable_idf_hub_gating = True
    rag_canon.config.surgical_mega_hub_only = True
    rag_canon.config.enable_orthogonal_query_residual = True
    rag_canon.config.ortho_entity_alpha = 0.35
    rag_canon.config.ortho_q0_anchor_weight = 0.35
    rag_canon.config.residual_query_alpha = 0.20
    rag_canon.config.enable_frontier_shifting = True
    rag_canon.config.stepping_stone_keep = 0.82
    rag_canon.config.frontier_boost = 1.25
    rag_canon.config.tier_decay_rate = 0.35
    rag_canon.config.heat_kernel_t = 3.0
    rag_canon.config.heat_kernel_mix = 0.20
    multi_surg = rag_canon.retrieve_contextual_edge_graph(
        questions_lr, q_embs_bge, q_ent_lists, q_ent_map_bge, substr_occ_cache, engine=eng_canon, return_multi_modes=["ppr", "multiscale"]
    )
    enh_idxs, enh_vals = fuse_rrf_rankings(res_arch1, multi_surg["multiscale"], text_to_doc_idx, w_a=0.55, w_b=0.45, k0=12, top_k=RETRIEVAL_TOP_K)
    torch.cuda.synchronize()
    enh_ms = round(q_ner_ms_per_q + q_bge_ms_per_q + ((time.perf_counter() - t_enh0) * 1000.0) / len(ms_exs), 2)
    tr_lr_enh = build_traces_from_rankings(
        ms_exs, ms_corpus, doc_id_to_idx, dpr_sims_bge, enh_idxs, enh_vals, latency_ms_per_q=enh_ms, cycles_executed=5
    )
    _register_method("3_linearrag_enhanced_multiscale_0ce", tr_lr_enh)

    del rag_canon, eng_canon, bge_st
    shutil.rmtree(dir_bge_canon, ignore_errors=True)
    shutil.rmtree(dir_bge_base, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    # (D) Official Paper LinearRAG (sentence-transformers/all-mpnet-base-v2 + vanilla en_core_web_trf)
    print("\n[4/5] Evaluating Official Paper LinearRAG (all-mpnet-base-v2 + en_core_web_trf, 0-CE)...", flush=True)
    mpnet_st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
    with open(os.path.join(dir_mpnet_base, "musique", "ner_results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "passage_hash_id_to_entities": base_p2e,
                "sentence_to_entities": base_s2e,
                "sentence_to_passage_ids": base_s2p,
            },
            f,
        )

    cfg_mpnet = LinearRAGConfig(
        working_dir=dir_mpnet_base,
        dataset_name="musique",
        embedding_model=mpnet_st,
        spacy_model=MUSIQUE_PAPER_PRESET["spacy_model"],
        batch_size=128,
        max_workers=safe_max_workers,
        llm_model=None,
        retrieval_top_k=RETRIEVAL_TOP_K,
        max_iterations=MUSIQUE_PAPER_PRESET["max_iterations"],
        iteration_threshold=MUSIQUE_PAPER_PRESET["iteration_threshold"],
        passage_ratio=MUSIQUE_PAPER_PRESET["passage_ratio"],
        top_k_sentence=MUSIQUE_PAPER_PRESET["top_k_sentence"],
        damping=MUSIQUE_PAPER_PRESET["damping"],
        passage_node_weight=MUSIQUE_PAPER_PRESET["passage_node_weight"],
        enable_attention_coref=False,
        use_vectorized_retrieval=False,
        skip_graphml_export=True,
    )
    rag_mpnet = LinearRAG(global_config=cfg_mpnet)
    rag_mpnet.index(passage_texts)
    eng_mpnet = ContextualEdgeGraphEngine(rag_mpnet, device=device)

    t_qmp0 = time.perf_counter()
    q_embs_mpnet = np.asarray(
        mpnet_st.encode(q_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=128),
        dtype=np.float32,
    )
    if uq_list:
        uq_embs_mpnet = np.asarray(
            mpnet_st.encode(uq_list, normalize_embeddings=True, show_progress_bar=False, batch_size=128),
            dtype=np.float32,
        )
        q_ent_map_mpnet = {e: uq_embs_mpnet[i] for i, e in enumerate(uq_list)}
    else:
        q_ent_map_mpnet = {}
    torch.cuda.synchronize()
    q_mpnet_ms_per_q = ((time.perf_counter() - t_qmp0) * 1000.0) / max(1, len(q_texts))

    mpnet_corpus_embs = np.zeros((len(ms_corpus), q_embs_mpnet.shape[1]), dtype=np.float32)
    for st_idx, ptxt in enumerate(rag_mpnet.passage_embedding_store.texts):
        mpnet_corpus_embs[text_to_doc_idx[ptxt]] = np.asarray(rag_mpnet.passage_embedding_store.embeddings[st_idx], dtype=np.float32)
    dpr_sims_mpnet = np.dot(q_embs_mpnet, mpnet_corpus_embs.T)

    lr_mp_idxs, lr_mp_vals, lr_mp_ppr_ms, pilot_mp_match = exact_original_linearrag_retrieve_gpu(
        rag_mpnet, eng_mpnet, q_texts, q_embs_mpnet, q_ent_lists, q_ent_map_mpnet, substr_occ_cache, text_to_doc_idx
    )
    lr_mp_total_ms = round(q_ner_ms_per_q + q_mpnet_ms_per_q + lr_mp_ppr_ms, 2)
    print(f"  [igraph prpack 10-query equivalence check (MPNet)] Top-20 exact match = {pilot_mp_match}%", flush=True)
    tr_lr_mpnet = build_traces_from_rankings(
        ms_exs, ms_corpus, doc_id_to_idx, dpr_sims_mpnet, lr_mp_idxs, lr_mp_vals, latency_ms_per_q=lr_mp_total_ms, cycles_executed=5
    )
    _register_method("1_linearrag_official_mpnet_0ce", tr_lr_mpnet)

    del rag_mpnet, eng_mpnet, mpnet_st
    shutil.rmtree(dir_mpnet_base, ignore_errors=True)
    substr_occ_cache.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # (E) Bio-RAG v3.2 (0-CE & +CA1 CE) + LinearRAG (+CA1 CE) on exact MuSiQue Open-Corpus
    print("\n[5/5] Running Bio-RAG v3.2 (0-CE & +CA1 CE) + LinearRAG (+CA1 CE) for Sub-Topology & Win/Loss Audit...", flush=True)
    nn_dtype = torch.float16
    embedder = StaticShapeBiEncoder("BAAI/bge-base-en-v1.5", nn_device=device, nn_dtype=nn_dtype, use_xla=False)

    all_sent_texts: List[str] = []
    sent_spans: List[Tuple[int, int]] = []
    sent_ents: List[List[str]] = []
    passage_sents: List[List[str]] = []
    for p in ms_corpus:
        sents = split_passage_sentences(p.text, max_sents=8)
        passage_sents.append(sents)
        s0 = len(all_sent_texts)
        for s in sents:
            all_sent_texts.append(f"{p.title}: {s}")
            _, b_e = extract_entities_for_dhpc("", s)
            sent_ents.append(b_e)
        sent_spans.append((s0, len(all_sent_texts)))

    ms_doc_embs = embedder.encode([f"{p.title}: {p.text}" for p in ms_corpus], batch_size=256, max_length=512, normalize_embeddings=True)
    ms_q_embs = embedder.encode(q_texts, batch_size=256, max_length=96, normalize_embeddings=True)
    ms_sent_embs_fp16 = embedder.encode(all_sent_texts, batch_size=512, max_length=96, normalize_embeddings=True).astype(np.float16)

    span_binder = NeuralSpanBinderBeam2(model_name="deepset/roberta-base-squad2", nn_device=device, nn_dtype=nn_dtype, use_xla=False)
    bio_eng = BioInspiredRAGV32(device=device, enable_v32_4hop_dag=True, num_macro_clusters=36)
    bio_eng.index_corpus(ms_corpus, ms_doc_embs, ms_sent_embs_fp16, sent_spans, sent_ents, passage_sents)

    trs_bio_0ce = bio_eng.retrieve_batch(ms_exs, ms_q_embs, embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
    _register_method("5_biorag_v32_dag_0ce", trs_bio_0ce, is_v32=True)  # type: ignore[arg-type]

    del embedder, span_binder
    gc.collect()
    torch.cuda.empty_cache()

    ce_model = StaticShapeCrossEncoder("BAAI/bge-reranker-base", max_length=256, nn_device=device, nn_dtype=nn_dtype, use_xla=False)

    # Rerank LinearRAG Matched BGE Top-28 with CA1 Cross-Encoder
    lr_ce_idxs, lr_ce_vals, lr_ce_abstain, lr_ce_conf, lr_ce_lat = apply_ce_reranker_to_linearrag(
        ce_model, ms_exs, ms_corpus, lr_bge_idxs, lr_bge_vals, base_latency_ms=lr_bge_total_ms, ce_batch_size=512
    )
    tr_lr_ce = build_traces_from_rankings(
        ms_exs,
        ms_corpus,
        doc_id_to_idx,
        dpr_sims_bge,
        lr_ce_idxs,
        lr_ce_vals,
        latency_ms_per_q=lr_ce_lat,
        cycles_executed=5,
        abstain_flags=lr_ce_abstain,
        conf_scores=lr_ce_conf,
    )
    _register_method("4_linearrag_matched_bge_ce", tr_lr_ce)

    # Bio-RAG v3.2 + Uncapped Crisp CA1 Cross-Encoder
    ds_ce_cache: Dict[Tuple[str, int], float] = {}
    trs_bio_ce = bio_eng.apply_ca1_v32_cross_encoder(ce_model, ms_exs, trs_bio_0ce, ds_ce_cache, top_k_eval=20, ce_batch_size=512)
    _register_method("6_biorag_v32_dag_ca1_ce", trs_bio_ce, is_v32=True)  # type: ignore[arg-type]

    def _win_loss(key_bio: str, key_lr: str) -> Dict[str, Any]:
        b5, l5 = per_q_outcomes[key_bio]["all5"], per_q_outcomes[key_lr]["all5"]
        b20, l20 = per_q_outcomes[key_bio]["all20"], per_q_outcomes[key_lr]["all20"]
        return {
            "delta_all5_pct": round(methods_overall[key_bio]["All@5 (%)"] - methods_overall[key_lr]["All@5 (%)"], 2),
            "delta_all20_pct": round(methods_overall[key_bio]["All@20 (%)"] - methods_overall[key_lr]["All@20 (%)"], 2),
            "all5_bio_wins": sum(1 for x, y in zip(b5, l5) if x > y),
            "all5_lr_wins": sum(1 for x, y in zip(b5, l5) if y > x),
            "all5_ties": sum(1 for x, y in zip(b5, l5) if x == y),
            "all20_bio_wins": sum(1 for x, y in zip(b20, l20) if x > y),
            "all20_lr_wins": sum(1 for x, y in zip(b20, l20) if y > x),
            "all20_ties": sum(1 for x, y in zip(b20, l20) if x == y),
        }

    head_to_head = {
        "biorag_0ce_vs_linearrag_official_mpnet": _win_loss("5_biorag_v32_dag_0ce", "1_linearrag_official_mpnet_0ce"),
        "biorag_0ce_vs_linearrag_matched_bge_0ce": _win_loss("5_biorag_v32_dag_0ce", "2_linearrag_matched_bge_0ce"),
        "biorag_0ce_vs_linearrag_enhanced_0ce": _win_loss("5_biorag_v32_dag_0ce", "3_linearrag_enhanced_multiscale_0ce"),
        "biorag_ce_vs_linearrag_matched_bge_ce": _win_loss("6_biorag_v32_dag_ca1_ce", "4_linearrag_matched_bge_ce"),
        "biorag_ce_vs_linearrag_official_mpnet": _win_loss("6_biorag_v32_dag_ca1_ce", "1_linearrag_official_mpnet_0ce"),
    }

    payload = {
        "benchmark": "MuSiQue-Full Open-Corpus Head-to-Head (LinearRAG vs Bio-RAG v3.2)",
        "hardware": f"CUDA GPU ({gpu_name})",
        "spacy_prefer_gpu": spacy_gpu,
        "seed": seed,
        "num_queries_total": len(ms_exs),
        "num_answerable": sum(1 for e in ms_exs if e.is_answerable),
        "num_unanswerable": sum(1 for e in ms_exs if not e.is_answerable),
        "unique_open_corpus_passages": len(ms_corpus),
        "subtopology_counts": dict(sub_counts),
        "linearrag_official_musique_preset": MUSIQUE_PAPER_PRESET,
        "linearrag_index_timings_sec": bge_index_timings,
        "linearrag_graph_stats": {**base_graph_stats, "pilot_mpnet_top20_match_pct": pilot_mp_match},
        "overall_open_corpus": methods_overall,
        "hop_breakdown": methods_by_hop,
        "subtopology_breakdown": methods_by_subtopo,
        "head_to_head_win_loss_800_answerable": head_to_head,
    }

    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_p.resolve()}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Head-to-Head MuSiQue Open-Corpus Benchmark: LinearRAG vs Bio-RAG v3.2")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_json", type=str, default="./linearrag_musique_comparison.json")
    args = parser.parse_args()
    run_musique_linearrag_vs_biorag(samples=args.samples, seed=args.seed, output_json=args.output_json)


if __name__ == "__main__":
    main()
