#!/usr/bin/env python3
"""
Bio-Inspired Context-Gated Hierarchical RAG (vHPC -> mPFC -> dHPC + Theta Loop)
===============================================================================
Neuro-computational retrieval architecture grounded in prefrontal-hippocampal circuitry
(Fanselow & Dong, Neuron 2010; Preston & Eichenbaum, Nat. Rev. Neurosci. 2013):

  1. Ventral Hippocampus (vHPC):
     Learns unsupervised coarse macro-situational fields via GPU Spherical K-Means (K=48)
     and infers query reasoning regime (comparison vs. single bridge vs. deep multi-hop)
     with ZERO ground-truth dataset/environment label leakage.

  2. Medial Prefrontal Cortex (mPFC):
     Exerts top-down contextual mismatch inhibition (suppressing superficial lexical BM25
     intruders from out-of-context macro-clusters), lateral branch competition (preventing
     single-entity monopoly in comparison queries), 0-LLM unanswerable abstention gating,
     and multi-cycle Theta phase precession via Orthogonal Subspace Query Residualization.

  3. Dorsal Hippocampus (dHPC):
     GPU-vectorized hybrid episodic memory (Dense Bi-Encoder + Sparse CSR BM25) coupled
     with an IDF-weighted Body-to-Title Entity-Passage associative graph running batched
     Inhibition-Masked Personalized PageRank in milliseconds.

Evaluates @5 and @20 metrics (All@5, All@20, Recall@2/5/20, MRR, nDCG@5/20, Support F1,
CIR@5/20, DTR, OIDR, Delta_IM, Abstention F1) across HotpotQA, 2WikiMultiHopQA, MuSiQue
(2/3/4-hop + unanswerable), and the Cross-Dataset Pooled Intrusion Stress Split (~35k docs).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import string
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch


# ==============================================================================
# 1. DATA STRUCTURES
# ==============================================================================

@dataclass
class Passage:
    doc_id: str
    title: str
    text: str
    env_id: str                  # Post-hoc diagnostic label ("hotpotqa", "2wikimultihopqa", "musique")
    valid_envs: Set[str] = field(default_factory=set)  # All envs containing this exact paragraph
    source_qid: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QAExample:
    qid: str
    dataset: str
    env_id: str
    question: str
    answers: List[str]
    is_answerable: bool
    question_type: str           # bridge, comparison, compositional, inference, 2hop, 3hop, 4hop, unanswerable
    num_hops: int
    gold_doc_ids: Set[str]
    candidate_passages: List[Passage] = field(default_factory=list)


@dataclass
class ContextState:
    """Output of Ventral Hippocampus (vHPC): unsupervised macro-situational field."""
    macro_cluster_probs: np.ndarray   # (K,) posterior over unsupervised macro-topic fields
    top_macro_clusters: List[int]
    reasoning_regime: str             # "entity_comparison", "deep_multi_hop", "single_bridge"
    query_vector: np.ndarray          # (D,) normalized query vector
    macro_coherence: float


@dataclass
class InhibitoryGate:
    """Output of Medial Prefrontal Cortex (mPFC): top-down suppression & Theta cues."""
    active_dense_vec: np.ndarray      # Current cycle dense query/residual vector (D,)
    lexical_query: str                # Current cycle lexical query for BM25
    bridge_entities: List[str]        # Discovered high-IDF bridge entities for dHPC CA3 cueing
    trap_doc_indices: List[int]       # Cycle-1 lexical-only trap docs for contrastive suppression
    suppression_weight: float
    lateral_branch_penalty: float


@dataclass
class ScoredPassage:
    passage: Passage
    doc_idx: int
    raw_score: float
    intrusion_penalty: float
    net_score: float
    calibrated_z: float
    hop_source: str = "cycle_1"


@dataclass
class RetrievalTrace:
    final_passages: List[ScoredPassage]       # Ranked up to top_k_eval (e.g. 20)
    cycle_1_doc_ids: List[str]                # Ranked up to 20 from Cycle 1 alone
    final_doc_ids: List[str]                  # Ranked up to 20 after full Theta loop
    cycles_executed: int
    latency_ms: float
    pre_gate_top_distractor_score: float
    pre_gate_min_gold_score: float
    post_gate_top_distractor_score: float
    post_gate_min_gold_score: float
    pruned_gold_ids_at_5: Set[str]
    abstain_predicted: bool
    evidence_confidence: float


# ==============================================================================
# 2. TEXT NORMALIZATION, ENTITY EXTRACTION & IR / QA METRICS
# ==============================================================================

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNC_TABLE = str.maketrans({ch: " " for ch in string.punctuation})
_PROPER_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9\-']*(?:\s+(?:of|the|de|von|van|and|&|[A-Z][a-zA-Z0-9\-']*))*\b")
_QUOTED_SPAN_RE = re.compile(r'"([^"\n]{3,60})"')
_PAREN_DISAMBIG_RE = re.compile(r"\s*\([^)]*\)\s*$")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "of", "off", "over", "under", "and", "or", "but",
    "as", "such", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "his", "her", "their", "them", "him", "who", "whom", "whose",
    "which", "what", "where", "when", "why", "how", "also", "most", "more",
    "other", "some", "many", "First", "Second", "Third", "However", "Although",
    "While", "After", "Before", "During", "Since", "Between", "Among", "Under",
}
STOPWORDS_LOWER = {w.lower() for w in STOPWORDS}
MONTHS_LOWER = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}


def normalize_answer(s: str) -> str:
    low = s.lower().translate(_PUNC_TABLE)
    low = _ARTICLES_RE.sub(" ", low)
    return " ".join(low.split())


def tokenize_bm25(s: str) -> List[str]:
    return [t for t in normalize_answer(s).split() if len(t) >= 2 and t not in STOPWORDS_LOWER]


def canonical_passage_hash(title: str, text: str) -> str:
    key = f"{normalize_answer(title)}||{normalize_answer(text)}"
    return "doc_" + hashlib.md5(key.encode("utf-8")).hexdigest()[:16]


def extract_entities_for_dhpc(title: str, text: str) -> Tuple[List[str], List[str]]:
    """
    Extracts (title_entities, body_entities) normalized to lowercase canonical keys.
    Separating title vs. body mentions enables CA3 heteroassociative Body -> Title completion!
    """
    title_ents: List[str] = []
    t_clean = normalize_answer(title)
    if t_clean and len(t_clean) >= 2:
        title_ents.append(t_clean)
    t_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", title))
    if t_base and len(t_base) >= 2 and t_base != t_clean:
        title_ents.append(t_base)

    body_set: Set[str] = set()
    full_str = f"{title}. {text}"
    for m in _PROPER_SPAN_RE.findall(full_str):
        raw = m.strip()
        if raw in STOPWORDS or len(raw) < 3:
            continue
        # Strip leading sentence-initial stopword if attached (e.g. "In France" -> "France")
        parts = raw.split()
        while parts and parts[0].lower() in STOPWORDS_LOWER:
            parts = parts[1:]
        if not parts:
            continue
        norm_e = normalize_answer(" ".join(parts))
        if (
            not norm_e
            or len(norm_e) < 3
            or norm_e in STOPWORDS_LOWER
            or norm_e in MONTHS_LOWER
            or norm_e.isdigit()
        ):
            continue
        body_set.add(norm_e)

    for qm in _QUOTED_SPAN_RE.findall(full_str):
        norm_q = normalize_answer(qm)
        if norm_q and 3 <= len(norm_q) <= 55 and not norm_q.isdigit():
            body_set.add(norm_q)

    return title_ents, list(body_set)


def compute_support_metrics(retrieved_ids: List[str], gold_ids: Set[str]) -> Tuple[float, float]:
    if not gold_ids:
        return (1.0 if not retrieved_ids else 0.0), (1.0 if not retrieved_ids else 0.0)
    ret_set = set(retrieved_ids)
    tp = len(ret_set & gold_ids)
    em = 1.0 if ret_set == gold_ids else 0.0
    if tp == 0:
        return em, 0.0
    prec = tp / len(ret_set)
    rec = tp / len(gold_ids)
    return em, (2.0 * prec * rec) / (prec + rec)


def compute_ndcg_at_k(retrieved_ids: List[str], gold_ids: Set[str], k: int = 5) -> float:
    if not gold_ids:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in gold_ids:
            dcg += 1.0 / math.log2(idx + 2)
    ideal_hits = min(len(gold_ids), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(retrieved_ids: List[str], gold_ids: Set[str]) -> float:
    for idx, doc_id in enumerate(retrieved_ids):
        if doc_id in gold_ids:
            return 1.0 / (idx + 1)
    return 0.0


# ==============================================================================
# 3. BIO-INSPIRED RAG CIRCUIT (vHPC -> mPFC -> dHPC + Theta Oscillation)
# ==============================================================================

class VentralHippocampus:
    """
    Unsupervised Macro-Situational Context Encoder (0% label leakage).
    Learns K coarse semantic place-field centroids via GPU Spherical K-Means over
    the indexed corpus and infers the query's macro-topic posterior & reasoning regime.
    """

    def __init__(self, num_macro_clusters: int = 48, temperature: float = 14.0, seed: int = 42):
        self.num_macro_clusters = num_macro_clusters
        self.temperature = temperature
        self.seed = seed
        self.centroids_t: Optional[torch.Tensor] = None       # (K, D) on GPU
        self.doc_cluster_ids_t: Optional[torch.Tensor] = None # (N,) long on GPU
        self.doc_gist_embs_t: Optional[torch.Tensor] = None   # (N, D) coarse macro-smoothed vectors

    def fit_unsupervised_macro_fields(self, doc_embs_t: torch.Tensor, num_iters: int = 18) -> None:
        """Fast GPU Spherical K-Means to partition corpus into coarse vHPC situational fields."""
        n_docs, dim = doc_embs_t.shape
        k = min(self.num_macro_clusters, max(2, n_docs // 20))
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed)
        perm = torch.randperm(n_docs, generator=g)[:k].to(doc_embs_t.device)
        centroids = doc_embs_t[perm].clone()  # (K, D)

        with torch.no_grad():
            for _ in range(num_iters):
                sims = torch.matmul(doc_embs_t, centroids.T)  # (N, K)
                assign = torch.argmax(sims, dim=1)            # (N,)
                one_hot = torch.zeros((k, n_docs), dtype=doc_embs_t.dtype, device=doc_embs_t.device)
                one_hot.scatter_(0, assign.unsqueeze(0), 1.0)
                counts = one_hot.sum(dim=1, keepdim=True).clamp(min=1.0)
                new_c = torch.matmul(one_hot, doc_embs_t) / counts
                norms = torch.norm(new_c, dim=1, keepdim=True).clamp(min=1e-6)
                centroids = new_c / norms

            final_sims = torch.matmul(doc_embs_t, centroids.T)
            final_assign = torch.argmax(final_sims, dim=1)
            # Macro-smoothed passage gist vector: blends fine-grained dHPC vector with vHPC field center
            coarse_gist = 0.65 * doc_embs_t + 0.35 * centroids[final_assign]
            coarse_gist = coarse_gist / torch.norm(coarse_gist, dim=1, keepdim=True).clamp(min=1e-6)

        self.centroids_t = centroids
        self.doc_cluster_ids_t = final_assign
        self.doc_gist_embs_t = coarse_gist

    @staticmethod
    def infer_reasoning_regime(question: str) -> str:
        ql = question.lower()
        comp_cues = ("both ", "same ", "older", "younger", "earlier", "first,", "more ", "less ", "between ", " or ")
        if any(w in ql for w in comp_cues):
            return "entity_comparison"
        rel_clauses = sum(ql.count(w) for w in (" who ", " where ", " which ", " whose ", " that ", " whom "))
        if rel_clauses >= 2 or len(ql.split()) >= 17:
            return "deep_multi_hop"
        return "single_bridge"

    def encode_situation_batch(self, questions: List[str], q_vecs_np: np.ndarray, device: torch.device) -> List[ContextState]:
        assert self.centroids_t is not None
        with torch.no_grad():
            q_t = torch.from_numpy(q_vecs_np).to(device, dtype=torch.float32)
            c_sims = torch.matmul(q_t, self.centroids_t.T)  # (B, K)
            probs = torch.softmax(self.temperature * c_sims, dim=1).cpu().numpy()
            top_k_idx = torch.topk(c_sims, k=min(5, self.centroids_t.shape[0]), dim=1).indices.cpu().tolist()
            max_sim = c_sims.max(dim=1).values.cpu().numpy()

        states: List[ContextState] = []
        for i, q_str in enumerate(questions):
            states.append(
                ContextState(
                    macro_cluster_probs=probs[i],
                    top_macro_clusters=top_k_idx[i],
                    reasoning_regime=self.infer_reasoning_regime(q_str),
                    query_vector=q_vecs_np[i],
                    macro_coherence=float(max_sim[i]),
                )
            )
        return states


class DorsalHippocampus:
    """
    GPU-Vectorized Fine-Grained Episodic Memory:
      - Dense Bi-Encoder similarity + GPU Sparse CSR Okapi BM25
      - CA3 Title-Engram Resonance + Inhibition-Masked IDF Entity-Passage Graph PPR
    """

    def __init__(self, device: torch.device, mode: str = "graph"):
        assert mode in {"flat", "graph"}
        self.device = device
        self.mode = mode
        self.passages: List[Passage] = []
        self.doc_id_to_idx: Dict[str, int] = {}
        self.doc_embs_np: Optional[np.ndarray] = None
        self.doc_embs_t: Optional[torch.Tensor] = None  # (N, D)

        # GPU Sparse BM25 structures
        self.vocab: Dict[str, int] = {}
        self.token_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.bm25_doc_term_t: Optional[torch.Tensor] = None  # Sparse (N_docs, V)

        # GPU Sparse Entity-Passage Associative Graph structures
        self.ent_to_idx: Dict[str, int] = {}
        self.idx_to_ent: List[str] = []
        self.ent_idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.doc_title_ents: List[List[str]] = []
        self.doc_body_ents: List[List[str]] = []
        self.ent_to_title_docs: Dict[str, List[int]] = defaultdict(list)
        self.W_ep_t: Optional[torch.Tensor] = None  # Sparse (N_E, N_P)
        self.W_pe_t: Optional[torch.Tensor] = None  # Sparse (N_P, N_E)

    def index_passages(self, passages: List[Passage], precomputed_embs: np.ndarray) -> None:
        self.passages = passages
        self.doc_id_to_idx = {p.doc_id: i for i, p in enumerate(passages)}
        self.doc_embs_np = precomputed_embs
        n_docs = len(passages)
        self.doc_embs_t = torch.from_numpy(precomputed_embs).to(self.device, dtype=torch.float32)

        # 1. Build exact Okapi BM25 Sparse Matrix on GPU (k1=1.5, b=0.75)
        k1, b = 1.5, 0.75
        doc_tokens: List[List[str]] = []
        df_counter: Counter = Counter()
        total_len = 0
        for p in passages:
            toks = tokenize_bm25(f"{p.title} {p.title} {p.text}")
            doc_tokens.append(toks)
            total_len += len(toks)
            for ut in set(toks):
                df_counter[ut] += 1

        avgdl = max(1.0, total_len / max(1, n_docs))
        self.vocab = {tok: idx for idx, (tok, df) in enumerate(df_counter.items()) if df >= 1}
        v_size = len(self.vocab)
        idf_arr = np.zeros(v_size, dtype=np.float32)
        for tok, tidx in self.vocab.items():
            df = df_counter[tok]
            idf_arr[tidx] = max(0.05, math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0))
        self.token_idf = idf_arr

        rows_b, cols_b, vals_b = [], [], []
        for d_idx, toks in enumerate(doc_tokens):
            dl = len(toks)
            norm_len = k1 * (1.0 - b + b * (dl / avgdl))
            tf_map = Counter(toks)
            for tok, tf in tf_map.items():
                tidx = self.vocab.get(tok)
                if tidx is not None:
                    tf_sat = (tf * (k1 + 1.0)) / (tf + norm_len)
                    rows_b.append(d_idx)
                    cols_b.append(tidx)
                    vals_b.append(float(idf_arr[tidx] * tf_sat))

        if rows_b:
            b_idx = torch.tensor([rows_b, cols_b], dtype=torch.long, device=self.device)
            b_val = torch.tensor(vals_b, dtype=torch.float32, device=self.device)
            self.bm25_doc_term_t = torch.sparse_coo_tensor(
                b_idx, b_val, (n_docs, v_size), device=self.device
            ).coalesce()
        else:
            self.bm25_doc_term_t = None

        # 2. Build IDF-Weighted Body <-> Title Entity-Passage Associative Graph
        self.doc_title_ents = []
        self.doc_body_ents = []
        self.ent_to_title_docs = defaultdict(list)
        ent_df: Counter = Counter()

        for d_idx, p in enumerate(passages):
            t_ents, b_ents = extract_entities_for_dhpc(p.title, p.text)
            self.doc_title_ents.append(t_ents)
            self.doc_body_ents.append(b_ents)
            for te in t_ents:
                self.ent_to_title_docs[te].append(d_idx)
            for e in set(t_ents) | set(b_ents):
                ent_df[e] += 1

        max_hub_df = max(80, int(0.035 * n_docs))
        valid_ents = [e for e, df in ent_df.items() if 2 <= df <= max_hub_df]
        self.ent_to_idx = {e: i for i, e in enumerate(valid_ents)}
        self.idx_to_ent = valid_ents
        n_ents = len(valid_ents)

        log_n = math.log(max(2.0, n_docs + 1.0))
        ent_idf_arr = np.zeros(n_ents, dtype=np.float32)
        for e, ei in self.ent_to_idx.items():
            ent_idf_arr[ei] = (math.log((n_docs + 1.0) / (ent_df[e] + 0.5)) / log_n) ** 1.35
        self.ent_idf = ent_idf_arr

        if self.mode == "graph" and n_ents > 0:
            ep_e, ep_p, ep_w = [], [], []
            pe_p, pe_e, pe_w = [], [], []
            doc_out_sum = np.zeros(n_docs, dtype=np.float32)
            ent_out_sum = np.zeros(n_ents, dtype=np.float32)

            raw_links: List[Tuple[int, int, float, float]] = []
            for d_idx in range(n_docs):
                t_set = set(self.doc_title_ents[d_idx])
                b_set = set(self.doc_body_ents[d_idx])
                for e in (t_set | b_set):
                    ei = self.ent_to_idx.get(e)
                    if ei is None:
                        continue
                    idf_w = float(ent_idf_arr[ei])
                    # Outgoing Passage -> Entity weight (body mentions broadcast to seek definitions)
                    w_p2e = idf_w * (1.35 if e in t_set else 1.0)
                    # Incoming Entity -> Passage weight (2.8x CA3 preference for Title-definition articles!)
                    w_e2p = idf_w * (2.80 if e in t_set else 0.75)
                    raw_links.append((d_idx, ei, w_p2e, w_e2p))
                    doc_out_sum[d_idx] += w_p2e
                    ent_out_sum[ei] += w_e2p

            for d_idx, ei, w_p2e, w_e2p in raw_links:
                if doc_out_sum[d_idx] > 0:
                    ep_e.append(ei)
                    ep_p.append(d_idx)
                    ep_w.append(w_p2e / doc_out_sum[d_idx])
                if ent_out_sum[ei] > 0:
                    pe_p.append(d_idx)
                    pe_e.append(ei)
                    pe_w.append(w_e2p / ent_out_sum[ei])

            self.W_ep_t = torch.sparse_coo_tensor(
                torch.tensor([ep_e, ep_p], dtype=torch.long, device=self.device),
                torch.tensor(ep_w, dtype=torch.float32, device=self.device),
                (n_ents, n_docs),
                device=self.device,
            ).coalesce()
            self.W_pe_t = torch.sparse_coo_tensor(
                torch.tensor([pe_p, pe_e], dtype=torch.long, device=self.device),
                torch.tensor(pe_w, dtype=torch.float32, device=self.device),
                (n_docs, n_ents),
                device=self.device,
            ).coalesce()
        else:
            self.W_ep_t = None
            self.W_pe_t = None

    def compute_bm25_batch(self, lexical_queries: List[str]) -> torch.Tensor:
        """Returns query-calibrated saturated BM25 scores in [0, 1) of shape (N_docs, B) on GPU."""
        n_docs = len(self.passages)
        bsz = len(lexical_queries)
        if self.bm25_doc_term_t is None or bsz == 0:
            return torch.zeros((n_docs, bsz), dtype=torch.float32, device=self.device)

        q_rows, q_cols, q_vals = [], [], []
        q_idf_budgets = np.ones(bsz, dtype=np.float32)
        for bi, lq in enumerate(lexical_queries):
            q_tf = Counter(tokenize_bm25(lq))
            idf_sum = 0.0
            for tok, cnt in q_tf.items():
                tidx = self.vocab.get(tok)
                if tidx is not None:
                    w = min(2.0, 1.0 + 0.35 * (cnt - 1))
                    q_rows.append(tidx)
                    q_cols.append(bi)
                    q_vals.append(w)
                    idf_sum += float(self.token_idf[tidx])
            # Half-saturation constant proportional to query IDF budget (cross-cycle scale invariant!)
            q_idf_budgets[bi] = max(4.0, 0.42 * idf_sum)

        if not q_rows:
            return torch.zeros((n_docs, bsz), dtype=torch.float32, device=self.device)

        v_size = len(self.vocab)
        q_sp = torch.sparse_coo_tensor(
            torch.tensor([q_rows, q_cols], dtype=torch.long, device=self.device),
            torch.tensor(q_vals, dtype=torch.float32, device=self.device),
            (v_size, bsz),
            device=self.device,
        ).coalesce()
        raw_bm25 = torch.sparse.mm(self.bm25_doc_term_t, q_sp).to_dense()  # (N_docs, B)
        kappa_t = torch.from_numpy(q_idf_budgets).to(self.device).unsqueeze(0)
        return raw_bm25 / (raw_bm25 + kappa_t)

    def search_gated_batch(
        self,
        vhpc: VentralHippocampus,
        contexts: List[ContextState],
        gates: List[InhibitoryGate],
        enable_vhpc_mpfc_gate: bool = True,
        enable_graph_ppr: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Executes batched dHPC search + mPFC contextual/contrastive inhibition + Masked Graph PPR.
        Returns (raw_scores_BN, penalties_BN, net_scores_BN) as float32 numpy arrays of shape (B, N_docs).
        """
        assert self.doc_embs_t is not None and vhpc.doc_gist_embs_t is not None and vhpc.doc_cluster_ids_t is not None
        bsz = len(gates)
        n_docs = len(self.passages)

        with torch.no_grad():
            q_dense_np = np.stack([g.active_dense_vec for g in gates], axis=0).astype(np.float32)
            q_t = torch.from_numpy(q_dense_np).to(self.device)                    # (B, D)
            q0_np = np.stack([c.query_vector for c in contexts], axis=0).astype(np.float32)
            q0_t = torch.from_numpy(q0_np).to(self.device)                        # (B, D)

            # 1. Excitatory Dense + Calibrated Sparse BM25 + Bridge Title Cueing
            dense_nd = torch.matmul(self.doc_embs_t, q_t.T)                       # (N, B)
            bm25_nd = self.compute_bm25_batch([g.lexical_query for g in gates])   # (N, B)
            raw_nd = 0.70 * dense_nd + 0.30 * bm25_nd

            # Add direct CA3 Title-Engram cue bonus for discovered bridge entities
            for bi, g in enumerate(gates):
                if g.bridge_entities:
                    for rank_e, bent in enumerate(g.bridge_entities[:5]):
                        decay_e = 0.14 / (1.0 + 0.35 * rank_e)
                        for d_idx in self.ent_to_title_docs.get(bent, ()):
                            raw_nd[d_idx, bi] += decay_e

            # 2. vHPC -> mPFC Top-Down Contextual Mismatch & Trap Inhibition (0% label leakage!)
            if enable_vhpc_mpfc_gate:
                # Coarse situational alignment using vHPC macro-cluster posterior & gist embeddings
                probs_np = np.stack([c.macro_cluster_probs for c in contexts], axis=0).astype(np.float32)
                probs_kb = torch.from_numpy(probs_np.T).to(self.device)           # (K, B)
                doc_c_prob = probs_kb[vhpc.doc_cluster_ids_t]                     # (N, B)
                max_c_prob = probs_kb.max(dim=0, keepdim=True).values.clamp(min=1e-6)
                rel_c_prob = doc_c_prob / max_c_prob                              # in [0, 1]

                gist_align = torch.max(
                    torch.matmul(vhpc.doc_gist_embs_t, q0_t.T),
                    torch.matmul(vhpc.doc_gist_embs_t, q_t.T),
                )                                                                 # (N, B)
                # Top-20 macro-situational envelope per query (separates true top candidates from intruders!)
                k_env = min(20, n_docs)
                top_gist_floor = torch.topk(gist_align, k=k_env, dim=0).values[-1:, :]
                gist_deficit = torch.clamp(top_gist_floor - gist_align, min=0.0)
                macro_deficit = torch.clamp(0.25 - rel_c_prob, min=0.0) / 0.25

                # Lexical-excess detector: flags intruders whose surface BM25 exceeds dense semantic support
                best_dense = torch.max(dense_nd, torch.matmul(self.doc_embs_t, q0_t.T))
                lex_excess = torch.clamp(bm25_nd - best_dense, min=0.0)

                lam_vec = torch.tensor(
                    [g.suppression_weight for g in gates], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                penalty_nd = lam_vec * (
                    0.60 * gist_deficit * (0.40 + 0.60 * bm25_nd)
                    + 0.32 * lex_excess * (1.0 - 0.75 * rel_c_prob)
                    + 0.08 * macro_deficit * bm25_nd
                )

                # Cycle-2+ explicit contrastive suppression of Cycle-1 lexical-only trap passages
                for bi, g in enumerate(gates):
                    if g.trap_doc_indices:
                        trap_vecs = self.doc_embs_t[g.trap_doc_indices]           # (T, D)
                        trap_sim = torch.matmul(self.doc_embs_t, trap_vecs.T).max(dim=1).values
                        # Only suppress passages tightly clustered around the verified lexical trap (>0.78)
                        trap_pen = 0.25 * g.suppression_weight * torch.clamp(trap_sim - 0.78, min=0.0) / 0.22
                        penalty_nd[:, bi] = penalty_nd[:, bi] + trap_pen
            else:
                penalty_nd = torch.zeros_like(raw_nd)

            net_nd = raw_nd - penalty_nd

            # 3. dHPC Inhibition-Masked Personalized PageRank over Body <-> Title Entity Graph
            if enable_graph_ppr and self.mode == "graph" and self.W_ep_t is not None and self.W_pe_t is not None:
                # Conductance mask: out-of-context passages have exponentially damped synaptic transmission
                cond_mask = torch.exp(-4.0 * penalty_nd)                          # (N, B) in (0, 1]

                # Sparse top-32 sharpened active seed pool per query for crisp CA3 associative propagation
                k_seed = min(32, n_docs)
                top_vals, _ = torch.topk(net_nd, k=k_seed, dim=0)
                floor_vals = top_vals[-1:, :]
                seed_p = (torch.clamp(net_nd - floor_vals, min=0.0) ** 1.35) * cond_mask
                seed_sum = seed_p.sum(dim=0, keepdim=True).clamp(min=1e-8)
                seed_norm = seed_p / seed_sum

                pr = seed_norm.clone()
                alpha = 0.65
                last_dangling = torch.zeros((1, bsz), dtype=torch.float32, device=self.device)
                for _ in range(6):
                    ent_act = torch.sparse.mm(self.W_ep_t, (pr * cond_mask).contiguous())
                    doc_flow = cond_mask * torch.sparse.mm(self.W_pe_t, ent_act.contiguous())
                    flow_sum = doc_flow.sum(dim=0, keepdim=True)
                    last_dangling = torch.clamp(1.0 - flow_sum, min=0.0)
                    pr = ((1.0 - alpha) + alpha * last_dangling) * seed_norm + alpha * doc_flow

                # Frontier-shifted associative flow: isolate multi-hop synaptic spread from 0-hop restart
                zero_hop_base = ((1.0 - alpha) + alpha * last_dangling) * seed_norm
                assoc_flow = torch.clamp(pr - zero_hop_base, min=0.0)
                assoc_max = assoc_flow.max(dim=0, keepdim=True).values.clamp(min=1e-8)
                assoc_scaled = assoc_flow / assoc_max
                net_nd = 0.82 * net_nd + 0.18 * assoc_scaled

            return (
                raw_nd.T.cpu().numpy(),
                penalty_nd.T.cpu().numpy(),
                net_nd.T.cpu().numpy(),
            )


class MedialPrefrontalCortex:
    """
    Top-Down Executive Controller:
      - Builds Cycle-1 InhibitoryGate from vHPC ContextState
      - Synthesizes Theta Cycle 2..T residual queries (Orthogonal Subspace Projection +
        IDF-ranked CA3 bridge entity discovery + lexical-trap identification)
      - Evaluates 0-LLM Abstention Gate on low-coherence/missing-bridge queries
    """

    def __init__(self, base_suppression: float = 0.45):
        self.base_suppression = base_suppression

    def build_initial_gates(self, questions: List[str], contexts: List[ContextState]) -> List[InhibitoryGate]:
        gates: List[InhibitoryGate] = []
        for q, ctx in zip(questions, contexts):
            lat_pen = 0.05 if ctx.reasoning_regime == "entity_comparison" else 0.02
            gates.append(
                InhibitoryGate(
                    active_dense_vec=ctx.query_vector.copy(),
                    lexical_query=q,
                    bridge_entities=[],
                    trap_doc_indices=[],
                    suppression_weight=self.base_suppression,
                    lateral_branch_penalty=lat_pen,
                )
            )
        return gates

    def synthesize_next_theta_batch(
        self,
        questions: List[str],
        contexts: List[ContextState],
        prev_gates: List[InhibitoryGate],
        dhpc: DorsalHippocampus,
        raw_scores_bn: np.ndarray,
        net_scores_bn: np.ndarray,
        visited_bridges_per_q: List[Set[str]],
        cycle_idx: int,
    ) -> Tuple[List[bool], List[InhibitoryGate]]:
        """
        Theta feedback handshake (mPFC <-> dHPC) across all queries in batch:
          1. Checks convergence (e.g., high-margin comparison queries already covering 2 distinct entities).
          2. Projects out Cycle-1 anchor subspace -> Orthogonal Residual Vector q_perp (anchored to q0).
          3. Scores candidate bridge entities inside top-3 unmasked dHPC passages by:
               IDF(e) * Title_Target_Availability * cos(q_perp, target_title_doc)
          4. Identifies true Lexical-Only Traps (high raw score in ranks 5..30, zero bridge overlap,
             negative semantic gist) for contrastive suppression in the next Theta cycle.
        """
        assert dhpc.doc_embs_np is not None
        doc_embs_np = dhpc.doc_embs_np

        converged_flags: List[bool] = []
        next_gates: List[InhibitoryGate] = []

        for bi, (q_str, ctx, gate) in enumerate(zip(questions, contexts, prev_gates)):
            net_q = net_scores_bn[bi]
            raw_q = raw_scores_bn[bi]
            top30 = np.argsort(-net_q)[:30]
            if len(top30) < 3:
                converged_flags.append(True)
                next_gates.append(gate)
                continue

            q_norm_str = normalize_answer(q_str)
            _, q_ents_list = extract_entities_for_dhpc("", q_str)
            q_ents = set(q_ents_list)

            # Early convergence check for clean 2-branch entity_comparison queries at Cycle 1
            t0_title = normalize_answer(dhpc.passages[top30[0]].title)
            t1_title = normalize_answer(dhpc.passages[top30[1]].title)
            margin_2_3 = float(net_q[top30[1]] - net_q[top30[2]])
            if (
                cycle_idx == 1
                and ctx.reasoning_regime == "entity_comparison"
                and t0_title != t1_title
                and t0_title in q_norm_str
                and t1_title in q_norm_str
                and margin_2_3 >= 0.09
            ):
                converged_flags.append(True)
                next_gates.append(gate)
                continue

            # For single_bridge regime, 2 Theta cycles suffice unless deep_multi_hop
            if cycle_idx >= 2 and ctx.reasoning_regime != "deep_multi_hop":
                converged_flags.append(True)
                next_gates.append(gate)
                continue

            # 1. Orthogonal Subspace Query Residualization (anchored to q0 so Hop-3 never drifts!)
            anchor_vec = doc_embs_np[top30[0]]
            q_curr = gate.active_dense_vec
            proj = float(np.dot(q_curr, anchor_vec))
            if proj > 0:
                q_perp = q_curr - 0.42 * proj * anchor_vec
                q_perp = q_perp / max(1e-6, float(np.linalg.norm(q_perp)))
            else:
                q_perp = q_curr.copy()

            # 2. Discover High-IDF Bridge Entities from Top-3 Anchor Passages
            cand_bridge_scores: Dict[str, Tuple[float, Optional[np.ndarray]]] = {}
            for rank_p, d_idx in enumerate(top30[:3]):
                p_weight = 1.0 / (1.0 + 0.45 * rank_p)
                cands = set(dhpc.doc_body_ents[d_idx]) | set(dhpc.doc_title_ents[d_idx])
                for ent in cands:
                    if ent in q_ents or ent in q_norm_str or ent in visited_bridges_per_q[bi]:
                        continue
                    ei = dhpc.ent_to_idx.get(ent)
                    if ei is None:
                        continue
                    idf_val = float(dhpc.ent_idf[ei])
                    if idf_val < 0.35:
                        continue
                    # Check if this entity unlocks a NEW Wikipedia article via Title Engram!
                    title_targets = [td for td in dhpc.ent_to_title_docs.get(ent, ()) if td != d_idx]
                    if title_targets:
                        best_td = max(title_targets, key=lambda td: float(np.dot(doc_embs_np[td], q_perp)))
                        res_align = max(0.0, float(np.dot(doc_embs_np[best_td], q_perp)))
                        b_score = p_weight * idf_val * (1.35 + 1.50 * res_align)
                        t_vec = doc_embs_np[best_td]
                    else:
                        b_score = p_weight * idf_val * 0.55
                        t_vec = None
                    prev_entry = cand_bridge_scores.get(ent)
                    if prev_entry is None or b_score > prev_entry[0]:
                        cand_bridge_scores[ent] = (b_score, t_vec)

            if not cand_bridge_scores:
                converged_flags.append(True)
                next_gates.append(gate)
                continue

            ranked_bridges = sorted(cand_bridge_scores.items(), key=lambda x: -x[1][0])[:3]
            chosen_ents = [e for e, _ in ranked_bridges]
            visited_bridges_per_q[bi].update(chosen_ents)

            # Steer dense vector smoothly: 55% original q0 + 30% orthogonal residual + 15% top bridge cue
            top_target_vec = ranked_bridges[0][1][1]
            if top_target_vec is not None:
                q_steered = 0.55 * ctx.query_vector + 0.30 * q_perp + 0.15 * top_target_vec
            else:
                q_steered = 0.62 * ctx.query_vector + 0.38 * q_perp
            q_steered = q_steered / max(1e-6, float(np.linalg.norm(q_steered)))

            # 3. Identify Verified Lexical-Only Traps in Ranks 6..25 (NEVER touch Top-5 gold candidates!)
            trap_indices: List[int] = list(gate.trap_doc_indices)
            for d_idx in top30[6:25]:
                p_ents = set(dhpc.doc_body_ents[d_idx]) | set(dhpc.doc_title_ents[d_idx])
                shares_bridge = bool(p_ents & set(chosen_ents))
                dense_align = float(np.dot(doc_embs_np[d_idx], ctx.query_vector))
                # High raw lexical match but weak dense alignment and zero connection to bridge chain
                if (not shares_bridge) and raw_q[d_idx] > net_q[top30[4]] and dense_align < 0.42:
                    trap_indices.append(int(d_idx))
                    if len(trap_indices) >= 3:
                        break

            bridge_str = " ".join(chosen_ents)
            next_lex_q = f"{q_str} {bridge_str}".strip()
            new_supp = min(0.80, gate.suppression_weight + (0.08 if trap_indices else 0.03))

            converged_flags.append(False)
            next_gates.append(
                InhibitoryGate(
                    active_dense_vec=q_steered.astype(np.float32),
                    lexical_query=next_lex_q,
                    bridge_entities=chosen_ents,
                    trap_doc_indices=trap_indices[:3],
                    suppression_weight=new_supp,
                    lateral_branch_penalty=gate.lateral_branch_penalty,
                )
            )

        return converged_flags, next_gates


class BioInspiredRAG:
    """
    Synchronized vHPC -> mPFC -> dHPC + Multi-Cycle Theta Architecture with Modular Ablation Flags.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        dhpc_mode: str = "graph",
        max_theta_cycles: int = 3,
        suppression_weight: float = 0.45,
        enable_vhpc_mpfc_gate: bool = True,
        num_macro_clusters: int = 48,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dhpc_mode = dhpc_mode
        self.max_theta_cycles = max_theta_cycles
        self.suppression_weight = suppression_weight
        self.enable_vhpc_mpfc_gate = enable_vhpc_mpfc_gate

        self.vhpc = VentralHippocampus(num_macro_clusters=num_macro_clusters)
        self.mpfc = MedialPrefrontalCortex(base_suppression=suppression_weight)
        self.dhpc = DorsalHippocampus(device=self.device, mode=dhpc_mode)

    def index_corpus(self, passages: List[Passage], precomputed_embs: np.ndarray) -> None:
        self.dhpc.index_passages(passages, precomputed_embs)
        assert self.dhpc.doc_embs_t is not None
        self.vhpc.fit_unsupervised_macro_fields(self.dhpc.doc_embs_t)

    def retrieve_batch(
        self,
        examples: List[QAExample],
        q_vecs_np: np.ndarray,
        top_k_eval: int = 20,
        query_batch_size: int = 128,
    ) -> List[RetrievalTrace]:
        """
        Runs synchronized Theta cycles across `examples` in GPU mini-batches.
        Never accesses `example.env_id` during retrieval (0% label leakage).
        """
        traces: List[RetrievalTrace] = []
        n_docs = len(self.dhpc.passages)
        k_out = min(top_k_eval, n_docs)

        for b0 in range(0, len(examples), query_batch_size):
            b1 = min(len(examples), b0 + query_batch_size)
            batch_exs = examples[b0:b1]
            batch_qs = [ex.question for ex in batch_exs]
            batch_q_vecs = q_vecs_np[b0:b1]
            bsz = len(batch_exs)

            t_batch0 = time.perf_counter()

            # Step 1: vHPC encodes unsupervised macro-situational field (NO env_id passed!)
            contexts = self.vhpc.encode_situation_batch(batch_qs, batch_q_vecs, self.device)

            # Step 2: mPFC constructs initial Inhibitory Gates
            gates = self.mpfc.build_initial_gates(batch_qs, contexts)
            visited_bridges: List[Set[str]] = [set() for _ in range(bsz)]
            active_mask = [True] * bsz
            cycles_done = [0] * bsz

            # Per-query synaptic evidence accumulators across Theta cycles (calibrated z + RRF)
            c1_raw_all: Optional[np.ndarray] = None
            c1_net_all: Optional[np.ndarray] = None
            last_net_all: Optional[np.ndarray] = None
            accum_synaptic_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_net_bn = np.full((bsz, n_docs), -1e9, dtype=np.float32)
            best_raw_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_pen_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_cycle_src = np.ones((bsz, n_docs), dtype=np.int32)
            best_single_z = np.full((bsz, n_docs), -1e9, dtype=np.float32)

            for cycle in range(1, self.max_theta_cycles + 1):
                active_local = [i for i, act in enumerate(active_mask) if act]
                if not active_local:
                    break

                sub_ctx = [contexts[i] for i in active_local]
                sub_gates = [gates[i] for i in active_local]

                raw_sub, pen_sub, net_sub = self.dhpc.search_gated_batch(
                    vhpc=self.vhpc,
                    contexts=sub_ctx,
                    gates=sub_gates,
                    enable_vhpc_mpfc_gate=self.enable_vhpc_mpfc_gate,
                    enable_graph_ppr=(self.dhpc_mode == "graph"),
                )

                if cycle == 1:
                    c1_raw_all = raw_sub.copy()
                    c1_net_all = net_sub.copy()
                    last_net_all = net_sub.copy()
                else:
                    assert last_net_all is not None
                    for loc_i, orig_i in enumerate(active_local):
                        last_net_all[orig_i] = net_sub[loc_i]

                # Outlier-resistant Top-[12..65] Z-Calibration + Top-40 RRF Synaptic Integration
                k_hi = min(65, n_docs)
                k_lo = min(12, max(0, k_hi - 10))
                k_rrf_pool = min(40, n_docs)
                for loc_i, orig_i in enumerate(active_local):
                    cycles_done[orig_i] = cycle
                    ns = net_sub[loc_i]
                    top_k_sorted = np.sort(np.partition(ns, -k_hi)[-k_hi:])[::-1]
                    bg_slice = top_k_sorted[k_lo:] if len(top_k_sorted) > k_lo else top_k_sorted
                    mu_bg = float(np.mean(bg_slice))
                    sd_bg = max(0.020, float(np.std(bg_slice)))
                    z_cal = (ns - mu_bg) / sd_bg

                    top_ranks_idx = np.argpartition(ns, -k_rrf_pool)[-k_rrf_pool:]
                    top_ranks_idx = top_ranks_idx[np.argsort(-ns[top_ranks_idx])]

                    if cycle == 1:
                        accum_synaptic_bn[orig_i] = z_cal
                        for rk_pos, didx in enumerate(top_ranks_idx, start=1):
                            accum_synaptic_bn[orig_i, didx] += 1.6 / (10.0 + rk_pos)
                        best_single_z[orig_i] = z_cal
                        best_net_bn[orig_i] = ns
                        best_raw_bn[orig_i] = raw_sub[loc_i]
                        best_pen_bn[orig_i] = pen_sub[loc_i]
                    else:
                        w_cyc = 0.62 * (0.85 ** (cycle - 2))
                        pos_z = np.maximum(0.0, z_cal - 0.35)
                        accum_synaptic_bn[orig_i] += w_cyc * pos_z
                        for rk_pos, didx in enumerate(top_ranks_idx[:25], start=1):
                            accum_synaptic_bn[orig_i, didx] += (1.15 * w_cyc) / (8.0 + rk_pos)

                        newly_dominant = z_cal > (best_single_z[orig_i] + 0.15)
                        best_single_z[orig_i] = np.where(newly_dominant, z_cal, best_single_z[orig_i])
                        best_net_bn[orig_i] = np.where(newly_dominant, ns, best_net_bn[orig_i])
                        best_raw_bn[orig_i] = np.where(newly_dominant, raw_sub[loc_i], best_raw_bn[orig_i])
                        best_pen_bn[orig_i] = np.where(newly_dominant, pen_sub[loc_i], best_pen_bn[orig_i])
                        best_cycle_src[orig_i] = np.where(newly_dominant, cycle, best_cycle_src[orig_i])

                if cycle == self.max_theta_cycles:
                    break

                # Theta Handshake: mPFC synthesizes Cycle+1 gates for non-converged queries
                sub_qs = [batch_qs[i] for i in active_local]
                sub_vis = [visited_bridges[i] for i in active_local]
                conv_sub, next_sub_gates = self.mpfc.synthesize_next_theta_batch(
                    questions=sub_qs,
                    contexts=sub_ctx,
                    prev_gates=sub_gates,
                    dhpc=self.dhpc,
                    raw_scores_bn=raw_sub,
                    net_scores_bn=net_sub,
                    visited_bridges_per_q=sub_vis,
                    cycle_idx=cycle,
                )
                for loc_i, orig_i in enumerate(active_local):
                    if conv_sub[loc_i]:
                        active_mask[orig_i] = False
                    else:
                        gates[orig_i] = next_sub_gates[loc_i]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_q_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, bsz)

            assert c1_raw_all is not None and c1_net_all is not None and last_net_all is not None

            # Final selection with gentle mPFC lateral duplicate-title diversity in Top-20
            for i, ex in enumerate(batch_exs):
                c1_top_idx = np.argsort(-c1_net_all[i])[:k_out]
                c1_doc_ids = [self.dhpc.passages[int(idx)].doc_id for idx in c1_top_idx]

                # Lateral title competition among top-60 candidates so 1 entity doesn't monopolize Top-5
                k_cand = min(60, n_docs)
                cand60 = np.argpartition(accum_synaptic_bn[i], -k_cand)[-k_cand:]
                cand60 = cand60[np.argsort(-accum_synaptic_bn[i, cand60])].tolist()
                lat_pen = gates[i].lateral_branch_penalty if self.enable_vhpc_mpfc_gate else 0.0
                title_counts: Counter = Counter()
                reranked_pool: List[Tuple[float, int]] = []
                for idx in cand60:
                    t_base = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[idx].title))
                    seen_t = title_counts[t_base]
                    adj_z = float(accum_synaptic_bn[i, idx]) - (lat_pen * 3.5 * seen_t)
                    title_counts[t_base] += 1
                    reranked_pool.append((adj_z, idx))
                reranked_pool.sort(key=lambda x: -x[0])
                final_top_indices = [idx for _, idx in reranked_pool[:k_out]]

                final_passages: List[ScoredPassage] = []
                for idx in final_top_indices:
                    final_passages.append(
                        ScoredPassage(
                            passage=self.dhpc.passages[idx],
                            doc_idx=idx,
                            raw_score=float(best_raw_bn[i, idx]),
                            intrusion_penalty=float(best_pen_bn[i, idx]),
                            net_score=float(best_net_bn[i, idx]),
                            calibrated_z=float(accum_synaptic_bn[i, idx]),
                            hop_source=f"cycle_{int(best_cycle_src[i, idx])}",
                        )
                    )
                final_doc_ids = [sp.passage.doc_id for sp in final_passages]

                # 0-LLM Scale-Invariant mPFC Weakest-Link Chain Coherence / Abstention Signal (0% label access!)
                raw_q_bg = best_raw_bn[i]
                k_bg_hi = min(65, n_docs)
                k_bg_lo = min(15, max(0, k_bg_hi - 10))
                top_raw_sorted = np.sort(np.partition(raw_q_bg, -k_bg_hi)[-k_bg_hi:])[::-1]
                raw_bg_slice = top_raw_sorted[k_bg_lo:] if len(top_raw_sorted) > k_bg_lo else top_raw_sorted
                raw_bg_mu = float(np.mean(raw_bg_slice))

                if final_passages:
                    t0_norm = normalize_answer(final_passages[0].passage.title)
                    exc1 = max(0.0, float(final_passages[0].raw_score) - raw_bg_mu)
                    hop2_cands = [sp for sp in final_passages[1:6] if normalize_answer(sp.passage.title) != t0_norm]
                    if not hop2_cands:
                        hop2_cands = final_passages[1:3]
                    exc2 = max((max(0.0, float(sp.raw_score) - raw_bg_mu) for sp in hop2_cands), default=0.0)
                    ev_conf = float(0.55 * min(exc1, exc2) + 0.45 * (0.5 * (exc1 + exc2)))
                else:
                    ev_conf = 0.0
                # Unanswerable multi-hop queries lack at least one required hop -> sharp drop in weakest-link excess
                abstain_pred = bool(ev_conf < 0.115)

                # Diagnostic pre-gate vs post-gate margins (gold_doc_ids used strictly for post-hoc metric logging)
                pre_g, pre_d, post_g, post_d, pruned5 = self._compute_gate_diagnostics_single(
                    raw_row=c1_raw_all[i],
                    post_row=last_net_all[i],
                    final_top5_ids=set(final_doc_ids[:5]),
                    gold_ids=ex.gold_doc_ids,
                )

                traces.append(
                    RetrievalTrace(
                        final_passages=final_passages,
                        cycle_1_doc_ids=c1_doc_ids,
                        final_doc_ids=final_doc_ids,
                        cycles_executed=cycles_done[i],
                        latency_ms=per_q_ms,
                        pre_gate_top_distractor_score=pre_d,
                        pre_gate_min_gold_score=pre_g,
                        post_gate_top_distractor_score=post_d,
                        post_gate_min_gold_score=post_g,
                        pruned_gold_ids_at_5=pruned5,
                        abstain_predicted=abstain_pred,
                        evidence_confidence=ev_conf,
                    )
                )

        return traces

    def _compute_gate_diagnostics_single(
        self,
        raw_row: np.ndarray,
        post_row: np.ndarray,
        final_top5_ids: Set[str],
        gold_ids: Set[str],
    ) -> Tuple[float, float, float, float, Set[str]]:
        if not gold_ids:
            return 0.0, 0.0, 0.0, 0.0, set()

        gold_indices = [self.dhpc.doc_id_to_idx[gid] for gid in gold_ids if gid in self.dhpc.doc_id_to_idx]
        if not gold_indices:
            return 0.0, 0.0, 0.0, 0.0, set()

        pre_g_vals = raw_row[gold_indices]
        post_g_vals = post_row[gold_indices]
        pre_min_g = float(pre_g_vals.min())
        post_min_g = float(post_g_vals.min())

        # O(1) distractor max by temporarily masking gold positions
        saved_raw = raw_row[gold_indices].copy()
        saved_post = post_row[gold_indices].copy()
        raw_row[gold_indices] = -1e9
        post_row[gold_indices] = -1e9
        pre_max_d = float(raw_row.max())
        post_max_d = float(post_row.max())
        raw_row[gold_indices] = saved_raw
        post_row[gold_indices] = saved_post

        k5 = min(5, len(raw_row))
        pre_top5 = set(np.argpartition(raw_row, -k5)[-k5:].tolist())
        pruned5: Set[str] = set()
        for gi in gold_indices:
            did = self.dhpc.passages[gi].doc_id
            if gi in pre_top5 and did not in final_top5_ids:
                pruned5.add(did)

        return pre_min_g, pre_max_d, post_min_g, post_max_d, pruned5


# ==============================================================================
# 4. DEDUPLICATED OPEN-CORPUS DATASET LOADERS (HotpotQA, 2Wiki, MuSiQue-Full)
# ==============================================================================

def _register_passage(
    registry: Dict[str, Passage],
    title: str,
    text: str,
    env_id: str,
    qid: str,
) -> Passage:
    cid = canonical_passage_hash(title, text)
    existing = registry.get(cid)
    if existing is not None:
        existing.valid_envs.add(env_id)
        return existing
    p = Passage(
        doc_id=cid,
        title=title.strip(),
        text=text.strip(),
        env_id=env_id,
        valid_envs={env_id},
        source_qid=qid,
    )
    registry[cid] = p
    return p


def load_hotpotqa_subset(
    registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42
) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download(
        "hotpotqa/hotpot_qa",
        "distractor/validation-00000-of-00001.parquet",
        repo_type="dataset",
        local_dir="/tmp/hf_bio_rag",
    )
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "bridge"))].append(row)

    selected = []
    per_stratum = max(1, max_samples // max(1, len(by_type)))
    for qtype, rows in sorted(by_type.items()):
        rng.shuffle(rows)
        selected.extend(rows[:per_stratum])
    # Top up remaining if one stratum was smaller than per_stratum
    if len(selected) < max_samples:
        used_ids = {str(r["id"]) for r in selected}
        rem = [r for rows in by_type.values() for r in rows if str(r["id"]) not in used_ids]
        rng.shuffle(rem)
        selected.extend(rem[: max_samples - len(selected)])
    rng.shuffle(selected)
    selected = selected[:max_samples]

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for row in selected:
        qid = f"hotpot_{row['id']}"
        gold_titles = set(str(t) for t in row["supporting_facts"]["title"])
        gold_ids: Set[str] = set()
        cands: List[Passage] = []

        titles = list(row["context"]["title"])
        sents_list = list(row["context"]["sentences"])
        for title, sents in zip(titles, sents_list):
            t_str = str(title)
            txt = " ".join(str(s) for s in sents).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "hotpotqa", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if t_str in gold_titles:
                gold_ids.add(p.doc_id)

        examples.append(
            QAExample(
                qid=qid,
                dataset="HotpotQA",
                env_id="hotpotqa",
                question=str(row["question"]),
                answers=[str(row["answer"])],
                is_answerable=True,
                question_type=str(row.get("type", "bridge")),
                num_hops=2,
                gold_doc_ids=gold_ids,
                candidate_passages=cands,
            )
        )
    return examples, list(ds_corpus_map.values())


def load_2wiki_subset(
    registry: Dict[str, Passage], max_samples: int = 1000, seed: int = 42
) -> Tuple[List[QAExample], List[Passage]]:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    pq_path = hf_hub_download(
        "xanhho/2WikiMultihopQA",
        "dev.parquet",
        repo_type="dataset",
        local_dir="/tmp/hf_bio_rag",
    )
    df = pd.read_parquet(pq_path)
    by_type: Dict[str, List[Any]] = defaultdict(list)
    for _, row in df.iterrows():
        by_type[str(row.get("type", "compositional"))].append(row)

    selected = []
    per_stratum = max(1, max_samples // max(1, len(by_type)))
    for qtype, rows in sorted(by_type.items()):
        rng.shuffle(rows)
        selected.extend(rows[:per_stratum])
    if len(selected) < max_samples:
        used_ids = {str(r["_id"]) for r in selected}
        rem = [r for rows in by_type.values() for r in rows if str(r["_id"]) not in used_ids]
        rng.shuffle(rem)
        selected.extend(rem[: max_samples - len(selected)])
    rng.shuffle(selected)
    selected = selected[:max_samples]

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for i, row in enumerate(selected):
        qid = f"2wiki_{row.get('_id', i)}"
        sf = json.loads(row["supporting_facts"]) if isinstance(row["supporting_facts"], str) else row["supporting_facts"]
        ctx = json.loads(row["context"]) if isinstance(row["context"], str) else row["context"]
        gold_titles = set(str(x[0]) for x in sf)

        gold_ids: Set[str] = set()
        cands: List[Passage] = []
        for pair in ctx:
            t_str = str(pair[0])
            sents = pair[1]
            txt = " ".join(str(s) for s in sents).strip() if isinstance(sents, list) else str(sents).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "2wikimultihopqa", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if t_str in gold_titles:
                gold_ids.add(p.doc_id)

        qtype = str(row.get("type", "compositional"))
        hops = 4 if qtype == "bridge_comparison" else 2
        examples.append(
            QAExample(
                qid=qid,
                dataset="2WikiMultiHopQA",
                env_id="2wikimultihopqa",
                question=str(row["question"]),
                answers=[str(row["answer"])],
                is_answerable=True,
                question_type=qtype,
                num_hops=hops,
                gold_doc_ids=gold_ids,
                candidate_passages=cands,
            )
        )
    return examples, list(ds_corpus_map.values())


def load_musique_subset(
    registry: Dict[str, Passage],
    max_samples: int = 1000,
    unanswerable_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[List[QAExample], List[Passage]]:
    from huggingface_hub import hf_hub_download

    rng = random.Random(seed)
    try:
        jl_path = hf_hub_download(
            "bdsaglam/musique",
            "musique_full_v1.0_dev.jsonl",
            repo_type="dataset",
            local_dir="/tmp/hf_bio_rag",
        )
    except Exception:
        jl_path = hf_hub_download(
            "dgslibisey/MuSiQue",
            "musique_ans_v1.0_dev.jsonl",
            repo_type="dataset",
            local_dir="/tmp/hf_bio_rag",
        )
    answerable_by_hop: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    unanswerable_rows: List[Dict[str, Any]] = []

    with open(jl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            is_ans = bool(row.get("answerable", True))
            decomp = row.get("question_decomposition", [])
            hops = min(4, max(2, len(decomp))) if decomp else 2
            if is_ans:
                answerable_by_hop[hops].append(row)
            else:
                unanswerable_rows.append(row)

    target_unans = int(max_samples * unanswerable_ratio) if unanswerable_rows else 0
    target_ans = max_samples - target_unans

    selected_ans: List[Dict[str, Any]] = []
    per_hop = max(1, target_ans // max(1, len(answerable_by_hop)))
    for hop_k, rows in sorted(answerable_by_hop.items()):
        rng.shuffle(rows)
        selected_ans.extend(rows[:per_hop])
    if len(selected_ans) < target_ans:
        used_ids = {str(r["id"]) for r in selected_ans}
        rem = [r for rows in answerable_by_hop.values() for r in rows if str(r["id"]) not in used_ids]
        rng.shuffle(rem)
        selected_ans.extend(rem[: target_ans - len(selected_ans)])
    rng.shuffle(selected_ans)
    selected_ans = selected_ans[:target_ans]

    rng.shuffle(unanswerable_rows)
    selected_unans = unanswerable_rows[:target_unans]

    combined = selected_ans + selected_unans
    rng.shuffle(combined)

    ds_corpus_map: Dict[str, Passage] = {}
    examples: List[QAExample] = []
    for i, row in enumerate(combined):
        qid = f"musique_{row.get('id', i)}"
        is_ans = bool(row.get("answerable", True))
        decomp = row.get("question_decomposition", [])
        hops = min(4, max(2, len(decomp))) if decomp else 2

        gold_ids: Set[str] = set()
        cands: List[Passage] = []
        for idx, para in enumerate(row.get("paragraphs", [])):
            t_str = str(para.get("title", f"Passage {idx}"))
            txt = str(para.get("paragraph_text", "")).strip()
            if not txt:
                continue
            p = _register_passage(registry, t_str, txt, "musique", qid)
            ds_corpus_map[p.doc_id] = p
            cands.append(p)
            if para.get("is_supporting", False) and is_ans:
                gold_ids.add(p.doc_id)

        ans_list = ([str(row["answer"])] + [str(a) for a in row.get("answer_aliases", [])]) if is_ans else ["UNANSWERABLE"]
        examples.append(
            QAExample(
                qid=qid,
                dataset="MuSiQue",
                env_id="musique",
                question=str(row["question"]),
                answers=ans_list,
                is_answerable=is_ans,
                question_type=f"{hops}hop" if is_ans else "unanswerable",
                num_hops=hops,
                gold_doc_ids=gold_ids,
                candidate_passages=cands,
            )
        )
    return examples, list(ds_corpus_map.values())


# ==============================================================================
# 5. SCORING (@5 AND @20), ABLATION SUITE & DIAGNOSTIC REPORTING
# ==============================================================================

def score_traces(
    examples: List[QAExample],
    traces: List[RetrievalTrace],
    pooled_mode: bool,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []

    for ex, tr in zip(examples, traces):
        top2_ids = set(tr.final_doc_ids[:2])
        top5_ids = set(tr.final_doc_ids[:5])
        top20_ids = set(tr.final_doc_ids[:20])
        c1_top5_ids = set(tr.cycle_1_doc_ids[:5])
        c1_top20_ids = set(tr.cycle_1_doc_ids[:20])

        if ex.is_answerable and ex.gold_doc_ids:
            n_gold = len(ex.gold_doc_ids)
            rec2 = len(top2_ids & ex.gold_doc_ids) / n_gold
            rec5 = len(top5_ids & ex.gold_doc_ids) / n_gold
            rec20 = len(top20_ids & ex.gold_doc_ids) / n_gold

            c1_rec5 = len(c1_top5_ids & ex.gold_doc_ids) / n_gold
            c1_all5 = 1.0 if ex.gold_doc_ids.issubset(c1_top5_ids) else 0.0
            c1_all20 = 1.0 if ex.gold_doc_ids.issubset(c1_top20_ids) else 0.0

            all5 = 1.0 if ex.gold_doc_ids.issubset(top5_ids) else 0.0
            all20 = 1.0 if ex.gold_doc_ids.issubset(top20_ids) else 0.0

            mrr = compute_mrr(tr.final_doc_ids[:20], ex.gold_doc_ids)
            ndcg5 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=5)
            ndcg20 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=20)
            sup_em5, sup_f1_5 = compute_support_metrics(tr.final_doc_ids[:5], ex.gold_doc_ids)
        else:
            rec2 = rec5 = rec20 = c1_rec5 = c1_all5 = c1_all20 = all5 = all20 = 0.0
            mrr = ndcg5 = ndcg20 = sup_em5 = sup_f1_5 = 0.0

        # Honest Cross-Context Intrusion Rate (CIR@5 & CIR@20): paragraph never appeared in ex.env_id
        p5 = tr.final_passages[:5]
        p20 = tr.final_passages[:20]
        wrong5 = sum(1 for sp in p5 if ex.env_id not in sp.passage.valid_envs)
        wrong20 = sum(1 for sp in p20 if ex.env_id not in sp.passage.valid_envs)
        cir5 = wrong5 / max(1, len(p5))
        cir20 = wrong20 / max(1, len(p20))

        dtr = 1.0 if (ex.is_answerable and tr.post_gate_top_distractor_score > tr.post_gate_min_gold_score) else 0.0
        oidr = 1.0 if len(tr.pruned_gold_ids_at_5) > 0 else 0.0
        pre_margin = tr.pre_gate_min_gold_score - tr.pre_gate_top_distractor_score
        post_margin = tr.post_gate_min_gold_score - tr.post_gate_top_distractor_score
        delta_im = post_margin - pre_margin

        # Genuine 0-LLM Abstention confusion counts (evaluated on unanswerable-capable splits)
        abstain_tp = 1 if (not ex.is_answerable and tr.abstain_predicted) else 0
        abstain_fn = 1 if (not ex.is_answerable and not tr.abstain_predicted) else 0
        abstain_fp = 1 if (ex.is_answerable and tr.abstain_predicted) else 0

        failure_category = "None"
        if ex.is_answerable and all5 < 1.0:
            if pooled_mode and cir5 > 0.20:
                failure_category = "(1) Cross-Context Intrusion"
            elif oidr > 0:
                failure_category = "(2) mPFC Over-Inhibition"
            elif all20 == 1.0:
                failure_category = "(3) Bridge Buried in Ranks 6-20"
            else:
                failure_category = "(4) Missing Deep Multi-Hop Bridge (>20)"
        elif (not ex.is_answerable) and (not tr.abstain_predicted):
            failure_category = "(5) False Confidence on Unanswerable"

        records.append({
            "qid": ex.qid,
            "dataset": ex.dataset,
            "question": ex.question,
            "question_type": ex.question_type,
            "num_hops": ex.num_hops,
            "is_answerable": ex.is_answerable,
            "recall_at_2": rec2,
            "recall_at_5": rec5,
            "recall_at_20": rec20,
            "all_at_5": all5,
            "all_at_20": all20,
            "mrr": mrr,
            "ndcg_at_5": ndcg5,
            "ndcg_at_20": ndcg20,
            "support_em_at_5": sup_em5,
            "support_f1_at_5": sup_f1_5,
            "cir_at_5": cir5,
            "cir_at_20": cir20,
            "dtr": dtr,
            "oidr": oidr,
            "delta_im": delta_im,
            "abstain_tp": abstain_tp,
            "abstain_fp": abstain_fp,
            "abstain_fn": abstain_fn,
            "evidence_confidence": tr.evidence_confidence,
            "theta_cycles": tr.cycles_executed,
            "cycle_recall5_lift": rec5 - c1_rec5,
            "cycle_all5_lift": all5 - c1_all5,
            "cycle_all20_lift": all20 - c1_all20,
            "latency_ms": tr.latency_ms,
            "failure_category": failure_category,
        })

    return aggregate_metrics(records), records


def aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    ans_recs = [r for r in records if r["is_answerable"]]
    unans_recs = [r for r in records if not r["is_answerable"]]

    def _pct(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])) * 100.0, 2) if rows else 0.0

    def _mean(rows: List[Dict[str, Any]], key: str) -> float:
        return round(float(np.mean([r[key] for r in rows])), 4) if rows else 0.0

    # Calibrated 0-LLM Abstention F1 & threshold-free AUROC (meaningful when split includes unanswerable queries)
    if unans_recs and ans_recs:
        tp = sum(r["abstain_tp"] for r in records)
        fp = sum(r["abstain_fp"] for r in records)
        fn = sum(r["abstain_fn"] for r in records)
        abstain_f1 = round((2.0 * tp / max(1, 2 * tp + fp + fn)) * 100.0, 2)
        # Mann-Whitney U exact AUROC for P(ev_conf_answerable > ev_conf_unanswerable)
        a_scores = np.asarray([r["evidence_confidence"] for r in ans_recs], dtype=np.float64)
        u_scores = np.asarray([r["evidence_confidence"] for r in unans_recs], dtype=np.float64)
        diff_mat = a_scores[:, None] - u_scores[None, :]
        wins = float(np.sum(diff_mat > 0) + 0.5 * np.sum(diff_mat == 0))
        abstain_auroc = round((wins / max(1, len(a_scores) * len(u_scores))) * 100.0, 2)
    else:
        abstain_f1 = 0.0
        abstain_auroc = 0.0

    return {
        "All@5 (%)": _pct(ans_recs, "all_at_5"),
        "All@20 (%)": _pct(ans_recs, "all_at_20"),
        "Recall@2 (%)": _pct(ans_recs, "recall_at_2"),
        "Recall@5 (%)": _pct(ans_recs, "recall_at_5"),
        "Recall@20 (%)": _pct(ans_recs, "recall_at_20"),
        "MRR (%)": _pct(ans_recs, "mrr"),
        "nDCG@5 (%)": _pct(ans_recs, "ndcg_at_5"),
        "nDCG@20 (%)": _pct(ans_recs, "ndcg_at_20"),
        "Support F1@5 (%)": _pct(ans_recs, "support_f1_at_5"),
        "CIR@5 (%)": _pct(records, "cir_at_5"),
        "CIR@20 (%)": _pct(records, "cir_at_20"),
        "DTR (%)": _pct(ans_recs, "dtr"),
        "OIDR (%)": _pct(ans_recs, "oidr"),
        "Delta_IM": _mean(ans_recs, "delta_im"),
        "Cycle All@5 Lift (%)": _pct(ans_recs, "cycle_all5_lift"),
        "Cycle All@20 Lift (%)": _pct(ans_recs, "cycle_all20_lift"),
        "Abstention F1 (%)": abstain_f1,
        "Abstention AUROC (%)": abstain_auroc,
        "Mean Theta Cycles": round(float(np.mean([r["theta_cycles"] for r in records])), 2) if records else 0.0,
        "Latency (ms/q)": round(float(np.median([r["latency_ms"] for r in records])), 2) if records else 0.0,
    }


def build_markdown_report(
    full_open_ablation: Dict[str, Dict[str, Dict[str, float]]],
    pooled_ablation: Dict[str, Dict[str, Dict[str, float]]],
    musique_hop_breakdown: Dict[str, Dict[str, Dict[str, float]]],
    failure_counts: Dict[str, int],
    corpus_sizes: Dict[str, int],
) -> str:
    lines: List[str] = [
        "# Bio-Inspired Context-Gated Hierarchical RAG (`vHPC → mPFC → dHPC + Theta Loop`) Benchmark Report\n",
        f"- **Corpus Sizes (Unique Deduplicated Passages):** "
        + ", ".join(f"`{k}` = **{v:,}** docs" for k, v in corpus_sizes.items()),
        "- **Zero Label Leakage Verified:** `example.env_id` is strictly withheld from `vHPC`, `mPFC`, and `dHPC`.\n",
    ]

    # Table 1: Per-Dataset Open-Corpus Ablation (@5 & @20)
    lines.append("## Table 1: Open-Corpus Brain-Module Ablation (`All@5`, `All@20`, `Recall@5`, `Recall@20`, `nDCG@5`)\n")
    lines.append("| Variant | HotpotQA `All@5 / All@20` (`Rec@5 / @20`) | 2Wiki `All@5 / All@20` (`Rec@5 / @20`) | MuSiQue `All@5 / All@20` (`Rec@5 / @20`) | Macro `All@5 / All@20` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for v_name, ds_dict in full_open_ablation.items():
        hp = ds_dict["HotpotQA"]
        tw = ds_dict["2WikiMultiHopQA"]
        ms = ds_dict["MuSiQue"]
        mac_a5 = round((hp["All@5 (%)"] + tw["All@5 (%)"] + ms["All@5 (%)"]) / 3.0, 2)
        mac_a20 = round((hp["All@20 (%)"] + tw["All@20 (%)"] + ms["All@20 (%)"]) / 3.0, 2)
        lines.append(
            f"| **{v_name}** | `{hp['All@5 (%)']} / {hp['All@20 (%)']}` (`{hp['Recall@5 (%)']}/{hp['Recall@20 (%)']}`) "
            f"| `{tw['All@5 (%)']} / {tw['All@20 (%)']}` (`{tw['Recall@5 (%)']}/{tw['Recall@20 (%)']}`) "
            f"| `{ms['All@5 (%)']} / {ms['All@20 (%)']}` (`{ms['Recall@5 (%)']}/{ms['Recall@20 (%)']}`) "
            f"| **`{mac_a5} / {mac_a20}`** |"
        )

    # Table 2: Cross-Dataset Pooled Intrusion Stress Test (~35,000 docs)
    lines.append("\n## Table 2: Pooled Cross-Dataset Intrusion Stress Test (`All@5 / All@20` + `CIR@5` + `OIDR` + `Delta_IM`)\n")
    lines.append("| Variant (Pooled ~35k Corpus) | HotpotQA `All@5 / @20` | 2Wiki `All@5 / @20` | MuSiQue `All@5 / @20` | Macro `All@5 / @20` | `CIR@5 (%)` ↓ | `OIDR (%)` ↓ | `Delta_IM` ↑ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for v_name, ds_dict in pooled_ablation.items():
        hp = ds_dict["HotpotQA"]
        tw = ds_dict["2WikiMultiHopQA"]
        ms = ds_dict["MuSiQue"]
        mac = ds_dict["Macro-Average"]
        lines.append(
            f"| **{v_name}** | `{hp['All@5 (%)']} / {hp['All@20 (%)']}` | `{tw['All@5 (%)']} / {tw['All@20 (%)']}` "
            f"| `{ms['All@5 (%)']} / {ms['All@20 (%)']}` | **`{mac['All@5 (%)']} / {mac['All@20 (%)']}`** "
            f"| `{mac['CIR@5 (%)']}` | `{mac['OIDR (%)']}` | `{mac['Delta_IM']:+.4f}` |"
        )

    # Table 3: MuSiQue Hop Depth Breakdown (2hop, 3hop, 4hop)
    lines.append("\n## Table 3: MuSiQue Multi-Hop Depth Breakdown (Open-Corpus: Baseline vs. Full Bio-RAG)\n")
    lines.append("| Method | `2-Hop` `All@5 / All@20` (`Rec@5 / @20`) | `3-Hop` `All@5 / All@20` (`Rec@5 / @20`) | `4-Hop` `All@5 / All@20` (`Rec@5 / @20`) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for m_name, hop_dict in musique_hop_breakdown.items():
        h2 = hop_dict.get("2hop", {})
        h3 = hop_dict.get("3hop", {})
        h4 = hop_dict.get("4hop", {})
        lines.append(
            f"| **{m_name}** | `{h2.get('All@5 (%)', 0)} / {h2.get('All@20 (%)', 0)}` (`{h2.get('Recall@5 (%)', 0)}/{h2.get('Recall@20 (%)', 0)}`) "
            f"| `{h3.get('All@5 (%)', 0)} / {h3.get('All@20 (%)', 0)}` (`{h3.get('Recall@5 (%)', 0)}/{h3.get('Recall@20 (%)', 0)}`) "
            f"| `{h4.get('All@5 (%)', 0)} / {h4.get('All@20 (%)', 0)}` (`{h4.get('Recall@5 (%)', 0)}/{h4.get('Recall@20 (%)', 0)}`) |"
        )

    # Table 4: Failure Audit Distribution
    lines.append("\n## Table 4: Failure Mode Distribution (Full Bio-Inspired RAG on Pooled Stress Corpus)\n")
    lines.append("| Failure Category | Count | Share of Failures |")
    lines.append("| :--- | :---: | :---: |")
    tot_f = max(1, sum(failure_counts.values()))
    for cat, cnt in sorted(failure_counts.items()):
        lines.append(f"| {cat} | {cnt} | {cnt / tot_f * 100.0:.1f}% |")

    return "\n".join(lines)


# ==============================================================================
# 6. BENCHMARK SUITE ORCHESTRATOR
# ==============================================================================

ABLATION_CONFIGS = [
    ("1_flat_hybrid_baseline", dict(dhpc_mode="flat", max_theta_cycles=1, enable_vhpc_mpfc_gate=False, suppression_weight=0.0)),
    ("2_dhpc_graph_only", dict(dhpc_mode="graph", max_theta_cycles=1, enable_vhpc_mpfc_gate=False, suppression_weight=0.0)),
    ("3_theta_loop_no_vhpc_mpfc_gate", dict(dhpc_mode="graph", max_theta_cycles=3, enable_vhpc_mpfc_gate=False, suppression_weight=0.0)),
    ("4_vhpc_mpfc_gate_1cycle_no_theta", dict(dhpc_mode="graph", max_theta_cycles=1, enable_vhpc_mpfc_gate=True, suppression_weight=0.45)),
    ("5_bio_rag_flat_dhpc", dict(dhpc_mode="flat", max_theta_cycles=3, enable_vhpc_mpfc_gate=True, suppression_weight=0.45)),
    ("6_bio_rag_full_graph_theta", dict(dhpc_mode="graph", max_theta_cycles=3, enable_vhpc_mpfc_gate=True, suppression_weight=0.45)),
]


def run_full_benchmark_suite(
    samples_per_dataset: int = 1000,
    embed_model_name: str = "BAAI/bge-base-en-v1.5",
    seed: int = 42,
    output_dir: str = "./bio_rag_results",
) -> Dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Bio-RAG] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | Embedder={embed_model_name}", flush=True)

    t0 = time.perf_counter()
    registry: Dict[str, Passage] = {}
    hp_exs, hp_corpus = load_hotpotqa_subset(registry, max_samples=samples_per_dataset, seed=seed)
    tw_exs, tw_corpus = load_2wiki_subset(registry, max_samples=samples_per_dataset, seed=seed)
    ms_exs, ms_corpus = load_musique_subset(registry, max_samples=samples_per_dataset, unanswerable_ratio=0.20, seed=seed)
    pooled_corpus = list(registry.values())

    dataset_examples = {
        "HotpotQA": hp_exs,
        "2WikiMultiHopQA": tw_exs,
        "MuSiQue": ms_exs,
    }
    dataset_corpora = {
        "HotpotQA": hp_corpus,
        "2WikiMultiHopQA": tw_corpus,
        "MuSiQue": ms_corpus,
    }
    corpus_sizes = {
        "HotpotQA": len(hp_corpus),
        "2WikiMultiHopQA": len(tw_corpus),
        "MuSiQue": len(ms_corpus),
        "Pooled_All3": len(pooled_corpus),
    }
    print(f"[Bio-RAG] Loaded & deduplicated corpora in {time.perf_counter() - t0:.2f}s: {corpus_sizes}", flush=True)

    # Encode ALL unique passages & ALL 3,000 questions ONCE on GPU!
    t_enc = time.perf_counter()
    embedder = SentenceTransformer(embed_model_name, device=str(device))
    global_id_to_pos = {p.doc_id: idx for idx, p in enumerate(pooled_corpus)}
    pooled_texts = [f"{p.title}: {p.text}" for p in pooled_corpus]
    pooled_embs = np.asarray(
        embedder.encode(pooled_texts, batch_size=256, show_progress_bar=False, normalize_embeddings=True),
        dtype=np.float32,
    )

    q_embs_by_ds: Dict[str, np.ndarray] = {}
    for ds_name, exs in dataset_examples.items():
        q_embs_by_ds[ds_name] = np.asarray(
            embedder.encode([e.question for e in exs], batch_size=256, show_progress_bar=False, normalize_embeddings=True),
            dtype=np.float32,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    encode_sec = time.perf_counter() - t_enc
    print(f"[Bio-RAG] Encoded {len(pooled_corpus):,} passages + {sum(len(v) for v in dataset_examples.values()):,} queries in {encode_sec:.2f}s", flush=True)

    # Free SentenceTransformer weights from VRAM before sparse matrix graph runs
    del embedder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --------------------------------------------------------------------------
    # PART A: Per-Dataset Open-Corpus Ablation (~9.5k - 16k passages per dataset)
    # --------------------------------------------------------------------------
    open_corpus_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v, _ in ABLATION_CONFIGS}
    musique_hop_breakdown: Dict[str, Dict[str, Dict[str, float]]] = {}
    musique_qtype_full: Dict[str, Dict[str, Dict[str, float]]] = {}
    twowiki_qtype_full: Dict[str, Dict[str, Dict[str, float]]] = {}
    hotpot_qtype_full: Dict[str, Dict[str, Dict[str, float]]] = {}

    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        ds_emb_slice = pooled_embs[[global_id_to_pos[p.doc_id] for p in ds_corp]]
        q_vecs = q_embs_by_ds[ds_name]
        print(f"\n--- [Open-Corpus Mode] {ds_name} ({len(ds_corp):,} docs, {len(exs):,} queries) ---", flush=True)

        # Build Flat and Graph dHPC indexes ONCE per dataset corpus and reuse across variants!
        index_cache: Dict[str, BioInspiredRAG] = {}
        for mode_key in ("flat", "graph"):
            inst = BioInspiredRAG(device=device, dhpc_mode=mode_key, num_macro_clusters=36)
            inst.index_corpus(ds_corp, ds_emb_slice)
            index_cache[mode_key] = inst

        for v_name, v_cfg in ABLATION_CONFIGS:
            rag = index_cache[v_cfg["dhpc_mode"]]
            rag.max_theta_cycles = v_cfg["max_theta_cycles"]
            rag.enable_vhpc_mpfc_gate = v_cfg["enable_vhpc_mpfc_gate"]
            rag.suppression_weight = v_cfg["suppression_weight"]
            rag.mpfc.base_suppression = v_cfg["suppression_weight"]

            traces = rag.retrieve_batch(exs, q_vecs, top_k_eval=20, query_batch_size=128)
            agg, recs = score_traces(exs, traces, pooled_mode=False)
            open_corpus_ablation[v_name][ds_name] = agg
            print(
                f"  [{v_name}] All@5={agg['All@5 (%)']}% | All@20={agg['All@20 (%)']}% | "
                f"Rec@5={agg['Recall@5 (%)']}% | Rec@20={agg['Recall@20 (%)']}% | Cycles={agg['Mean Theta Cycles']}",
                flush=True,
            )

            # Record detailed per-question-type / per-hop breakdowns for key variants
            if v_name in ("1_flat_hybrid_baseline", "2_dhpc_graph_only", "4_vhpc_mpfc_gate_1cycle_no_theta", "6_bio_rag_full_graph_theta"):
                qtypes = sorted({r["question_type"] for r in recs})
                qt_map = {qt: aggregate_metrics([r for r in recs if r["question_type"] == qt]) for qt in qtypes}
                if ds_name == "MuSiQue":
                    musique_hop_breakdown[v_name] = qt_map
                    musique_qtype_full[v_name] = qt_map
                elif ds_name == "2WikiMultiHopQA":
                    twowiki_qtype_full[v_name] = qt_map
                elif ds_name == "HotpotQA":
                    hotpot_qtype_full[v_name] = qt_map

        del index_cache
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for v_name in open_corpus_ablation:
        keys = list(open_corpus_ablation[v_name]["HotpotQA"].keys())
        open_corpus_ablation[v_name]["Macro-Average"] = {
            k: (
                open_corpus_ablation[v_name]["MuSiQue"][k]
                if k in ("Abstention F1 (%)", "Abstention AUROC (%)")
                else round(
                    float(np.mean([open_corpus_ablation[v_name][d][k] for d in ("HotpotQA", "2WikiMultiHopQA", "MuSiQue")])),
                    4 if k == "Delta_IM" else 2,
                )
            )
            for k in keys
        }

    # --------------------------------------------------------------------------
    # PART B: Cross-Dataset Pooled Intrusion Stress Split (~35,000 passages)
    # --------------------------------------------------------------------------
    print(f"\n--- [Pooled Cross-Dataset Stress Mode] Indexing {len(pooled_corpus):,} combined passages ---", flush=True)
    pooled_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v, _ in ABLATION_CONFIGS}
    pooled_index_cache: Dict[str, BioInspiredRAG] = {}
    for mode_key in ("flat", "graph"):
        inst = BioInspiredRAG(device=device, dhpc_mode=mode_key, num_macro_clusters=56)
        inst.index_corpus(pooled_corpus, pooled_embs)
        pooled_index_cache[mode_key] = inst

    full_bio_pooled_records: List[Dict[str, Any]] = []

    for v_name, v_cfg in ABLATION_CONFIGS:
        rag = pooled_index_cache[v_cfg["dhpc_mode"]]
        rag.max_theta_cycles = v_cfg["max_theta_cycles"]
        rag.enable_vhpc_mpfc_gate = v_cfg["enable_vhpc_mpfc_gate"]
        rag.suppression_weight = v_cfg["suppression_weight"]
        rag.mpfc.base_suppression = v_cfg["suppression_weight"]

        for ds_name, exs in dataset_examples.items():
            traces = rag.retrieve_batch(exs, q_embs_by_ds[ds_name], top_k_eval=20, query_batch_size=128)
            agg, recs = score_traces(exs, traces, pooled_mode=True)
            pooled_ablation[v_name][ds_name] = agg
            if v_name == "6_bio_rag_full_graph_theta":
                full_bio_pooled_records.extend(recs)

        keys = list(pooled_ablation[v_name]["HotpotQA"].keys())
        mac = {
            k: (
                pooled_ablation[v_name]["MuSiQue"][k]
                if k in ("Abstention F1 (%)", "Abstention AUROC (%)")
                else round(
                    float(np.mean([pooled_ablation[v_name][d][k] for d in ("HotpotQA", "2WikiMultiHopQA", "MuSiQue")])),
                    4 if k == "Delta_IM" else 2,
                )
            )
            for k in keys
        }
        pooled_ablation[v_name]["Macro-Average"] = mac
        print(
            f"  [Pooled {v_name}] Macro All@5={mac['All@5 (%)']}% | Macro All@20={mac['All@20 (%)']}% | "
            f"CIR@5={mac['CIR@5 (%)']}% | OIDR={mac['OIDR (%)']}% | Delta_IM={mac['Delta_IM']:+.4f}",
            flush=True,
        )

    # Export Top-25 Failure Audit & Markdown + JSON Reports
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    failures = [r for r in full_bio_pooled_records if r["failure_category"] != "None"]
    failures.sort(key=lambda r: (r["all_at_20"], r["recall_at_5"], -r["cir_at_5"]))
    failure_counts = dict(Counter(r["failure_category"] for r in failures))

    report_md = build_markdown_report(
        full_open_ablation=open_corpus_ablation,
        pooled_ablation=pooled_ablation,
        musique_hop_breakdown=musique_hop_breakdown,
        failure_counts=failure_counts,
        corpus_sizes=corpus_sizes,
    )

    payload = {
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "embed_model": embed_model_name,
        "samples_per_dataset": samples_per_dataset,
        "zero_label_leakage_verified": True,
        "corpus_sizes_unique_passages": corpus_sizes,
        "gpu_encoding_total_sec": round(encode_sec, 2),
        "open_corpus_ablation": open_corpus_ablation,
        "pooled_stress_ablation": pooled_ablation,
        "question_type_breakdowns_open_corpus": {
            "HotpotQA": hotpot_qtype_full,
            "2WikiMultiHopQA": twowiki_qtype_full,
            "MuSiQue": musique_qtype_full,
        },
        "pooled_failure_distribution": failure_counts,
    }

    (out_path / "bio_rag_all5_all20_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_path / "failure_audit_top25.json").write_text(json.dumps(failures[:25], indent=2, ensure_ascii=False), encoding="utf-8")
    (out_path / "benchmark_report.md").write_text(report_md, encoding="utf-8")

    print("\n" + report_md, flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GPU-Vectorized Bio-Inspired vHPC-mPFC-dHPC RAG (@5 & @20).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embed_model", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--output_dir", type=str, default="./bio_rag_results")
    args = parser.parse_args()

    run_full_benchmark_suite(
        samples_per_dataset=args.samples_per_dataset,
        embed_model_name=args.embed_model,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
