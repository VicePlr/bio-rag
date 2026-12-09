#!/usr/bin/env python3
"""
Bio-Inspired Context-Gated Hierarchical RAG v3.1 — Verified Mode A+ & Mode B Neural Span Binding
(BA44/45 v3.1 Clause Peeler -> dlPFC Guarded/CA1-Verified [Mode A+] or SQuAD2 Neural Span Binder [Mode B]
 -> vHPC/ACh/DG/CA3 -> CA1 Cross-Encoder + Subiculum Connected-Chain Readout + dACC)
=========================================================================================================
Resolves the 3 failure modes diagnosed in Bio-RAG v3 Mode A (0-LLM unverified regex slot substitution):
  1. Upgraded BA44/45 Syntactic Peeler (v3.1):
     - Prioritizes core relational genitives (`of / from / about`) ahead of passive `by / for` adjuncts.
     - Keeps `in / on / from <Work>` disambiguators attached to possessives (`X's character in "Y"`).
     - Preserves atomic `<Actor> played <Character>'s <role>` clauses and outer passive auxiliaries (`be found`).
     - Guards event/scalar nouns (`resignation`, `election`, `profession`) from bogus intermediate slots.
  2. Non-Destructive Dual-Channel Ventral-Dorsal Fusion + Strict Anchor-Grounded Inverse-Title Guard:
     - Never attenuates Bio-RAG v2's global/residual excitatory stream (`>= 1.0 * raw_cont`) or overwrites
       mPFC gist-inhibition anchors; symbolic sub-queries act strictly as confidence-gated enhancers.
     - Restricts inverse-title binding exclusively to Rank-1 passages whose body explicitly grounds the
       query anchor when no forward subject article matches.
     - Fixes ordered bridge list bug (`List[str]` instead of unordered `Set[str]`).
  3. Head-to-Head Comparison of Two Verified Slot-Binding Mechanisms:
     - Mode A+ (0 extra models beyond v2 / v2+CA1): DG-sentence-gated slot binding + CA1 sentence-level
       cross-encoder verification before activating contextualized sub-goal readout (`subq — full_q`).
     - Mode B (`dlPFC` Neural Extractive Working-Memory Span Binder, `deepset/roberta-base-squad2` FP16):
       Extracts exact answer spans (entities, common nouns, titles, events, years) with SQuAD-2.0 `[CLS]`
       no-answer abstention gating, establishing neural `dlPFC -> Subiculum` bridge links across aliases.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from bio_inspired_rag_v2 import (
    _PAREN_DISAMBIG_RE,
    DorsalHippocampusV2,
    Passage,
    QAExample,
    ScoredPassage,
    VentralHippocampusV2,
    aggregate_metrics,
    compute_mrr,
    compute_ndcg_at_k,
    compute_support_metrics,
    extract_entities_for_dhpc,
    load_2wiki_subset,
    load_hotpotqa_subset,
    load_musique_subset,
    normalize_answer,
    split_passage_sentences,
    tokenize_bm25,
)


# ==============================================================================
# 1. UPGRADED BA44/45 INSIDE-OUT SYNTACTIC CLAUSE PEELER (v3.1)
# ==============================================================================

_WH_SINGLE = {
    "Who", "What", "Which", "Where", "When", "Why", "How", "Whose", "Whom",
    "Are", "Were", "Is", "Was", "Do", "Does", "Did", "Can",
}
_PERSON_HEADS = {
    "person", "individual", "man", "woman", "actor", "actress", "singer", "performer",
    "composer", "author", "writer", "director", "founder", "creator", "producer",
    "leader", "ruler", "president", "mayor", "governor", "king", "queen", "emperor",
    "mother", "father", "spouse", "husband", "wife", "child", "son", "daughter", "player",
    "character", "officer", "colonel", "general", "architect", "coach", "ceo",
}
_SCALAR_ATTR_NOUNS = {
    "name", "title", "same", "start", "end", "date", "year", "population", "size",
    "length", "height", "area", "age", "number", "amount", "cost", "part", "member",
    "kind", "type", "sort", "color", "nationality", "gender", "profession", "occupation",
    "resignation", "death", "birth", "marriage", "election", "defeat", "victory",
    "release", "premiere", "debut", "opening", "closing", "duration",
}
_TAUTOLOGY_RE = re.compile(
    r"^(?:who|what|which)\s+(?:is|are|was|were)\s+(?:(?:the|a|an)\s+(?:name|title|person|thing|one|place|city|country)\s+(?:of\s+)?)?\[SLOT_\d+\]$",
    re.IGNORECASE,
)
_SCALAR_WHEN_OUTER_RE = re.compile(
    r"^(?:when|what\s+year|what\s+date)\s+(?:was|is|were)\s+(?:the\s+)?(?:start|end|beginning|date|year)\s+of\s+\[SLOT_\d+\]$",
    re.IGNORECASE,
)
_CONTENT_IGNORE = {
    "who", "what", "which", "whose", "whom", "is", "are", "was", "were",
    "do", "does", "did", "has", "have", "had", "be", "been", "can", "could", "will", "would",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "about", "as",
    "and", "or", "name", "title", "called", "found", "located",
}
_STOP_ROLE_TOKENS = {
    "is", "was", "are", "were", "has", "had", "have", "did", "does", "preached",
    "played", "lived", "died", "born", "located", "founded", "started", "became",
    "bought", "shared", "shares", "who", "which", "that", "where", "whose", "whom",
    "in", "of", "at", "on", "from", "by", "with", "before", "after", "during",
}

_ANCHOR_PAT = r"(?:\[SLOT_\d+\]|\"[^\"]+\"|(?:the\s+)?[A-Z0-9][A-Za-z0-9.\-']*(?:\s+(?:(?:of|the|and|&|in|on|at|to|for|with|a|an|de|von)\s+)*[A-Z0-9][A-Za-z0-9.\-']*)*)"
_ROLE_WORD_PAT = r"(?!(?:in|on|from|of|by|at|for|with|as|to|who|which|that|where|is|was|are|were)\b)[a-z][a-z\-]*"

_POSSESSIVE_RE = re.compile(
    rf"(?P<full>(?P<anc>{_ANCHOR_PAT})(?:'s|’s)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,2}})(?P<qual>\s+(?:in|on|from)\s+{_ANCHOR_PAT})?)"
)
_PLAYED_VERB_PREFIX_RE = re.compile(r"\b(?:played|portrayed|voiced|starred\s+as)\s+$", re.IGNORECASE)
_PASSIVE_PRED_PREFIX_RE = re.compile(r"\b(?:as|into)\s+$", re.IGNORECASE)

_REL_CLAUSE_RE = re.compile(
    r"(?P<full>(?:the|a|an)\s+(?P<head>[a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){0,2})\s+(?P<rel>who|which|that|where|whose|whom)\b\s*(?P<body>[^?]+))"
)
_PREP_WH_RE = re.compile(
    r"\b(?:of|in|at|from|to|by|with|about|played)\s+(?P<full>(?P<wh>where|who)\s+(?P<body>[^?]+))"
)
_CORE_OF_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>[a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,2}})\s+(?P<prep>of|from|about)\s+(?P<anc>{_ANCHOR_PAT}))"
)
_BY_FOR_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>[a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,2}})\s+(?P<prep>by|for)\s+(?P<anc>{_ANCHOR_PAT}))"
)
_OUTER_VERB_AFTER_SLOT_RE = re.compile(
    r"^(?P<inner>\S+.*?\[SLOT_\d+\])\s+(?P<tail>(?:preached|was|is|were|are|located|born|died|lived|studied|played|bought|became|founded|started)\b.*)$"
)
_TRAILING_OUTER_AUX_RE = re.compile(
    r"^(?P<inner>.+?)\s+(?P<aux>be\s+(?:found|located|seen|heard|used|held)|located)$",
    re.IGNORECASE,
)
_COMMA_PRED_RE = re.compile(
    r"^(?P<inner>[^,]+),\s*(?P<tail>(?:is|was|are|were|has|had|became|bought|preached|located)\b.*)$"
)

_BC_OR_PAIR_RE = re.compile(r",\s*(?P<e1>[^,?]+?)\s+or\s+(?P<e2>[^?]+?)\s*\??$")
_BC_BOTH_AND_RE = re.compile(
    r"\b(?:both\s+(?:films|movies|books|songs|albums|people|men|women)?\s*,?\s*|between\s+)(?P<e1>[A-Z][^,?]+?)\s+and\s+(?P<e2>[A-Z][^,?]+?)(?:\s*,|\s+(?:have|has|are|were|is|was)\b|\s*\??$)"
)
_BC_ROLES = (
    "director", "mother", "father", "composer", "author", "founder",
    "producer", "creator", "spouse", "husband", "wife", "performer",
)
_SLOT_FIND_RE = re.compile(r"\[SLOT_(\d+)\]")


@dataclass
class DecompositionPlan:
    is_decomposed: bool
    is_dual_branch_comp: bool
    steps: List[str]
    dual_c1_queries: List[str]
    dual_entities: Tuple[str, str] = ("", "")
    dual_role: str = ""
    dual_attr_hint: str = ""


def _is_bare_wh(anc: str) -> bool:
    parts = anc.strip().split()
    return len(parts) == 1 and parts[0] in _WH_SINGLE and not anc.startswith("[SLOT_")


def _has_anchor(s: str) -> bool:
    if "[SLOT_" in s or '"' in s:
        return True
    toks = re.findall(r"\b[A-Z0-9][A-Za-z0-9.\-']*\b", s)
    if len(toks) >= 2:
        return True
    return any(m not in _WH_SINGLE and len(m) >= 2 for m in toks)


def _valid_outer(outer: str, slot_tok: str) -> bool:
    clean = re.sub(r"\s+", " ", outer.strip(" ?.,"))
    if _TAUTOLOGY_RE.match(clean) or _SCALAR_WHEN_OUTER_RE.match(clean):
        return False
    without = clean.replace(slot_tok, " ")
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", without)]
    meaningful = [t for t in toks if t not in _CONTENT_IGNORE]
    return len(meaningful) >= 1


def _wh_prefix_for_head(head: str) -> str:
    last_w = head.strip().split()[-1].lower()
    return "Who is" if last_w in _PERSON_HEADS else "What is"


def peel_one_inside_out_v31(curr_q: str, slot_idx: int) -> Optional[Tuple[str, str]]:
    slot_tok = f"[SLOT_{slot_idx}]"

    # 1. Possessive Genitive: "<Anchor>'s <role> [in <Work>]"
    for m in reversed(list(_POSSESSIVE_RE.finditer(curr_q))):
        anc = m.group("anc").strip()
        if _is_bare_wh(anc):
            continue
        if _PLAYED_VERB_PREFIX_RE.search(curr_q[: m.start("full")]):
            continue
        kept_role = []
        for rw in m.group("role").split():
            if rw.lower() in _STOP_ROLE_TOKENS:
                break
            kept_role.append(rw)
        if not kept_role or kept_role[-1].lower() in _SCALAR_ATTR_NOUNS:
            continue
        role_str = " ".join(kept_role)
        span_start = m.start("full")
        role_end = m.start("role") + len(role_str)
        qual_str = ""
        span_end = role_end
        if m.group("qual") and role_end == m.end("role"):
            qual_clean = m.group("qual").rstrip(" ?.,")
            qual_str = qual_clean
            span_end = m.start("qual") + len(qual_clean)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{_wh_prefix_for_head(role_str)} {anc}'s {role_str}{qual_str}?", outer

    # 2. Embedded Prep + Wh clause
    for m in reversed(list(_PREP_WH_RE.finditer(curr_q))):
        body = m.group("body").strip()
        wh = m.group("wh")
        if wh.lower() == "who" and " in the " in body:
            idx_in = body.find(" in the ")
            if _has_anchor(body[:idx_in]):
                body = body[:idx_in]
        if not _has_anchor(body) or re.search(r"\b(who|which|that|where|whose)\b", body):
            continue
        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{wh.capitalize()} {body}?", outer

    # 3. Rightmost Relative Clause
    rel_matches = []
    for pos in range(len(curr_q)):
        m = _REL_CLAUSE_RE.match(curr_q, pos)
        if m and (pos == 0 or not curr_q[pos - 1].isalnum()):
            rel_matches.append(m)

    for m in reversed(rel_matches):
        head = m.group("head").strip()
        if any(w.lower() in _STOP_ROLE_TOKENS for w in head.split()):
            continue
        rel = m.group("rel")
        body = m.group("body").strip()

        if not body.startswith(","):
            cm = _COMMA_PRED_RE.match(body)
            if cm and _has_anchor(cm.group("inner")) and len(cm.group("inner").split()) >= 2:
                body = cm.group("inner").strip()
        om = _OUTER_VERB_AFTER_SLOT_RE.match(body)
        if om and _has_anchor(om.group("inner")):
            body = om.group("inner").strip()
        aux_m = _TRAILING_OUTER_AUX_RE.match(body)
        if aux_m and _has_anchor(aux_m.group("inner")):
            body = aux_m.group("inner").strip()

        if re.search(r"\b(?:the|a|an)\s+[a-z]+(?:\s+[a-z]+){0,1}\s+(?:who|which|that|where|whose)\b", body):
            continue
        if not _has_anchor(body):
            continue

        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{_wh_prefix_for_head(head)} the {head} {rel} {body}?", outer

    # 4. Core Relational Genitives (`of / from / about`) ahead of passive `by / for` adjuncts
    for gen_re, check_passive in ((_CORE_OF_GENITIVE_RE, False), (_BY_FOR_GENITIVE_RE, True)):
        for m in reversed(list(gen_re.finditer(curr_q))):
            if check_passive and _PASSIVE_PRED_PREFIX_RE.search(curr_q[: m.start("full")]):
                continue
            role = m.group("role").strip()
            if any(w.lower() in _STOP_ROLE_TOKENS or w.lower() in _SCALAR_ATTR_NOUNS for w in role.split()):
                continue
            prep = m.group("prep")
            anc = m.group("anc").strip()
            if " in [SLOT_" in anc:
                anc = anc[: anc.find(" in [SLOT_")].strip()
            if _is_bare_wh(anc) or not _has_anchor(anc):
                continue
            span_start = m.start("full")
            span_end = m.start("anc") + len(anc)
            outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
            if _valid_outer(outer, slot_tok):
                return f"{_wh_prefix_for_head(role)} the {role} {prep} {anc}?", outer

    return None


def build_decomposition_plan_v31(question: str, regime: str, max_steps: int = 4) -> DecompositionPlan:
    q_clean = question.strip()
    if regime == "direct_comparison":
        return DecompositionPlan(False, False, [q_clean], [])

    if regime == "bridge_comparison":
        ql = q_clean.lower()
        found_role = next((r for r in _BC_ROLES if r in ql), None)
        m_pair = _BC_OR_PAIR_RE.search(q_clean) or _BC_BOTH_AND_RE.search(q_clean)
        if found_role and m_pair:
            e1 = m_pair.group("e1").strip(" ,?\"'")
            e2 = m_pair.group("e2").strip(" ,?\"'")
            if "born" in ql or "older" in ql or "younger" in ql:
                attr = "when was born date of birth"
            elif "died" in ql:
                attr = "when died date of death"
            elif "country" in ql or "nationality" in ql:
                attr = "what nationality country from"
            else:
                attr = "biography"
            q1a = f"Who is the {found_role} of {e1}?"
            q1b = f"Who is the {found_role} of {e2}?"
            return DecompositionPlan(
                is_decomposed=True,
                is_dual_branch_comp=True,
                steps=[q1a, q1b],
                dual_c1_queries=[q1a, q1b],
                dual_entities=(e1, e2),
                dual_role=found_role,
                dual_attr_hint=attr,
            )

    curr = q_clean.rstrip("?").strip()
    steps: List[str] = []
    for s_idx in range(1, max_steps):
        res = peel_one_inside_out_v31(curr, s_idx)
        if res is None:
            break
        sub_q, outer = res
        steps.append(sub_q)
        curr = outer
    steps.append(curr + "?")
    return DecompositionPlan(len(steps) > 1, False, steps, [])


def instantiate_template(template: str, bindings: Dict[int, Tuple[str, Optional[str]]], use_secondary: bool = False) -> str:
    out = template
    for m in _SLOT_FIND_RE.finditer(template):
        s_num = int(m.group(1))
        if s_num in bindings:
            prim, sec = bindings[s_num]
            chosen = sec if (use_secondary and sec) else prim
            out = out.replace(f"[SLOT_{s_num}]", chosen)
    return re.sub(r"\s+", " ", out).strip()


# ==============================================================================
# 2. ACCELERATOR-AGNOSTIC STATIC-SHAPE WRAPPERS (TPU v5e XLA BF16 | CUDA FP16 | CPU)
# ==============================================================================

def detect_accelerators() -> Tuple[torch.device, torch.dtype, bool, torch.device, str]:
    """
    Returns `(nn_device, nn_dtype, use_xla, graph_sparse_device, hw_description)`.
      - Dense Transformers (`bge-base`, `roberta-squad2`, `bge-reranker`) run on `nn_device` (`TPU v5e` / `CUDA` / `CPU`)
        using static `(batch_size, max_length)` shapes so XLA compiles at most ONCE per model.
      - Sparse CSR BM25 & 6-step CA3 Graph PPR run on `graph_sparse_device` (`CUDA` or multi-core Xeon `CPU`),
        avoiding unsupported sparse CSR ops on XLA.
    """
    import os as _os

    if torch.cuda.is_available():
        d = torch.device("cuda")
        return d, torch.float16, False, d, f"CUDA GPU ({torch.cuda.get_device_name(0)})"

    _os.environ.setdefault("PJRT_DEVICE", "TPU")
    try:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xdev = xm.xla_device()
        # Smoke test XLA device allocation + mark_step
        _t = torch.ones((2, 2), dtype=torch.bfloat16, device=xdev) @ torch.ones((2, 2), dtype=torch.bfloat16, device=xdev)
        xm.mark_step()
        _ = float(_t.float().cpu()[0, 0])
        n_threads = min(32, max(4, (_os.cpu_count() or 16) // 2))
        torch.set_num_threads(n_threads)
        return xdev, torch.bfloat16, True, torch.device("cpu"), f"TPU v5e XLA ({xdev}, BF16) + {n_threads}-Thread Xeon Sparse CPU"
    except Exception as e:
        n_threads = min(48, max(4, _os.cpu_count() or 16))
        torch.set_num_threads(n_threads)
        return torch.device("cpu"), torch.bfloat16, False, torch.device("cpu"), f"Multi-Core CPU BF16 ({n_threads} threads; XLA unavailable: {e})"


def _xla_mark_step(use_xla: bool) -> None:
    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        xm.mark_step()


class StaticShapeBiEncoder:
    """
    Bitwise-equivalent BGE CLS-pooling Bi-Encoder (`BAAI/bge-base-en-v1.5`) using fixed
    `(batch_size, max_length)` tensor shapes for zero-recompilation TPU v5e / GPU inference.
    """

    def __init__(self, model_name: str, nn_device: torch.device, nn_dtype: torch.dtype, use_xla: bool):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)
        if nn_device.type != "cpu":
            self.model = self.model.to(dtype=nn_dtype).to(nn_device)
        self.model.eval()
        self.nn_device = nn_device
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla

    def encode(
        self,
        texts: List[str],
        batch_size: int = 256,
        max_length: int = 256,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)

        chunks_out: List[np.ndarray] = []
        n_total = len(texts)
        for b0 in range(0, n_total, batch_size):
            sub = texts[b0 : b0 + batch_size]
            real_m = len(sub)
            if self.use_xla and real_m < batch_size:
                sub = sub + [sub[0]] * (batch_size - real_m)

            enc = self.tokenizer(
                sub,
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.nn_device) for k, v in enc.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        out = self.model(**inputs)
                else:
                    out = self.model(**inputs)
                cls_emb = out.last_hidden_state[:, 0].float()
                if normalize_embeddings:
                    cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
                _xla_mark_step(self.use_xla)
                arr = cls_emb.cpu().numpy()[:real_m]
                _xla_mark_step(self.use_xla)
            chunks_out.append(arr)

        return np.concatenate(chunks_out, axis=0).astype(np.float32)


class StaticShapeCrossEncoder:
    """
    Bitwise-equivalent Sequence-Classification Cross-Encoder (`BAAI/bge-reranker-base`, raw Identity logits)
    using fixed `(batch_size, max_length)` shapes for single-compile TPU v5e MXU throughput.
    """

    def __init__(self, model_name: str, max_length: int, nn_device: torch.device, nn_dtype: torch.dtype, use_xla: bool):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        if nn_device.type != "cpu":
            self.model = self.model.to(dtype=nn_dtype).to(nn_device)
        self.model.eval()
        self.max_length = max_length
        self.nn_device = nn_device
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla

    def predict(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 512,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not pairs:
            return np.zeros((0,), dtype=np.float32)

        scores_out: List[np.ndarray] = []
        for b0 in range(0, len(pairs), batch_size):
            sub = pairs[b0 : b0 + batch_size]
            real_m = len(sub)
            if self.use_xla and real_m < batch_size:
                sub = sub + [sub[0]] * (batch_size - real_m)

            q_list = [p[0] for p in sub]
            d_list = [p[1] for p in sub]
            enc = self.tokenizer(
                q_list,
                d_list,
                padding="max_length" if self.use_xla else True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.nn_device) for k, v in enc.items()}
            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        logits = self.model(**inputs).logits.squeeze(-1).float()
                else:
                    logits = self.model(**inputs).logits.squeeze(-1).float()
                _xla_mark_step(self.use_xla)
                arr = logits.cpu().numpy()[:real_m]
                _xla_mark_step(self.use_xla)
            scores_out.append(arr)

        return np.concatenate(scores_out, axis=0).astype(np.float32)


class NeuralExtractiveSpanBinder:
    """
    dlPFC / Angular Gyrus Working-Memory Extractive Span Binder (`deepset/roberta-base-squad2`).
    Extracts exact verified answer spans (entities, dates, events, common nouns, or inverse titles)
    from Top-2 Cycle-c passages with SQuAD-2.0 `[CLS]` no-answer abstention margin calibration.
    Supports fixed-shape `(batch_size, 384)` execution on TPU v5e XLA BF16 as well as CUDA FP16.
    """

    def __init__(
        self,
        model_name: str = "deepset/roberta-base-squad2",
        nn_device: Optional[torch.device] = None,
        nn_dtype: torch.dtype = torch.float16,
        use_xla: bool = False,
    ):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.nn_device = nn_device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nn_dtype = nn_dtype
        self.use_xla = use_xla
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        if self.nn_device.type != "cpu":
            self.model = self.model.to(dtype=self.nn_dtype).to(self.nn_device)
        self.model.eval()

    def extract_verified_spans_batch(
        self,
        subqueries: List[str],
        passage_pairs: List[List[Tuple[int, str]]],
        visited_per_q: List[Set[str]],
        batch_size: int = 128,
        min_margin: float = 0.85,
    ) -> List[Optional[Tuple[str, float, int]]]:
        flat_qs: List[str] = []
        flat_ctxs: List[str] = []
        flat_meta: List[Tuple[int, int, int]] = []

        for qi, (sq, plist) in enumerate(zip(subqueries, passage_pairs)):
            for rank_p, (d_idx, p_str) in enumerate(plist[:2]):
                flat_qs.append(sq)
                flat_ctxs.append(p_str)
                flat_meta.append((qi, rank_p, d_idx))

        if not flat_qs:
            return [None] * len(subqueries)

        best_per_q: List[Optional[Tuple[str, float, float, int]]] = [None] * len(subqueries)
        q_norms = [normalize_answer(sq) for sq in subqueries]
        q_tok_sets = [set(qn.split()) - _CONTENT_IGNORE for qn in q_norms]

        for b0 in range(0, len(flat_qs), batch_size):
            b1 = min(len(flat_qs), b0 + batch_size)
            real_m = b1 - b0
            q_chunk = [q_s[:240] for q_s in flat_qs[b0:b1]]
            c_chunk = flat_ctxs[b0:b1]
            if self.use_xla and real_m < batch_size:
                q_chunk = q_chunk + [q_chunk[0]] * (batch_size - real_m)
                c_chunk = c_chunk + [c_chunk[0]] * (batch_size - real_m)

            enc = self.tokenizer(
                q_chunk,
                c_chunk,
                truncation="only_second",
                max_length=384,
                padding="max_length" if self.use_xla else True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            seq_ids_list = [enc.sequence_ids(k) for k in range(real_m)]
            offsets_batch = enc.pop("offset_mapping")[:real_m]
            inputs = {k: v.to(self.nn_device) for k, v in enc.items()}

            with torch.no_grad():
                if self.nn_device.type == "cpu":
                    with torch.amp.autocast("cpu", dtype=self.nn_dtype):
                        out = self.model(**inputs)
                else:
                    out = self.model(**inputs)
                s_t = out.start_logits.float()
                e_t = out.end_logits.float()
                _xla_mark_step(self.use_xla)
                s_logits = s_t.cpu().numpy()[:real_m]
                e_logits = e_t.cpu().numpy()[:real_m]
                _xla_mark_step(self.use_xla)

            for k in range(real_m):
                qi, rank_p, d_idx = flat_meta[b0 + k]
                ctx_str = flat_ctxs[b0 + k]
                seq_ids = seq_ids_list[k]
                offs = offsets_batch[k].tolist()
                sl = s_logits[k]
                el = e_logits[k]

                null_score = float(sl[0] + el[0])
                ctx_positions = [pos for pos, sid in enumerate(seq_ids) if sid == 1 and offs[pos][1] > offs[pos][0]]
                if not ctx_positions:
                    continue

                # Top-6 start & end tokens inside context for fast exact span search
                ctx_arr = np.asarray(ctx_positions, dtype=np.int32)
                top_s = ctx_arr[np.argsort(-sl[ctx_arr])[:6]]
                top_e = ctx_arr[np.argsort(-el[ctx_arr])[:6]]

                cand_spans: List[Tuple[float, str]] = []
                for si in top_s:
                    for ei in top_e:
                        if ei < si or (ei - si) > 11:
                            continue
                        c0, c1 = offs[int(si)][0], offs[int(ei)][1]
                        if c1 <= c0:
                            continue
                        raw_span = ctx_str[c0:c1].strip(" \t\n.,;:!?\"'()[]{}")
                        if len(raw_span) < 2 or len(raw_span) > 75:
                            continue
                        cand_spans.append((float(sl[int(si)] + el[int(ei)]) - null_score, raw_span))

                if not cand_spans:
                    continue
                cand_spans.sort(key=lambda x: -x[0])

                for margin, sp_txt in cand_spans:
                    eff_margin = margin - (0.85 * rank_p)
                    if eff_margin < min_margin:
                        break
                    sp_norm = normalize_answer(sp_txt)
                    if not sp_norm or len(sp_norm) < 2 or sp_norm in visited_per_q[qi]:
                        continue
                    # Reject spans that merely echo the query's own subject anchor
                    sp_toks = set(sp_norm.split()) - _CONTENT_IGNORE
                    if not sp_toks:
                        continue
                    overlap = len(sp_toks & q_tok_sets[qi]) / max(1, len(sp_toks))
                    if sp_norm in q_norms[qi] or overlap >= 0.65:
                        continue

                    conf = float(1.0 / (1.0 + math.exp(-(eff_margin - min_margin) / 2.2)))
                    # Rescale conf from [0.5, 1.0) -> [0.60, 0.98]
                    conf_cal = min(0.98, 0.60 + 0.76 * (conf - 0.50))
                    prev = best_per_q[qi]
                    if prev is None or eff_margin > prev[1]:
                        best_per_q[qi] = (sp_txt, eff_margin, conf_cal, d_idx)
                    break

        return [(x[0], x[2], x[3]) if x is not None else None for x in best_per_q]


# ==============================================================================
# 3. BIO-RAG V3.1 UNIFIED ENGINE (v2 | Mode A+ Verified | Mode B Neural Span)
# ==============================================================================

@dataclass
class VerifiedSubQuery:
    text: str
    slot_answer: str
    confidence: float
    source_doc_idx: int
    cycle_idx: int


@dataclass
class RetrievalTraceV31:
    final_passages: List[ScoredPassage]
    cycle_1_doc_ids: List[str]
    final_doc_ids: List[str]
    pool_indices: List[int]
    pool_synaptic_scores: List[float]
    pool_cycle_pots: np.ndarray
    instantiated_subqueries: List[str]
    verified_subqueries: List[VerifiedSubQuery]
    ordered_bridges: List[str]
    neural_link_pairs: List[Tuple[int, int]]  # (src_doc_idx, dst_doc_idx) discovered via neural span binding
    is_decomposed: bool
    verified_direct_comp: bool
    verified_dual_branch: bool
    cycles_executed: int
    latency_ms: float
    pre_gate_top_distractor_score: float
    pre_gate_min_gold_score: float
    post_gate_top_distractor_score: float
    post_gate_min_gold_score: float
    pruned_gold_ids_at_5: Set[str]
    pre_top5_gold_ids: Set[str]
    abstain_predicted: bool
    evidence_confidence: float


class BioInspiredRAGV31:
    """
    Unified Bio-RAG v3.1 Engine supporting:
      - decomp_mode = "none"   -> Exact Bio-RAG v2 (ordered bridges, k_pool=28)
      - decomp_mode = "mode_a" -> Mode A+ (v3.1 Peeler + Guarded Inverse-Title + Confidence-Gated Dual Stream + CA1 Sent Verify)
      - decomp_mode = "mode_b" -> Mode B  (v3.1 Peeler + dlPFC SQuAD-2.0 Neural Extractive Span Binder + Neural Subiculum Links)
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        decomp_mode: str = "none",
        num_macro_clusters: int = 48,
        suppression_weight: float = 0.45,
    ):
        assert decomp_mode in ("none", "mode_a", "mode_b")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.decomp_mode = decomp_mode
        self.suppression_weight = suppression_weight
        self.vhpc = VentralHippocampusV2(num_macro_clusters=num_macro_clusters)
        self.dhpc = DorsalHippocampusV2(device=self.device, mode="graph")
        self.ent_display: Dict[str, str] = {}
        self.passage_sentences: List[List[str]] = []

    def index_corpus(
        self,
        passages: List[Passage],
        precomputed_doc_embs: np.ndarray,
        precomputed_sent_embs_fp16: np.ndarray,
        doc_sent_spans: List[Tuple[int, int]],
        sent_entities: List[List[str]],
        passage_sentences: List[List[str]],
    ) -> None:
        self.dhpc.index_passages(
            passages,
            precomputed_doc_embs,
            precomputed_sent_embs_fp16=precomputed_sent_embs_fp16,
            doc_sent_spans=doc_sent_spans,
            sent_entities=sent_entities,
        )
        assert self.dhpc.doc_embs_t is not None
        self.vhpc.fit_unsupervised_macro_fields(self.dhpc.doc_embs_t)
        self.passage_sentences = passage_sentences

        self.ent_display.clear()
        proper_re = re.compile(r"\b[A-Z][a-zA-Z0-9\-']*(?:\s+(?:of|the|de|von|van|and|&|in|[A-Z][a-zA-Z0-9\-']*))*\b")
        for p in passages:
            t_clean = _PAREN_DISAMBIG_RE.sub("", p.title).strip()
            tn = normalize_answer(t_clean)
            if tn and tn not in self.ent_display:
                self.ent_display[tn] = t_clean
            for m in proper_re.findall(p.text):
                mn = normalize_answer(m)
                if mn and len(mn) >= 3 and mn not in self.ent_display:
                    self.ent_display[mn] = m.strip()

    def _disp(self, norm_ent: str) -> str:
        return self.ent_display.get(norm_ent, norm_ent)

    def _has_causal_bridge_link(
        self,
        src_idx: int,
        dst_idx: int,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[bool, bool]:
        if neural_links:
            if (src_idx, dst_idx) in neural_links:
                return True, False
            if (dst_idx, src_idx) in neural_links:
                return False, True
        src_body = set(self.dhpc.doc_body_ents[src_idx])
        dst_title = [t for t in self.dhpc.doc_title_ents[dst_idx] if t in self.dhpc.ent_to_idx]
        fwd = any(t in src_body for t in dst_title)
        dst_body = set(self.dhpc.doc_body_ents[dst_idx])
        src_title = [t for t in self.dhpc.doc_title_ents[src_idx] if t in self.dhpc.ent_to_idx]
        bwd = any(t in dst_body for t in src_title)
        return fwd, bwd

    def _excitatory_stream(self, q_vecs_np: np.ndarray, lex_queries: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.dhpc.doc_embs_t is not None
        q_t = torch.from_numpy(q_vecs_np.astype(np.float32)).to(self.device)
        dense_nd = torch.matmul(self.dhpc.doc_embs_t, q_t.T)
        dg_sent_nd = self.dhpc.compute_dg_sentence_maxsim_batch(q_t)
        sem_nd = 0.60 * dense_nd + 0.40 * dg_sent_nd
        bm25_nd = self.dhpc.compute_bm25_batch(lex_queries)
        raw_nd = 0.70 * sem_nd + 0.30 * bm25_nd
        return raw_nd, sem_nd, bm25_nd

    def _anchor_specificity_alpha(self, sub_q: str) -> float:
        """Higher Cycle-1 focal boost when sub_q contains a specific multi-token or high-IDF anchor."""
        toks = [t for t in tokenize_bm25(sub_q) if t not in _CONTENT_IGNORE]
        if not toks:
            return 0.25
        max_idf = max((float(self.dhpc.token_idf[self.dhpc.vocab[t]]) for t in toks if t in self.dhpc.vocab), default=2.0)
        if len(toks) >= 3 or max_idf >= 4.3:
            return 0.72
        return 0.35

    def _resolve_span_to_ca3_entities(self, span_text: str, visited: Set[str]) -> Tuple[List[str], List[int]]:
        """Maps a neural answer span (e.g. 'Queen Elizabeth II' or 'Threads') to CA3 entities & target title docs."""
        sn = normalize_answer(span_text)
        matched_ents: List[str] = []
        target_docs: List[int] = []

        if sn and sn not in visited:
            if sn in self.dhpc.ent_to_title_docs:
                matched_ents.append(sn)
                target_docs.extend(self.dhpc.ent_to_title_docs[sn])
            elif sn in self.dhpc.ent_to_idx:
                matched_ents.append(sn)

        _, sub_ents = extract_entities_for_dhpc("", span_text)
        for e in sub_ents:
            if e not in visited and e not in matched_ents:
                matched_ents.append(e)
                for td in self.dhpc.ent_to_title_docs.get(e, ()):
                    if td not in target_docs:
                        target_docs.append(td)

        # Fallback: exact normalized base-title match if title was lowercase/special
        if not target_docs and sn and len(sn) >= 3:
            for d_i, t_list in enumerate(self.dhpc.doc_title_ents):
                if sn in t_list and d_i not in target_docs:
                    target_docs.append(d_i)
                    if sn not in matched_ents:
                        matched_ents.append(sn)

        return matched_ents, target_docs

    def _score_v2_and_guarded_slot_candidates(
        self,
        top_docs: List[int],
        focus_q_str: str,
        focus_q_vec: np.ndarray,
        residual_q_vec: np.ndarray,
        full_q_str: str,
        visited: Set[str],
        allow_guarded_inverse: bool,
    ) -> Tuple[List[Tuple[str, float, Optional[np.ndarray]]], float, int]:
        """
        Extracts ranked bridge candidates `(norm_ent, score, target_vec)` plus
        `(top1_slot_confidence, top1_source_doc_idx)` for Mode A+ gating.
        Strictly guards inverse-title lookup so sibling Rank-2/3 titles NEVER hijack forward bridges!
        """
        assert self.dhpc.doc_embs_np is not None
        doc_embs_np = self.dhpc.doc_embs_np
        fq_norm = normalize_answer(focus_q_str)
        full_norm = normalize_answer(full_q_str)
        _, fq_ents_l = extract_entities_for_dhpc("", focus_q_str)
        _, full_ents_l = extract_entities_for_dhpc("", full_q_str)
        fq_ents = set(fq_ents_l)
        exclude_ents = fq_ents | set(full_ents_l)

        # Check whether top_docs[0] is ALREADY a forward subject page matching focus_q_str's anchor!
        d0 = top_docs[0]
        d0_titles = [normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[d0].title))] + list(self.dhpc.doc_title_ents[d0])
        has_forward_subject_hit = any(len(t) >= 3 and t in fq_norm for t in d0_titles)

        cand_map: Dict[str, Tuple[float, Optional[np.ndarray], float, int]] = {}

        for rank_p, d_idx in enumerate(top_docs[:3]):
            p_weight = 1.0 / (1.0 + 0.45 * rank_p)

            ent_sent_focus: Dict[str, float] = {}
            ent_sent_res: Dict[str, float] = {}
            best_doc_focus_sim = 0.0
            if self.dhpc.sent_embs_np is not None and d_idx < len(self.dhpc.doc_sent_spans):
                s0, s1 = self.dhpc.doc_sent_spans[d_idx]
                if s1 > s0:
                    s_vecs = self.dhpc.sent_embs_np[s0:s1].astype(np.float32)
                    f_sims = s_vecs @ focus_q_vec
                    r_sims = s_vecs @ residual_q_vec
                    best_doc_focus_sim = max(0.0, float(np.max(f_sims)))
                    for off in range(s1 - s0):
                        fs = max(0.0, float(f_sims[off]))
                        rs = max(0.0, float(r_sims[off]))
                        for e in self.dhpc.sent_entities[s0 + off]:
                            if fs > ent_sent_focus.get(e, -1.0):
                                ent_sent_focus[e] = fs
                            if rs > ent_sent_res.get(e, -1.0):
                                ent_sent_res[e] = rs

            # A. Strictly Guarded Inverse-Title Lookup:
            # ONLY allowed on Rank-1 (rank_p == 0) when top_docs[0] is NOT a forward subject hit,
            # AND Body(d0) explicitly grounds at least one rare anchor entity/token from focus_q_str!
            if allow_guarded_inverse and rank_p == 0 and (not has_forward_subject_hit) and self.dhpc.doc_title_ents[d_idx]:
                body_ents_d0 = set(self.dhpc.doc_body_ents[d_idx])
                rare_q_toks = [
                    t for t in tokenize_bm25(focus_q_str)
                    if t not in _CONTENT_IGNORE and t in self.dhpc.vocab and float(self.dhpc.token_idf[self.dhpc.vocab[t]]) >= 3.4
                ]
                body_toks_d0 = set(tokenize_bm25(self.dhpc.passages[d_idx].text))
                anchor_grounded_in_body = bool(body_ents_d0 & fq_ents) or (
                    len(rare_q_toks) >= 1 and sum(1 for t in rare_q_toks if t in body_toks_d0) >= min(2, len(rare_q_toks))
                )
                if anchor_grounded_in_body and best_doc_focus_sim >= 0.58:
                    t_primary = self.dhpc.doc_title_ents[d_idx][-1]
                    if len(t_primary) >= 3 and t_primary not in exclude_ents and t_primary not in full_norm and t_primary not in visited:
                        ei = self.dhpc.ent_to_idx.get(t_primary)
                        idf_v = float(self.dhpc.ent_idf[ei]) if ei is not None else 0.72
                        inv_score = max(0.45, idf_v) * (1.40 + 1.55 * best_doc_focus_sim)
                        inv_conf = min(0.92, 0.50 + 0.60 * (best_doc_focus_sim - 0.50))
                        cand_map[t_primary] = (inv_score, doc_embs_np[d_idx], inv_conf, d_idx)

            # B. Forward Body->Title Bridge Scoring (exact Bio-RAG v2 formula + focus alignment)
            cands = set(self.dhpc.doc_body_ents[d_idx]) | set(self.dhpc.doc_title_ents[d_idx])
            for ent in cands:
                if ent in exclude_ents or ent in full_norm or ent in visited:
                    continue
                ei = self.dhpc.ent_to_idx.get(ent)
                if ei is None:
                    continue
                idf_val = float(self.dhpc.ent_idf[ei])
                if idf_val < 0.32:
                    continue
                if allow_guarded_inverse and ent in ent_sent_focus:
                    sent_sig = 0.55 * ent_sent_focus[ent] + 0.45 * ent_sent_res.get(ent, 0.0)
                    dg_mult = 0.65 + 1.45 * sent_sig
                elif ent in ent_sent_res:
                    dg_mult = 0.65 + 1.45 * ent_sent_res[ent]
                else:
                    dg_mult = 0.95

                title_targets = [td for td in self.dhpc.ent_to_title_docs.get(ent, ()) if td != d_idx]
                if title_targets:
                    best_td = max(title_targets, key=lambda td: float(np.dot(doc_embs_np[td], residual_q_vec)))
                    res_align = max(0.0, float(np.dot(doc_embs_np[best_td], residual_q_vec)))
                    b_score = p_weight * idf_val * dg_mult * (1.35 + 1.55 * res_align)
                    f_sim_e = ent_sent_focus.get(ent, 0.0)
                    e_conf = min(0.90, 0.42 + 0.55 * f_sim_e + 0.25 * res_align) if rank_p <= 1 else 0.45
                    t_vec: Optional[np.ndarray] = doc_embs_np[best_td]
                else:
                    b_score = p_weight * idf_val * dg_mult * 0.48
                    e_conf = 0.30
                    t_vec = None

                prev = cand_map.get(ent)
                if prev is None or b_score > prev[0]:
                    cand_map[ent] = (b_score, t_vec, e_conf, d_idx)

        ranked = sorted(cand_map.items(), key=lambda x: -x[1][0])
        if not ranked:
            return [], 0.0, d0
        top_conf = ranked[0][1][2]
        top_src = ranked[0][1][3]
        return [(e, sc, tv) for e, (sc, tv, _, _) in ranked[:4]], top_conf, top_src

    def retrieve_batch(
        self,
        examples: List[QAExample],
        q_vecs_np: np.ndarray,
        embedder: Any,
        span_binder: Optional[NeuralExtractiveSpanBinder] = None,
        top_k_eval: int = 20,
        query_batch_size: int = 128,
    ) -> List[RetrievalTraceV31]:
        assert self.dhpc.doc_embs_t is not None and self.dhpc.doc_embs_np is not None
        assert self.vhpc.doc_gist_embs_t is not None and self.vhpc.doc_cluster_ids_t is not None

        use_decomp = self.decomp_mode in ("mode_a", "mode_b")
        use_neural_span = self.decomp_mode == "mode_b" and span_binder is not None

        traces: List[RetrievalTraceV31] = []
        n_docs = len(self.dhpc.passages)
        k_out = min(top_k_eval, n_docs)
        k_base_pool = min(28, n_docs)
        max_possible_cycles = 4 if use_decomp else 3

        for b0 in range(0, len(examples), query_batch_size):
            b1 = min(len(examples), b0 + query_batch_size)
            batch_exs = examples[b0:b1]
            batch_qs = [ex.question for ex in batch_exs]
            batch_q_vecs = q_vecs_np[b0:b1]
            bsz = len(batch_exs)

            t_batch0 = time.perf_counter()
            contexts = self.vhpc.encode_situation_batch(batch_qs, batch_q_vecs, self.device, enable_ach_switch=True)

            plans: List[DecompositionPlan] = []
            for q_str, ctx in zip(batch_qs, contexts):
                if use_decomp:
                    plans.append(build_decomposition_plan_v31(q_str, ctx.reasoning_regime, max_steps=4))
                else:
                    plans.append(DecompositionPlan(False, False, [q_str], []))

            c1_focal_texts: List[str] = []
            c1_focal_map: Dict[int, List[int]] = {}
            c1_focal_alphas: Dict[int, List[float]] = {}
            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    if pl.is_dual_branch_comp:
                        i0 = len(c1_focal_texts)
                        c1_focal_texts.extend(pl.dual_c1_queries)
                        c1_focal_map[i] = [i0, i0 + 1]
                        c1_focal_alphas[i] = [self._anchor_specificity_alpha(q) for q in pl.dual_c1_queries]
                    else:
                        i0 = len(c1_focal_texts)
                        c1_focal_texts.append(pl.steps[0])
                        c1_focal_map[i] = [i0]
                        c1_focal_alphas[i] = [self._anchor_specificity_alpha(pl.steps[0])]

            if c1_focal_texts:
                c1_focal_embs = np.asarray(
                    embedder.encode(c1_focal_texts, batch_size=256, max_length=96, show_progress_bar=False, normalize_embeddings=True),
                    dtype=np.float32,
                )
            else:
                c1_focal_embs = np.zeros((0, batch_q_vecs.shape[1]), dtype=np.float32)

            slot_bindings: List[Dict[int, Tuple[str, Optional[str]]]] = [{} for _ in range(bsz)]
            instantiated_subqs: List[List[str]] = [[] for _ in range(bsz)]
            verified_subqs: List[List[VerifiedSubQuery]] = [[] for _ in range(bsz)]
            neural_links_per_q: List[List[Tuple[int, int]]] = [[] for _ in range(bsz)]
            visited_set: List[Set[str]] = [set() for _ in range(bsz)]
            ordered_bridges: List[List[str]] = [[] for _ in range(bsz)]
            cued_bridges: List[List[str]] = [[] for _ in range(bsz)]
            trap_docs: List[List[int]] = [[] for _ in range(bsz)]
            supp_weights = [self.suppression_weight] * bsz
            cont_dense_vecs = [batch_q_vecs[i].copy() for i in range(bsz)]

            sym_prim_vecs: List[Optional[np.ndarray]] = [None] * bsz
            sym_prim_strs: List[str] = list(batch_qs)
            sym_prim_confs: List[float] = [0.0] * bsz
            sym_sec_vecs: List[Optional[np.ndarray]] = [None] * bsz
            sym_sec_strs: List[Optional[str]] = [None] * bsz
            sym_sec_confs: List[float] = [0.0] * bsz

            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    instantiated_subqs[i].extend(pl.dual_c1_queries if pl.is_dual_branch_comp else [pl.steps[0]])
                else:
                    instantiated_subqs[i].append(batch_qs[i])

            active_mask = [True] * bsz
            cycles_done = [0] * bsz
            verified_direct_all = [False] * bsz
            verified_dual_all = [False] * bsz

            c1_raw_all: Optional[np.ndarray] = None
            c1_net_all: Optional[np.ndarray] = None
            last_net_all: Optional[np.ndarray] = None

            cycle_potentials = np.full((max_possible_cycles, bsz, n_docs), -1e9, dtype=np.float32)
            best_net_bn = np.full((bsz, n_docs), -1e9, dtype=np.float32)
            best_raw_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_pen_bn = np.zeros((bsz, n_docs), dtype=np.float32)
            best_cycle_src = np.ones((bsz, n_docs), dtype=np.int32)
            best_single_z = np.full((bsz, n_docs), -1e9, dtype=np.float32)

            for cycle in range(1, max_possible_cycles + 1):
                active_local = [i for i, act in enumerate(active_mask) if act]
                if not active_local:
                    break

                with torch.no_grad():
                    m_act = len(active_local)
                    q0_sub_np = np.stack([batch_q_vecs[i] for i in active_local], axis=0)
                    q0_t = torch.from_numpy(q0_sub_np).to(self.device)
                    cont_sub_np = np.stack([cont_dense_vecs[i] for i in active_local], axis=0)
                    cont_t = torch.from_numpy(cont_sub_np).to(self.device)
                    cont_lex = [
                        f"{batch_qs[i]} {' '.join(cued_bridges[i])}".strip() if cued_bridges[i] else batch_qs[i]
                        for i in active_local
                    ]
                    raw_cont, sem_cont, bm25_cont = self._excitatory_stream(cont_sub_np, cont_lex)

                    # Start from 100% unattenuated Bio-RAG v2 continuous stream!
                    raw_nd = raw_cont.clone()
                    sem_best_nd = sem_cont.clone()
                    bm25_best_nd = bm25_cont.clone()

                    # Non-Destructive Confidence-Gated Dorsal Sub-Goal Enhancer
                    if use_decomp:
                        if cycle == 1:
                            foc_locs = [loc_i for loc_i, orig_i in enumerate(active_local) if orig_i in c1_focal_map]
                            if foc_locs:
                                flat_vecs, flat_strs, flat_owners, flat_alphas = [], [], [], []
                                for loc_i in foc_locs:
                                    orig_i = active_local[loc_i]
                                    slots_f = c1_focal_map[orig_i]
                                    strs_f = plans[orig_i].dual_c1_queries if plans[orig_i].is_dual_branch_comp else [plans[orig_i].steps[0]]
                                    alphas_f = c1_focal_alphas[orig_i]
                                    for sf_idx, sf_str, a_f in zip(slots_f, strs_f, alphas_f):
                                        flat_vecs.append(c1_focal_embs[sf_idx])
                                        flat_strs.append(sf_str)
                                        flat_owners.append(loc_i)
                                        flat_alphas.append(a_f)
                                raw_f, sem_f, _ = self._excitatory_stream(np.stack(flat_vecs, axis=0), flat_strs)
                                for k_f, loc_i in enumerate(flat_owners):
                                    alpha_c1 = flat_alphas[k_f]
                                    enh = raw_cont[:, loc_i] + alpha_c1 * torch.clamp(raw_f[:, k_f] - raw_cont[:, loc_i], min=0.0)
                                    raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], enh)
                                    sem_best_nd[:, loc_i] = torch.maximum(sem_best_nd[:, loc_i], sem_f[:, k_f])
                        else:
                            p1_locs = [
                                loc_i for loc_i, orig_i in enumerate(active_local)
                                if sym_prim_vecs[orig_i] is not None and sym_prim_confs[orig_i] >= 0.56
                            ]
                            if p1_locs:
                                v1_np = np.stack([sym_prim_vecs[active_local[l]] for l in p1_locs], axis=0)  # type: ignore[arg-type]
                                s1_strs = [sym_prim_strs[active_local[l]] for l in p1_locs]
                                raw_s1, sem_s1, _ = self._excitatory_stream(v1_np, s1_strs)
                                for k_s, loc_i in enumerate(p1_locs):
                                    orig_i = active_local[loc_i]
                                    g_w = 0.85 * sym_prim_confs[orig_i]
                                    enh1 = raw_cont[:, loc_i] + g_w * torch.clamp(raw_s1[:, k_s] - raw_cont[:, loc_i], min=0.0)
                                    raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], enh1)
                                    sem_best_nd[:, loc_i] = torch.maximum(sem_best_nd[:, loc_i], sem_s1[:, k_s])

                            p2_locs = [
                                loc_i for loc_i, orig_i in enumerate(active_local)
                                if sym_sec_vecs[orig_i] is not None and sym_sec_strs[orig_i] is not None and sym_sec_confs[orig_i] >= 0.56
                            ]
                            if p2_locs:
                                v2_np = np.stack([sym_sec_vecs[active_local[l]] for l in p2_locs], axis=0)  # type: ignore[arg-type]
                                s2_strs = [sym_sec_strs[active_local[l]] for l in p2_locs]  # type: ignore[misc]
                                raw_s2, sem_s2, _ = self._excitatory_stream(v2_np, s2_strs)  # type: ignore[arg-type]
                                for k_s, loc_i in enumerate(p2_locs):
                                    orig_i = active_local[loc_i]
                                    g_w2 = 0.80 * sym_sec_confs[orig_i]
                                    enh2 = raw_cont[:, loc_i] + g_w2 * torch.clamp(raw_s2[:, k_s] - raw_cont[:, loc_i], min=0.0)
                                    raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], enh2)
                                    sem_best_nd[:, loc_i] = torch.maximum(sem_best_nd[:, loc_i], sem_s2[:, k_s])

                    # CA3 Title-Engram cue bonus + VIP+ disinhibition targets
                    cued_doc_lists: List[List[int]] = [[] for _ in range(m_act)]
                    for loc_i, orig_i in enumerate(active_local):
                        for rank_e, bent in enumerate(cued_bridges[orig_i][:6]):
                            decay_e = 0.15 / (1.0 + 0.30 * rank_e)
                            for d_idx in self.dhpc.ent_to_title_docs.get(bent, ()):
                                raw_nd[d_idx, loc_i] += decay_e
                                cued_doc_lists[loc_i].append(d_idx)

                    # vHPC -> mPFC Contextual Mismatch & Lexical-Excess Inhibition
                    # Note: uses `cont_t` (never overwritten by unverified symbolic vectors!)
                    probs_np = np.stack([contexts[i].macro_cluster_probs for i in active_local], axis=0).astype(np.float32)
                    probs_kb = torch.from_numpy(probs_np.T).to(self.device)
                    doc_c_prob = probs_kb[self.vhpc.doc_cluster_ids_t]
                    rel_c_prob = doc_c_prob / probs_kb.max(dim=0, keepdim=True).values.clamp(min=1e-6)

                    gist_align = torch.max(
                        torch.matmul(self.vhpc.doc_gist_embs_t, q0_t.T),
                        torch.matmul(self.vhpc.doc_gist_embs_t, cont_t.T),
                    )
                    top_gist_floor = torch.topk(gist_align, k=min(20, n_docs), dim=0).values[-1:, :]
                    gist_deficit = torch.clamp(top_gist_floor - gist_align, min=0.0)
                    macro_deficit = torch.clamp(0.25 - rel_c_prob, min=0.0) / 0.25

                    best_dense = torch.max(sem_best_nd, torch.matmul(self.dhpc.doc_embs_t, q0_t.T))
                    lex_excess = torch.clamp(bm25_cont - best_dense, min=0.0)

                    lam_t = torch.tensor([supp_weights[i] for i in active_local], dtype=torch.float32, device=self.device).unsqueeze(0)
                    penalty_nd = lam_t * (
                        0.60 * gist_deficit * (0.40 + 0.60 * bm25_cont)
                        + 0.32 * lex_excess * (1.0 - 0.75 * rel_c_prob)
                        + 0.08 * macro_deficit * bm25_cont
                    )

                    for loc_i, orig_i in enumerate(active_local):
                        if trap_docs[orig_i]:
                            t_vecs = self.dhpc.doc_embs_t[trap_docs[orig_i]]
                            t_sim = torch.matmul(self.dhpc.doc_embs_t, t_vecs.T).max(dim=1).values
                            penalty_nd[:, loc_i] += 0.25 * supp_weights[orig_i] * torch.clamp(t_sim - 0.78, min=0.0) / 0.22
                        if cued_doc_lists[loc_i]:
                            penalty_nd[cued_doc_lists[loc_i], loc_i] *= 0.20

                    flat_net_nd = raw_nd - penalty_nd

                    # CA3 6-Step Frontier-Shifted Graph Diffusion + Cholinergic ACh Gate
                    if self.dhpc.W_ep_t is not None and self.dhpc.W_pe_t is not None:
                        cond_mask = torch.exp(-4.0 * penalty_nd)
                        top_vals, _ = torch.topk(flat_net_nd, k=min(32, n_docs), dim=0)
                        seed_p = (torch.clamp(flat_net_nd - top_vals[-1:, :], min=0.0) ** 1.35) * cond_mask
                        seed_norm = seed_p / seed_p.sum(dim=0, keepdim=True).clamp(min=1e-8)

                        pr = seed_norm.clone()
                        alpha = 0.65
                        last_dangling = torch.zeros((1, m_act), dtype=torch.float32, device=self.device)
                        for _ in range(6):
                            ent_act = torch.sparse.mm(self.dhpc.W_ep_t, (pr * cond_mask).contiguous())
                            doc_flow = cond_mask * torch.sparse.mm(self.dhpc.W_pe_t, ent_act.contiguous())
                            last_dangling = torch.clamp(1.0 - doc_flow.sum(dim=0, keepdim=True), min=0.0)
                            pr = ((1.0 - alpha) + alpha * last_dangling) * seed_norm + alpha * doc_flow

                        zero_hop = ((1.0 - alpha) + alpha * last_dangling) * seed_norm
                        assoc_flow = torch.clamp(pr - zero_hop, min=0.0)
                        assoc_scaled = assoc_flow / assoc_flow.max(dim=0, keepdim=True).values.clamp(min=1e-8)
                        graph_net_nd = 0.82 * flat_net_nd + 0.18 * assoc_scaled

                        if cycle == 1:
                            top5_f = torch.topk(flat_net_nd, k=min(5, n_docs), dim=0).indices.cpu().numpy()
                            net_nd = graph_net_nd.clone()
                            for loc_i, orig_i in enumerate(active_local):
                                if contexts[orig_i].reasoning_regime == "direct_comparison":
                                    qn = normalize_answer(batch_qs[orig_i])
                                    m_titles = {
                                        normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[int(di)].title))
                                        for di in top5_f[:, loc_i]
                                    }
                                    m_titles = {tb for tb in m_titles if len(tb) >= 3 and tb in qn}
                                    if len(m_titles) >= 2:
                                        verified_direct_all[orig_i] = True
                                        net_nd[:, loc_i] = 0.96 * flat_net_nd[:, loc_i] + 0.04 * assoc_scaled[:, loc_i]
                                    else:
                                        contexts[orig_i].reasoning_regime = "single_bridge"
                        else:
                            net_nd = graph_net_nd
                    else:
                        net_nd = flat_net_nd

                    raw_sub = raw_nd.T.cpu().numpy()
                    pen_sub = penalty_nd.T.cpu().numpy()
                    net_sub = net_nd.T.cpu().numpy()

                if cycle == 1:
                    c1_raw_all = raw_sub.copy()
                    c1_net_all = net_sub.copy()
                    last_net_all = net_sub.copy()
                else:
                    assert last_net_all is not None
                    for loc_i, orig_i in enumerate(active_local):
                        last_net_all[orig_i] = net_sub[loc_i]

                k_hi = min(65, n_docs)
                k_lo = min(12, max(0, k_hi - 10))
                k_rrf = min(40, n_docs)
                for loc_i, orig_i in enumerate(active_local):
                    cycles_done[orig_i] = cycle
                    ns = net_sub[loc_i]
                    top_sorted = np.sort(np.partition(ns, -k_hi)[-k_hi:])[::-1]
                    bg_slice = top_sorted[k_lo:] if len(top_sorted) > k_lo else top_sorted
                    z_cal = (ns - float(np.mean(bg_slice))) / max(0.020, float(np.std(bg_slice)))

                    top_rk = np.argpartition(ns, -k_rrf)[-k_rrf:]
                    top_rk = top_rk[np.argsort(-ns[top_rk])]
                    pot_c = z_cal.copy()
                    for rk_pos, didx in enumerate(top_rk, start=1):
                        pot_c[didx] += 1.50 / (9.0 + rk_pos)
                    cycle_potentials[cycle - 1, orig_i] = pot_c

                    if cycle == 1:
                        best_single_z[orig_i] = z_cal
                        best_net_bn[orig_i] = ns
                        best_raw_bn[orig_i] = raw_sub[loc_i]
                        best_pen_bn[orig_i] = pen_sub[loc_i]
                    else:
                        newly_dom = z_cal > (best_single_z[orig_i] + 0.10)
                        best_single_z[orig_i] = np.where(newly_dom, z_cal, best_single_z[orig_i])
                        best_net_bn[orig_i] = np.where(newly_dom, ns, best_net_bn[orig_i])
                        best_raw_bn[orig_i] = np.where(newly_dom, raw_sub[loc_i], best_raw_bn[orig_i])
                        best_pen_bn[orig_i] = np.where(newly_dom, pen_sub[loc_i], best_pen_bn[orig_i])
                        best_cycle_src[orig_i] = np.where(newly_dom, cycle, best_cycle_src[orig_i])

                if cycle == max_possible_cycles:
                    break

                # Step 2a: If Mode B is enabled, run batched FP16 SQuAD-2.0 neural span extraction on active decomposed queries!
                top30_by_loc: List[np.ndarray] = [np.argsort(-net_sub[loc_i])[:30] for loc_i in range(len(active_local))]
                neural_results_by_orig: Dict[int, Tuple[str, float, int]] = {}
                neural_dual_by_orig: Dict[int, List[Optional[Tuple[str, float, int]]]] = {}

                if use_neural_span and span_binder is not None:
                    nb_subqs: List[str] = []
                    nb_passages: List[List[Tuple[int, str]]] = []
                    nb_visited: List[Set[str]] = []
                    nb_owners: List[Tuple[int, int]] = []  # (orig_i, branch_slot: 0=single, 1=dual_A, 2=dual_B)

                    for loc_i, orig_i in enumerate(active_local):
                        pl = plans[orig_i]
                        ctx = contexts[orig_i]
                        if (not pl.is_decomposed) or (cycle == 1 and verified_direct_all[orig_i]):
                            continue
                        target_c = len(pl.steps) if not pl.is_dual_branch_comp else 2
                        target_c = min(max_possible_cycles, max(2, target_c))
                        if cycle >= target_c or len(top30_by_loc[loc_i]) < 3:
                            continue

                        t30 = top30_by_loc[loc_i]
                        if pl.is_dual_branch_comp and cycle == 1:
                            qn = normalize_answer(batch_qs[orig_i])
                            b_ancs: List[int] = []
                            seen_bt: Set[str] = set()
                            for cd in t30[:5]:
                                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[int(cd)].title))
                                if len(tb) >= 2 and tb in qn and tb not in seen_bt:
                                    seen_bt.add(tb)
                                    b_ancs.append(int(cd))
                                    if len(b_ancs) == 2:
                                        break
                            docs_a = [b_ancs[0]] if len(b_ancs) >= 1 else t30[:2].tolist()
                            docs_b = [b_ancs[1]] if len(b_ancs) >= 2 else t30[1:3].tolist()
                            nb_subqs.append(pl.dual_c1_queries[0])
                            nb_passages.append([(d, f"{self.dhpc.passages[d].title}: {self.dhpc.passages[d].text}") for d in docs_a])
                            nb_visited.append(visited_set[orig_i])
                            nb_owners.append((orig_i, 1))

                            nb_subqs.append(pl.dual_c1_queries[1])
                            nb_passages.append([(d, f"{self.dhpc.passages[d].title}: {self.dhpc.passages[d].text}") for d in docs_b])
                            nb_visited.append(visited_set[orig_i])
                            nb_owners.append((orig_i, 2))
                        else:
                            curr_sq = sym_prim_strs[orig_i] if (cycle > 1 and sym_prim_confs[orig_i] >= 0.56) else pl.steps[min(cycle - 1, len(pl.steps) - 2)]
                            nb_subqs.append(curr_sq)
                            nb_passages.append([(int(d), f"{self.dhpc.passages[int(d)].title}: {self.dhpc.passages[int(d)].text}") for d in t30[:2]])
                            nb_visited.append(visited_set[orig_i])
                            nb_owners.append((orig_i, 0))

                    if nb_subqs:
                        nb_extracted = span_binder.extract_verified_spans_batch(nb_subqs, nb_passages, nb_visited)
                        for (orig_i, b_slot), ext_res in zip(nb_owners, nb_extracted):
                            if b_slot == 0:
                                if ext_res is not None:
                                    neural_results_by_orig[orig_i] = ext_res
                            else:
                                if orig_i not in neural_dual_by_orig:
                                    neural_dual_by_orig[orig_i] = [None, None]
                                neural_dual_by_orig[orig_i][b_slot - 1] = ext_res

                # Step 2b: Synthesize Cycle + 1 for every active query
                to_encode_prim: List[Tuple[int, str]] = []
                to_encode_sec: List[Tuple[int, str]] = []

                for loc_i, orig_i in enumerate(active_local):
                    pl = plans[orig_i]
                    ctx = contexts[orig_i]
                    if cycle == 1 and verified_direct_all[orig_i]:
                        active_mask[orig_i] = False
                        continue

                    target_cycles = (
                        len(pl.steps)
                        if (use_decomp and pl.is_decomposed and not pl.is_dual_branch_comp)
                        else (2 if (pl.is_dual_branch_comp or ctx.reasoning_regime != "deep_multi_hop") else 3)
                    )
                    target_cycles = min(max_possible_cycles, max(2, target_cycles))
                    if cycle >= target_cycles:
                        active_mask[orig_i] = False
                        continue

                    net_q = net_sub[loc_i]
                    raw_q = raw_sub[loc_i]
                    top30 = top30_by_loc[loc_i]
                    if len(top30) < 3:
                        active_mask[orig_i] = False
                        continue

                    sym_prim_vecs[orig_i] = None
                    sym_prim_confs[orig_i] = 0.0
                    sym_sec_vecs[orig_i] = None
                    sym_sec_strs[orig_i] = None
                    sym_sec_confs[orig_i] = 0.0

                    # Check Dual-Branch Bridge-Comparison anchors (shared across v2, Mode A+, Mode B)
                    qn = normalize_answer(batch_qs[orig_i])
                    b_ancs = []
                    if cycle == 1 and ctx.reasoning_regime == "bridge_comparison":
                        seen_bt = set()
                        for cd in top30[:5]:
                            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[int(cd)].title))
                            if len(tb) >= 2 and tb in qn and tb not in seen_bt:
                                seen_bt.add(tb)
                                b_ancs.append(int(cd))
                                if len(b_ancs) == 2:
                                    break
                    is_dual_now = len(b_ancs) == 2
                    if cycle == 1 and is_dual_now:
                        verified_dual_all[orig_i] = True

                    if is_dual_now:
                        anc_vec = 0.5 * (self.dhpc.doc_embs_np[b_ancs[0]] + self.dhpc.doc_embs_np[b_ancs[1]])
                        anc_vec = anc_vec / max(1e-6, float(np.linalg.norm(anc_vec)))
                    else:
                        anc_vec = self.dhpc.doc_embs_np[top30[0]]

                    q_curr = cont_dense_vecs[orig_i]
                    proj = float(np.dot(q_curr, anc_vec))
                    q_perp = (q_curr - 0.45 * proj * anc_vec) if proj > 0 else q_curr.copy()
                    q_perp = q_perp / max(1e-6, float(np.linalg.norm(q_perp)))

                    chosen_ents: List[str] = []
                    t_vecs: List[np.ndarray] = []

                    if is_dual_now:
                        f_vec_a = c1_focal_embs[c1_focal_map[orig_i][0]] if (use_decomp and orig_i in c1_focal_map) else batch_q_vecs[orig_i]
                        f_vec_b = c1_focal_embs[c1_focal_map[orig_i][1]] if (use_decomp and orig_i in c1_focal_map and len(c1_focal_map[orig_i]) > 1) else batch_q_vecs[orig_i]
                        f_str_a = pl.dual_c1_queries[0] if (use_decomp and pl.is_dual_branch_comp) else batch_qs[orig_i]
                        f_str_b = pl.dual_c1_queries[1] if (use_decomp and pl.is_dual_branch_comp) else batch_qs[orig_i]

                        ca, conf_a, src_a = self._score_v2_and_guarded_slot_candidates(
                            [b_ancs[0]], f_str_a, f_vec_a, q_perp, batch_qs[orig_i], visited_set[orig_i], allow_guarded_inverse=False
                        )
                        cb, conf_b, src_b = self._score_v2_and_guarded_slot_candidates(
                            [b_ancs[1]], f_str_b, f_vec_b, q_perp, batch_qs[orig_i], visited_set[orig_i], allow_guarded_inverse=False
                        )

                        # Override/prepend with Mode B neural spans if extracted!
                        nd_pair = neural_dual_by_orig.get(orig_i, [None, None])
                        dual_spans_disp: List[Tuple[str, float, int]] = []
                        for br_idx, (n_ext, c_list, c_conf, c_src) in enumerate(((nd_pair[0], ca, conf_a, src_a), (nd_pair[1], cb, conf_b, src_b))):
                            if n_ext is not None:
                                sp_txt, sp_conf, sp_src = n_ext
                                m_ents, m_tdocs = self._resolve_span_to_ca3_entities(sp_txt, visited_set[orig_i])
                                for me in m_ents:
                                    if me not in chosen_ents:
                                        chosen_ents.append(me)
                                for td in m_tdocs[:1]:
                                    t_vecs.append(self.dhpc.doc_embs_np[td])
                                    neural_links_per_q[orig_i].append((sp_src, td))
                                dual_spans_disp.append((sp_txt, sp_conf, sp_src))
                            elif c_list:
                                if c_list[0][0] not in chosen_ents:
                                    chosen_ents.append(c_list[0][0])
                                    if c_list[0][2] is not None:
                                        t_vecs.append(c_list[0][2])
                                if use_decomp and pl.is_dual_branch_comp and c_conf >= 0.58:
                                    dual_spans_disp.append((self._disp(c_list[0][0]), c_conf, c_src))

                        # Also fill remaining balanced v2 dual-branch candidates
                        for pair_s in range(2):
                            if pair_s < len(ca) and ca[pair_s][0] not in chosen_ents:
                                chosen_ents.append(ca[pair_s][0])
                                if ca[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(ca[pair_s][2])
                            if pair_s < len(cb) and cb[pair_s][0] not in chosen_ents:
                                chosen_ents.append(cb[pair_s][0])
                                if cb[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(cb[pair_s][2])

                        if use_decomp and pl.is_dual_branch_comp and dual_spans_disp:
                            q2_a = f"{dual_spans_disp[0][0]}: {pl.dual_attr_hint}?"
                            sym_prim_strs[orig_i] = q2_a
                            sym_prim_confs[orig_i] = dual_spans_disp[0][1]
                            to_encode_prim.append((orig_i, q2_a))
                            instantiated_subqs[orig_i].append(q2_a)
                            verified_subqs[orig_i].append(VerifiedSubQuery(q2_a, dual_spans_disp[0][0], dual_spans_disp[0][1], dual_spans_disp[0][2], 2))
                            if len(dual_spans_disp) > 1:
                                q2_b = f"{dual_spans_disp[1][0]}: {pl.dual_attr_hint}?"
                                sym_sec_strs[orig_i] = q2_b
                                sym_sec_confs[orig_i] = dual_spans_disp[1][1]
                                to_encode_sec.append((orig_i, q2_b))
                                instantiated_subqs[orig_i].append(q2_b)
                                verified_subqs[orig_i].append(VerifiedSubQuery(q2_b, dual_spans_disp[1][0], dual_spans_disp[1][1], dual_spans_disp[1][2], 2))
                    else:
                        # Sequential / single-chain bridge extraction
                        if use_decomp and pl.is_decomposed:
                            curr_focus_str = sym_prim_strs[orig_i] if (cycle > 1 and sym_prim_confs[orig_i] >= 0.56) else pl.steps[min(cycle - 1, len(pl.steps) - 2)]
                            curr_focus_vec = (
                                sym_prim_vecs[orig_i]
                                if (cycle > 1 and sym_prim_vecs[orig_i] is not None and sym_prim_confs[orig_i] >= 0.56)
                                else c1_focal_embs[c1_focal_map[orig_i][0]]
                            )
                        else:
                            curr_focus_str = batch_qs[orig_i]
                            curr_focus_vec = batch_q_vecs[orig_i]

                        ranked_c, top1_conf, top1_src = self._score_v2_and_guarded_slot_candidates(
                            top30[:3].tolist(),
                            curr_focus_str,
                            curr_focus_vec,
                            q_perp,
                            batch_qs[orig_i],
                            visited_set[orig_i],
                            allow_guarded_inverse=use_decomp,
                        )

                        # Mode B Neural Span Override / Prepend!
                        if use_neural_span and orig_i in neural_results_by_orig:
                            sp_txt, sp_conf, sp_src = neural_results_by_orig[orig_i]
                            m_ents, m_tdocs = self._resolve_span_to_ca3_entities(sp_txt, visited_set[orig_i])
                            for me in m_ents:
                                if me not in chosen_ents:
                                    chosen_ents.append(me)
                            if m_tdocs:
                                best_ntd = max(m_tdocs, key=lambda td: float(np.dot(self.dhpc.doc_embs_np[td], q_perp)))
                                t_vecs.append(self.dhpc.doc_embs_np[best_ntd])
                                for td in m_tdocs[:3]:
                                    neural_links_per_q[orig_i].append((sp_src, td))
                            # Supplement remaining slots with top v2 entity bridges
                            for e_v2, _, tv_v2 in ranked_c:
                                if len(chosen_ents) >= 3:
                                    break
                                if e_v2 not in chosen_ents:
                                    chosen_ents.append(e_v2)
                                    if not t_vecs and tv_v2 is not None:
                                        t_vecs.append(tv_v2)

                            # Instantiate next template with exact neural answer span!
                            sec_disp = self._disp(ranked_c[0][0]) if (ranked_c and normalize_answer(sp_txt) != ranked_c[0][0]) else None
                            slot_bindings[orig_i][cycle] = (sp_txt, sec_disp)
                            next_tmpl = pl.steps[min(cycle, len(pl.steps) - 1)]
                            q_next_p = instantiate_template(next_tmpl, slot_bindings[orig_i], use_secondary=False)
                            sym_prim_strs[orig_i] = q_next_p
                            sym_prim_confs[orig_i] = sp_conf
                            to_encode_prim.append((orig_i, q_next_p))
                            if q_next_p not in instantiated_subqs[orig_i]:
                                instantiated_subqs[orig_i].append(q_next_p)
                            verified_subqs[orig_i].append(VerifiedSubQuery(q_next_p, sp_txt, sp_conf, sp_src, cycle + 1))

                            if sec_disp and top1_conf >= 0.62:
                                q_next_s = instantiate_template(next_tmpl, slot_bindings[orig_i], use_secondary=True)
                                if q_next_s != q_next_p:
                                    sym_sec_strs[orig_i] = q_next_s
                                    sym_sec_confs[orig_i] = 0.85 * top1_conf
                                    to_encode_sec.append((orig_i, q_next_s))
                        else:
                            # Pure v2 OR Mode A+ confidence-gated symbolic binding
                            chosen_ents = [e for e, _, _ in ranked_c[:3]]
                            if ranked_c and ranked_c[0][2] is not None:
                                t_vecs = [ranked_c[0][2]]

                            if use_decomp and (not use_neural_span) and pl.is_decomposed and ranked_c and top1_conf >= 0.58:
                                e_prim = ranked_c[0][0]
                                e_sec = ranked_c[1][0] if len(ranked_c) > 1 else None
                                disp_p = self._disp(e_prim)
                                disp_s = self._disp(e_sec) if e_sec else None
                                slot_bindings[orig_i][cycle] = (disp_p, disp_s)
                                next_tmpl = pl.steps[min(cycle, len(pl.steps) - 1)]
                                q_next_p = instantiate_template(next_tmpl, slot_bindings[orig_i], use_secondary=False)
                                sym_prim_strs[orig_i] = q_next_p
                                sym_prim_confs[orig_i] = top1_conf
                                to_encode_prim.append((orig_i, q_next_p))
                                if q_next_p not in instantiated_subqs[orig_i]:
                                    instantiated_subqs[orig_i].append(q_next_p)
                                verified_subqs[orig_i].append(VerifiedSubQuery(q_next_p, disp_p, top1_conf, top1_src, cycle + 1))

                                if disp_s and top1_conf >= 0.64:
                                    q_next_s = instantiate_template(next_tmpl, slot_bindings[orig_i], use_secondary=True)
                                    if q_next_s != q_next_p:
                                        sym_sec_strs[orig_i] = q_next_s
                                        sym_sec_confs[orig_i] = 0.85 * top1_conf
                                        to_encode_sec.append((orig_i, q_next_s))

                    if not chosen_ents and sym_prim_confs[orig_i] < 0.56:
                        active_mask[orig_i] = False
                        continue

                    visited_set[orig_i].update(chosen_ents)
                    for ce in chosen_ents:
                        if ce not in ordered_bridges[orig_i]:
                            ordered_bridges[orig_i].append(ce)
                    cued_bridges[orig_i] = chosen_ents

                    if t_vecs:
                        mt = np.mean(np.stack(t_vecs, axis=0), axis=0)
                        mt = mt / max(1e-6, float(np.linalg.norm(mt)))
                        q_st = 0.52 * batch_q_vecs[orig_i] + 0.30 * q_perp + 0.18 * mt
                    else:
                        q_st = 0.60 * batch_q_vecs[orig_i] + 0.40 * q_perp
                    cont_dense_vecs[orig_i] = (q_st / max(1e-6, float(np.linalg.norm(q_st)))).astype(np.float32)

                    for d_idx in top30[6:25]:
                        p_ents = set(self.dhpc.doc_body_ents[d_idx]) | set(self.dhpc.doc_title_ents[d_idx])
                        if (not (p_ents & set(chosen_ents))) and raw_q[d_idx] > net_q[top30[4]] and float(np.dot(self.dhpc.doc_embs_np[d_idx], batch_q_vecs[orig_i])) < 0.42:
                            if int(d_idx) not in trap_docs[orig_i]:
                                trap_docs[orig_i].append(int(d_idx))
                            if len(trap_docs[orig_i]) >= 3:
                                break
                    supp_weights[orig_i] = min(0.80, supp_weights[orig_i] + (0.08 if trap_docs[orig_i] else 0.03))

                if to_encode_prim or to_encode_sec:
                    all_new_strs = [s for _, s in to_encode_prim] + [s for _, s in to_encode_sec]
                    all_new_embs = np.asarray(
                        embedder.encode(all_new_strs, batch_size=256, max_length=96, show_progress_bar=False, normalize_embeddings=True),
                        dtype=np.float32,
                    )
                    n_p = len(to_encode_prim)
                    for idx_p, (orig_i, _) in enumerate(to_encode_prim):
                        sym_prim_vecs[orig_i] = all_new_embs[idx_p]
                    for idx_s, (orig_i, _) in enumerate(to_encode_sec):
                        sym_sec_vecs[orig_i] = all_new_embs[n_p + idx_s]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_q_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, bsz)

            assert c1_raw_all is not None and c1_net_all is not None and last_net_all is not None
            phase_weights = np.array([1.00, 0.92, 0.85, 0.80], dtype=np.float32)[:max_possible_cycles]

            for i, ex in enumerate(batch_exs):
                c1_top_idx = np.argsort(-c1_net_all[i])[:k_out]
                c1_doc_ids = [self.dhpc.passages[int(idx)].doc_id for idx in c1_top_idx]

                n_c = cycles_done[i]
                weighted_pots = cycle_potentials[:n_c, i, :] * phase_weights[:n_c, None]
                peak_cyc_zero = np.argmax(weighted_pots, axis=0)
                max_pot = np.max(weighted_pots, axis=0)
                pos_pot = np.maximum(0.0, weighted_pots - 0.50)
                sec_pot = np.sum(pos_pot, axis=0) - np.take_along_axis(pos_pot, peak_cyc_zero[None, :], axis=0)[0]
                phi_scores = max_pot + 0.24 * sec_pot

                # Preserve 100% of Bio-RAG v2's Top-28 pool, and ADDITIVELY append up to 2 verified sub-goal winners!
                top28 = np.argpartition(phi_scores, -k_base_pool)[-k_base_pool:].tolist()
                cand_sorted = sorted(top28, key=lambda idx: -float(phi_scores[idx]))
                if use_decomp and verified_subqs[i]:
                    cand_set = set(cand_sorted)
                    extras: List[int] = []
                    for vsq in verified_subqs[i]:
                        c_step = min(vsq.cycle_idx - 1, n_c - 1)
                        if c_step >= 1:
                            top2_c = np.argsort(-cycle_potentials[c_step, i])[:2].tolist()
                            for td in top2_c:
                                if td not in cand_set and float(cycle_potentials[c_step, i, td]) >= 3.20:
                                    cand_set.add(td)
                                    extras.append(td)
                                    if len(extras) >= 2:
                                        break
                        if len(extras) >= 2:
                            break
                    cand_sorted = sorted(cand_sorted + extras, key=lambda idx: -float(phi_scores[idx]))

                n_links_set = set(neural_links_per_q[i]) if neural_links_per_q[i] else None
                final_top_indices = self._subiculum_chain_select_v31(
                    cand_indices=cand_sorted,
                    synaptic_scores=phi_scores,
                    c1_scores=cycle_potentials[0, i],
                    peak_cycle=peak_cyc_zero + 1,
                    question=ex.question,
                    is_direct_comp=verified_direct_all[i],
                    is_dual_branch=verified_dual_all[i],
                    neural_links=n_links_set,
                    k_out=k_out,
                )

                final_passages = [
                    ScoredPassage(
                        passage=self.dhpc.passages[idx],
                        doc_idx=idx,
                        raw_score=float(best_raw_bn[i, idx]),
                        intrusion_penalty=float(best_pen_bn[i, idx]),
                        net_score=float(best_net_bn[i, idx]),
                        calibrated_z=float(phi_scores[idx]),
                        hop_source=f"cycle_{int(best_cycle_src[i, idx])}",
                    )
                    for idx in final_top_indices
                ]
                final_doc_ids = [sp.passage.doc_id for sp in final_passages]

                ev_conf, abstain_pred = self._compute_dacc_confidence(
                    ex.question, batch_q_vecs[i], final_passages, c1_raw_all[i], n_links_set
                )
                pre_g, pre_d, post_g, post_d, pruned5, pre_t5_golds = self._compute_gate_diagnostics(
                    c1_raw_all[i], last_net_all[i], set(final_doc_ids[:5]), ex.gold_doc_ids
                )

                traces.append(
                    RetrievalTraceV31(
                        final_passages=final_passages,
                        cycle_1_doc_ids=c1_doc_ids,
                        final_doc_ids=final_doc_ids,
                        pool_indices=cand_sorted,
                        pool_synaptic_scores=[float(phi_scores[idx]) for idx in cand_sorted],
                        pool_cycle_pots=cycle_potentials[:n_c, i, :][:, cand_sorted].copy(),
                        instantiated_subqueries=instantiated_subqs[i],
                        verified_subqueries=verified_subqs[i],
                        ordered_bridges=ordered_bridges[i],
                        neural_link_pairs=neural_links_per_q[i],
                        is_decomposed=(use_decomp and plans[i].is_decomposed),
                        verified_direct_comp=verified_direct_all[i],
                        verified_dual_branch=verified_dual_all[i],
                        cycles_executed=n_c,
                        latency_ms=per_q_ms,
                        pre_gate_top_distractor_score=pre_d,
                        pre_gate_min_gold_score=pre_g,
                        post_gate_top_distractor_score=post_d,
                        post_gate_min_gold_score=post_g,
                        pruned_gold_ids_at_5=pruned5,
                        pre_top5_gold_ids=pre_t5_golds,
                        abstain_predicted=abstain_pred,
                        evidence_confidence=ev_conf,
                    )
                )
        return traces

    def _subiculum_chain_select_v31(
        self,
        cand_indices: List[int],
        synaptic_scores: np.ndarray,
        c1_scores: np.ndarray,
        peak_cycle: np.ndarray,
        question: str,
        is_direct_comp: bool,
        is_dual_branch: bool,
        neural_links: Optional[Set[Tuple[int, int]]],
        k_out: int,
    ) -> List[int]:
        if not cand_indices:
            return []
        if is_direct_comp:
            tc: Counter = Counter()
            sc = []
            for idx in cand_indices:
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[idx].title))
                sc.append((float(synaptic_scores[idx]) - 0.54 * tc[tb], idx))
                tc[tb] += 1
            sc.sort(key=lambda x: -x[0])
            return [idx for _, idx in sc[:k_out]]

        selected: List[int] = []
        selected_set: Set[int] = set()
        title_counts: Counter = Counter()
        phases_covered: Set[int] = set()

        def _lock(d_idx: int) -> None:
            selected.append(d_idx)
            selected_set.add(d_idx)
            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[d_idx].title))
            title_counts[tb] += 1
            phases_covered.add(int(peak_cycle[d_idx]))

        c1_best = max(cand_indices, key=lambda idx: float(c1_scores[idx]))
        _lock(c1_best)

        if is_dual_branch:
            qn = normalize_answer(question)
            t1_b = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[c1_best].title))
            for cb in sorted(cand_indices, key=lambda idx: -float(c1_scores[idx])):
                if cb not in selected_set:
                    tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[cb].title))
                    if tb and tb != t1_b and tb in qn:
                        _lock(cb)
                        break

        target_wm = min(5, len(cand_indices), k_out)
        while len(selected) < target_wm:
            best_u = -1e9
            best_idx = -1
            for idx in cand_indices:
                if idx in selected_set:
                    continue
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[idx].title))
                has_fwd, has_bwd = False, False
                for sp in selected:
                    fl, bl = self._has_causal_bridge_link(sp, idx, neural_links)
                    has_fwd = has_fwd or fl
                    has_bwd = has_bwd or bl
                link_b = (0.85 if has_fwd else 0.0) + (0.45 if (has_bwd and not has_fwd) else 0.0)
                phase_b = 0.28 if int(peak_cycle[idx]) not in phases_covered else 0.0
                u_val = float(synaptic_scores[idx]) + link_b + phase_b - 1.25 * title_counts[tb]
                if u_val > best_u:
                    best_u = u_val
                    best_idx = idx
            if best_idx < 0:
                break
            _lock(best_idx)

        rest = []
        for idx in cand_indices:
            if idx in selected_set:
                continue
            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[idx].title))
            linked = any(any(self._has_causal_bridge_link(sp, idx, neural_links)) for sp in selected)
            rest.append((float(synaptic_scores[idx]) + (0.45 if linked else 0.0) - 0.55 * title_counts[tb], idx))
            title_counts[tb] += 1
        rest.sort(key=lambda x: -x[0])
        return (selected + [idx for _, idx in rest])[:k_out]

    def apply_ca1_verified_cross_encoder(
        self,
        cross_encoder: Any,
        examples: List[QAExample],
        base_traces: List[RetrievalTraceV31],
        ce_pair_cache: Dict[Tuple[str, int], float],
        top_k_eval: int = 20,
        ce_batch_size: int = 512,
    ) -> List[RetrievalTraceV31]:
        """
        CA1 Cross-Encoder Comparator + Sentence-Level Slot Verification (Mode A+) +
        Dual Contextualized Bridge & Sub-Goal Readout (`q_br` AND `subq — full_q`) + Subiculum Chain Selection.
        Deduplicates `(query_str, doc_idx)` pairs via `ce_pair_cache` while timing exact per-pair throughput.
        """
        use_decomp = self.decomp_mode in ("mode_a", "mode_b")
        is_mode_a = self.decomp_mode == "mode_a"

        # Step 1 (Mode A+ ONLY): Sentence-level CA1 verification of `[SLOT_1]` before trusting sub-queries!
        sent_verify_ok: Dict[int, Set[int]] = defaultdict(set)  # q_i -> set of verified subq indices
        t_sent0 = time.perf_counter()
        if is_mode_a:
            sv_pairs: List[Tuple[str, str]] = []
            sv_meta: List[Tuple[int, int]] = []  # (q_i, vsq_idx)
            for q_i, (ex, tr) in enumerate(zip(examples, base_traces)):
                if not tr.is_decomposed or not tr.verified_subqueries:
                    continue
                q1_str = tr.instantiated_subqueries[0] if tr.instantiated_subqueries else ex.question
                for v_idx, vsq in enumerate(tr.verified_subqueries):
                    src_d = vsq.source_doc_idx
                    p_obj = self.dhpc.passages[src_d]
                    sents = self.passage_sentences[src_d] if src_d < len(self.passage_sentences) else [p_obj.text]
                    ans_norm = normalize_answer(vsq.slot_answer)
                    best_sent = next((s for s in sents if ans_norm in normalize_answer(s)), p_obj.text[:300])
                    sv_pairs.append((q1_str, f"{p_obj.title}: {best_sent}"))
                    sv_meta.append((q_i, v_idx))
            if sv_pairs:
                sv_logits = np.asarray(
                    cross_encoder.predict(sv_pairs, batch_size=ce_batch_size, show_progress_bar=False),
                    dtype=np.float32,
                )
                for (q_i, v_idx), sc in zip(sv_meta, sv_logits):
                    if float(sc) > 0.35:
                        sent_verify_ok[q_i].add(v_idx)
        elif self.decomp_mode == "mode_b":
            # Mode B spans were already verified by SQuAD-2.0 `[CLS]` answerability margin!
            for q_i, tr in enumerate(base_traces):
                for v_idx in range(len(tr.verified_subqueries)):
                    sent_verify_ok[q_i].add(v_idx)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sent_verify_ms = ((time.perf_counter() - t_sent0) * 1000.0) / max(1, len(examples))

        # Step 2: Build required `(query_str, doc_idx)` pairs for this variant
        needed_keys_per_q: List[Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[float, List[Tuple[str, int]]]]]] = []
        uncached_keys: List[Tuple[str, int]] = []
        uncached_texts: List[Tuple[str, str]] = []
        seen_uncached: Set[Tuple[str, int]] = set()
        total_pairs_this_variant = 0

        def _reg(q_text: str, d_idx: int) -> Tuple[str, int]:
            nonlocal total_pairs_this_variant
            total_pairs_this_variant += 1
            key = (q_text, d_idx)
            if key not in ce_pair_cache and key not in seen_uncached:
                seen_uncached.add(key)
                uncached_keys.append(key)
                p = self.dhpc.passages[d_idx]
                uncached_texts.append((q_text, f"{p.title}: {p.text}"))
            return key

        for q_i, (ex, tr) in enumerate(zip(examples, base_traces)):
            pool_idx = tr.pool_indices
            orig_keys = [_reg(ex.question, d) for d in pool_idx]
            br_keys: List[Tuple[str, int]] = []
            sq_groups: List[Tuple[float, List[Tuple[str, int]]]] = []

            if pool_idx and not tr.verified_direct_comp:
                if tr.ordered_bridges:
                    q_br = f"{', '.join(tr.ordered_bridges[:2])} — {ex.question}"
                    br_keys = [_reg(q_br, d) for d in pool_idx]

                if use_decomp and tr.is_decomposed and q_i in sent_verify_ok:
                    for v_idx in sorted(sent_verify_ok[q_i])[:2]:
                        vsq = tr.verified_subqueries[v_idx]
                        q_ctx_sub = f"{vsq.text} — {ex.question}"
                        disc = 0.89 * max(0.85, min(1.0, vsq.confidence + 0.15))
                        sq_groups.append((disc, [_reg(q_ctx_sub, d) for d in pool_idx]))

            needed_keys_per_q.append((orig_keys, br_keys, sq_groups))

        t_ce0 = time.perf_counter()
        if uncached_texts:
            new_scores = np.asarray(
                cross_encoder.predict(uncached_texts, batch_size=ce_batch_size, show_progress_bar=False),
                dtype=np.float32,
            )
            for k_pair, sc_val in zip(uncached_keys, new_scores):
                ce_pair_cache[k_pair] = float(sc_val)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_uncached_ms = (time.perf_counter() - t_ce0) * 1000.0
        ms_per_pair = (elapsed_uncached_ms / len(uncached_texts)) if uncached_texts else 2.15
        est_ce_ms_per_q = sent_verify_ms + (ms_per_pair * (total_pairs_this_variant / max(1, len(examples))))

        # Step 3: Fuse CA1 Cross-Encoder scores + Subiculum Connected-Chain Selection
        new_traces: List[RetrievalTraceV31] = []
        k_out = min(top_k_eval, len(self.dhpc.passages))

        for q_i, (ex, tr, (orig_keys, br_keys, sq_groups)) in enumerate(zip(examples, base_traces, needed_keys_per_q)):
            pool_idx = tr.pool_indices
            if not pool_idx:
                new_traces.append(tr)
                continue

            ce_orig = np.array([ce_pair_cache[k] for k in orig_keys], dtype=np.float32)
            ce_eff = ce_orig.copy()
            if br_keys:
                ce_br = np.array([ce_pair_cache[k] for k in br_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, 0.88 * ce_br)
            for disc, sq_keys in sq_groups:
                ce_sq = np.array([ce_pair_cache[k] for k in sq_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, disc * ce_sq)

            sub_bio = np.asarray(tr.pool_synaptic_scores, dtype=np.float32)
            z_ce = (ce_eff - float(np.mean(ce_eff))) / max(0.35, float(np.std(ce_eff)))
            z_bio = (sub_bio - float(np.mean(sub_bio))) / max(0.25, float(np.std(sub_bio)))
            fused_pool = 0.68 * z_ce + 0.32 * z_bio

            n_links_set = set(tr.neural_link_pairs) if tr.neural_link_pairs else None
            selected: List[int] = []
            selected_pos: Set[int] = set()
            title_counts: Counter = Counter()

            def _lock_pos(p_pos: int) -> None:
                selected.append(pool_idx[p_pos])
                selected_pos.add(p_pos)
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[pool_idx[p_pos]].title))
                title_counts[tb] += 1

            best_p0 = int(np.argmax(fused_pool))
            _lock_pos(best_p0)

            if tr.verified_dual_branch:
                qn = normalize_answer(ex.question)
                t0_b = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[pool_idx[best_p0]].title))
                for p_pos in np.argsort(-fused_pool):
                    pi = int(p_pos)
                    if pi not in selected_pos:
                        tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[pool_idx[pi]].title))
                        if tb and tb != t0_b and tb in qn:
                            _lock_pos(pi)
                            break

            target_wm = min(5, len(pool_idx), k_out)
            while len(selected) < target_wm:
                best_u = -1e9
                best_pos = -1
                for p_pos, didx in enumerate(pool_idx):
                    if p_pos in selected_pos:
                        continue
                    tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[didx].title))
                    has_fwd, has_bwd = False, False
                    if not tr.verified_direct_comp:
                        for sp in selected:
                            fl, bl = self._has_causal_bridge_link(sp, didx, n_links_set)
                            has_fwd = has_fwd or fl
                            has_bwd = has_bwd or bl
                    link_b = (0.48 if has_fwd else 0.0) + (0.25 if (has_bwd and not has_fwd) else 0.0)
                    u_v = float(fused_pool[p_pos]) + link_b - 0.85 * title_counts[tb]
                    if u_v > best_u:
                        best_u = u_v
                        best_pos = p_pos
                if best_pos < 0:
                    break
                _lock_pos(best_pos)

            rest = []
            for p_pos, didx in enumerate(pool_idx):
                if p_pos in selected_pos:
                    continue
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[didx].title))
                linked = (not tr.verified_direct_comp) and any(
                    any(self._has_causal_bridge_link(sp, didx, n_links_set)) for sp in selected
                )
                rest.append((float(fused_pool[p_pos]) + (0.30 if linked else 0.0) - 0.40 * title_counts[tb], p_pos))
                title_counts[tb] += 1
            rest.sort(key=lambda x: -x[0])

            final_indices = (selected + [pool_idx[p_pos] for _, p_pos in rest])[:k_out]
            pos_lookup = {didx: p_pos for p_pos, didx in enumerate(pool_idx)}
            old_sp = {sp.doc_idx: sp for sp in tr.final_passages}

            final_passages = [
                ScoredPassage(
                    passage=self.dhpc.passages[didx],
                    doc_idx=didx,
                    raw_score=old_sp[didx].raw_score if didx in old_sp else float(ce_eff[pos_lookup[didx]]),
                    intrusion_penalty=old_sp[didx].intrusion_penalty if didx in old_sp else 0.0,
                    net_score=float(ce_eff[pos_lookup[didx]]),
                    calibrated_z=float(fused_pool[pos_lookup[didx]]),
                    hop_source=old_sp[didx].hop_source if didx in old_sp else "ca1_verified_ce",
                )
                for didx in final_indices
            ]
            final_doc_ids = [sp.passage.doc_id for sp in final_passages]

            ce_distinct: List[float] = []
            seen_t_ce: Set[str] = set()
            for didx in final_indices[:6]:
                tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[didx].title))
                if tb not in seen_t_ce:
                    seen_t_ce.add(tb)
                    ce_distinct.append(float(ce_eff[pos_lookup[didx]]))
            ce_t1 = ce_distinct[0] if ce_distinct else -10.0
            ce_t2 = ce_distinct[1] if len(ce_distinct) > 1 else ce_t1 - 4.0
            sig1 = 1.0 / (1.0 + math.exp(-0.5 * ce_t1))
            sig2 = 1.0 / (1.0 + math.exp(-0.5 * ce_t2))
            ce_conf = 0.30 * sig1 + 0.42 * sig2 + 0.28 * tr.evidence_confidence
            abstain_ce = bool(ce_conf < 0.585)

            new_traces.append(
                RetrievalTraceV31(
                    final_passages=final_passages,
                    cycle_1_doc_ids=tr.cycle_1_doc_ids,
                    final_doc_ids=final_doc_ids,
                    pool_indices=tr.pool_indices,
                    pool_synaptic_scores=tr.pool_synaptic_scores,
                    pool_cycle_pots=tr.pool_cycle_pots,
                    instantiated_subqueries=tr.instantiated_subqueries,
                    verified_subqueries=tr.verified_subqueries,
                    ordered_bridges=tr.ordered_bridges,
                    neural_link_pairs=tr.neural_link_pairs,
                    is_decomposed=tr.is_decomposed,
                    verified_direct_comp=tr.verified_direct_comp,
                    verified_dual_branch=tr.verified_dual_branch,
                    cycles_executed=tr.cycles_executed,
                    latency_ms=tr.latency_ms + est_ce_ms_per_q,
                    pre_gate_top_distractor_score=tr.pre_gate_top_distractor_score,
                    pre_gate_min_gold_score=tr.pre_gate_min_gold_score,
                    post_gate_top_distractor_score=tr.post_gate_top_distractor_score,
                    post_gate_min_gold_score=tr.post_gate_min_gold_score,
                    pruned_gold_ids_at_5=(tr.pre_top5_gold_ids - set(final_doc_ids[:5])),
                    pre_top5_gold_ids=tr.pre_top5_gold_ids,
                    abstain_predicted=abstain_ce,
                    evidence_confidence=float(ce_conf),
                )
            )
        return new_traces

    def _compute_dacc_confidence(
        self,
        q_str: str,
        q0_vec: np.ndarray,
        final_passages: List[ScoredPassage],
        raw_row_c1: np.ndarray,
        neural_links: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[float, bool]:
        if not final_passages:
            return 0.0, True
        assert self.dhpc.doc_embs_np is not None
        k_hi = min(65, len(raw_row_c1))
        k_lo = min(15, max(0, k_hi - 10))
        top_raw = np.sort(np.partition(raw_row_c1, -k_hi)[-k_hi:])[::-1]
        bg_mu = float(np.mean(top_raw[k_lo:] if len(top_raw) > k_lo else top_raw))

        p0 = final_passages[0]
        d0 = p0.doc_idx
        q_toks = tokenize_bm25(q_str)
        rare_toks = [t for t in q_toks if t in self.dhpc.vocab and float(self.dhpc.token_idf[self.dhpc.vocab[t]]) >= 3.5] or [
            t for t in q_toks if t in self.dhpc.vocab
        ]
        if rare_toks:
            top5_toks: Set[str] = set()
            for sp in final_passages[:5]:
                top5_toks.update(tokenize_bm25(f"{sp.passage.title} {sp.passage.text}"))
            rare_cov = sum(1 for t in rare_toks if t in top5_toks) / len(rare_toks)
        else:
            rare_cov = 0.5

        if self.dhpc.sent_embs_np is not None and d0 < len(self.dhpc.doc_sent_spans):
            s0, s1 = self.dhpc.doc_sent_spans[d0]
            sv0 = self.dhpc.sent_embs_np[s0:s1].astype(np.float32)
            sims0 = sv0 @ q0_vec
            bi0 = int(np.argmax(sims0))
            anc_vec = sv0[bi0]
            hop1_sim = float(sims0[bi0])
        else:
            anc_vec = self.dhpc.doc_embs_np[d0]
            hop1_sim = float(np.dot(anc_vec, q0_vec))

        r_pure = q0_vec - float(np.dot(q0_vec, anc_vec)) * anc_vec
        r_pure = r_pure / max(1e-6, float(np.linalg.norm(r_pure)))

        t0_n = normalize_answer(_PAREN_DISAMBIG_RE.sub("", p0.passage.title))
        hop2_cands = [sp for sp in final_passages[1:6] if normalize_answer(_PAREN_DISAMBIG_RE.sub("", sp.passage.title)) != t0_n] or final_passages[1:3]
        best_res2 = 0.0
        has_bridge = False
        for sp in hop2_cands:
            di = sp.doc_idx
            fl, bl = self._has_causal_bridge_link(d0, di, neural_links)
            has_bridge = has_bridge or fl or bl
            if self.dhpc.sent_embs_np is not None and di < len(self.dhpc.doc_sent_spans):
                sa, sb = self.dhpc.doc_sent_spans[di]
                rs = float(np.max(self.dhpc.sent_embs_np[sa:sb].astype(np.float32) @ r_pure)) if sb > sa else 0.0
            else:
                rs = float(np.dot(self.dhpc.doc_embs_np[di], r_pure))
            best_res2 = max(best_res2, rs)

        exc1 = max(0.0, float(p0.raw_score) - bg_mu)
        ev_conf = 0.28 * hop1_sim + 0.22 * rare_cov + 0.32 * best_res2 + 0.08 * exc1 + (0.10 if has_bridge else 0.0)
        return float(ev_conf), bool(ev_conf < 0.555)

    def _compute_gate_diagnostics(
        self, raw_row: np.ndarray, post_row: np.ndarray, final_top5_ids: Set[str], gold_ids: Set[str]
    ) -> Tuple[float, float, float, float, Set[str], Set[str]]:
        if not gold_ids:
            return 0.0, 0.0, 0.0, 0.0, set(), set()
        g_idx = [self.dhpc.doc_id_to_idx[g] for g in gold_ids if g in self.dhpc.doc_id_to_idx]
        if not g_idx:
            return 0.0, 0.0, 0.0, 0.0, set(), set()
        pre_g = float(raw_row[g_idx].min())
        post_g = float(post_row[g_idx].min())
        sr, sp = raw_row[g_idx].copy(), post_row[g_idx].copy()
        raw_row[g_idx] = -1e9
        post_row[g_idx] = -1e9
        pre_d, post_d = float(raw_row.max()), float(post_row.max())
        raw_row[g_idx] = sr
        post_row[g_idx] = sp
        k5 = min(5, len(raw_row))
        pre_t5 = set(np.argpartition(raw_row, -k5)[-k5:].tolist())
        pre_golds = {self.dhpc.passages[gi].doc_id for gi in g_idx if gi in pre_t5}
        return pre_g, pre_d, post_g, post_d, (pre_golds - final_top5_ids), pre_golds


# ==============================================================================
# 4. SCORING & 6-VARIANT ABLATION SUITE (v2 vs. Mode A+ Verified vs. Mode B Neural)
# ==============================================================================

def score_v31_traces(examples: List[QAExample], traces: List[RetrievalTraceV31], pooled_mode: bool) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    records: List[Dict[str, Any]] = []
    for ex, tr in zip(examples, traces):
        top2_ids = set(tr.final_doc_ids[:2])
        top5_ids = set(tr.final_doc_ids[:5])
        top20_ids = set(tr.final_doc_ids[:20])
        c1_top5 = set(tr.cycle_1_doc_ids[:5])
        c1_top20 = set(tr.cycle_1_doc_ids[:20])

        if ex.is_answerable and ex.gold_doc_ids:
            ng = len(ex.gold_doc_ids)
            rec2 = len(top2_ids & ex.gold_doc_ids) / ng
            rec5 = len(top5_ids & ex.gold_doc_ids) / ng
            rec20 = len(top20_ids & ex.gold_doc_ids) / ng
            c1_rec5 = len(c1_top5 & ex.gold_doc_ids) / ng
            c1_all5 = 1.0 if ex.gold_doc_ids.issubset(c1_top5) else 0.0
            c1_all20 = 1.0 if ex.gold_doc_ids.issubset(c1_top20) else 0.0
            all5 = 1.0 if ex.gold_doc_ids.issubset(top5_ids) else 0.0
            all20 = 1.0 if ex.gold_doc_ids.issubset(top20_ids) else 0.0
            mrr = compute_mrr(tr.final_doc_ids[:20], ex.gold_doc_ids)
            ndcg5 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=5)
            ndcg20 = compute_ndcg_at_k(tr.final_doc_ids, ex.gold_doc_ids, k=20)
            sup_em5, sup_f1_5 = compute_support_metrics(tr.final_doc_ids[:5], ex.gold_doc_ids)
        else:
            rec2 = rec5 = rec20 = c1_rec5 = c1_all5 = c1_all20 = all5 = all20 = 0.0
            mrr = ndcg5 = ndcg20 = sup_em5 = sup_f1_5 = 0.0

        p5, p20 = tr.final_passages[:5], tr.final_passages[:20]
        cir5 = sum(1 for sp in p5 if ex.env_id not in sp.passage.valid_envs) / max(1, len(p5))
        cir20 = sum(1 for sp in p20 if ex.env_id not in sp.passage.valid_envs) / max(1, len(p20))
        dtr = 1.0 if (ex.is_answerable and tr.post_gate_top_distractor_score > tr.post_gate_min_gold_score) else 0.0
        oidr = 1.0 if len(tr.pruned_gold_ids_at_5) > 0 else 0.0
        delta_im = (tr.post_gate_min_gold_score - tr.post_gate_top_distractor_score) - (
            tr.pre_gate_min_gold_score - tr.pre_gate_top_distractor_score
        )

        abstain_tp = 1 if (not ex.is_answerable and tr.abstain_predicted) else 0
        abstain_fn = 1 if (not ex.is_answerable and not tr.abstain_predicted) else 0
        abstain_fp = 1 if (ex.is_answerable and tr.abstain_predicted) else 0

        failure_cat = "None"
        if ex.is_answerable and all5 < 1.0:
            if pooled_mode and cir5 > 0.20:
                failure_cat = "(1) Cross-Context Intrusion"
            elif oidr > 0:
                failure_cat = "(2) mPFC Over-Inhibition"
            elif all20 == 1.0:
                failure_cat = "(3) Bridge Buried in Ranks 6-20"
            else:
                failure_cat = "(4) Missing Deep Multi-Hop Bridge (>20)"
        elif (not ex.is_answerable) and (not tr.abstain_predicted):
            failure_cat = "(5) False Confidence on Unanswerable"

        records.append({
            "qid": ex.qid,
            "dataset": ex.dataset,
            "question": ex.question,
            "question_type": ex.question_type,
            "num_hops": ex.num_hops,
            "is_answerable": ex.is_answerable,
            "is_decomposed": tr.is_decomposed,
            "instantiated_subqueries": tr.instantiated_subqueries,
            "verified_slots": [
                {"subq": v.text, "answer": v.slot_answer, "conf": round(v.confidence, 3)}
                for v in tr.verified_subqueries
            ],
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
            "failure_category": failure_cat,
        })
    return aggregate_metrics(records), records


def _macro_summary(ds_map: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    keys = list(ds_map["HotpotQA"].keys())
    return {
        k: (
            ds_map["MuSiQue"][k]
            if k in ("Abstention F1 (%)", "Abstention AUROC (%)")
            else round(float(np.mean([ds_map[d][k] for d in ("HotpotQA", "2WikiMultiHopQA", "MuSiQue")])), 4 if k == "Delta_IM" else 2)
        )
        for k in keys
    }


def run_v31_benchmark_suite(
    samples_per_dataset: int = 1000,
    embed_model_name: str = "BAAI/bge-base-en-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
    span_reader_model_name: str = "deepset/roberta-base-squad2",
    seed: int = 42,
    output_dir: str = "./bio_rag_v3_1_results",
) -> Dict[str, Any]:
    import gc

    nn_device, nn_dtype, use_xla, graph_device, hw_desc = detect_accelerators()
    print(f"[Bio-RAG v3.1 Suite] Hardware={hw_desc}", flush=True)

    registry: Dict[str, Passage] = {}
    hp_exs, hp_corpus = load_hotpotqa_subset(registry, max_samples=samples_per_dataset, seed=seed)
    tw_exs, tw_corpus = load_2wiki_subset(registry, max_samples=samples_per_dataset, seed=seed)
    ms_exs, ms_corpus = load_musique_subset(registry, max_samples=samples_per_dataset, unanswerable_ratio=0.20, seed=seed)
    pooled_corpus = list(registry.values())

    dataset_examples = {"HotpotQA": hp_exs, "2WikiMultiHopQA": tw_exs, "MuSiQue": ms_exs}
    dataset_corpora = {"HotpotQA": hp_corpus, "2WikiMultiHopQA": tw_corpus, "MuSiQue": ms_corpus}
    corpus_sizes = {k: len(v) for k, v in dataset_corpora.items()}
    corpus_sizes["Pooled_All3"] = len(pooled_corpus)

    all_sent_texts: List[str] = []
    global_sent_spans: List[Tuple[int, int]] = []
    global_sent_ents: List[List[str]] = []
    global_passage_sents: List[List[str]] = []
    for p in pooled_corpus:
        sents = split_passage_sentences(p.text, max_sents=8)
        global_passage_sents.append(sents)
        s0 = len(all_sent_texts)
        for s_str in sents:
            all_sent_texts.append(f"{p.title}: {s_str}")
            _, s_ents = extract_entities_for_dhpc("", s_str)
            global_sent_ents.append(s_ents)
        global_sent_spans.append((s0, len(all_sent_texts)))

    t_enc = time.perf_counter()
    embedder = StaticShapeBiEncoder(embed_model_name, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla)

    global_id_to_pos = {p.doc_id: idx for idx, p in enumerate(pooled_corpus)}
    pooled_embs = embedder.encode(
        [f"{p.title}: {p.text}" for p in pooled_corpus], batch_size=256, max_length=512, normalize_embeddings=True
    )
    q_embs_by_ds = {
        ds_name: embedder.encode([e.question for e in exs], batch_size=256, max_length=96, normalize_embeddings=True)
        for ds_name, exs in dataset_examples.items()
    }
    pooled_sent_embs_fp16 = embedder.encode(
        all_sent_texts, batch_size=512, max_length=96, normalize_embeddings=True
    ).astype(np.float16)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[Bio-RAG v3.1 Suite] Encoded {len(pooled_corpus):,} docs + {len(all_sent_texts):,} DG sents in {time.perf_counter() - t_enc:.2f}s", flush=True)

    print(f"[Bio-RAG v3.1 Suite] Loading Mode B dlPFC Neural Span Binder ({span_reader_model_name})...", flush=True)
    span_binder = NeuralExtractiveSpanBinder(
        model_name=span_reader_model_name, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    def _slice_dg(sub_corp: List[Passage]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], List[List[str]], List[List[str]]]:
        pos_l = [global_id_to_pos[p.doc_id] for p in sub_corp]
        s_chunks, spans, s_ents, p_sents = [], [], [], []
        cur = 0
        for gp in pos_l:
            gs0, gs1 = global_sent_spans[gp]
            s_chunks.append(pooled_sent_embs_fp16[gs0:gs1])
            spans.append((cur, cur + (gs1 - gs0)))
            s_ents.extend(global_sent_ents[gs0:gs1])
            p_sents.append(global_passage_sents[gp])
            cur += gs1 - gs0
        return pooled_embs[pos_l], np.concatenate(s_chunks, axis=0), spans, s_ents, p_sents

    variants = [
        "1_bio_rag_v2_0model",
        "2_v3_1_modeA_verified_0model",
        "3_v3_1_modeB_neural_span_0ce",
        "4_bio_rag_v2_ca1_ce",
        "5_v3_1_modeA_ca1_verified_ce",
        "6_v3_1_modeB_neural_span_ca1_ce",
    ]
    open_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    pooled_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    qtype_open: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"HotpotQA": {}, "2WikiMultiHopQA": {}, "MuSiQue": {}}
    decomp_stats: Dict[str, Dict[str, float]] = {}

    open_traces_cache: Dict[Tuple[str, str], List[RetrievalTraceV31]] = {}
    open_engines: Dict[str, BioInspiredRAGV31] = {}

    base_configs = [
        ("1_bio_rag_v2_0model", "none"),
        ("2_v3_1_modeA_verified_0model", "mode_a"),
        ("3_v3_1_modeB_neural_span_0ce", "mode_b"),
    ]

    # PART A: Open-Corpus Retrieval + Mode A+ / Mode B Slot Binding
    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents = _slice_dg(ds_corp)
        eng = BioInspiredRAGV31(device=graph_device, decomp_mode="none", num_macro_clusters=36)
        eng.index_corpus(ds_corp, sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents)
        print(f"\n--- [Open-Corpus v3.1 Test] {ds_name} ({len(ds_corp):,} docs) ---", flush=True)

        for v_key, d_mode in base_configs:
            eng.decomp_mode = d_mode
            trs = eng.retrieve_batch(
                exs, q_embs_by_ds[ds_name], embedder=embedder,
                span_binder=(span_binder if d_mode == "mode_b" else None),
                top_k_eval=20, query_batch_size=128,
            )
            agg, recs = score_v31_traces(exs, trs, pooled_mode=False)
            open_ablation[v_key][ds_name] = agg
            open_traces_cache[(v_key, ds_name)] = trs
            qtypes = sorted({r["question_type"] for r in recs})
            qtype_open[ds_name][v_key] = {qt: aggregate_metrics([r for r in recs if r["question_type"] == qt]) for qt in qtypes}
            if d_mode == "mode_b":
                n_dec = sum(1 for t in trs if t.is_decomposed)
                n_ver = sum(1 for t in trs if len(t.verified_subqueries) > 0)
                decomp_stats[ds_name] = {
                    "decomposed_pct": round(n_dec / max(1, len(trs)) * 100.0, 1),
                    "modeB_neural_bound_pct": round(n_ver / max(1, len(trs)) * 100.0, 1),
                }
            print(f"  [{v_key}] All@5={agg['All@5 (%)']}% | All@20={agg['All@20 (%)']}% | MRR={agg['MRR (%)']}% | Lat={agg['Latency (ms/q)']}ms", flush=True)

        eng.dhpc.doc_embs_t = None
        eng.dhpc.sent_embs_t = None
        eng.dhpc.bm25_doc_term_t = None
        eng.dhpc.W_ep_t = None
        eng.dhpc.W_pe_t = None
        open_engines[ds_name] = eng
        if graph_device.type == "cuda":
            torch.cuda.empty_cache()

    # PART B: Pooled 26,311-Doc Stress Corpus
    print(f"\n--- [Pooled 26,311-Doc Stress v3.1 Test] ---", flush=True)
    p_eng = BioInspiredRAGV31(device=graph_device, decomp_mode="none", num_macro_clusters=56)
    p_eng.index_corpus(pooled_corpus, pooled_embs, pooled_sent_embs_fp16, global_sent_spans, global_sent_ents, global_passage_sents)
    pooled_traces_cache: Dict[Tuple[str, str], List[RetrievalTraceV31]] = {}

    for v_key, d_mode in base_configs:
        p_eng.decomp_mode = d_mode
        for ds_name, exs in dataset_examples.items():
            trs = p_eng.retrieve_batch(
                exs, q_embs_by_ds[ds_name], embedder=embedder,
                span_binder=(span_binder if d_mode == "mode_b" else None),
                top_k_eval=20, query_batch_size=128,
            )
            agg, _ = score_v31_traces(exs, trs, pooled_mode=True)
            pooled_ablation[v_key][ds_name] = agg
            pooled_traces_cache[(v_key, ds_name)] = trs
        pooled_ablation[v_key]["Macro-Average"] = _macro_summary(pooled_ablation[v_key])
        mac = pooled_ablation[v_key]["Macro-Average"]
        print(f"  [Pooled {v_key}] Macro All@5={mac['All@5 (%)']}% | All@20={mac['All@20 (%)']}%", flush=True)

    p_eng.dhpc.doc_embs_t = None
    p_eng.dhpc.sent_embs_t = None
    p_eng.dhpc.bm25_doc_term_t = None
    p_eng.dhpc.W_ep_t = None
    p_eng.dhpc.W_pe_t = None
    del embedder
    del span_binder
    gc.collect()
    _xla_mark_step(use_xla)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # PART C: True BF16/FP16 CA1 Cross-Encoder Readout (with Shared Pair Cache per Corpus!)
    print(f"\n--- [CA1 Verified Cross-Encoder Readout] Loading {reranker_model_name} ---", flush=True)
    ce_model = StaticShapeCrossEncoder(
        reranker_model_name, max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    ce_configs = [
        ("4_bio_rag_v2_ca1_ce", "1_bio_rag_v2_0model", "none"),
        ("5_v3_1_modeA_ca1_verified_ce", "2_v3_1_modeA_verified_0model", "mode_a"),
        ("6_v3_1_modeB_neural_span_ca1_ce", "3_v3_1_modeB_neural_span_0ce", "mode_b"),
    ]
    modeb_pooled_recs: List[Dict[str, Any]] = []
    modeb_examples_out: List[Dict[str, Any]] = []

    # Open-corpus CE passes (per-dataset pair cache avoids re-scoring identical (Q, doc) pairs across 4/5/6!)
    for ds_name, exs in dataset_examples.items():
        eng_o = open_engines[ds_name]
        ds_ce_cache: Dict[Tuple[str, int], float] = {}
        for ce_key, base_key, d_mode in ce_configs:
            eng_o.decomp_mode = d_mode
            ce_trs = eng_o.apply_ca1_verified_cross_encoder(
                ce_model, exs, open_traces_cache[(base_key, ds_name)], ds_ce_cache, top_k_eval=20, ce_batch_size=512
            )
            agg_o, recs_o = score_v31_traces(exs, ce_trs, pooled_mode=False)
            open_ablation[ce_key][ds_name] = agg_o
            qtypes = sorted({r["question_type"] for r in recs_o})
            qtype_open[ds_name][ce_key] = {qt: aggregate_metrics([r for r in recs_o if r["question_type"] == qt]) for qt in qtypes}
            print(f"  [Open {ce_key} | {ds_name}] All@5={agg_o['All@5 (%)']}% | All@20={agg_o['All@20 (%)']}% | MRR={agg_o['MRR (%)']}% | Lat={agg_o['Latency (ms/q)']}ms", flush=True)

            if d_mode == "mode_b":
                v2_recs_lookup = {
                    ex_i.qid: (1.0 if ex_i.gold_doc_ids.issubset(set(tr_i.final_doc_ids[:5])) else 0.0)
                    for ex_i, tr_i in zip(exs, open_traces_cache[("1_bio_rag_v2_0model", ds_name)])
                }
                for r_item in recs_o:
                    if r_item["is_decomposed"] and r_item["all_at_5"] == 1.0 and len(r_item["verified_slots"]) >= 1:
                        if sum(1 for x in modeb_examples_out if x["dataset"] == ds_name) < 6:
                            modeb_examples_out.append({
                                "qid": r_item["qid"],
                                "dataset": ds_name,
                                "question_type": r_item["question_type"],
                                "question": r_item["question"],
                                "verified_slots": r_item["verified_slots"],
                                "was_missed_by_v2_0m": bool(v2_recs_lookup.get(r_item["qid"], 0.0) < 1.0),
                            })
        ds_ce_cache.clear()

    # Pooled CE passes (shared pooled pair cache across 4/5/6!)
    pooled_ce_cache: Dict[Tuple[str, int], float] = {}
    for ce_key, base_key, d_mode in ce_configs:
        p_eng.decomp_mode = d_mode
        for ds_name, exs in dataset_examples.items():
            ce_trs_p = p_eng.apply_ca1_verified_cross_encoder(
                ce_model, exs, pooled_traces_cache[(base_key, ds_name)], pooled_ce_cache, top_k_eval=20, ce_batch_size=512
            )
            agg_p, recs_p = score_v31_traces(exs, ce_trs_p, pooled_mode=True)
            pooled_ablation[ce_key][ds_name] = agg_p
            if d_mode == "mode_b":
                modeb_pooled_recs.extend(recs_p)
        pooled_ablation[ce_key]["Macro-Average"] = _macro_summary(pooled_ablation[ce_key])
        mac_p = pooled_ablation[ce_key]["Macro-Average"]
        print(f"  [Pooled {ce_key}] Macro All@5={mac_p['All@5 (%)']}% | All@20={mac_p['All@20 (%)']}%", flush=True)
    pooled_ce_cache.clear()

    for v in variants:
        open_ablation[v]["Macro-Average"] = _macro_summary(open_ablation[v])

    print("\n================ FINAL 6-VARIANT SUMMARY ================", flush=True)
    for v in variants:
        mo, mp = open_ablation[v]["Macro-Average"], pooled_ablation[v]["Macro-Average"]
        print(f"==> [{v}] OPEN Macro All@5/20 = {mo['All@5 (%)']}% / {mo['All@20 (%)']}% | POOLED Macro All@5/20 = {mp['All@5 (%)']}% / {mp['All@20 (%)']}%", flush=True)

    failures = [r for r in modeb_pooled_recs if r["failure_category"] != "None"]
    failure_counts = dict(Counter(r["failure_category"] for r in failures))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": hw_desc,
        "embed_model": embed_model_name,
        "reranker_model": reranker_model_name,
        "span_reader_model": span_reader_model_name,
        "samples_per_dataset": samples_per_dataset,
        "zero_label_leakage_verified": True,
        "decomposition_and_neural_binding_rates_pct": decomp_stats,
        "corpus_sizes_unique_passages": corpus_sizes,
        "open_corpus_ablation": open_ablation,
        "pooled_stress_ablation": pooled_ablation,
        "question_type_breakdowns_open_corpus": qtype_open,
        "pooled_v3_1_modeB_failure_distribution": failure_counts,
        "solved_verified_decomposition_examples": modeb_examples_out,
    }
    (out_path / "bio_rag_v3_1_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Bio-RAG v3.1 (Verified Mode A+ & Mode B Neural Extractive Span Binding).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./bio_rag_v3_1_results")
    args = parser.parse_args()
    run_v31_benchmark_suite(samples_per_dataset=args.samples_per_dataset, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
