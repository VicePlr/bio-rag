#!/usr/bin/env python3
"""
Bio-Inspired Context-Gated Hierarchical RAG v3.2 — 4-Hop Multi-Root DAG & Multi-Phase Working Memory
(BA44/45 v3.2 Atomic DAG Peeler -> dlPFC Beam-2 Top-3 Neural Span Binder -> Gram-Schmidt mPFC +
 Frontier-Seeded CA3 -> Uncapped Crisp/Contextual CA1 Cross-Encoder + DAG-Resonant Subiculum + dACC)
====================================================================================================
Implements the 3-Phase Bio-RAG v3.2 plan targeting the 6 compounding failure modes on 4-Hop QA:
  1. BA44/45 v3.2 Atomic Innermost-First Multi-Root DAG Decomposer:
     - Never aborts decomposition when comparative cues ("larger than", "between") appear inside hops.
     - Fuses 2-sentence questions ("An X was held in Y. Who won the race?").
     - Peels atomic innermost possessives, noun-noun role compounds ("the Southeast Library designer"),
       contact/zero-relatives ("the continent César Gaytan was born in"), and core relational genitives
       BEFORE outer relative clauses (eliminating Double-Hop Collapse).
     - Builds a true topological DAG (`DAGPlanV32`) executing parallel root branches (`4hop2`/`4hop3`)
       simultaneously in Layer 1 across up to 5 nodes / layers.
  2. Beam-2 Multi-Passage dlPFC Span Continuation + Gram-Schmidt Residualization + Frontier CA3:
     - Per-DAG-node isolated Top-3 passage windows for SQuAD-2.0 (`deepset/roberta-base-squad2`) span
       extraction, returning Beam-2 distinct verified spans with relaxed deep-layer continuation.
     - Iterative Gram-Schmidt orthogonal projection against ALL prior locked anchor vectors {u_1..u_c}
       with cycle-decaying original-query gravity (0.52 -> 0.34 -> 0.20) and frontier-seeded CA3 PPR.
  3. Uncapped All-Subgoal CA1 Readout + DAG-Resonant Subiculum Working-Memory Slots:
     - Removes all `[:2]` sub-query/bridge caps; scores crisp resolved sub-queries on deep (>=3-node)
       chains so Hop-3/Hop-4 passages receive strong positive entailment logits instead of eviction.
     - Grants verified sub-goal resonance bonuses in Subiculum so confirmed Hop-3 and Hop-4 bridges
       enter Top-5 and Top-20 alongside Hop-1/Hop-2 anchors.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import gc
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
from bio_inspired_rag_v3_1 import (
    StaticShapeBiEncoder,
    StaticShapeCrossEncoder,
    _xla_mark_step,
    detect_accelerators,
)


# ==============================================================================
# 1. PHASE 1: BA44/45 v3.2 ATOMIC INNERMOST-FIRST MULTI-ROOT DAG DECOMPOSER
# ==============================================================================

_WH_SINGLE = {
    "Who", "What", "Which", "Where", "When", "Why", "How", "Whose", "Whom",
    "Are", "Were", "Is", "Was", "Do", "Does", "Did", "Can", "Between", "During", "In", "On", "At", "From",
}
_PERSON_HEADS = {
    "person", "individual", "man", "woman", "actor", "actress", "singer", "performer",
    "composer", "author", "writer", "director", "founder", "creator", "producer",
    "leader", "ruler", "president", "mayor", "governor", "king", "queen", "emperor",
    "mother", "father", "spouse", "husband", "wife", "child", "son", "daughter", "player",
    "character", "officer", "colonel", "general", "architect", "coach", "ceo", "designer",
    "screenwriter", "navigator", "explorer", "priest", "monarch", "publisher",
}
_COMPOUND_ROLE_HEADS = (
    "performer", "designer", "screenwriter", "director", "author", "writer",
    "founder", "creator", "composer", "producer", "architect", "publisher",
    "developer", "manufacturer", "maker", "owner", "leader", "president", "coach",
)
_SCALAR_ATTR_NOUNS = {
    "name", "title", "same", "start", "end", "date", "year", "population", "size",
    "length", "height", "area", "age", "number", "amount", "cost", "part", "member",
    "kind", "type", "sort", "color", "nationality", "gender", "profession", "occupation",
    "resignation", "death", "birth", "marriage", "election", "defeat", "victory",
    "release", "premiere", "debut", "opening", "closing", "duration", "history",
    "terms", "average", "championships", "titles", "coast", "shore", "side", "edge", "half", "border",
}
_TAUTOLOGY_RE = re.compile(
    r"^(?:(?:who|what|which)\s+(?:is|are|was|were)\s+(?:(?:the|a|an)\s+(?:name|title|person|thing|one|place|city|country)\s+(?:of\s+)?)?|(?P<wh2>when|where|how|why)\s+(?:is|are|was|were|did|does|do)\s+)\[SLOT_\d+\]$",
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
    "played", "plays", "lived", "died", "born", "located", "founded", "started", "became",
    "bought", "shared", "shares", "who", "which", "that", "where", "whose", "whom",
    "before", "after", "during", "empty", "empties", "meet", "meets", "attend", "first",
}

_ANCHOR_NO_AND_PAT = r"(?:\[SLOT_\d+\]|\"[^\"]+\"|(?:the\s+)?[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*(?:\s+(?:(?:of|the|in|on|at|to|for|with|a|an|de|von|d'|al|el|la|le|del|da)\s+)*[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*)*)"
_POSS_ANCHOR_PAT = rf"(?:{_ANCHOR_NO_AND_PAT}(?:\s+[a-z\u00C0-\u017F]{{3,14}})?)"
_ANCHOR_PAT = r"(?:\[SLOT_\d+\]|\"[^\"]+\"|(?:the\s+)?[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*(?:\s+(?:(?:of|the|and|&|in|on|at|to|for|with|a|an|de|von|d'|al|el|la|le|del|da|,)\s+)*[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*)*)"

_NO_LOWER_NOUN_AHEAD = r"(?![A-Za-z0-9\u00C0-\u017F'])(?![ \t]+(?!(?:is|was|are|were|has|had|have|did|does|can|could|will|would|who|which|that|where|whose|whom|in|on|at|by|for|from|to|with|about|near|between|and|or|after|before|during|empty|empties|become|became|first|meet|meets|reach|open|won|played|plays|died|born|located|created|established|expelled|abolished)\b)[a-z])"
_ROLE_WORD_PAT = r"(?!(?:the|a|an|in|on|from|of|by|at|for|with|as|to|near|between|who|which|that|where|whose|whom|is|was|are|were|has|had|have|did|does)\b)[a-z][a-z0-9\-]*"

_POSSESSIVE_RE = re.compile(
    rf"(?P<full>(?P<anc>{_POSS_ANCHOR_PAT})(?:'s|’s)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,2}})(?P<qual>\s+(?:in|on|from)\s+{_ANCHOR_NO_AND_PAT})?)"
)
_PLAYED_VERB_PREFIX_RE = re.compile(r"\b(?:played|portrayed|voiced|starred\s+as)\s+$", re.IGNORECASE)
_PASSIVE_PRED_PREFIX_RE = re.compile(r"\b(?:as|into)\s+$", re.IGNORECASE)

_NOUN_COMPOUND_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<anc>{_ANCHOR_PAT})\s+(?P<role>{'|'.join(_COMPOUND_ROLE_HEADS)})\b)"
)
_BETWEEN_PAIR_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,2}})\s+between\s+(?P<a1>{_ANCHOR_NO_AND_PAT})\s+and\s+(?P<a2>{_ANCHOR_NO_AND_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_NESTED_OF_ORIGIN_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<role>(?:country|state|city|place|town|region|land)\s+of\s+(?:origin|birth|citizenship|residence|death))\s+of\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_CORE_OF_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+(?:and\s+(?:the\s+)?)?{_ROLE_WORD_PAT}){{0,3}})\s+(?P<prep>of|from|about|near|containing|immediately\s+north\s+of|immediately\s+south\s+of|north\s+of|south\s+of|east\s+of|west\s+of|larger\s+than|smaller\s+than|titled\s+after|named\s+after)\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_IN_BY_SLOT_GENITIVE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)\s+(?P<role>{_ROLE_WORD_PAT}(?:\s+{_ROLE_WORD_PAT}){{0,3}})\s+(?P<prep>in|by|for|at|with)\s+(?P<anc>{_ANCHOR_PAT}){_NO_LOWER_NOUN_AHEAD})"
)
_CONTACT_REL_RE = re.compile(
    rf"(?P<full>\bthe\s+(?P<head>continent|country|state|city|town|county|region|place|university|college|school|film|movie|book|album|song|band|team|league|company|network)\s+(?P<anc>{_ANCHOR_NO_AND_PAT})\s+(?P<vp>(?:was|is|were)\s+(?:born|raised|educated|located|filmed|set|founded|formed|buried)\s+(?:in|at|on)|played\s+(?:for|in)|attended|graduated\s+from|wrote|directed))"
)
_PREP_WH_RE = re.compile(
    r"(?:,\s*and|\b(?:of|in|at|from|to|by|with|about|played|and))\s+(?P<full>(?P<wh>where|who)\s+(?P<body>[^?.]+))"
)
_REL_PRON_PAT = r"(?:(?:in|on|at|from|after|before|by|for|with|under|through|during)\s+(?:which|whom)|who|which|that|where|whose|whom)"
_REL_CLAUSE_RE = re.compile(
    rf"(?P<full>(?:the|a|an)?\s*(?P<head>(?:[A-Z][a-z]+\s+)?[a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,3}})\s+(?P<rel>{_REL_PRON_PAT})\b\s*(?P<body>[^?.]+))"
)

_OUTER_VERB_AFTER_SLOT_RE = re.compile(
    r"^(?P<inner>\S+.*?\[SLOT_\d+\](?:\s+(?:is|was|were|are)\s+(?:from|located|born|in|at))?)\s+(?P<tail>(?:preached|was|is|were|are|located|born|died|lived|studied|played|plays|bought|became|become|founded|started|empty|empties|first\s+attend|attend|meet|meets|created|established|expelled)\b.*)$",
    re.IGNORECASE,
)
_INTRANS_REL_TAIL_RE = re.compile(
    r"^(?P<inner>.+?\b(?:died|born|formed|founded|awarded|located|can\s+be\s+found|is\s+from|was\s+from))\s+(?P<tail>(?:empty|empties|become|became|first\s+attend|attend|meet|meets|created|established|expelled|and\s+the\s+[A-Z]).*)$",
    re.IGNORECASE,
)
_PASSIVE_PARTICIPLE_TAIL_RE = re.compile(
    r"^(?P<inner>.+?\b[A-Z][A-Za-z0-9.\-\u00C0-\u017F']*)\s+(?P<tail>(?:expelled|abolished|established|created)\s+(?:from|in|by|at)\s+.*)$"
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
_ZERO_HOP_DIRECT_COMP_RE = re.compile(
    r"^(?:are|were|do|does|did|is|was)\s+(?:both\s+)?[A-Z][^?]+\s+and\s+[A-Z][^?]+\??$|^(?:which|who)\s+(?:is|was|has|had)\s+(?:older|younger|taller|larger|smaller|more|born\s+first|born\s+earlier|died\s+first)[^?]*,\s*[A-Z][^,?]+\s+or\s+[A-Z][^?]+\??$",
    re.IGNORECASE,
)
_SLOT_FIND_RE = re.compile(r"\[SLOT_(\d+)\]")


@dataclass
class DAGSubGoal:
    slot_id: int
    template: str
    depends_on: List[int]
    layer: int = 1


@dataclass
class DAGPlanV32:
    is_decomposed: bool
    is_dual_branch_comp: bool
    nodes: List[DAGSubGoal]
    num_layers: int
    dual_c1_queries: List[str] = field(default_factory=list)
    dual_entities: Tuple[str, str] = ("", "")
    dual_role: str = ""
    dual_attr_hint: str = ""

    @property
    def non_final_root_nodes(self) -> List[DAGSubGoal]:
        if len(self.nodes) <= 1:
            return []
        final_sid = self.nodes[-1].slot_id
        return [n for n in self.nodes if n.layer == 1 and n.slot_id != final_sid]


def _is_bare_wh(anc: str) -> bool:
    parts = anc.strip().split()
    return len(parts) == 1 and parts[0] in _WH_SINGLE and not anc.startswith("[SLOT_")


def _has_anchor(s: str, allow_descriptive: bool = False) -> bool:
    if "[SLOT_" in s or '"' in s:
        return True
    toks = re.findall(r"\b[A-Z0-9][A-Za-z0-9.\-\u00C0-\u017F']*\b", s)
    if len(toks) >= 2 or any(m not in _WH_SINGLE and len(m) >= 2 for m in toks):
        return True
    if allow_descriptive:
        c_toks = [
            t.lower()
            for t in re.findall(r"[a-z]{4,}", s.lower())
            if t.lower() not in _CONTENT_IGNORE and t.lower() not in _STOP_ROLE_TOKENS
        ]
        return len(c_toks) >= 3
    return False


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


def _normalize_multisents(q: str) -> str:
    if ". " not in q:
        return q
    parts = [p.strip() for p in q.split(". ") if p.strip()]
    if len(parts) == 2 and any(parts[1].lower().startswith(w) for w in ("who ", "what ", "when ", "where ", "which ", "how ")):
        p0, p1 = parts[0].rstrip("."), parts[1]
        m_subj = re.match(
            r"^(?:An?|The)\s+([^,]+?)\s+(?:was|were|is)\s+(?:held|located|established|occurred)\s+(in|at|on)\s+(.+)$",
            p0,
            re.IGNORECASE,
        )
        if m_subj:
            ev_np, prep, loc_np = m_subj.group(1), m_subj.group(2), m_subj.group(3)
            p1_clean = re.sub(
                r"\bthe\s+" + re.escape(ev_np.split()[-1]) + r"\b",
                f"the {ev_np} {prep} {loc_np}",
                p1,
                flags=re.IGNORECASE,
            )
            if p1_clean != p1:
                return p1_clean
        return f"{p1.rstrip('?')} ({p0})?"
    return q


def _contains_unpeeled_inner_hop(body: str) -> bool:
    for m in _POSSESSIVE_RE.finditer(body):
        anc = m.group("anc").strip()
        role_w = m.group("role").split()
        if not _is_bare_wh(anc) and role_w and role_w[-1].lower() not in _SCALAR_ATTR_NOUNS:
            if not _PLAYED_VERB_PREFIX_RE.search(body[: m.start("full")]):
                return True
    if _NOUN_COMPOUND_RE.search(body) or _CONTACT_REL_RE.search(body) or _NESTED_OF_ORIGIN_RE.search(body):
        return True
    for m in _CORE_OF_GENITIVE_RE.finditer(body):
        role = m.group("role").strip()
        anc = m.group("anc").strip()
        r_words = [w.lower() for w in role.split() if w.lower() not in ("and", "the")]
        if r_words and not any(w in _STOP_ROLE_TOKENS or w in _SCALAR_ATTR_NOUNS for w in r_words):
            if not _is_bare_wh(anc) and _has_anchor(anc):
                return True
    return False


def peel_one_atomic_v32(curr_q: str, slot_idx: int) -> Optional[Tuple[str, str]]:
    slot_tok = f"[SLOT_{slot_idx}]"

    # 1. Possessive Genitive: "<Anchor>'s <role> [in <Work>]"
    for m in reversed(list(_POSSESSIVE_RE.finditer(curr_q))):
        anc = m.group("anc").strip()
        if _is_bare_wh(anc) or _PLAYED_VERB_PREFIX_RE.search(curr_q[: m.start("full")]):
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

    # 2. Noun-Noun Role Compound: "the Southeast Library designer"
    for m in reversed(list(_NOUN_COMPOUND_RE.finditer(curr_q))):
        anc = m.group("anc").strip()
        role = m.group("role").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{_wh_prefix_for_head(role)} the {role} of {anc}?", outer

    # 3. Contact / Zero-Pronoun Relative Clause: "the continent César Gaytan was born in"
    for m in reversed(list(_CONTACT_REL_RE.finditer(curr_q))):
        head = m.group("head").strip()
        anc = m.group("anc").strip()
        vp = m.group("vp").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            q_out = f"What {head} {anc} {vp}?" if not vp.startswith(("was", "is", "were")) else f"What is the {head} that {anc} {vp}?"
            return q_out, outer

    # 4. Atomic Innermost Genitives (BEFORE relative clauses to prevent Double-Hop Collapse!)
    for m in reversed(list(_NESTED_OF_ORIGIN_RE.finditer(curr_q))):
        role = m.group("role").strip()
        anc = m.group("anc").strip()
        if _is_bare_wh(anc) or not _has_anchor(anc):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"What is the {role} of {anc}?", outer

    for m in reversed(list(_BETWEEN_PAIR_RE.finditer(curr_q))):
        role = m.group("role").strip()
        a1, a2 = m.group("a1").strip(), m.group("a2").strip()
        if _is_bare_wh(a1) or _is_bare_wh(a2):
            continue
        outer = (curr_q[: m.start("full")] + slot_tok + curr_q[m.end("full") :]).strip()
        if _valid_outer(outer, slot_tok):
            return f"What is the {role} between {a1} and {a2}?", outer

    for gen_re, require_slot_or_by in ((_CORE_OF_GENITIVE_RE, False), (_IN_BY_SLOT_GENITIVE_RE, True)):
        for m in reversed(list(gen_re.finditer(curr_q))):
            prep = m.group("prep").strip()
            anc = m.group("anc").strip()
            if require_slot_or_by:
                if prep.lower() in ("in", "at", "with") and "[SLOT_" not in anc:
                    continue
                if _PASSIVE_PRED_PREFIX_RE.search(curr_q[: m.start("full")]):
                    continue
            role = m.group("role").strip()
            role_words = [w.lower() for w in role.split() if w.lower() not in ("and", "the")]
            if not role_words or any(w in _STOP_ROLE_TOKENS or w in _SCALAR_ATTR_NOUNS for w in role_words):
                continue
            if " in [SLOT_" in anc:
                anc = anc[: anc.find(" in [SLOT_")].strip()
            if _is_bare_wh(anc) or not _has_anchor(anc):
                continue
            span_start = m.start("full")
            span_end = m.start("anc") + len(anc)
            outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
            if _valid_outer(outer, slot_tok):
                return f"{_wh_prefix_for_head(role_words[-1])} the {role} {prep} {anc}?", outer

    # 5. Embedded Prep + Wh clause (including coordinated `, and where X is located`)
    for m in reversed(list(_PREP_WH_RE.finditer(curr_q))):
        body = re.sub(r",\s*(?:in|at|on|from|to|with|by)$", "", m.group("body").strip()).strip()
        wh = m.group("wh")
        if wh.lower() == "who" and " in the " in body:
            idx_in = body.find(" in the ")
            if _has_anchor(body[:idx_in]):
                body = body[:idx_in]
        if not _has_anchor(body) or re.search(r"\b(who|which|that|where|whose)\b", body) or _contains_unpeeled_inner_hop(body):
            continue
        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            return f"{wh.capitalize()} {body}?", outer

    # 6. Atomic Relative Clause (including `in which`, `from whom`, `after which`)
    rel_matches = []
    for pos in range(len(curr_q)):
        m = _REL_CLAUSE_RE.match(curr_q, pos)
        if m and (pos == 0 or not curr_q[pos - 1].isalnum()):
            rel_matches.append(m)

    for m in reversed(rel_matches):
        full_txt = m.group("full").strip()
        if not full_txt.lower().startswith(("the ", "a ", "an ", "people ", "men ", "women ", "countries ", "cities ", "states ")):
            continue
        head = m.group("head").strip()
        if head.lower() in ("the", "a", "an") or any(w.lower() in _STOP_ROLE_TOKENS for w in head.split()):
            continue
        if head.lower().startswith(("the ", "a ", "an ")):
            head = head.split(" ", 1)[1].strip()
        rel = m.group("rel").strip()
        body = m.group("body").strip()

        if not body.startswith(","):
            cm = _COMMA_PRED_RE.match(body)
            if cm and _has_anchor(cm.group("inner")) and len(cm.group("inner").split()) >= 2:
                body = cm.group("inner").strip()
        pm = _PASSIVE_PARTICIPLE_TAIL_RE.match(body)
        if pm and _has_anchor(pm.group("inner")):
            body = pm.group("inner").strip()
        om = _OUTER_VERB_AFTER_SLOT_RE.match(body)
        if om and _has_anchor(om.group("inner"), allow_descriptive=True):
            body = om.group("inner").strip()
        im = _INTRANS_REL_TAIL_RE.match(body)
        if im and _has_anchor(im.group("inner"), allow_descriptive=True):
            body = im.group("inner").strip()
        aux_m = _TRAILING_OUTER_AUX_RE.match(body)
        if (
            aux_m
            and not body.lower().endswith(("is located", "was located", "are located", "were located"))
            and _has_anchor(aux_m.group("inner"), allow_descriptive=True)
        ):
            body = aux_m.group("inner").strip()

        if re.search(rf"\b(?:the|a|an)\s+[a-z]+(?:\s+[a-z]+){{0,2}}\s+{_REL_PRON_PAT}\b", body):
            continue
        if _contains_unpeeled_inner_hop(body):
            continue
        if not _has_anchor(body, allow_descriptive=True):
            continue

        span_start = m.start("full")
        span_end = m.start("body") + len(body)
        outer = (curr_q[:span_start] + slot_tok + curr_q[span_end:]).strip()
        if _valid_outer(outer, slot_tok):
            prefix_det = "" if head.split()[0].lower() in ("people", "men", "women", "countries", "cities", "states") else "the "
            return f"{_wh_prefix_for_head(head)} {prefix_det}{head} {rel} {body}?", outer

    return None


def build_dag_plan_v32(question: str, regime: str, max_nodes: int = 5) -> DAGPlanV32:
    q_clean = question.strip()

    # 1. Explicit 2Wiki-style Dual-Branch Bridge-Comparison ("Which film has the director born earlier, X or Y?")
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
            nodes_bc = [
                DAGSubGoal(1, q1a, [], layer=1),
                DAGSubGoal(2, q1b, [], layer=1),
                DAGSubGoal(3, q_clean, [1, 2], layer=2),
            ]
            return DAGPlanV32(
                is_decomposed=True,
                is_dual_branch_comp=True,
                nodes=nodes_bc,
                num_layers=2,
                dual_c1_queries=[q1a, q1b],
                dual_entities=(e1, e2),
                dual_role=found_role,
                dual_attr_hint=attr,
            )

    # 2. Only bypass decomposition for genuine 0-hop surface entity comparisons ("Are X and Y both...")
    if regime == "direct_comparison" and _ZERO_HOP_DIRECT_COMP_RE.match(q_clean):
        return DAGPlanV32(False, False, [DAGSubGoal(1, q_clean, [], layer=1)], num_layers=1)

    # 3. General Inside-Out Multi-Root DAG Peeling (never blocked by embedded "larger than" / "between"!)
    q_norm = _normalize_multisents(q_clean)
    curr = q_norm.rstrip("?").strip()
    raw_steps: List[Tuple[int, str]] = []
    for s_idx in range(1, max_nodes):
        res = peel_one_atomic_v32(curr, s_idx)
        if res is None:
            break
        sub_q, outer = res
        raw_steps.append((s_idx, sub_q))
        curr = outer
    final_slot = len(raw_steps) + 1
    raw_steps.append((final_slot, curr + "?"))

    # If vHPC guessed direct_comparison AND 0 nested hops peeled, treat as non-decomposed direct comparison
    if len(raw_steps) == 1:
        return DAGPlanV32(False, False, [DAGSubGoal(1, q_clean, [], layer=1)], num_layers=1)

    nodes: List[DAGSubGoal] = []
    slot_to_layer: Dict[int, int] = {}
    for s_id, tmpl in raw_steps:
        deps = sorted({int(m.group(1)) for m in _SLOT_FIND_RE.finditer(tmpl) if int(m.group(1)) < s_id})
        layer = 1 if not deps else (1 + max(slot_to_layer[d] for d in deps))
        slot_to_layer[s_id] = layer
        nodes.append(DAGSubGoal(slot_id=s_id, template=tmpl, depends_on=deps, layer=layer))

    num_layers = max((n.layer for n in nodes), default=1)
    return DAGPlanV32(is_decomposed=True, is_dual_branch_comp=False, nodes=nodes, num_layers=num_layers)


def instantiate_dag_template(template: str, bindings: Dict[int, Tuple[str, Optional[str]]], use_secondary: bool = False) -> Optional[str]:
    """Substitutes bound [SLOT_k] values; returns None if any required [SLOT_k] is still unbound."""
    out = template
    for m in _SLOT_FIND_RE.finditer(template):
        s_num = int(m.group(1))
        if s_num not in bindings:
            return None
        prim, sec = bindings[s_num]
        chosen = sec if (use_secondary and sec) else prim
        out = out.replace(f"[SLOT_{s_num}]", chosen)
    return re.sub(r"\s+", " ", out).strip()


# ==============================================================================
# 2. PHASE 2A: BEAM-2 MULTI-PASSAGE dlPFC NEURAL SPAN BINDER (Top-3 Passages)
# ==============================================================================

class NeuralSpanBinderBeam2:
    """
    Upgraded dlPFC Working-Memory Extractive Span Binder (`deepset/roberta-base-squad2`).
    Inspects up to Top-3 passages per active DAG sub-goal and returns Beam-2 distinct verified
    answer spans `[(span_1, conf_1, doc_1), (span_2, conf_2, doc_2)]` with layer-adaptive SQuAD-2.0
    no-answer thresholds so 3-hop and 4-hop chains maintain Beam-2 continuation.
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
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        if self.nn_device.type != "cpu":
            self.model = self.model.to(dtype=self.nn_dtype).to(self.nn_device)
        self.model.eval()

    def extract_beam2_spans_batch(
        self,
        subqueries: List[str],
        passage_lists: List[List[Tuple[int, str]]],  # Per task: up to 3 (doc_idx, "{title}: {text}")
        visited_per_task: List[Set[str]],
        min_margins: List[float],
        batch_size: int = 128,
    ) -> List[List[Tuple[str, float, int]]]:
        """Returns per task a list of 0, 1, or 2 distinct `(span_str, calibrated_conf, source_doc_idx)` tuples."""
        flat_qs: List[str] = []
        flat_ctxs: List[str] = []
        flat_meta: List[Tuple[int, int, int]] = []  # (task_i, rank_p, doc_idx)

        for ti, (sq, plist) in enumerate(zip(subqueries, passage_lists)):
            for rank_p, (d_idx, p_str) in enumerate(plist[:3]):
                flat_qs.append(sq)
                flat_ctxs.append(p_str)
                flat_meta.append((ti, rank_p, d_idx))

        if not flat_qs:
            return [[] for _ in subqueries]

        cands_per_task: List[List[Tuple[float, str, float, int]]] = [[] for _ in subqueries]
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
                ti, rank_p, d_idx = flat_meta[b0 + k]
                min_m = min_margins[ti]
                ctx_str = flat_ctxs[b0 + k]
                seq_ids = seq_ids_list[k]
                offs = offsets_batch[k].tolist()
                sl = s_logits[k]
                el = e_logits[k]

                null_score = float(sl[0] + el[0])
                ctx_positions = [pos for pos, sid in enumerate(seq_ids) if sid == 1 and offs[pos][1] > offs[pos][0]]
                if not ctx_positions:
                    continue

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
                    eff_margin = margin - (0.60 * rank_p)
                    if eff_margin < min_m:
                        break
                    sp_norm = normalize_answer(sp_txt)
                    if not sp_norm or len(sp_norm) < 2 or sp_norm in visited_per_task[ti]:
                        continue
                    sp_toks = set(sp_norm.split()) - _CONTENT_IGNORE
                    if not sp_toks:
                        continue
                    overlap = len(sp_toks & q_tok_sets[ti]) / max(1, len(sp_toks))
                    if sp_norm in q_norms[ti] or overlap >= 0.65:
                        continue

                    sig = float(1.0 / (1.0 + math.exp(-(eff_margin - min_m) / 2.2)))
                    conf_cal = min(0.98, 0.60 + 0.76 * (sig - 0.50))
                    cands_per_task[ti].append((eff_margin, sp_txt, conf_cal, d_idx))
                    break

        out_beams: List[List[Tuple[str, float, int]]] = []
        for c_list in cands_per_task:
            if not c_list:
                out_beams.append([])
                continue
            c_list.sort(key=lambda x: -x[0])
            chosen: List[Tuple[str, float, int]] = []
            seen_norms: Set[str] = set()
            for _, sp_txt, conf_cal, d_idx in c_list:
                sn = normalize_answer(sp_txt)
                if sn not in seen_norms:
                    seen_norms.add(sn)
                    chosen.append((sp_txt, conf_cal, d_idx))
                    if len(chosen) >= 2:
                        break
            out_beams.append(chosen)
        return out_beams


# ==============================================================================
# 3. PHASE 2B & 3: BIO-RAG V3.2 ENGINE (4-Hop DAG + Gram-Schmidt + Uncapped CA1)
# ==============================================================================

@dataclass
class VerifiedSubQueryV32:
    text: str
    slot_answer: str
    confidence: float
    source_doc_idx: int
    cycle_idx: int
    slot_id: int
    is_deep_chain: bool


@dataclass
class RetrievalTraceV32:
    final_passages: List[ScoredPassage]
    cycle_1_doc_ids: List[str]
    final_doc_ids: List[str]
    pool_indices: List[int]
    pool_synaptic_scores: List[float]
    pool_cycle_pots: np.ndarray
    instantiated_subqueries: List[str]
    verified_subqueries: List[VerifiedSubQueryV32]
    ordered_bridges: List[str]
    neural_link_pairs: List[Tuple[int, int]]
    is_decomposed: bool
    num_dag_nodes: int
    num_dag_layers: int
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


class BioInspiredRAGV32:
    """
    Bio-RAG v3.2: Multi-Root 4-Hop DAG + Beam-2 Neural Span Continuation +
    Multi-Hop Gram-Schmidt Projection + Frontier-Seeded CA3 + Uncapped CA1 & Subiculum.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        enable_v32_4hop_dag: bool = True,
        num_macro_clusters: int = 48,
        suppression_weight: float = 0.45,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enable_v32_4hop_dag = enable_v32_4hop_dag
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
        toks = [t for t in tokenize_bm25(sub_q) if t not in _CONTENT_IGNORE]
        if not toks:
            return 0.25
        max_idf = max((float(self.dhpc.token_idf[self.dhpc.vocab[t]]) for t in toks if t in self.dhpc.vocab), default=2.0)
        if len(toks) >= 3 or max_idf >= 4.3:
            return 0.75
        return 0.35

    def _resolve_span_to_ca3_entities(self, span_text: str, visited: Set[str]) -> Tuple[List[str], List[int]]:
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

        if not target_docs and sn and len(sn) >= 3:
            for d_i, t_list in enumerate(self.dhpc.doc_title_ents):
                if sn in t_list and d_i not in target_docs:
                    target_docs.append(d_i)
                    if sn not in matched_ents:
                        matched_ents.append(sn)

        return matched_ents, target_docs

    def _score_fallback_entity_bridges(
        self,
        top_docs: List[int],
        focus_q_str: str,
        focus_q_vec: np.ndarray,
        residual_q_vec: np.ndarray,
        full_q_str: str,
        visited: Set[str],
    ) -> List[Tuple[str, float, Optional[np.ndarray]]]:
        assert self.dhpc.doc_embs_np is not None
        doc_embs_np = self.dhpc.doc_embs_np
        full_norm = normalize_answer(full_q_str)
        _, fq_ents_l = extract_entities_for_dhpc("", focus_q_str)
        _, full_ents_l = extract_entities_for_dhpc("", full_q_str)
        exclude_ents = set(fq_ents_l) | set(full_ents_l)

        cand_map: Dict[str, Tuple[float, Optional[np.ndarray]]] = {}
        for rank_p, d_idx in enumerate(top_docs[:3]):
            p_weight = 1.0 / (1.0 + 0.45 * rank_p)
            ent_sent_sig: Dict[str, float] = {}
            if self.dhpc.sent_embs_np is not None and d_idx < len(self.dhpc.doc_sent_spans):
                s0, s1 = self.dhpc.doc_sent_spans[d_idx]
                if s1 > s0:
                    s_vecs = self.dhpc.sent_embs_np[s0:s1].astype(np.float32)
                    f_sims = s_vecs @ focus_q_vec
                    r_sims = s_vecs @ residual_q_vec
                    for off in range(s1 - s0):
                        sig = 0.55 * max(0.0, float(f_sims[off])) + 0.45 * max(0.0, float(r_sims[off]))
                        for e in self.dhpc.sent_entities[s0 + off]:
                            if sig > ent_sent_sig.get(e, -1.0):
                                ent_sent_sig[e] = sig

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
                dg_mult = (0.65 + 1.45 * ent_sent_sig[ent]) if ent in ent_sent_sig else 0.95
                title_targets = [td for td in self.dhpc.ent_to_title_docs.get(ent, ()) if td != d_idx]
                if title_targets:
                    best_td = max(title_targets, key=lambda td: float(np.dot(doc_embs_np[td], residual_q_vec)))
                    res_align = max(0.0, float(np.dot(doc_embs_np[best_td], residual_q_vec)))
                    b_score = p_weight * idf_val * dg_mult * (1.35 + 1.55 * res_align)
                    t_vec: Optional[np.ndarray] = doc_embs_np[best_td]
                else:
                    b_score = p_weight * idf_val * dg_mult * 0.48
                    t_vec = None
                prev = cand_map.get(ent)
                if prev is None or b_score > prev[0]:
                    cand_map[ent] = (b_score, t_vec)

        ranked = sorted(cand_map.items(), key=lambda x: -x[1][0])
        return [(e, sc, tv) for e, (sc, tv) in ranked[:4]]

    def _gram_schmidt_residual(self, q0_vec: np.ndarray, gs_basis: List[np.ndarray], new_doc_idx: int) -> np.ndarray:
        """
        Adds the best DG sentence vector of `new_doc_idx` to the query's orthonormal visited-anchor
        basis `gs_basis` and projects `q0_vec` orthogonally out of span(U_c).
        """
        assert self.dhpc.doc_embs_np is not None
        if self.dhpc.sent_embs_np is not None and new_doc_idx < len(self.dhpc.doc_sent_spans):
            s0, s1 = self.dhpc.doc_sent_spans[new_doc_idx]
            if s1 > s0:
                sv = self.dhpc.sent_embs_np[s0:s1].astype(np.float32)
                v_cand = sv[int(np.argmax(sv @ q0_vec))].copy()
            else:
                v_cand = self.dhpc.doc_embs_np[new_doc_idx].copy()
        else:
            v_cand = self.dhpc.doc_embs_np[new_doc_idx].copy()

        for u in gs_basis:
            v_cand = v_cand - float(np.dot(v_cand, u)) * u
        v_norm = float(np.linalg.norm(v_cand))
        if v_norm > 0.22 and len(gs_basis) < 4:
            gs_basis.append((v_cand / v_norm).astype(np.float32))

        q_res = q0_vec.copy()
        # Stronger multi-hop projection on deeper cycles while preserving numerical stability
        proj_strength = 0.48 if len(gs_basis) == 1 else 0.72
        for u in gs_basis:
            p_u = float(np.dot(q0_vec, u))
            if p_u > 0:
                q_res = q_res - proj_strength * p_u * u
        rn = float(np.linalg.norm(q_res))
        return (q_res / max(1e-6, rn)).astype(np.float32)

    def retrieve_batch(
        self,
        examples: List[QAExample],
        q_vecs_np: np.ndarray,
        embedder: Any,
        span_binder: NeuralSpanBinderBeam2,
        top_k_eval: int = 20,
        query_batch_size: int = 128,
    ) -> List[RetrievalTraceV32]:
        assert self.dhpc.doc_embs_t is not None and self.dhpc.doc_embs_np is not None
        assert self.vhpc.doc_gist_embs_t is not None and self.vhpc.doc_cluster_ids_t is not None

        traces: List[RetrievalTraceV32] = []
        n_docs = len(self.dhpc.passages)
        k_out = min(top_k_eval, n_docs)
        k_base_pool = min(28, n_docs)
        max_possible_cycles = 5 if self.enable_v32_4hop_dag else 4

        for b0 in range(0, len(examples), query_batch_size):
            b1 = min(len(examples), b0 + query_batch_size)
            batch_exs = examples[b0:b1]
            batch_qs = [ex.question for ex in batch_exs]
            batch_q_vecs = q_vecs_np[b0:b1]
            bsz = len(batch_exs)

            t_batch0 = time.perf_counter()
            contexts = self.vhpc.encode_situation_batch(batch_qs, batch_q_vecs, self.device, enable_ach_switch=True)

            plans: List[DAGPlanV32] = []
            for i, (q_str, ctx) in enumerate(zip(batch_qs, contexts)):
                pl = build_dag_plan_v32(q_str, ctx.reasoning_regime, max_nodes=(5 if self.enable_v32_4hop_dag else 4))
                # Rescue disguised 4-hop queries that contained "larger than" / "between" inside a hop!
                if pl.is_decomposed and not pl.is_dual_branch_comp and ctx.reasoning_regime == "direct_comparison":
                    ctx.reasoning_regime = "deep_multi_hop" if len(pl.nodes) >= 3 else "single_bridge"
                plans.append(pl)

            # Active DAG sub-queries for Cycle 1 (ALL Layer-1 root nodes in parallel!)
            # Per query `i`: list of `(slot_id, query_str, query_vec, conf_weight, alpha_c1)`
            active_node_specs: List[List[Tuple[int, str, np.ndarray, float, float]]] = [[] for _ in range(bsz)]
            c1_encode_strs: List[str] = []
            c1_encode_meta: List[Tuple[int, int, str, float]] = []  # (orig_i, slot_id, q_str, alpha)

            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    roots = pl.non_final_root_nodes
                    for rn in roots:
                        c1_encode_meta.append((i, rn.slot_id, rn.template, self._anchor_specificity_alpha(rn.template)))
                        c1_encode_strs.append(rn.template)

            if c1_encode_strs:
                c1_embs = embedder.encode(c1_encode_strs, batch_size=256, max_length=96, normalize_embeddings=True)
                for (orig_i, s_id, q_s, a_c1), vec_s in zip(c1_encode_meta, c1_embs):
                    active_node_specs[orig_i].append((s_id, q_s, vec_s, 1.0, a_c1))

            slot_bindings: List[Dict[int, Tuple[str, Optional[str]]]] = [{} for _ in range(bsz)]
            slot_meta: List[Dict[int, Tuple[str, float, int]]] = [{} for _ in range(bsz)]
            executed_slots: List[Set[int]] = [set() for _ in range(bsz)]
            instantiated_subqs: List[List[str]] = [[] for _ in range(bsz)]
            verified_subqs: List[List[VerifiedSubQueryV32]] = [[] for _ in range(bsz)]
            neural_links_per_q: List[List[Tuple[int, int]]] = [[] for _ in range(bsz)]
            visited_set: List[Set[str]] = [set() for _ in range(bsz)]
            ordered_bridges: List[List[str]] = [[] for _ in range(bsz)]
            cued_bridges: List[List[str]] = [[] for _ in range(bsz)]
            trap_docs: List[List[int]] = [[] for _ in range(bsz)]
            locked_prev_anchors: List[List[int]] = [[] for _ in range(bsz)]
            gs_bases: List[List[np.ndarray]] = [[] for _ in range(bsz)]
            supp_weights = [self.suppression_weight] * bsz
            cont_dense_vecs = [batch_q_vecs[i].copy() for i in range(bsz)]

            for i, pl in enumerate(plans):
                if pl.is_decomposed:
                    for _, q_s, _, _, _ in active_node_specs[i]:
                        instantiated_subqs[i].append(q_s)
                else:
                    instantiated_subqs[i].append(batch_qs[i])

            active_mask = [True] * bsz
            cycles_done = [0] * bsz
            verified_direct_all = [False] * bsz
            verified_dual_all = [False] * bsz
            multi_root_anchors: List[List[int]] = [[] for _ in range(bsz)]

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

                # Per-active-query per-node isolated raw scores so multi-branch DAG nodes extract spans from their OWN top-3 docs!
                per_node_raw_by_loc: Dict[int, List[Tuple[int, str, np.ndarray, np.ndarray]]] = defaultdict(list)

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

                    raw_nd = raw_cont.clone()
                    sem_best_nd = sem_cont.clone()

                    # Evaluate all active DAG sub-goal specs for this cycle in one batched GPU/CPU matmul!
                    flat_specs_vecs: List[np.ndarray] = []
                    flat_specs_strs: List[str] = []
                    flat_specs_meta: List[Tuple[int, int, str, np.ndarray, float, float]] = []
                    for loc_i, orig_i in enumerate(active_local):
                        for s_id, q_s, q_v, conf_w, alpha_w in active_node_specs[orig_i]:
                            flat_specs_vecs.append(q_v)
                            flat_specs_strs.append(q_s)
                            flat_specs_meta.append((loc_i, s_id, q_s, q_v, conf_w, alpha_w))

                    if flat_specs_vecs:
                        raw_sp, sem_sp, _ = self._excitatory_stream(np.stack(flat_specs_vecs, axis=0), flat_specs_strs)
                        raw_sp_cpu = raw_sp.T.cpu().numpy()
                        for k_sp, (loc_i, s_id, q_s, q_v, conf_w, alpha_w) in enumerate(flat_specs_meta):
                            if cycle == 1:
                                g_gain = alpha_w
                            else:
                                g_gain = 0.88 * conf_w
                            enh = raw_cont[:, loc_i] + g_gain * torch.clamp(raw_sp[:, k_sp] - raw_cont[:, loc_i], min=0.0)
                            raw_nd[:, loc_i] = torch.maximum(raw_nd[:, loc_i], enh)
                            sem_best_nd[:, loc_i] = torch.maximum(sem_best_nd[:, loc_i], sem_sp[:, k_sp])
                            if s_id > 0:
                                per_node_raw_by_loc[loc_i].append((s_id, q_s, q_v, raw_sp_cpu[k_sp]))

                    # CA3 Title-Engram cue bonus + VIP+ disinhibition targets
                    cued_doc_lists: List[List[int]] = [[] for _ in range(m_act)]
                    for loc_i, orig_i in enumerate(active_local):
                        for rank_e, bent in enumerate(cued_bridges[orig_i][:6]):
                            decay_e = 0.16 / (1.0 + 0.28 * rank_e)
                            for d_idx in self.dhpc.ent_to_title_docs.get(bent, ()):
                                raw_nd[d_idx, loc_i] += decay_e
                                cued_doc_lists[loc_i].append(d_idx)

                    # vHPC -> mPFC Contextual Mismatch & Lexical-Excess Inhibition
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

                    # Frontier-Seeded CA3 6-Step Graph Diffusion (Phase 2 Upgrade!)
                    if self.dhpc.W_ep_t is not None and self.dhpc.W_pe_t is not None:
                        cond_mask = torch.exp(-4.0 * penalty_nd)
                        top_vals, _ = torch.topk(flat_net_nd, k=min(32, n_docs), dim=0)
                        seed_p = (torch.clamp(flat_net_nd - top_vals[-1:, :], min=0.0) ** 1.35) * cond_mask

                        # Dampen already-locked prior-cycle anchors on Cycles >= 2 so CA3 PPR radiates outward from frontier!
                        if self.enable_v32_4hop_dag and cycle >= 2:
                            for loc_i, orig_i in enumerate(active_local):
                                if locked_prev_anchors[orig_i]:
                                    seed_p[locked_prev_anchors[orig_i], loc_i] *= 0.30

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
                                if contexts[orig_i].reasoning_regime == "direct_comparison" and not plans[orig_i].is_decomposed:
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

                # Determine which queries continue to Cycle + 1 (Guaranteed 4 cycles on deep_multi_hop!)
                top30_by_loc: List[np.ndarray] = [np.argsort(-net_sub[loc_i])[:30] for loc_i in range(len(active_local))]
                continuing_locs: List[int] = []
                for loc_i, orig_i in enumerate(active_local):
                    pl = plans[orig_i]
                    ctx = contexts[orig_i]
                    if cycle == 1 and verified_direct_all[orig_i]:
                        active_mask[orig_i] = False
                        continue

                    if self.enable_v32_4hop_dag:
                        base_min = 4 if (ctx.reasoning_regime == "deep_multi_hop" or len(pl.nodes) >= 4) else (
                            3 if len(pl.nodes) == 3 else 2
                        )
                        target_cycles = min(max_possible_cycles, max(pl.num_layers, base_min))
                        if pl.is_dual_branch_comp:
                            target_cycles = 2
                    else:
                        target_cycles = min(
                            max_possible_cycles,
                            max(2, pl.num_layers if (pl.is_decomposed and not pl.is_dual_branch_comp) else (3 if ctx.reasoning_regime == "deep_multi_hop" else 2)),
                        )

                    if cycle >= target_cycles or len(top30_by_loc[loc_i]) < 3:
                        active_mask[orig_i] = False
                        continue
                    continuing_locs.append(loc_i)

                if not continuing_locs:
                    break

                # Run batched Beam-2 SQuAD-2.0 neural span extraction per active DAG node using its OWN isolated Top-3 docs!
                nb_subqs: List[str] = []
                nb_passages: List[List[Tuple[int, str]]] = []
                nb_visited: List[Set[str]] = []
                nb_margins: List[float] = []
                nb_meta: List[Tuple[int, int]] = []  # (orig_i, slot_id)

                for loc_i in continuing_locs:
                    orig_i = active_local[loc_i]
                    pl = plans[orig_i]
                    if not pl.is_decomposed:
                        continue
                    t30 = top30_by_loc[loc_i]
                    pen_row = pen_sub[loc_i]

                    if pl.is_dual_branch_comp and cycle == 1:
                        qn = normalize_answer(batch_qs[orig_i])
                        b_ancs: List[int] = []
                        seen_bt: Set[str] = set()
                        for cd in t30[:6]:
                            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[int(cd)].title))
                            if len(tb) >= 2 and tb in qn and tb not in seen_bt:
                                seen_bt.add(tb)
                                b_ancs.append(int(cd))
                                if len(b_ancs) == 2:
                                    break
                        docs_a = [b_ancs[0]] if len(b_ancs) >= 1 else t30[:2].tolist()
                        docs_b = [b_ancs[1]] if len(b_ancs) >= 2 else t30[1:3].tolist()
                        for s_id, q_dual, d_list in ((1, pl.dual_c1_queries[0], docs_a), (2, pl.dual_c1_queries[1], docs_b)):
                            nb_subqs.append(q_dual)
                            nb_passages.append([(int(d), f"{self.dhpc.passages[int(d)].title}: {self.dhpc.passages[int(d)].text}") for d in d_list])
                            nb_visited.append(visited_set[orig_i])
                            nb_margins.append(0.85)
                            nb_meta.append((orig_i, s_id))
                    else:
                        node_entries = per_node_raw_by_loc.get(loc_i, [])
                        # Deduplicate by slot_id (if Beam-1 and Beam-2 both ran for same slot_id, union their top docs!)
                        by_sid: Dict[int, Tuple[str, np.ndarray]] = {}
                        for s_id, q_s, _, r_row in node_entries:
                            if s_id in executed_slots[orig_i]:
                                continue
                            if s_id not in by_sid:
                                by_sid[s_id] = (q_s, r_row.copy())
                            else:
                                by_sid[s_id] = (by_sid[s_id][0], np.maximum(by_sid[s_id][1], r_row))

                        for s_id, (q_s, r_row) in by_sid.items():
                            node_net = r_row - pen_row
                            k_top_n = 3 if (self.enable_v32_4hop_dag and len(pl.nodes) >= 3) else 2
                            top_n_docs = np.argsort(-node_net)[:k_top_n].tolist()
                            if cycle == 1 and len(by_sid) >= 2 and top_n_docs:
                                if top_n_docs[0] not in multi_root_anchors[orig_i]:
                                    multi_root_anchors[orig_i].append(int(top_n_docs[0]))
                            min_m = 0.65 if (self.enable_v32_4hop_dag and cycle >= 2 and len(pl.nodes) >= 3) else 0.85
                            nb_subqs.append(q_s)
                            nb_passages.append([(int(d), f"{self.dhpc.passages[int(d)].title}: {self.dhpc.passages[int(d)].text}") for d in top_n_docs])
                            nb_visited.append(visited_set[orig_i])
                            nb_margins.append(min_m)
                            nb_meta.append((orig_i, s_id))

                beams_by_orig_slot: Dict[Tuple[int, int], List[Tuple[str, float, int]]] = {}
                if nb_subqs:
                    extracted_beams = span_binder.extract_beam2_spans_batch(nb_subqs, nb_passages, nb_visited, nb_margins)
                    for (orig_i, s_id), b_res in zip(nb_meta, extracted_beams):
                        executed_slots[orig_i].add(s_id)
                        if b_res:
                            beams_by_orig_slot[(orig_i, s_id)] = b_res

                # Synthesize Cycle + 1 DAG sub-goals & Gram-Schmidt continuous residual streams
                next_specs_to_encode: List[Tuple[int, int, str, float, float, str, int, bool]] = []
                # tuple: (orig_i, next_slot_id, next_q_str, conf_w, alpha_w, bound_ans_str, src_doc_idx, is_primary)

                for loc_i in continuing_locs:
                    orig_i = active_local[loc_i]
                    pl = plans[orig_i]
                    ctx = contexts[orig_i]
                    net_q = net_sub[loc_i]
                    raw_q = raw_sub[loc_i]
                    top30 = top30_by_loc[loc_i]

                    active_node_specs[orig_i] = []

                    # Record locked frontier anchor of this cycle for CA3 dampening & Gram-Schmidt orthogonalization
                    new_front_doc = next((int(d) for d in top30[:5] if int(d) not in locked_prev_anchors[orig_i]), int(top30[0]))
                    locked_prev_anchors[orig_i].append(new_front_doc)

                    # Dual-branch check on Cycle 1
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
                    if cycle == 1 and (is_dual_now or len(multi_root_anchors[orig_i]) >= 2):
                        verified_dual_all[orig_i] = True

                    # Multi-Hop Gram-Schmidt Residualization (Phase 2 Upgrade!)
                    if self.enable_v32_4hop_dag and not is_dual_now:
                        q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], new_front_doc)
                    else:
                        if is_dual_now:
                            anc_vec = 0.5 * (self.dhpc.doc_embs_np[b_ancs[0]] + self.dhpc.doc_embs_np[b_ancs[1]])
                            anc_vec = anc_vec / max(1e-6, float(np.linalg.norm(anc_vec)))
                        else:
                            anc_vec = self.dhpc.doc_embs_np[top30[0]]
                        q_curr = cont_dense_vecs[orig_i]
                        proj = float(np.dot(q_curr, anc_vec))
                        q_perp = (q_curr - 0.45 * proj * anc_vec) if proj > 0 else q_curr.copy()
                        q_perp = (q_perp / max(1e-6, float(np.linalg.norm(q_perp)))).astype(np.float32)

                    chosen_ents: List[str] = []
                    t_vecs: List[np.ndarray] = []

                    # Harvest all newly extracted neural spans across active slots of `orig_i`
                    newly_bound_any = False
                    last_bound_ans = ""
                    last_bound_conf = 0.0
                    last_bound_src = new_front_doc

                    for n_obj in pl.nodes[:-1]:
                        b_list = beams_by_orig_slot.get((orig_i, n_obj.slot_id))
                        if not b_list:
                            continue
                        newly_bound_any = True
                        prim_txt, prim_conf, prim_src = b_list[0]
                        sec_txt = b_list[1][0] if (self.enable_v32_4hop_dag and len(b_list) > 1) else None
                        slot_bindings[orig_i][n_obj.slot_id] = (prim_txt, sec_txt)
                        slot_meta[orig_i][n_obj.slot_id] = (prim_txt, prim_conf, prim_src)
                        if prim_src not in locked_prev_anchors[orig_i]:
                            locked_prev_anchors[orig_i].append(prim_src)
                            if self.enable_v32_4hop_dag and not is_dual_now and prim_src != new_front_doc:
                                q_perp = self._gram_schmidt_residual(batch_q_vecs[orig_i], gs_bases[orig_i], prim_src)
                        last_bound_ans, last_bound_conf, last_bound_src = prim_txt, prim_conf, prim_src

                        for sp_t, _, sp_src in b_list:
                            m_ents, m_tdocs = self._resolve_span_to_ca3_entities(sp_t, visited_set[orig_i])
                            for me in m_ents:
                                if me not in chosen_ents:
                                    chosen_ents.append(me)
                            if m_tdocs:
                                best_ntd = max(m_tdocs, key=lambda td: float(np.dot(self.dhpc.doc_embs_np[td], q_perp)))
                                t_vecs.append(self.dhpc.doc_embs_np[best_ntd])
                                for td in m_tdocs[:3]:
                                    neural_links_per_q[orig_i].append((sp_src, td))

                    # Fallback / supplementary entity bridges (also provides backup slot binding if SQuAD2 abstained on an intermediate hop!)
                    if is_dual_now:
                        ca = self._score_fallback_entity_bridges([b_ancs[0]], batch_qs[orig_i], batch_q_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i])
                        cb = self._score_fallback_entity_bridges([b_ancs[1]], batch_qs[orig_i], batch_q_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i])
                        for pair_s in range(2):
                            if pair_s < len(ca) and ca[pair_s][0] not in chosen_ents:
                                chosen_ents.append(ca[pair_s][0])
                                if ca[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(ca[pair_s][2])
                            if pair_s < len(cb) and cb[pair_s][0] not in chosen_ents:
                                chosen_ents.append(cb[pair_s][0])
                                if cb[pair_s][2] is not None and len(t_vecs) < 2:
                                    t_vecs.append(cb[pair_s][2])

                        if pl.is_dual_branch_comp:
                            for s_dual in (1, 2):
                                b_d = beams_by_orig_slot.get((orig_i, s_dual))
                                if b_d:
                                    sp_t, sp_c, sp_src = b_d[0]
                                    q2_d = f"{sp_t}: {pl.dual_attr_hint}?"
                                    next_specs_to_encode.append((orig_i, 3, q2_d, sp_c, 0.72, sp_t, sp_src, True))
                    else:
                        fb_ranked = self._score_fallback_entity_bridges(
                            top30[:3].tolist(), batch_qs[orig_i], cont_dense_vecs[orig_i], q_perp, batch_qs[orig_i], visited_set[orig_i]
                        )
                        for e_fb, _, tv_fb in fb_ranked:
                            if len(chosen_ents) >= 4:
                                break
                            if e_fb not in chosen_ents:
                                chosen_ents.append(e_fb)
                                if not t_vecs and tv_fb is not None:
                                    t_vecs.append(tv_fb)

                        # On deep >=3-node DAGs, if a prerequisite slot abstained in SQuAD2, bind top high-IDF entity fallback so Layer+1 still fires!
                        if self.enable_v32_4hop_dag and pl.is_decomposed and len(pl.nodes) >= 3 and fb_ranked:
                            for n_obj in pl.nodes[:-1]:
                                if n_obj.slot_id in executed_slots[orig_i] and n_obj.slot_id not in slot_bindings[orig_i]:
                                    fb_disp = self._disp(fb_ranked[0][0])
                                    slot_bindings[orig_i][n_obj.slot_id] = (fb_disp, None)
                                    slot_meta[orig_i][n_obj.slot_id] = (fb_disp, 0.62, new_front_doc)
                                    last_bound_ans, last_bound_conf, last_bound_src = fb_disp, 0.62, new_front_doc
                                    newly_bound_any = True

                        # Instantiate any unexecuted DAG node whose `depends_on` slots are ALL bound!
                        if pl.is_decomposed and newly_bound_any:
                            final_sid = pl.nodes[-1].slot_id
                            for n_cand in pl.nodes:
                                if n_cand.slot_id in executed_slots[orig_i] or not n_cand.depends_on:
                                    continue
                                if all(d_id in slot_bindings[orig_i] for d_id in n_cand.depends_on):
                                    q_p = instantiate_dag_template(n_cand.template, slot_bindings[orig_i], use_secondary=False)
                                    q_s = instantiate_dag_template(n_cand.template, slot_bindings[orig_i], use_secondary=True)
                                    if q_p:
                                        # Mark final root as executed once scheduled; intermediate nodes marked executed when span-extracted
                                        if n_cand.slot_id == final_sid:
                                            executed_slots[orig_i].add(n_cand.slot_id)
                                        eff_sid = n_cand.slot_id if n_cand.slot_id != final_sid else -final_sid
                                        dep_infos = [slot_meta[orig_i][d_id] for d_id in n_cand.depends_on if d_id in slot_meta[orig_i]]
                                        c_dep = min((x[1] for x in dep_infos), default=last_bound_conf)
                                        ans_dep = " | ".join(x[0] for x in dep_infos) if dep_infos else last_bound_ans
                                        src_dep = dep_infos[-1][2] if dep_infos else last_bound_src
                                        next_specs_to_encode.append(
                                            (orig_i, eff_sid, q_p, c_dep, 0.75, ans_dep, src_dep, True)
                                        )
                                        if self.enable_v32_4hop_dag and q_s and q_s != q_p:
                                            next_specs_to_encode.append(
                                                (orig_i, eff_sid, q_s, 0.85 * c_dep, 0.70, ans_dep, src_dep, False)
                                            )

                    if not chosen_ents and not newly_bound_any:
                        active_mask[orig_i] = False
                        continue

                    visited_set[orig_i].update(chosen_ents)
                    for ce in chosen_ents:
                        if ce not in ordered_bridges[orig_i]:
                            ordered_bridges[orig_i].append(ce)
                    cued_bridges[orig_i] = chosen_ents

                    # Cycle-decaying original-query gravity on deep multi-hop chains!
                    is_deep_q = self.enable_v32_4hop_dag and (len(pl.nodes) >= 3 or ctx.reasoning_regime == "deep_multi_hop")
                    if is_deep_q:
                        w0 = 0.50 if cycle == 1 else (0.32 if cycle == 2 else 0.18)
                    else:
                        w0 = 0.52 if t_vecs else 0.60

                    if t_vecs:
                        mt = np.mean(np.stack(t_vecs, axis=0), axis=0)
                        mt = mt / max(1e-6, float(np.linalg.norm(mt)))
                        rem = 1.0 - w0
                        q_st = w0 * batch_q_vecs[orig_i] + (0.62 * rem) * q_perp + (0.38 * rem) * mt
                    else:
                        q_st = w0 * batch_q_vecs[orig_i] + (1.0 - w0) * q_perp
                    cont_dense_vecs[orig_i] = (q_st / max(1e-6, float(np.linalg.norm(q_st)))).astype(np.float32)

                    for d_idx in top30[6:25]:
                        p_ents = set(self.dhpc.doc_body_ents[d_idx]) | set(self.dhpc.doc_title_ents[d_idx])
                        if (
                            (not (p_ents & set(chosen_ents)))
                            and raw_q[d_idx] > net_q[top30[4]]
                            and float(np.dot(self.dhpc.doc_embs_np[d_idx], batch_q_vecs[orig_i])) < 0.42
                        ):
                            if int(d_idx) not in trap_docs[orig_i]:
                                trap_docs[orig_i].append(int(d_idx))
                            if len(trap_docs[orig_i]) >= 3:
                                break
                    supp_weights[orig_i] = min(0.80, supp_weights[orig_i] + (0.08 if trap_docs[orig_i] else 0.03))

                if next_specs_to_encode:
                    enc_strs = [x[2] for x in next_specs_to_encode]
                    enc_vecs = embedder.encode(enc_strs, batch_size=256, max_length=96, normalize_embeddings=True)
                    for (orig_i, eff_sid, q_s, c_w, a_w, ans_s, src_d, is_prim), vec_q in zip(next_specs_to_encode, enc_vecs):
                        active_node_specs[orig_i].append((max(0, eff_sid), q_s, vec_q, c_w, a_w))
                        if is_prim:
                            if q_s not in instantiated_subqs[orig_i]:
                                instantiated_subqs[orig_i].append(q_s)
                            verified_subqs[orig_i].append(
                                VerifiedSubQueryV32(
                                    text=q_s,
                                    slot_answer=ans_s,
                                    confidence=c_w,
                                    source_doc_idx=src_d,
                                    cycle_idx=cycle + 1,
                                    slot_id=abs(eff_sid),
                                    is_deep_chain=(len(plans[orig_i].nodes) >= 3),
                                )
                            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_q_ms = ((time.perf_counter() - t_batch0) * 1000.0) / max(1, bsz)

            assert c1_raw_all is not None and c1_net_all is not None and last_net_all is not None

            for i, ex in enumerate(batch_exs):
                c1_top_idx = np.argsort(-c1_net_all[i])[:k_out]
                c1_doc_ids = [self.dhpc.passages[int(idx)].doc_id for idx in c1_top_idx]

                n_c = cycles_done[i]
                is_deep_plan = self.enable_v32_4hop_dag and (
                    len(plans[i].nodes) >= 3 or contexts[i].reasoning_regime == "deep_multi_hop"
                )
                if is_deep_plan:
                    pw = np.array([1.00, 0.96, 0.93, 0.90, 0.88], dtype=np.float32)[:n_c]
                else:
                    pw = np.array([1.00, 0.92, 0.85, 0.80, 0.76], dtype=np.float32)[:n_c]

                weighted_pots = cycle_potentials[:n_c, i, :] * pw[:, None]
                peak_cyc_zero = np.argmax(weighted_pots, axis=0)
                max_pot = np.max(weighted_pots, axis=0)
                pos_pot = np.maximum(0.0, weighted_pots - 0.50)
                sec_pot = np.sum(pos_pot, axis=0) - np.take_along_axis(pos_pot, peak_cyc_zero[None, :], axis=0)[0]
                phi_scores = max_pot + 0.24 * sec_pot

                # Preserve Top-28 pool + additively append up to 6 verified late-cycle sub-goal winners on deep chains!
                top28 = np.argpartition(phi_scores, -k_base_pool)[-k_base_pool:].tolist()
                cand_sorted = sorted(top28, key=lambda idx: -float(phi_scores[idx]))
                max_extras = 6 if is_deep_plan else 2
                if verified_subqs[i]:
                    cand_set = set(cand_sorted)
                    extras: List[int] = []
                    for vsq in verified_subqs[i]:
                        c_step = min(vsq.cycle_idx - 1, n_c - 1)
                        if c_step >= 1:
                            top2_c = np.argsort(-cycle_potentials[c_step, i])[:2].tolist()
                            for td in top2_c:
                                if td not in cand_set and float(cycle_potentials[c_step, i, td]) >= 2.95:
                                    cand_set.add(td)
                                    extras.append(td)
                                    if len(extras) >= max_extras:
                                        break
                        if len(extras) >= max_extras:
                            break
                    cand_sorted = sorted(cand_sorted + extras, key=lambda idx: -float(phi_scores[idx]))

                n_links_set = set(neural_links_per_q[i]) if neural_links_per_q[i] else None
                final_top_indices = self._subiculum_select_v32(
                    cand_indices=cand_sorted,
                    synaptic_scores=phi_scores,
                    c1_scores=cycle_potentials[0, i],
                    peak_cycle=peak_cyc_zero + 1,
                    question=ex.question,
                    is_direct_comp=verified_direct_all[i],
                    is_dual_branch=verified_dual_all[i],
                    multi_root_docs=multi_root_anchors[i],
                    neural_links=n_links_set,
                    is_deep_plan=is_deep_plan,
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
                    RetrievalTraceV32(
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
                        is_decomposed=plans[i].is_decomposed,
                        num_dag_nodes=len(plans[i].nodes),
                        num_dag_layers=plans[i].num_layers,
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

    def _subiculum_select_v32(
        self,
        cand_indices: List[int],
        synaptic_scores: np.ndarray,
        c1_scores: np.ndarray,
        peak_cycle: np.ndarray,
        question: str,
        is_direct_comp: bool,
        is_dual_branch: bool,
        multi_root_docs: List[int],
        neural_links: Optional[Set[Tuple[int, int]]],
        is_deep_plan: bool,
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
        cand_set = set(cand_indices)

        def _lock(d_idx: int) -> None:
            selected.append(d_idx)
            selected_set.add(d_idx)
            tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[d_idx].title))
            title_counts[tb] += 1
            phases_covered.add(int(peak_cycle[d_idx]))

        c1_best = max(cand_indices, key=lambda idx: float(c1_scores[idx]))
        _lock(c1_best)

        if is_dual_branch:
            t1_b = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[c1_best].title))
            locked_second = False
            for mr_d in multi_root_docs:
                if mr_d in cand_set and mr_d not in selected_set:
                    tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[mr_d].title))
                    if tb and tb != t1_b:
                        _lock(mr_d)
                        locked_second = True
                        break
            if not locked_second:
                qn = normalize_answer(question)
                for cb in sorted(cand_indices, key=lambda idx: -float(c1_scores[idx])):
                    if cb not in selected_set:
                        tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[cb].title))
                        if tb and tb != t1_b and tb in qn:
                            _lock(cb)
                            break

        phase_b_weight = 0.52 if is_deep_plan else 0.28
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
                link_b = (0.88 if has_fwd else 0.0) + (0.45 if (has_bwd and not has_fwd) else 0.0)
                phase_b = phase_b_weight if int(peak_cycle[idx]) not in phases_covered else 0.0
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
            rest.append((float(synaptic_scores[idx]) + (0.48 if linked else 0.0) - 0.55 * title_counts[tb], idx))
            title_counts[tb] += 1
        rest.sort(key=lambda x: -x[0])
        return (selected + [idx for _, idx in rest])[:k_out]

    def apply_ca1_v32_cross_encoder(
        self,
        cross_encoder: Any,
        examples: List[QAExample],
        base_traces: List[RetrievalTraceV32],
        ce_pair_cache: Dict[Tuple[str, int], float],
        top_k_eval: int = 20,
        ce_batch_size: int = 512,
    ) -> List[RetrievalTraceV32]:
        """
        Phase 3 Upgrade: Uncapped All-Subgoal Crisp + Contextual CA1 Cross-Encoder Readout
        with DAG-Node-Protected Subiculum Top-5 Working-Memory Slots on >=3-Node Chains.
        """
        needed_keys_per_q: List[
            Tuple[
                List[Tuple[str, int]],
                List[Tuple[str, int]],
                List[Tuple[float, VerifiedSubQueryV32, List[Tuple[str, int]]]],
            ]
        ] = []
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

        for ex, tr in zip(examples, base_traces):
            pool_idx = tr.pool_indices
            orig_keys = [_reg(ex.question, d) for d in pool_idx]
            br_keys: List[Tuple[str, int]] = []
            sq_groups: List[Tuple[float, VerifiedSubQueryV32, List[Tuple[str, int]]]] = []

            if pool_idx and not tr.verified_direct_comp:
                is_deep = self.enable_v32_4hop_dag and tr.num_dag_nodes >= 3
                if tr.ordered_bridges:
                    max_br = 4 if is_deep else 2
                    q_br = f"{', '.join(tr.ordered_bridges[:max_br])} — {ex.question}"
                    br_keys = [_reg(q_br, d) for d in pool_idx]

                if tr.is_decomposed and tr.verified_subqueries:
                    # Uncapped on v3.2 deep chains (up to 5 sub-queries covering Hops 2, 3, and 4!); capped at 2 in v3.1 compatibility mode
                    vsq_slice = tr.verified_subqueries[:5] if self.enable_v32_4hop_dag else tr.verified_subqueries[:2]
                    for vsq in vsq_slice:
                        if is_deep:
                            # Crisp resolved atomic sub-question prevents 40-word outer 4-hop tokens from drowning out Hop-3/4 entailment!
                            disc = 0.94 * max(0.86, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_reg(vsq.text, d) for d in pool_idx]))
                        else:
                            q_ctx_sub = f"{vsq.text} — {ex.question}"
                            disc = 0.89 * max(0.85, min(1.0, vsq.confidence + 0.15))
                            sq_groups.append((disc, vsq, [_reg(q_ctx_sub, d) for d in pool_idx]))

                    # On deep chains, ALSO score ALL Layer-1 root sub-queries so parallel root anchors (`4hop2`/`4hop3`) aren't demoted!
                    if is_deep and tr.instantiated_subqueries:
                        already_scored_sq = {v.text for v in vsq_slice}
                        n_roots = max(1, sum(1 for sq_txt in tr.instantiated_subqueries[:2] if sq_txt != ex.question and sq_txt not in already_scored_sq))
                        for r_pos, root_q in enumerate(tr.instantiated_subqueries[:n_roots]):
                            if root_q != ex.question and root_q not in already_scored_sq:
                                dummy_v0 = VerifiedSubQueryV32(root_q, "", 0.90, 0, 1, r_pos + 1, True)
                                sq_groups.append((0.92, dummy_v0, [_reg(root_q, d) for d in pool_idx]))

            needed_keys_per_q.append((orig_keys, br_keys, sq_groups))

        t_ce0 = time.perf_counter()
        if uncached_texts:
            new_scores = cross_encoder.predict(uncached_texts, batch_size=ce_batch_size, show_progress_bar=False)
            for k_pair, sc_val in zip(uncached_keys, new_scores):
                ce_pair_cache[k_pair] = float(sc_val)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_uncached_ms = (time.perf_counter() - t_ce0) * 1000.0
        ms_per_pair = (elapsed_uncached_ms / len(uncached_texts)) if uncached_texts else 2.15
        est_ce_ms_per_q = ms_per_pair * (total_pairs_this_variant / max(1, len(examples)))

        new_traces: List[RetrievalTraceV32] = []
        k_out = min(top_k_eval, len(self.dhpc.passages))

        for ex, tr, (orig_keys, br_keys, sq_groups) in zip(examples, base_traces, needed_keys_per_q):
            pool_idx = tr.pool_indices
            if not pool_idx:
                new_traces.append(tr)
                continue

            ce_orig = np.array([ce_pair_cache[k] for k in orig_keys], dtype=np.float32)
            ce_eff = ce_orig.copy()
            if br_keys:
                ce_br = np.array([ce_pair_cache[k] for k in br_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, 0.88 * ce_br)

            per_vsq_arrays: List[Tuple[VerifiedSubQueryV32, np.ndarray]] = []
            for disc, vsq, sq_keys in sq_groups:
                ce_sq = np.array([ce_pair_cache[k] for k in sq_keys], dtype=np.float32)
                ce_eff = np.maximum(ce_eff, disc * ce_sq)
                if vsq.cycle_idx >= 2:
                    per_vsq_arrays.append((vsq, ce_sq))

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
                        if tb and tb != t0_b and (tb in qn or tr.num_dag_nodes >= 4):
                            _lock_pos(pi)
                            break

            # Phase 3 DAG-Node-Protected Working-Memory Slots (ONLY on deep >=3-node chains with high-logit verified sub-goals!)
            is_deep = self.enable_v32_4hop_dag and tr.num_dag_nodes >= 3
            if is_deep and per_vsq_arrays:
                seen_slots_locked: Set[int] = set()
                for vsq, ce_sq_arr in per_vsq_arrays:
                    if len(selected) >= min(4, len(pool_idx), k_out):
                        break
                    if vsq.slot_id in seen_slots_locked or vsq.confidence < 0.68:
                        continue
                    best_cand_p = -1
                    best_cand_sc = -1e9
                    for p_pos, didx in enumerate(pool_idx):
                        if p_pos in selected_pos:
                            continue
                        tb = normalize_answer(_PAREN_DISAMBIG_RE.sub("", self.dhpc.passages[didx].title))
                        if title_counts[tb] > 0:
                            continue
                        raw_sq_logit = float(ce_sq_arr[p_pos])
                        linked = any(any(self._has_causal_bridge_link(sp, didx, n_links_set)) for sp in selected)
                        # Strict entailment gate: must have strong positive CE logit on the crisp sub-query!
                        min_req_logit = 0.85 if linked else 2.20
                        if raw_sq_logit < min_req_logit:
                            continue
                        cand_u = raw_sq_logit + 0.45 * float(z_bio[p_pos]) + (0.65 if linked else 0.0)
                        if cand_u > best_cand_sc:
                            best_cand_sc = cand_u
                            best_cand_p = p_pos
                    if best_cand_p >= 0:
                        _lock_pos(best_cand_p)
                        seen_slots_locked.add(vsq.slot_id)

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
                    link_b = (0.50 if has_fwd else 0.0) + (0.25 if (has_bwd and not has_fwd) else 0.0)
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
                rest.append((float(fused_pool[p_pos]) + (0.32 if linked else 0.0) - 0.40 * title_counts[tb], p_pos))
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
                    hop_source=old_sp[didx].hop_source if didx in old_sp else "ca1_v32_dag_ce",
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
                RetrievalTraceV32(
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
                    num_dag_nodes=tr.num_dag_nodes,
                    num_dag_layers=tr.num_dag_layers,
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
# 4. SCORING & BENCHMARK RUNNER (Bio-RAG v3.2 4-Hop DAG Suite)
# ==============================================================================

def score_v32_traces(examples: List[QAExample], traces: List[RetrievalTraceV32], pooled_mode: bool) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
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
            "num_dag_nodes": tr.num_dag_nodes,
            "num_dag_layers": tr.num_dag_layers,
            "instantiated_subqueries": tr.instantiated_subqueries,
            "verified_slots": [
                {"subq": v.text, "answer": v.slot_answer, "conf": round(v.confidence, 3), "cycle": v.cycle_idx}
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


def run_v32_benchmark_suite(
    samples_per_dataset: int = 1000,
    embed_model_name: str = "BAAI/bge-base-en-v1.5",
    reranker_model_name: str = "BAAI/bge-reranker-base",
    span_reader_model_name: str = "deepset/roberta-base-squad2",
    seed: int = 42,
    output_dir: str = "./bio_rag_v3_2_results",
) -> Dict[str, Any]:
    nn_device, nn_dtype, use_xla, graph_device, hw_desc = detect_accelerators()
    print(f"[Bio-RAG v3.2 4-Hop DAG Suite] Hardware={hw_desc}", flush=True)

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
    print(f"[Bio-RAG v3.2] Encoded {len(pooled_corpus):,} docs + {len(all_sent_texts):,} DG sents in {time.perf_counter() - t_enc:.2f}s", flush=True)

    print(f"[Bio-RAG v3.2] Loading Beam-2 dlPFC Neural Span Binder ({span_reader_model_name})...", flush=True)
    span_binder = NeuralSpanBinderBeam2(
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
        "1_v3_2_4hop_dag_0ce",
        "2_v3_2_4hop_dag_ca1_ce",
    ]
    open_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    pooled_ablation: Dict[str, Dict[str, Dict[str, float]]] = {v: {} for v in variants}
    qtype_open: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"HotpotQA": {}, "2WikiMultiHopQA": {}, "MuSiQue": {}}
    dag_stats: Dict[str, Any] = {}

    open_traces_cache: Dict[str, List[RetrievalTraceV32]] = {}
    open_engines: Dict[str, BioInspiredRAGV32] = {}

    # PART A: Open-Corpus v3.2 4-Hop DAG Retrieval (0-Cross-Encoder)
    for ds_name, exs in dataset_examples.items():
        ds_corp = dataset_corpora[ds_name]
        sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents = _slice_dg(ds_corp)
        eng = BioInspiredRAGV32(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=36)
        eng.index_corpus(ds_corp, sub_doc, sub_sent, sub_spans, sub_sents_e, sub_psents)
        print(f"\n--- [Open-Corpus v3.2 4-Hop DAG] {ds_name} ({len(ds_corp):,} docs) ---", flush=True)

        trs = eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
        agg, recs = score_v32_traces(exs, trs, pooled_mode=False)
        open_ablation["1_v3_2_4hop_dag_0ce"][ds_name] = agg
        open_traces_cache[ds_name] = trs
        qtypes = sorted({r["question_type"] for r in recs})
        qtype_open[ds_name]["1_v3_2_4hop_dag_0ce"] = {qt: aggregate_metrics([r for r in recs if r["question_type"] == qt]) for qt in qtypes}

        dag_stats[ds_name] = {
            "decomposed_pct": round(sum(1 for t in trs if t.is_decomposed) / max(1, len(trs)) * 100.0, 1),
            "ge3_node_dag_pct": round(sum(1 for t in trs if t.num_dag_nodes >= 3) / max(1, len(trs)) * 100.0, 1),
            "ge4_node_dag_pct": round(sum(1 for t in trs if t.num_dag_nodes >= 4) / max(1, len(trs)) * 100.0, 1),
            "mean_cycles_executed": round(float(np.mean([t.cycles_executed for t in trs])), 2),
        }
        if ds_name == "MuSiQue":
            t4 = [t for ex_i, t in zip(exs, trs) if ex_i.question_type == "4hop"]
            dag_stats["MuSiQue_4hop_only"] = {
                "count": len(t4),
                "decomposed_pct": round(sum(1 for t in t4 if t.is_decomposed) / max(1, len(t4)) * 100.0, 1),
                "ge3_node_dag_pct": round(sum(1 for t in t4 if t.num_dag_nodes >= 3) / max(1, len(t4)) * 100.0, 1),
                "ge4_node_dag_pct": round(sum(1 for t in t4 if t.num_dag_nodes >= 4) / max(1, len(t4)) * 100.0, 1),
                "mean_cycles_executed": round(float(np.mean([t.cycles_executed for t in t4])), 2),
            }
            h4_agg = qtype_open["MuSiQue"]["1_v3_2_4hop_dag_0ce"].get("4hop", {})
            h3_agg = qtype_open["MuSiQue"]["1_v3_2_4hop_dag_0ce"].get("3hop", {})
            print(f"  [MuSiQue 0-CE Breakdown] 3hop All@5/20={h3_agg.get('All@5 (%)')}%/{h3_agg.get('All@20 (%)')}% | 4hop All@5/20={h4_agg.get('All@5 (%)')}%/{h4_agg.get('All@20 (%)')}% (MeanCycles={h4_agg.get('Mean Theta Cycles')})", flush=True)

        print(f"  [1_v3_2_4hop_dag_0ce] All@5={agg['All@5 (%)']}% | All@20={agg['All@20 (%)']}% | MRR={agg['MRR (%)']}% | Lat={agg['Latency (ms/q)']}ms", flush=True)

        eng.dhpc.doc_embs_t = None
        eng.dhpc.sent_embs_t = None
        eng.dhpc.bm25_doc_term_t = None
        eng.dhpc.W_ep_t = None
        eng.dhpc.W_pe_t = None
        open_engines[ds_name] = eng
        if graph_device.type == "cuda":
            torch.cuda.empty_cache()

    # PART B: Pooled 26,311-Doc Stress Corpus
    print(f"\n--- [Pooled 26,311-Doc Stress v3.2 4-Hop DAG] ---", flush=True)
    p_eng = BioInspiredRAGV32(device=graph_device, enable_v32_4hop_dag=True, num_macro_clusters=56)
    p_eng.index_corpus(pooled_corpus, pooled_embs, pooled_sent_embs_fp16, global_sent_spans, global_sent_ents, global_passage_sents)
    pooled_traces_cache: Dict[str, List[RetrievalTraceV32]] = {}

    for ds_name, exs in dataset_examples.items():
        trs = p_eng.retrieve_batch(exs, q_embs_by_ds[ds_name], embedder=embedder, span_binder=span_binder, top_k_eval=20, query_batch_size=128)
        agg, _ = score_v32_traces(exs, trs, pooled_mode=True)
        pooled_ablation["1_v3_2_4hop_dag_0ce"][ds_name] = agg
        pooled_traces_cache[ds_name] = trs
    pooled_ablation["1_v3_2_4hop_dag_0ce"]["Macro-Average"] = _macro_summary(pooled_ablation["1_v3_2_4hop_dag_0ce"])
    mac0 = pooled_ablation["1_v3_2_4hop_dag_0ce"]["Macro-Average"]
    print(f"  [Pooled 1_v3_2_4hop_dag_0ce] Macro All@5={mac0['All@5 (%)']}% | All@20={mac0['All@20 (%)']}%", flush=True)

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

    # PART C: Uncapped All-Subgoal CA1 Cross-Encoder Readout
    print(f"\n--- [Uncapped All-Subgoal CA1 Cross-Encoder] Loading {reranker_model_name} ---", flush=True)
    ce_model = StaticShapeCrossEncoder(
        reranker_model_name, max_length=256, nn_device=nn_device, nn_dtype=nn_dtype, use_xla=use_xla
    )

    v32_pooled_recs: List[Dict[str, Any]] = []
    solved_4hop_examples: List[Dict[str, Any]] = []

    for ds_name, exs in dataset_examples.items():
        eng_o = open_engines[ds_name]
        ds_ce_cache: Dict[Tuple[str, int], float] = {}
        ce_trs = eng_o.apply_ca1_v32_cross_encoder(ce_model, exs, open_traces_cache[ds_name], ds_ce_cache, top_k_eval=20, ce_batch_size=512)
        agg_o, recs_o = score_v32_traces(exs, ce_trs, pooled_mode=False)
        open_ablation["2_v3_2_4hop_dag_ca1_ce"][ds_name] = agg_o
        qtypes = sorted({r["question_type"] for r in recs_o})
        qtype_open[ds_name]["2_v3_2_4hop_dag_ca1_ce"] = {qt: aggregate_metrics([r for r in recs_o if r["question_type"] == qt]) for qt in qtypes}
        print(f"  [Open 2_v3_2_4hop_dag_ca1_ce | {ds_name}] All@5={agg_o['All@5 (%)']}% | All@20={agg_o['All@20 (%)']}% | MRR={agg_o['MRR (%)']}% | Lat={agg_o['Latency (ms/q)']}ms", flush=True)

        if ds_name == "MuSiQue":
            h4_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("4hop", {})
            h3_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("3hop", {})
            h2_ce = qtype_open["MuSiQue"]["2_v3_2_4hop_dag_ca1_ce"].get("2hop", {})
            print(f"  [MuSiQue +CA1 Breakdown] 2hop All@5/20={h2_ce.get('All@5 (%)')}%/{h2_ce.get('All@20 (%)')}% | 3hop All@5/20={h3_ce.get('All@5 (%)')}%/{h3_ce.get('All@20 (%)')}% | 4hop All@5/20={h4_ce.get('All@5 (%)')}%/{h4_ce.get('All@20 (%)')}%", flush=True)
            for r_item in recs_o:
                if r_item["question_type"] in ("4hop", "3hop") and r_item["all_at_20"] == 1.0 and len(r_item["verified_slots"]) >= 2 and len(solved_4hop_examples) < 16:
                    solved_4hop_examples.append({
                        "qid": r_item["qid"],
                        "question_type": r_item["question_type"],
                        "all_at_5": r_item["all_at_5"],
                        "all_at_20": r_item["all_at_20"],
                        "num_dag_nodes": r_item["num_dag_nodes"],
                        "theta_cycles": r_item["theta_cycles"],
                        "question": r_item["question"],
                        "instantiated_subqueries": r_item["instantiated_subqueries"],
                        "verified_slots": r_item["verified_slots"],
                    })
        ds_ce_cache.clear()

    pooled_ce_cache: Dict[Tuple[str, int], float] = {}
    for ds_name, exs in dataset_examples.items():
        ce_trs_p = p_eng.apply_ca1_v32_cross_encoder(ce_model, exs, pooled_traces_cache[ds_name], pooled_ce_cache, top_k_eval=20, ce_batch_size=512)
        agg_p, recs_p = score_v32_traces(exs, ce_trs_p, pooled_mode=True)
        pooled_ablation["2_v3_2_4hop_dag_ca1_ce"][ds_name] = agg_p
        v32_pooled_recs.extend(recs_p)
    pooled_ablation["2_v3_2_4hop_dag_ca1_ce"]["Macro-Average"] = _macro_summary(pooled_ablation["2_v3_2_4hop_dag_ca1_ce"])
    pooled_ce_cache.clear()

    for v in variants:
        open_ablation[v]["Macro-Average"] = _macro_summary(open_ablation[v])

    print("\n================ FINAL BIO-RAG V3.2 SUMMARY ================", flush=True)
    for v in variants:
        mo, mp = open_ablation[v]["Macro-Average"], pooled_ablation[v]["Macro-Average"]
        print(f"==> [{v}] OPEN Macro All@5/20 = {mo['All@5 (%)']}% / {mo['All@20 (%)']}% | POOLED Macro All@5/20 = {mp['All@5 (%)']}% / {mp['All@20 (%)']}%", flush=True)

    failures = [r for r in v32_pooled_recs if r["failure_category"] != "None"]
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
        "v3_2_dag_decomposition_stats": dag_stats,
        "corpus_sizes_unique_passages": corpus_sizes,
        "open_corpus_ablation": open_ablation,
        "pooled_stress_ablation": pooled_ablation,
        "question_type_breakdowns_open_corpus": qtype_open,
        "pooled_v3_2_failure_distribution": failure_counts,
        "solved_3_and_4hop_dag_examples": solved_4hop_examples,
    }
    (out_path / "bio_rag_v3_2_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Bio-RAG v3.2 (4-Hop Multi-Root DAG & Multi-Phase Working Memory).")
    parser.add_argument("--samples_per_dataset", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./bio_rag_v3_2_results")
    args = parser.parse_args()
    run_v32_benchmark_suite(samples_per_dataset=args.samples_per_dataset, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
