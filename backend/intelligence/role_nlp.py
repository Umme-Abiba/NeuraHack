"""Role 3: Multilingual Citizen Report Intelligence (`role_nlp.py`).

CPU-friendly NLP & spatiotemporal clustering for Bangla (`bn`), English (`en`), and Banglish reports:
- Landmark & free-text to DMA mapping using `landmark_gazetteer.csv` pipe-separated aliases.
- Ambiguity guard: generic multi-DMA names like `'Mirpur'` or `'মিরপুর'` without ward/block numbers,
  or reports with no matching alias/coordinates, are flagged `needs_review=True` rather than guessed.
- Two-stage deduplication within a 6-hour window:
  1. Explicit `duplicate_of` reference graph.
  2. Vectorized TF-IDF (`char_wb` 3-5 n-grams + normalized cross-lingual Bangla/English/Banglish
     symptom & landmark tokens, using `sklearn.feature_extraction.text.TfidfVectorizer` when
     installed or exact L2-normalized numpy TF-IDF) + pairwise cosine similarity clustering.
- Viral social burst damping (`log1p` cluster count + multi-channel credibility diversity).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from typing import Any

import networkx as nx
import numpy as np

from backend.intelligence import RoleResult, clamp01, parse_iso_utc

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidf
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine
except ImportError:
    _SklearnTfidf = None
    _sklearn_cosine = None

# Multi-DMA umbrella terms that must trigger `needs_review` if mentioned without a specific sector/block
AMBIGUOUS_UMBRELLA_TERMS = {"mirpur", "মিরপুর"}

CHANNEL_CREDIBILITY = {
    "call_center": 1.00,
    "ward_booth": 0.95,
    "app": 0.85,
    "social": 0.45,
}

# Cross-lingual Bangla, English, and Romanized Banglish symptom lexicon -> canonical tokens
SYMPTOM_CONCEPTS: dict[str, tuple[str, ...]] = {
    "SYM_NO_WATER": (
        "পানি নেই",
        "পানি আসে না",
        "পানি নাই",
        "no water",
        "line dry",
        "pani nai",
        "pani ashe na",
        "dry line",
    ),
    "SYM_LOW_PRESSURE": (
        "পানির চাপ খুব কম",
        "পানির চাপ কম",
        "চাপ একদম কম",
        "চাপ কম",
        "low pressure",
        "pani kom",
        "chhap kom",
        "trickle",
    ),
    "SYM_SURFACE_LEAK": (
        "জলাবদ্ধতা",
        "পাইপ ফাটা",
        "লিক",
        "pipe burst",
        "leak",
        "overflow",
    ),
}


def extract_canonical_concepts(text: str) -> list[str]:
    """Map Bangla, English, and Banglish phrases into canonical cross-lingual concept tokens."""
    lower = (text or "").lower()
    matched: list[str] = []
    for concept, phrases in SYMPTOM_CONCEPTS.items():
        if any(p in lower for p in phrases):
            matched.append(concept)
    if not matched and ("water" in lower or "পানি" in lower or "pani" in lower):
        matched.append("SYM_GENERAL_WATER_ISSUE")
    return matched


def map_landmark_or_text_to_dma(
    conn: sqlite3.Connection,
    *,
    dma_id_hint: str | None = None,
    landmark: str | None = None,
    text: str = "",
) -> dict[str, Any]:
    """Resolve a report's DMA using `dma_id_hint` or `landmark_gazetteer`, flagging ambiguity."""
    known_dmas = {
        str(r["dma_id"]) for r in conn.execute("SELECT dma_id FROM dma_master").fetchall()
    }
    if dma_id_hint and dma_id_hint.strip() in known_dmas:
        return {
            "dma_id": dma_id_hint.strip(),
            "method": "explicit_hint",
            "needs_review": False,
            "reason": None,
        }

    gaz_rows = conn.execute(
        "SELECT landmark_id, landmark, aliases_json, dma_id FROM landmark_gazetteer"
    ).fetchall()

    def _scan_text_against_gazetteer(candidate: str) -> tuple[set[str], bool]:
        norm = candidate.strip().lower()
        if not norm:
            return set(), False
        # Clean punctuation to inspect standalone umbrella words like 'Mirpur'
        tokens = set(re.findall(r"[\w\u0980-\u09FF-]+", norm))
        hits: set[str] = set()
        for r in gaz_rows:
            aliases = [str(r["landmark"]).lower()] + [
                str(a).lower() for a in json.loads(r["aliases_json"])
            ]
            for alias in aliases:
                if alias in AMBIGUOUS_UMBRELLA_TERMS:
                    continue
                if norm == alias or alias in norm:
                    hits.add(str(r["dma_id"]))
        has_umbrella_only = not hits and bool(tokens & AMBIGUOUS_UMBRELLA_TERMS)
        return hits, has_umbrella_only

    # 1. Check landmark column first
    if landmark and landmark.strip():
        lm_norm = landmark.strip().lower()
        if lm_norm in AMBIGUOUS_UMBRELLA_TERMS:
            return {
                "dma_id": None,
                "method": "needs_review",
                "needs_review": True,
                "reason": f"Landmark {landmark!r} spans multiple DMAs and needs human review.",
            }
        lm_hits, lm_umbrella = _scan_text_against_gazetteer(landmark)
        if len(lm_hits) == 1:
            return {
                "dma_id": next(iter(lm_hits)),
                "method": "gazetteer_landmark",
                "needs_review": False,
                "reason": None,
            }
        if len(lm_hits) > 1 or lm_umbrella:
            return {
                "dma_id": None,
                "method": "needs_review",
                "needs_review": True,
                "reason": f"Ambiguous landmark {landmark!r} matched {sorted(lm_hits) or 'multiple zones'}.",
            }

    # 2. Check free text against gazetteer aliases
    txt_hits, txt_umbrella = _scan_text_against_gazetteer(text)
    if len(txt_hits) == 1:
        return {
            "dma_id": next(iter(txt_hits)),
            "method": "gazetteer_text",
            "needs_review": False,
            "reason": None,
        }
    if len(txt_hits) > 1 or txt_umbrella:
        return {
            "dma_id": None,
            "method": "needs_review",
            "needs_review": True,
            "reason": "Report text mentions an ambiguous multi-DMA area (e.g. Mirpur without block/sector).",
        }

    return {
        "dma_id": None,
        "method": "needs_review",
        "needs_review": True,
        "reason": "No dma_id_hint or matching gazetteer landmark alias found.",
    }


def _extract_tfidf_features(doc: str) -> Counter[str]:
    """Extract word tokens + `char_wb` (3..5) n-grams for cross-script/Banglish resilience."""
    clean = re.sub(r"\s+", " ", doc.strip().lower())
    words = re.findall(r"[\w\u0980-\u09FF]+", clean)
    counts: Counter[str] = Counter()
    for w in words:
        counts[f"w:{w}"] += 1
        padded = f" {w} "
        for n in (3, 4, 5):
            if len(padded) >= n:
                for idx in range(len(padded) - n + 1):
                    counts[f"c:{padded[idx : idx + n]}"] += 1
    return counts


def compute_tfidf_cosine_matrix(corpus: list[str]) -> np.ndarray:
    """Compute exact L2-normalized TF-IDF pairwise cosine similarity matrix on CPU."""
    n_docs = len(corpus)
    if n_docs == 0:
        return np.zeros((0, 0), dtype=float)
    if n_docs == 1:
        return np.ones((1, 1), dtype=float)

    if _SklearnTfidf is not None and _sklearn_cosine is not None:
        vec = _SklearnTfidf(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        mat = vec.fit_transform(corpus)
        return np.asarray(_sklearn_cosine(mat), dtype=float)

    doc_counters = [_extract_tfidf_features(doc) for doc in corpus]
    vocab: dict[str, int] = {}
    df_counts: Counter[str] = Counter()
    for ctr in doc_counters:
        for term in ctr:
            if term not in vocab:
                vocab[term] = len(vocab)
            df_counts[term] += 1

    if not vocab:
        return np.eye(n_docs, dtype=float)

    tf_mat = np.zeros((n_docs, len(vocab)), dtype=float)
    for doc_i, ctr in enumerate(doc_counters):
        for term, freq in ctr.items():
            tf_mat[doc_i, vocab[term]] = 1.0 + math.log(freq)

    idf_vec = np.array(
        [math.log((1.0 + n_docs) / (1.0 + df_counts[t])) + 1.0 for t in vocab],
        dtype=float,
    )
    tfidf = tf_mat * idf_vec
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    tfidf_norm = tfidf / norms
    return np.clip(tfidf_norm @ tfidf_norm.T, 0.0, 1.0)


def deduplicate_reports_within_window(
    reports: list[dict[str, Any]],
    *,
    window_hours: float = 6.0,
    cosine_threshold: float = 0.42,
) -> dict[str, Any]:
    """Cluster duplicate & near-duplicate reports within `window_hours` via `duplicate_of` + TF-IDF cosine."""
    if not reports:
        return {
            "raw_count": 0,
            "unique_cluster_count": 0,
            "duplicates_suppressed": 0,
            "clusters": [],
            "max_pairwise_cosine": 0.0,
        }

    augmented_docs: list[str] = []
    parsed_times = [parse_iso_utc(str(r["ts"])) for r in reports]
    id_to_idx = {str(r["report_id"]): idx for idx, r in enumerate(reports)}

    for r in reports:
        concepts = extract_canonical_concepts(str(r.get("text", "")))
        lm_tag = f"LM_{str(r.get('landmark') or '').strip().lower().replace(' ', '_')}" if r.get("landmark") else ""
        # Repeat canonical cross-lingual concepts so Bangla & English equivalents align in TF-IDF space
        concept_str = " ".join(concepts * 3)
        augmented_docs.append(f"{r.get('text', '')} {lm_tag} {concept_str}".strip())

    sim_matrix = compute_tfidf_cosine_matrix(augmented_docs)
    graph = nx.Graph()
    for idx in range(len(reports)):
        graph.add_node(idx)

    max_off_diag_cos = 0.0
    for i in range(len(reports)):
        dup_ref = reports[i].get("duplicate_of")
        if dup_ref and str(dup_ref) in id_to_idx:
            j = id_to_idx[str(dup_ref)]
            if abs((parsed_times[i] - parsed_times[j]).total_seconds()) <= window_hours * 3600.0:
                graph.add_edge(i, j, reason="explicit_duplicate_of")

        for j in range(i + 1, len(reports)):
            dt_hours = abs((parsed_times[i] - parsed_times[j]).total_seconds()) / 3600.0
            if dt_hours <= window_hours:
                cos_ij = float(sim_matrix[i, j])
                max_off_diag_cos = max(max_off_diag_cos, cos_ij)
                if cos_ij >= cosine_threshold:
                    graph.add_edge(i, j, reason="tfidf_cosine_sim", similarity=round(cos_ij, 3))

    clusters: list[dict[str, Any]] = []
    for comp in nx.connected_components(graph):
        ordered = sorted(comp, key=lambda idx: str(reports[idx]["ts"]))
        lead = reports[ordered[0]]
        channels = sorted({str(reports[idx]["channel"]) for idx in ordered})
        clusters.append(
            {
                "lead_report_id": str(lead["report_id"]),
                "member_ids": [str(reports[idx]["report_id"]) for idx in ordered],
                "size": len(ordered),
                "channels": channels,
                "landmark": lead.get("landmark"),
                "concepts": extract_canonical_concepts(str(lead.get("text", ""))),
            }
        )

    raw_n = len(reports)
    uniq_n = len(clusters)
    return {
        "raw_count": raw_n,
        "unique_cluster_count": uniq_n,
        "duplicates_suppressed": raw_n - uniq_n,
        "clusters": clusters,
        "max_pairwise_cosine": round(max_off_diag_cos, 3),
    }


class CitizenNLPRole:
    """Role 3: Evaluates deduplicated multilingual citizen complaint clusters per DMA."""

    ROLE_NAME = "citizen_nlp"

    def evaluate_dma(
        self,
        conn: sqlite3.Connection,
        dma_id: str,
        eval_ts: str,
    ) -> RoleResult:
        eval_dt = parse_iso_utc(eval_ts)

        all_rows = conn.execute(
            """
            SELECT report_id, ts, channel, text, language, landmark, dma_id_hint,
                   resolved_dma_id, location_ambiguous, duplicate_of
            FROM citizen_reports
            WHERE ts <= ?
            ORDER BY ts ASC
            """,
            (eval_ts,),
        ).fetchall()

        reports_6h: list[dict[str, Any]] = []
        reports_72h: list[dict[str, Any]] = []
        global_ambiguous_6h: list[str] = []

        for r in all_rows:
            r_dict = dict(r)
            age_hours = (eval_dt - parse_iso_utc(str(r_dict["ts"]))).total_seconds() / 3600.0
            if age_hours < 0 or age_hours > 72.0:
                continue

            # Resolve dynamically if resolved_dma_id wasn't set
            res_dma = r_dict.get("resolved_dma_id")
            ambig = bool(r_dict.get("location_ambiguous"))
            if not res_dma and not ambig:
                mapped = map_landmark_or_text_to_dma(
                    conn,
                    dma_id_hint=r_dict.get("dma_id_hint"),
                    landmark=r_dict.get("landmark"),
                    text=str(r_dict.get("text", "")),
                )
                res_dma = mapped["dma_id"]
                ambig = bool(mapped["needs_review"])

            if ambig and age_hours <= 6.0:
                global_ambiguous_6h.append(str(r_dict["report_id"]))

            if res_dma == dma_id:
                reports_72h.append(r_dict)
                if age_hours <= 6.0:
                    reports_6h.append(r_dict)

        dedup_6h = deduplicate_reports_within_window(reports_6h, window_hours=6.0)
        raw_6h = dedup_6h["raw_count"]
        uniq_6h = dedup_6h["unique_cluster_count"]
        suppressed_6h = dedup_6h["duplicates_suppressed"]

        channel_counts = Counter(str(r["channel"]) for r in reports_6h)
        distinct_channels = len(channel_counts)
        landmarks = sorted({str(r["landmark"]) for r in reports_6h if r.get("landmark")})

        # Credibility-weighted cluster mass (damps social-only viral bursts!)
        cluster_cred_sum = 0.0
        for cl in dedup_6h["clusters"]:
            best_ch_w = max(CHANNEL_CREDIBILITY.get(ch, 0.5) for ch in cl["channels"])
            # Diminishing return for additional duplicates inside same cluster
            intra_bonus = min(0.30, 0.08 * (cl["size"] - 1))
            cluster_cred_sum += best_ch_w + intra_bonus

        if raw_6h > 0:
            vol_term = clamp01(math.log1p(cluster_cred_sum) / math.log1p(4.0))
            diversity_bonus = min(0.22, 0.09 * max(0, distinct_channels - 1))
            score = clamp01(0.28 + 0.52 * vol_term + diversity_bonus)
        elif reports_72h:
            score = 0.12
        else:
            score = 0.0

        social_share = (channel_counts.get("social", 0) / raw_6h) if raw_6h > 0 else 0.0
        is_viral_flood = raw_6h >= 5 and suppressed_6h >= 4

        evidence: list[str] = []
        caveats: list[str] = []
        needs_review = False

        if raw_6h > 0:
            ch_summary = ", ".join(f"{k}:{v}" for k, v in sorted(channel_counts.items()))
            lm_str = f" near {', '.join(landmarks)}" if landmarks else ""
            evidence.append(
                f"{raw_6h} citizen report(s) in 6h{lm_str} -> deduplicated to {uniq_6h} unique "
                f"incident cluster(s) ({suppressed_6h} duplicate/echo post(s) compressed; channels: {ch_summary})."
            )
            if is_viral_flood:
                pattern_hint = "report_burst_deduped"
                needs_review = True
                confidence = 0.58 if distinct_channels >= 2 else 0.42
                caveats.append(
                    f"High repost ratio ({suppressed_6h}/{raw_6h} duplicate/similar within 6h, "
                    f"{social_share * 100:.0f}% social) — requires hydraulic/field verification."
                )
            else:
                pattern_hint = "corroborating_report_cluster"
                confidence = 0.78 if distinct_channels >= 2 else 0.65
        elif reports_72h:
            pattern_hint = "older_background_reports"
            confidence = 0.70
            evidence.append(
                f"{len(reports_72h)} older complaint(s) in trailing 72h; 0 active reports in last 6h."
            )
        else:
            pattern_hint = "no_recent_reports"
            confidence = 0.80
            evidence.append("0 citizen reports mapped to this DMA in the last 6h.")

        if global_ambiguous_6h:
            caveats.append(
                f"{len(global_ambiguous_6h)} ambiguous unmapped report(s) in system queue require manual location triage."
            )

        return RoleResult(
            role_name=self.ROLE_NAME,
            dma_id=dma_id,
            status="ok",
            score=round(score, 4),
            confidence=round(confidence, 4),
            pattern_hint=pattern_hint,
            evidence=evidence,
            caveats=caveats,
            needs_review=needs_review,
            metrics={
                "raw_reports_6h": raw_6h,
                "unique_clusters_6h": uniq_6h,
                "duplicates_suppressed_6h": suppressed_6h,
                "reports_72h": len(reports_72h),
                "channel_counts_6h": dict(channel_counts),
                "distinct_channels_6h": distinct_channels,
                "social_share_6h": round(social_share, 2),
                "landmarks_6h": landmarks,
                "is_viral_flood": is_viral_flood,
                "max_pairwise_cosine_6h": dedup_6h["max_pairwise_cosine"],
                "clusters_6h": dedup_6h["clusters"],
                "global_ambiguous_report_ids_6h": global_ambiguous_6h,
            },
        )
