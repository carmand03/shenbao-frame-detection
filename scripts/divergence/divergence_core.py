"""Shared helpers for the two-model divergence analyses.

Used by `divergence_layers_analysis.ipynb` and by the scripts in
`scripts/validation/`. Reads the flattened CSVs written by
`framing_optimized_prompt.ipynb` (one row per segment and model) and never
modifies them.

Terminology
-----------
- signed frame  : a frame family with its polarity, e.g. "economic (negative)".
- frame family  : the family alone, e.g. "economic".
- layer         : how the two models' signed frame sets relate in one segment
                  (see LAYER_ORDER and `assign_layer`).
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

FRAME_NAMES = ["modernization", "patriotism", "victimhood", "moral", "economic", "diplomacy"]
POLARITIES = ["positive", "negative"]
SIGNED_FRAMES = [f"{f} ({p})" for f in FRAME_NAMES for p in POLARITIES]

# Layers, from agreement to substitution. Threshold layers are those where one
# model's reading contains the other's; interpretive layers are those where the
# two readings conflict or replace each other.
LAYER_ORDER = [
    "agree_none",            # both NOT_FRAMED
    "agree_full",            # identical non-empty signed sets
    "threshold_one_empty",   # one model frames, the other does not
    "threshold_nested",      # one signed set strictly contains the other
    "polarity_conflict",     # same family, different polarity in at least one family
    "substitution_partial",  # some families shared, others replaced; no polarity conflict
    "substitution_full",     # no family in common
]
LAYER_GROUP = {
    "agree_none": "agreement",
    "agree_full": "agreement",
    "threshold_one_empty": "threshold",
    "threshold_nested": "threshold",
    "polarity_conflict": "interpretive",
    "substitution_partial": "interpretive",
    "substitution_full": "interpretive",
}

PERIOD_BINS = [1871, 1894, 1911, 1927, 1937, 1949]
PERIOD_LABELS = ["1872-1894", "1895-1911", "1912-1927", "1928-1937", "1938-1949"]

_SIGNED_RE = re.compile(r"^\s*(\w+)\s*\(\s*(positive|negative)\s*\)\s*$", re.I)


# --------------------------------------------------------------------------
# Loading and pairing
# --------------------------------------------------------------------------
def parse_signed(value) -> frozenset:
    """Parse a '|'-joined frame_type cell into a set of valid signed frames.

    Unknown tokens are dropped (they are reported by `load_pairs`)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return frozenset()
    out = set()
    for tok in str(value).split("|"):
        m = _SIGNED_RE.match(tok)
        if m and m.group(1).lower() in FRAME_NAMES:
            out.add(f"{m.group(1).lower()} ({m.group(2).lower()})")
    return frozenset(out)


def families(signed: frozenset) -> frozenset:
    return frozenset(s.split(" (")[0] for s in signed)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def _is_error(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().isin({"TRUE", "1", "YES"})


def _year(df: pd.DataFrame) -> pd.Series:
    year = pd.to_numeric(df.get("year", pd.Series(index=df.index, dtype=str)), errors="coerce")
    if "date" in df:
        d = df["date"].astype(str).str.strip()
        fallback = pd.to_datetime(d, format="%Y%m%d", errors="coerce")
        fallback = fallback.fillna(pd.to_datetime(d, format="%Y-%m-%d", errors="coerce")).dt.year
        year = year.where(year.between(1800, 2000)).fillna(fallback)
    return year


def load_pairs(csv_a, csv_b, name_a="Gemma 3 27B", name_b="Qwen 3.5 35B", keys=None) -> pd.DataFrame:
    """Align the two model outputs on identifiers and return one row per segment.

    Columns: identifiers, metadata (taken from model A), signed sets `sA`/`sB`,
    family sets `fA`/`fB`, labels, evidence and grounding flags for each side,
    `year`, `period`, and `layer`. Pairs with a processing error on either side
    or different segment text are dropped and counted in `df.attrs['excluded']`.
    """
    a, b = _read(Path(csv_a)), _read(Path(csv_b))
    keys = keys or (["_row_id"] if "_row_id" in a and "_row_id" in b else ["doc_id", "segment_index"])
    for side, df in (("A", a), ("B", b)):
        if df.duplicated(keys).any():
            raise ValueError(f"Duplicate identifiers in model {side}")
    m = a.merge(b, on=keys, how="inner", suffixes=("_a", "_b"))
    excluded = {"unmatched_a": len(a) - len(m), "unmatched_b": len(b) - len(m)}

    err = pd.Series(False, index=m.index)
    for s in ("a", "b"):
        col = f"frame_processing_error_{s}"
        if col in m:
            err |= _is_error(m[col])
    excluded["processing_error"] = int(err.sum())
    if "segment_text_a" in m and "segment_text_b" in m:
        mismatch = m.segment_text_a != m.segment_text_b
        excluded["text_mismatch"] = int((mismatch & ~err).sum())
        err |= mismatch
    m = m.loc[~err].copy()

    out = pd.DataFrame(index=m.index)
    for k in keys:
        out[k] = m[k]

    def meta(name):
        for c in (name, f"{name}_a"):
            if c in m:
                return m[c]
        return pd.Series("", index=m.index)

    for col in ("doc_id", "segment_index", "date", "year", "title", "segment_text",
                "relevance_to_original_topic", "gender_mentioned", "topic_type"):
        if col not in out:
            out[col] = meta(col)
    out["year"] = _year(out)
    out["period"] = pd.cut(out["year"], bins=PERIOD_BINS, labels=PERIOD_LABELS)
    out["decade"] = (out["year"] // 10 * 10).astype("Int64")
    out["bin5"] = (out["year"] // 5 * 5).astype("Int64")

    for s, S in (("a", "A"), ("b", "B")):
        out[f"label{S}"] = m[f"frame_label_{s}"].str.strip().str.upper()
        out[f"s{S}"] = m[f"frame_type_{s}"].map(parse_signed)
        out[f"f{S}"] = out[f"s{S}"].map(families)
        for col in ("frame_evidence", "frame_evidence_grounded", "frame_explanation",
                    "framing_actors", "framed_actors", "framed_events"):
            src = f"{col}_{s}"
            out[f"{col}_{S}"] = m[src] if src in m else ""
    out["layer"] = [assign_layer(x, y) for x, y in zip(out.sA, out.sB)]
    out["layer_group"] = out.layer.map(LAYER_GROUP)
    out["consensus"] = [x & y for x, y in zip(out.sA, out.sB)]
    out.attrs.update(name_a=name_a, name_b=name_b, keys=keys, excluded=excluded)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------
def polarity_conflict(sA: frozenset, sB: frozenset) -> bool:
    for f in families(sA) & families(sB):
        if {x for x in sA if x.startswith(f + " ")} != {x for x in sB if x.startswith(f + " ")}:
            return True
    return False


def assign_layer(sA: frozenset, sB: frozenset) -> str:
    if not sA and not sB:
        return "agree_none"
    if sA == sB:
        return "agree_full"
    if not sA or not sB:
        return "threshold_one_empty"
    if polarity_conflict(sA, sB):
        return "polarity_conflict"
    if sA < sB or sB < sA:
        return "threshold_nested"
    if families(sA) & families(sB):
        return "substitution_partial"
    return "substitution_full"


def layer_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.layer.value_counts().reindex(LAYER_ORDER, fill_value=0).rename("segments").to_frame()
    t["pct"] = (100 * t.segments / len(df)).round(1)
    t["group"] = t.index.map(LAYER_GROUP)
    # Which model reads more in threshold layers (A frames more, or B frames more).
    for lay in ("threshold_one_empty", "threshold_nested"):
        sub = df[df.layer == lay]
        t.loc[lay, "A_reads_more"] = int((sub.sA.map(len) > sub.sB.map(len)).sum())
        t.loc[lay, "B_reads_more"] = int((sub.sB.map(len) > sub.sA.map(len)).sum())
    return t


def endorsement_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per family: how often each model's detection is shared by the other,
    and how often polarity differs when both detect the family."""
    rows = []
    for f in FRAME_NAMES:
        a = df.fA.map(lambda s: f in s)
        b = df.fB.map(lambda s: f in s)
        both = a & b
        sub = df[both]
        pa = sub.sA.map(lambda s: frozenset(x for x in s if x.startswith(f + " ")))
        pb = sub.sB.map(lambda s: frozenset(x for x in s if x.startswith(f + " ")))
        rows.append({
            "frame": f, "A_segments": int(a.sum()), "B_segments": int(b.sum()), "both": int(both.sum()),
            "A_endorsed_by_B_pct": round(100 * both.sum() / a.sum(), 1) if a.sum() else np.nan,
            "B_endorsed_by_A_pct": round(100 * both.sum() / b.sum(), 1) if b.sum() else np.nan,
            "polarity_disagreement_pct": round(100 * (pa != pb).mean(), 1) if len(sub) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("A_endorsed_by_B_pct", ascending=False)


# --------------------------------------------------------------------------
# Document-clustered bootstrap
# --------------------------------------------------------------------------
def doc_bootstrap(df: pd.DataFrame, stat, n_boot=1000, seed=0, cluster="doc_id"):
    """Percentile bootstrap that resamples whole documents.

    `stat(frame) -> float or 1-D array`. Returns (estimate, low, high)."""
    rng = np.random.default_rng(seed)
    groups = df.groupby(cluster, sort=False).indices
    idx = list(groups.values())
    n = len(idx)
    est = np.asarray(stat(df), dtype=float)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        rows = np.concatenate([idx[i] for i in pick])
        draws.append(np.asarray(stat(df.iloc[rows]), dtype=float))
    draws = np.array(draws, dtype=float).reshape(n_boot, -1)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    if est.ndim == 0:
        return float(est), float(lo[0]), float(hi[0])
    return est, lo, hi


def prevalence_by(df: pd.DataFrame, indicator: pd.Series, by: str, n_boot=1000, seed=0,
                  min_n=30) -> pd.DataFrame:
    """Segment prevalence (%) of a boolean indicator by group, with document
    bootstrap intervals. Groups with fewer than `min_n` segments are flagged."""
    d = df.assign(_x=indicator.astype(float).values)
    levels = [v for v in d[by].dropna().unique()]
    levels = sorted(levels)

    def stat(frame):
        g = frame.groupby(by, observed=True)["_x"].mean()
        return np.array([100 * g.get(v, np.nan) for v in levels])

    est, lo, hi = doc_bootstrap(d, stat, n_boot=n_boot, seed=seed)
    n = d.groupby(by, observed=True).size().reindex(levels).values
    return pd.DataFrame({by: levels, "n": n, "pct": est, "low": lo, "high": hi,
                         "low_n": n < min_n})


# --------------------------------------------------------------------------
# Evidence location (frame level)
# --------------------------------------------------------------------------
_PUNCT = re.compile(r"[\s　，。、；：！？「」『』（）《》〈〉【】,.;:!?\"'()\[\]<>·…—\-]")


def _norm(text: str) -> str:
    return _PUNCT.sub("", unicodedata.normalize("NFKC", str(text)))


def evidence_items(value) -> list[dict]:
    try:
        items = json.loads(value) if str(value).strip() else []
    except (json.JSONDecodeError, TypeError):
        return []
    if isinstance(items, dict):
        items = [items]
    return [x for x in items if isinstance(x, dict)]


def frame_evidence_located(row, side: str) -> dict:
    """For one model, return {signed frame: True/False} = at least one quote
    for that frame is found in the segment text (whitespace and punctuation
    removed, NFKC). Frames with no quote at all map to False."""
    src = _norm(row["segment_text"])
    found = {s: False for s in row[f"s{side}"]}
    for it in evidence_items(row[f"frame_evidence_{side}"]):
        t = str(it.get("frame_type", "")).strip().lower()
        q = _norm(it.get("quote", ""))
        if t in found and q and q in src:
            found[t] = True
    return found
