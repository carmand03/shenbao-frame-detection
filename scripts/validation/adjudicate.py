#!/usr/bin/env python3
"""Inter-coder agreement, adjudication sheet, and evaluation against the gold standard.

Step 1, after both coders have filled their blind sheets:

    python scripts/validation/adjudicate.py agreement --dir validation --coders A B

    -> validation/agreement_report.csv     Krippendorff's alpha and % agreement per variable
    -> validation/adjudication.xlsx        both codings side by side; `final_*` columns pre-filled
                                           where coders agree, blank (yellow) where they disagree

Step 2, after the `final_*` columns of adjudication.xlsx are completed:

    python scripts/validation/adjudicate.py evaluate --dir validation

    -> validation/eval_frames.csv          precision / recall / F1 per model and frame (weighted, with CIs)
    -> validation/eval_layers.csv          per layer: in-scope rate, label accuracy, which model is closer
    -> validation/eval_divergent_frames.csv
                                           precision of consensus frames vs frames proposed by one model only
    -> validation/eval_causes.csv          (if phase2_unblinded/diagnosis_sheet.xlsx is filled)
    -> validation/eval_report.txt

Weights: each sampled segment carries `weight` = layer population / layer sample
(see make_validation_sample.py), so weighted figures estimate the full corpus of
paired segments. The 20 `random` items are excluded from weighted estimates and
reported separately as a check. Intervals are percentile bootstraps that resample
items within strata (1,000 draws by default).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "divergence"))
from divergence_core import FRAME_NAMES, LAYER_ORDER, parse_signed  # noqa: E402

CODE_VARS = ["in_scope", "text_quality", "genre"] + [f"frame_{f}" for f in FRAME_NAMES] + ["ambiguity"]


# --------------------------------------------------------------------------
# Reading sheets
# --------------------------------------------------------------------------
def read_sheet(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, dtype=str).fillna("")
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    return df.set_index("sample_id")


def signed_from_codes(row, prefix="frame_") -> frozenset:
    out = set()
    for f in FRAME_NAMES:
        v = str(row.get(f"{prefix}{f}", "")).strip().lower()
        if v in ("positive", "both"):
            out.add(f"{f} (positive)")
        if v in ("negative", "both"):
            out.add(f"{f} (negative)")
    return frozenset(out)


def label_of(signed: frozenset) -> str:
    return "NOT_FRAMED" if not signed else ("SINGLE_FRAME" if len(signed) == 1 else "MULTIPLE_FRAMES")


# --------------------------------------------------------------------------
# Agreement
# --------------------------------------------------------------------------
def krippendorff_nominal(units: list[list]) -> float:
    """Krippendorff's alpha for nominal data. `units` = list of the values given
    by each coder for one unit; empty strings/None are missing."""
    pairs = {}
    n_total = 0
    for vals in units:
        vals = [v for v in vals if v not in ("", None)]
        m = len(vals)
        if m < 2:
            continue
        n_total += m
        for i, x in enumerate(vals):
            for j, y in enumerate(vals):
                if i != j:
                    pairs[(x, y)] = pairs.get((x, y), 0) + 1 / (m - 1)
    if n_total == 0:
        return np.nan
    cats = sorted({k for kk in pairs for k in kk})
    n_c = {c: sum(v for (x, _), v in pairs.items() if x == c) for c in cats}
    d_obs = sum(v for (x, y), v in pairs.items() if x != y)
    d_exp = sum(n_c[x] * n_c[y] for x in cats for y in cats if x != y) / (n_total - 1)
    if d_exp == 0:
        return 1.0 if d_obs == 0 else np.nan
    return 1 - d_obs / d_exp


def cmd_agreement(a):
    d = Path(a.dir)
    sheets = {c: read_sheet(d / f"annotation_sheet_{c}.xlsx") for c in a.coders}
    ids = sorted(set.intersection(*[set(s.index) for s in sheets.values()]))
    rows = []
    derived = {c: {i: label_of(signed_from_codes(s.loc[i])) for i in ids} for c, s in sheets.items()}
    variables = CODE_VARS + ["derived_label", "derived_any_frame"]
    for var in variables:
        units = []
        for i in ids:
            if var == "derived_label":
                units.append([derived[c][i] for c in a.coders])
            elif var == "derived_any_frame":
                units.append([str(derived[c][i] != "NOT_FRAMED") for c in a.coders])
            else:
                units.append([sheets[c].loc[i].get(var, "") for c in a.coders])
        complete = [u for u in units if all(v != "" for v in u)]
        agree = np.mean([len(set(u)) == 1 for u in complete]) if complete else np.nan
        rows.append({"variable": var, "n_complete": len(complete),
                     "pct_agreement": round(100 * agree, 1) if complete else np.nan,
                     "krippendorff_alpha": round(krippendorff_nominal(units), 3)})
    rep = pd.DataFrame(rows)
    rep.to_csv(d / "agreement_report.csv", index=False, encoding="utf-8-sig")
    print(rep.to_string(index=False))

    # Adjudication sheet: coder columns side by side, final_* pre-filled on agreement.
    base = sheets[a.coders[0]].loc[ids, ["doc_id", "date", "title", "segment_text"]].copy()
    for var in CODE_VARS + [f"evidence_{f}" for f in FRAME_NAMES] + ["confidence", "notes"]:
        for c in a.coders:
            base[f"{var}__{c}"] = sheets[c].loc[ids].get(var, "")
    for var in CODE_VARS:
        vals = base[[f"{var}__{c}" for c in a.coders]]
        same = vals.nunique(axis=1).eq(1) & vals.iloc[:, 0].ne("")
        base[f"final_{var}"] = np.where(same, vals.iloc[:, 0], "")
    base["adjudication_notes"] = ""
    base = base.reset_index()
    _write_adjudication(d / "adjudication.xlsx", base)
    n_open = int((base[[f"final_{v}" for v in CODE_VARS]] == "").any(axis=1).sum())
    print(f"\nadjudication.xlsx written: {n_open} of {len(base)} segments need a decision.")


def _write_adjudication(path, df):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "adjudication"
    ws.append(list(df.columns))
    for r in df.itertuples(index=False):
        ws.append(list(r))
    todo = PatternFill("solid", fgColor="FFE08A")
    for j, c in enumerate(df.columns, start=1):
        ws.cell(row=1, column=j).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(j)].width = 70 if c == "segment_text" else 16
        if c.startswith("final_"):
            for i in range(2, len(df) + 2):
                if ws.cell(row=i, column=j).value in ("", None):
                    ws.cell(row=i, column=j).fill = todo
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "F2"
    wb.save(path)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def _boot(items: pd.DataFrame, fn, n_boot: int, seed: int):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rng = np.random.default_rng(seed)
    est = fn(items)
    groups = [g.index.values for _, g in items.groupby("stratum")]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        draws.append(fn(items.loc[idx]))
    lo, hi = np.nanpercentile(np.array(draws, dtype=float), [2.5, 97.5])
    return est, lo, hi


def _prf(items, pred_col, gold_col, target, w="weight"):
    tp = (items[pred_col].map(lambda s: target in s) & items[gold_col].map(lambda s: target in s))
    fp = (items[pred_col].map(lambda s: target in s) & ~items[gold_col].map(lambda s: target in s))
    fn = (~items[pred_col].map(lambda s: target in s) & items[gold_col].map(lambda s: target in s))
    W = items[w]
    TP, FP, FN = (W * tp).sum(), (W * fp).sum(), (W * fn).sum()
    p = TP / (TP + FP) if TP + FP else np.nan
    r = TP / (TP + FN) if TP + FN else np.nan
    f = 2 * p * r / (p + r) if p and r and not np.isnan(p) and not np.isnan(r) else np.nan
    return p, r, f, int(tp.sum()), int(fp.sum()), int(fn.sum())


def _family_set(signed):
    return frozenset(s.split(" (")[0] for s in signed)


def cmd_evaluate(a):
    d = Path(a.dir)
    man = pd.read_csv(d / "sample_manifest.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    adj = pd.read_excel(d / "adjudication.xlsx", dtype=str).fillna("")
    missing = adj[[f"final_frame_{f}" for f in FRAME_NAMES]].eq("").any(axis=1)
    if missing.any():
        print(f"WARNING: {int(missing.sum())} segments have blank final_frame_* values; they are excluded.")
    adj = adj[~missing]
    it = man.merge(adj, on="sample_id", how="inner", suffixes=("", "_adj"))
    it["weight"] = it.weight.astype(float)
    it["gold"] = it.apply(lambda r: signed_from_codes(r, "final_frame_"), axis=1)
    it["A"] = it.model_A_frames.map(lambda s: parse_signed(s.replace(" | ", "|")))
    it["B"] = it.model_B_frames.map(lambda s: parse_signed(s.replace(" | ", "|")))
    it["C"] = [x & y for x, y in zip(it.A, it.B)]
    for k in ("gold", "A", "B", "C"):
        it[f"{k}_fam"] = it[k].map(_family_set)
    strat = it[it.stratum != "random"].reset_index(drop=True)
    rnd = it[it.stratum == "random"].reset_index(drop=True)

    # 1. Per frame, per model (signed frames and families), weighted to the corpus.
    rows = []
    for unit, suffix, targets in (("signed", "", [f"{f} ({p})" for f in FRAME_NAMES for p in ("positive", "negative")]),
                                  ("family", "_fam", FRAME_NAMES)):
        for model, col in (("A", "A"), ("B", "B"), ("consensus", "C")):
            for t in targets:
                stats = {}
                for k, idx in (("precision", 0), ("recall", 1), ("f1", 2)):
                    est, lo, hi = _boot(strat, lambda x: _prf(x, col + suffix, "gold" + suffix, t)[idx], a.n_boot, a.seed)
                    stats.update({k: est, f"{k}_low": lo, f"{k}_high": hi})
                _, _, _, tp, fp, fn = _prf(strat, col + suffix, "gold" + suffix, t)
                rows.append({"unit": unit, "model": model, "frame": t, "tp": tp, "fp": fp, "fn": fn, **stats})
    frames = pd.DataFrame(rows)
    frames.round(3).to_csv(d / "eval_frames.csv", index=False, encoding="utf-8-sig")

    # 2. Precision of consensus frames vs frames proposed by one model only.
    def share_in_gold(df, kind):
        num = den = 0.0
        for r in df.itertuples():
            if kind == "consensus":
                props = r.C
            elif kind == "A_only":
                props = r.A - r.B
            else:
                props = r.B - r.A
            den += r.weight * len(props)
            num += r.weight * len(props & r.gold)
        return num / den if den else np.nan

    drows = []
    for kind in ("consensus", "A_only", "B_only"):
        est, lo, hi = _boot(strat, lambda x: share_in_gold(x, kind), a.n_boot, a.seed)
        n_props = int(sum(len(r.C if kind == "consensus" else (r.A - r.B if kind == "A_only" else r.B - r.A))
                          for r in strat.itertuples()))
        drows.append({"proposed_by": kind, "n_frames": n_props, "share_confirmed_by_gold": est, "low": lo, "high": hi})
    div = pd.DataFrame(drows)
    div.round(3).to_csv(d / "eval_divergent_frames.csv", index=False, encoding="utf-8-sig")

    # 3. Per layer (unweighted within layer): scope, label accuracy, closeness to gold.
    def jac(x, y):
        return 1.0 if not x and not y else len(x & y) / len(x | y)

    lrows = []
    for layer, g in it.groupby("stratum"):
        gl = g.gold.map(label_of)
        lrows.append({
            "stratum": layer, "n": len(g),
            "in_scope_pct": round(100 * g.final_in_scope.eq("yes").mean(), 1) if "final_in_scope" in g else np.nan,
            "gold_not_framed_pct": round(100 * gl.eq("NOT_FRAMED").mean(), 1),
            "label_acc_A": round(100 * (g.A.map(label_of) == gl).mean(), 1),
            "label_acc_B": round(100 * (g.B.map(label_of) == gl).mean(), 1),
            "mean_jaccard_A_gold": round(np.mean([jac(x, y) for x, y in zip(g.A, g.gold)]), 3),
            "mean_jaccard_B_gold": round(np.mean([jac(x, y) for x, y in zip(g.B, g.gold)]), 3),
            "ambiguity_flagged_pct": round(100 * g.get("final_ambiguity", pd.Series("", index=g.index))
                                           .isin(["irony", "ambivalent", "unclear_referent"]).mean(), 1),
        })
    order = {k: i for i, k in enumerate(LAYER_ORDER + ["random"])}
    layers = pd.DataFrame(lrows).sort_values("stratum", key=lambda s: s.map(order))
    layers.to_csv(d / "eval_layers.csv", index=False, encoding="utf-8-sig")

    # 4. Causes of divergence (phase 2), if coded.
    diag_path = d / "phase2_unblinded" / "diagnosis_sheet.xlsx"
    causes = None
    if diag_path.exists():
        dg = pd.read_excel(diag_path, dtype=str).fillna("")
        dg = dg[dg.cause_1.ne("")]
        if len(dg):
            long = pd.concat([dg[["layer", "cause_1"]].rename(columns={"cause_1": "cause"}),
                              dg[["layer", "cause_2"]].rename(columns={"cause_2": "cause"})])
            causes = long[long.cause.ne("")].groupby(["layer", "cause"]).size().unstack(fill_value=0)
            causes.to_csv(d / "eval_causes.csv", encoding="utf-8-sig")

    with open(d / "eval_report.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Gold segments: {len(it)} (stratified {len(strat)}, random {len(rnd)})\n\n")
        fam = frames[(frames.unit == "family")].pivot(index="frame", columns="model", values="f1").round(2)
        fh.write("F1 by frame family (weighted to the paired corpus):\n" + fam.to_string() + "\n\n")
        fh.write("Share of proposed signed frames confirmed by the gold standard:\n" + div.round(3).to_string(index=False) + "\n\n")
        fh.write("By stratum:\n" + layers.to_string(index=False) + "\n")
        if len(rnd):
            fh.write("\nRandom check sample (unweighted): label accuracy A "
                     f"{100 * (rnd.A.map(label_of) == rnd.gold.map(label_of)).mean():.1f}%, "
                     f"B {100 * (rnd.B.map(label_of) == rnd.gold.map(label_of)).mean():.1f}%\n")
        if causes is not None:
            fh.write("\nCauses of divergence (phase 2):\n" + causes.to_string() + "\n")
    print((d / "eval_report.txt").read_text(encoding="utf-8"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("agreement", help="inter-coder agreement and adjudication sheet")
    s1.add_argument("--dir", default="validation")
    s1.add_argument("--coders", nargs="+", default=["A", "B"])
    s2 = sub.add_parser("evaluate", help="evaluate models against the adjudicated gold standard")
    s2.add_argument("--dir", default="validation")
    s2.add_argument("--n-boot", type=int, default=1000)
    s2.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    {"agreement": cmd_agreement, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
