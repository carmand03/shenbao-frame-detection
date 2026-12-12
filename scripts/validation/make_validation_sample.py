#!/usr/bin/env python3
"""Draw a stratified validation sample and write blind annotation sheets.

Usage (from the repository root):

    python scripts/validation/make_validation_sample.py \
        --csv-a data/frames_debate_complete_gemma3_27b.csv \
        --csv-b data/frames_debate_complete_qwen3.5_35b.csv \
        --out validation --coders A B --seed 2026

Strata (default 300 segments):
    agreement     agree_full 60, agree_none 20
    threshold     threshold_one_empty 50, threshold_nested 50
    interpretive  polarity_conflict 50, substitution_partial 25, substitution_full 25
    random        20 segments drawn from all remaining eligible segments

Within each layer the sample is allocated across periods in proportion to the
layer's size (largest remainder). At most one segment per document is drawn,
so that each item is an independent text. Weights (layer size / layer sample)
are stored for population estimates.

Outputs (in --out):
    sample_manifest.csv              everything, including model outputs (do NOT give to coders)
    annotation_sheet_<coder>.xlsx    blind sheets: text only, codebook tab, dropdowns
    phase2_unblinded/diagnosis_sheet.xlsx
                                     model outputs for the divergent strata, to code the cause of
                                     divergence AFTER phase-1 adjudication
    sample_design.json               counts, seed, input hashes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "divergence"))
from divergence_core import FRAME_NAMES, load_pairs  # noqa: E402

DEFAULT_DESIGN = {
    "agree_full": 60, "agree_none": 20,
    "threshold_one_empty": 50, "threshold_nested": 50,
    "polarity_conflict": 50, "substitution_partial": 25, "substitution_full": 25,
}
RANDOM_N = 20

FRAME_CODES = ["none", "positive", "negative", "both"]
DROPDOWNS = {
    "in_scope": ["yes", "no", "unsure"],
    "text_quality": ["ok", "truncated", "multiple_items", "ocr_noise", "other"],
    "genre": ["opinion_debate", "news_report", "policy_regulation", "biography_notice",
              "advertisement_other"],
    "ambiguity": ["none", "irony", "ambivalent", "unclear_referent"],
    "confidence": ["1", "2", "3"],
}
for f in FRAME_NAMES:
    DROPDOWNS[f"frame_{f}"] = FRAME_CODES

DIAG_CAUSES = ["lexical_cue_not_frame", "codebook_boundary", "polarity_stance", "irony_missed",
               "off_topic_segment", "text_quality", "classical_language", "both_readings_defensible",
               "model_error_other"]

CODEBOOK = [
    ("modernization", "Contribution to reform, progress, reconstruction, useful expertise, institutional capacity.",
     "Failed expectations, ineffective reform, mismatch between foreign training and national or social needs."),
    ("patriotism", "Loyalty, national service, sacrifice, defence of national interests.",
     "Disloyalty, betrayal, abandonment of national duty."),
    ("victimhood", "Students shown sympathetically as victims of hardship, discrimination, repression or other external conditions.",
     "Students shown as exploiters, predators, threats or harmful competitors."),
    ("moral", "Integrity, discipline, public spirit, selflessness, upright conduct.",
     "Corruption, dishonesty, selfishness, careerism, moral decline."),
    ("economic", "Valuable investment, productive human capital, efficient expenditure, material benefit.",
     "Financial burden, scarcity, waste, unequal access, poor allocation of resources."),
    ("diplomacy", "International representation, mediation, cultural exchange, advocacy across national audiences.",
     "Foreign manipulation, imperial influence, domination, cultural penetration."),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allocate(sizes: pd.Series, n: int) -> pd.Series:
    """Largest-remainder proportional allocation, capped by stratum size."""
    sizes = sizes[sizes > 0]
    if sizes.sum() <= n:
        return sizes.copy()
    raw = sizes / sizes.sum() * n
    alloc = np.floor(raw).astype(int)
    for k in (raw - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    return np.minimum(alloc, sizes)


def draw(df: pd.DataFrame, design: dict, random_n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    used_docs: set = set()
    picks = []
    for layer, n in design.items():
        pool = df[df.layer == layer]
        alloc = allocate(pool.period.astype(str).value_counts(), n)
        chosen = []
        for period, k in alloc.items():
            cand = pool[(pool.period.astype(str) == period) & ~pool.doc_id.isin(used_docs)]
            cand = cand.sample(frac=1, random_state=int(rng.integers(1 << 31)))
            cand = cand.drop_duplicates("doc_id").head(int(k))
            chosen.append(cand)
            used_docs.update(cand.doc_id)
        got = pd.concat(chosen) if chosen else pool.head(0)
        # Top up from any period if one-per-document left a shortfall.
        short = n - len(got)
        if short > 0:
            extra = pool[~pool.index.isin(got.index) & ~pool.doc_id.isin(used_docs)]
            extra = extra.sample(frac=1, random_state=int(rng.integers(1 << 31))).drop_duplicates("doc_id").head(short)
            used_docs.update(extra.doc_id)
            got = pd.concat([got, extra])
        got = got.assign(stratum=layer, stratum_pool=len(pool), stratum_n=len(got))
        picks.append(got)
    if random_n:
        rest = df[~df.doc_id.isin(used_docs)]
        rnd = rest.sample(frac=1, random_state=int(rng.integers(1 << 31))).drop_duplicates("doc_id").head(random_n)
        picks.append(rnd.assign(stratum="random", stratum_pool=len(df), stratum_n=len(rnd)))
    s = pd.concat(picks)
    s["weight"] = s.stratum_pool / s.stratum_n
    s = s.sample(frac=1, random_state=seed).reset_index(drop=True)   # one shuffled order for all coders
    s.insert(0, "sample_id", [f"V{i:03d}" for i in range(1, len(s) + 1)])
    return s


def _fmt(signed) -> str:
    return " | ".join(sorted(signed))


def write_sheet(path: Path, rows: pd.DataFrame, text_cols: list[str], code_cols: list[str],
                dropdowns: dict, title: str, extra_sheets: dict | None = None):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "annotation"
    cols = text_cols + code_cols
    ws.append(cols)
    for _, r in rows.iterrows():
        ws.append([r.get(c, "") if c in text_cols else "" for c in cols])
    head_fill = PatternFill("solid", fgColor="DDE7F0")
    code_fill = PatternFill("solid", fgColor="FFF6D5")
    for j, c in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=j)
        cell.font = Font(bold=True)
        cell.fill = head_fill if c in text_cols else code_fill
        width = {"segment_text": 80, "title": 30, "notes": 40}.get(c, 18)
        if c.startswith("evidence_") or c.startswith("model_"):
            width = 40
        ws.column_dimensions[get_column_letter(j)].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = ws.cell(row=2, column=len(text_cols) + 1)
    n = len(rows) + 1
    for c, options in dropdowns.items():
        if c not in cols:
            continue
        j = cols.index(c) + 1
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.error = f"Choose one of: {', '.join(options)}"
        ws.add_data_validation(dv)
        dv.add(f"{get_column_letter(j)}2:{get_column_letter(j)}{n}")
    info = wb.create_sheet("read_me")
    info.append([title])
    info.append(["See ANNOTATION_GUIDELINES.md. Fill only the yellow columns. Do not reorder rows or rename columns."])
    for name, table in (extra_sheets or {}).items():
        sh = wb.create_sheet(name)
        for line in table:
            sh.append(list(line))
        for col in ("A", "B", "C"):
            sh.column_dimensions[col].width = 60 if col != "A" else 18
    wb.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv-a", required=True, help="Model A CSV (default: Gemma)")
    p.add_argument("--csv-b", required=True, help="Model B CSV (default: Qwen)")
    p.add_argument("--name-a", default="Gemma 3 27B")
    p.add_argument("--name-b", default="Qwen 3.5 35B")
    p.add_argument("--out", default="validation")
    p.add_argument("--coders", nargs="+", default=["A", "B"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--random-n", type=int, default=RANDOM_N)
    p.add_argument("--design", help='JSON dict to override layer sizes, e.g. \'{"agree_full": 50}\'')
    a = p.parse_args(argv)

    out = Path(a.out)
    (out / "phase2_unblinded").mkdir(parents=True, exist_ok=True)
    design = dict(DEFAULT_DESIGN, **(json.loads(a.design) if a.design else {}))

    df = load_pairs(a.csv_a, a.csv_b, a.name_a, a.name_b)
    df = df[df.segment_text.astype(str).str.strip() != ""]
    s = draw(df, design, a.random_n, a.seed)

    manifest = s.copy()
    for S in ("A", "B"):
        manifest[f"model_{S}_frames"] = manifest[f"s{S}"].map(_fmt)
        manifest[f"model_{S}_label"] = manifest[f"label{S}"]
    manifest["consensus_frames"] = manifest.consensus.map(_fmt)
    keep = ["sample_id", "stratum", "layer", "layer_group", "weight", "stratum_pool", "stratum_n",
            "doc_id", "segment_index", "date", "year", "period", "title", "segment_text",
            "relevance_to_original_topic", "gender_mentioned", "topic_type",
            "model_A_label", "model_A_frames", "model_B_label", "model_B_frames", "consensus_frames",
            "frame_explanation_A", "frame_explanation_B", "frame_evidence_A", "frame_evidence_B",
            "frame_evidence_grounded_A", "frame_evidence_grounded_B"]
    if "_row_id" in manifest:
        keep.insert(1, "_row_id")
    manifest[keep].to_csv(out / "sample_manifest.csv", index=False, encoding="utf-8-sig")

    text_cols = ["sample_id", "doc_id", "date", "title", "segment_text"]
    code_cols = (["in_scope", "text_quality", "genre"]
                 + [x for f in FRAME_NAMES for x in (f"frame_{f}", f"evidence_{f}")]
                 + ["ambiguity", "confidence", "notes"])
    codebook = [("frame", "positive", "negative")] + CODEBOOK
    for coder in a.coders:
        write_sheet(out / f"annotation_sheet_{coder}.xlsx", s, text_cols, code_cols, DROPDOWNS,
                    f"Blind annotation, coder {coder}. {len(s)} segments.", {"codebook": codebook})

    div = manifest[manifest.layer_group.isin(["threshold", "interpretive"])].copy()
    div = div.rename(columns={"model_A_frames": f"model_A_frames ({a.name_a})",
                              "model_B_frames": f"model_B_frames ({a.name_b})"})
    dtext = ["sample_id", "layer", "title", "segment_text", f"model_A_frames ({a.name_a})",
             f"model_B_frames ({a.name_b})", "frame_explanation_A", "frame_explanation_B"]
    dcodes = ["cause_1", "cause_2", "closer_to_gold", "diagnosis_notes"]
    ddrop = {"cause_1": DIAG_CAUSES, "cause_2": DIAG_CAUSES, "closer_to_gold": ["A", "B", "both", "neither"]}
    write_sheet(out / "phase2_unblinded" / "diagnosis_sheet.xlsx", div, dtext, dcodes, ddrop,
                "Phase 2: code the cause of divergence only after the phase-1 gold standard is adjudicated.",
                {"causes": [("cause", "meaning", "")] + [(c, "", "") for c in DIAG_CAUSES]})

    design_out = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "seed": a.seed,
        "inputs": {a.name_a: str(a.csv_a), a.name_b: str(a.csv_b)},
        "input_sha256": {a.name_a: sha256(a.csv_a), a.name_b: sha256(a.csv_b)},
        "eligible_pairs": len(df), "excluded": df.attrs.get("excluded"),
        "layer_population": df.layer.value_counts().to_dict(),
        "design": design, "random_n": a.random_n,
        "drawn": s.stratum.value_counts().to_dict(),
        "by_period": s.groupby(["stratum", s.period.astype(str)]).size().unstack(fill_value=0).to_dict(),
        "coders": a.coders,
    }
    (out / "sample_design.json").write_text(json.dumps(design_out, ensure_ascii=False, indent=2, default=str),
                                            encoding="utf-8")
    print(f"Sampled {len(s)} segments from {s.doc_id.nunique()} documents.")
    print(s.stratum.value_counts().to_string())
    print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
