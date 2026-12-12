# Divergence analysis and human validation

These additions sit beside the existing notebooks. They read the two detection CSVs (`data/frames_debate_complete_gemma3_27b.csv`, `data/frames_debate_complete_qwen3.5_35b.csv`) and never modify them.

```text
scripts/
├── divergence/
│   └── divergence_core.py              shared helpers: alignment, layers, bootstrap, evidence location
├── divergence_layers_analysis.ipynb     layers, endorsement, consensus frames, normalized plots,
│                                        segment-level polarity tests, evidence grounding by layer,
│                                        retrieval-bias check on the US contrast
└── validation/
    ├── make_validation_sample.py       stratified 300-segment sample + blind annotation sheets
    ├── adjudicate.py                   inter-coder agreement, adjudication sheet, evaluation
    └── ANNOTATION_GUIDELINES.md        coding rules, adjudication and phase-2 diagnosis
```

Extra dependencies: `statsmodels` (notebook) and `openpyxl` (sheets).

```bash
python -m pip install statsmodels openpyxl
```

## 1. Divergence analysis

Open `scripts/divergence_layers_analysis.ipynb`, check the paths in the first code cell, and run all. Outputs go to `output/divergence/`. With `N_BOOT = 1000` a full run takes a few minutes on a laptop; set 200 for a quick pass.

| Output | Content |
| --- | --- |
| `layers.csv` | Segments per divergence layer and which model reads more |
| `endorsement.csv` | Per family, share of each model's detections shared by the other; polarity disagreement |
| `consensus_by_period.csv`, `consensus_us_contrast.csv` | Consensus prevalence with document-bootstrap intervals |
| `prevalence_by_bin.csv`, `prevalence_over_time.png` | Segment prevalence per 5-year bin, both models and consensus, with denominators |
| `polarity_by_family_segment_level.csv`, `polarity_tests.csv` | Segment-level, document-clustered tests replacing the incidence-level chi-square |
| `grounding_flag_by_layer.csv`, `evidence_located_*.csv` | Evidence grounding by layer; shared vs model-only frames |
| `us_contrast_without_credential_terms.csv` | US contrast re-estimated without credential vocabulary |

## 2. Human validation

```bash
# 1. Draw the sample (once; keep the seed)
python scripts/validation/make_validation_sample.py \
    --csv-a data/frames_debate_complete_gemma3_27b.csv \
    --csv-b data/frames_debate_complete_qwen3.5_35b.csv \
    --out validation --coders A B --seed 2026

# 2. Each coder fills validation/annotation_sheet_<coder>.xlsx independently (see guidelines)

# 3. Agreement and adjudication sheet
python scripts/validation/adjudicate.py agreement --dir validation --coders A B

# 4. Fill the highlighted final_* cells of validation/adjudication.xlsx, then:
python scripts/validation/adjudicate.py evaluate --dir validation

# 5. Optional phase 2: code causes in validation/phase2_unblinded/diagnosis_sheet.xlsx, rerun step 4
```

`sample_manifest.csv` and the `phase2_unblinded/` folder contain the models' outputs: keep them away from the coders until phase 1 is adjudicated.

The scripts were tested on data reconstructed from `frame_segment_network.html`, with synthetic segment text and grounding flags. Results on frames, layers and polarity reproduce the real outputs; evidence-location and credential-term results must be read from a run on the real CSVs.
