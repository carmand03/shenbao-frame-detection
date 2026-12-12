# Annotation guidelines: validating LLM frame detection in *Shenbao*

These guidelines accompany `annotation_sheet_<coder>.xlsx`. They define how two historians code the same 300 segments independently, how disagreements are adjudicated, and how the causes of model divergence are coded afterwards.

The codebook is the one given to the models (six frame families, each positive or negative). The procedure, however, is designed so that the human coding does not depend on the models: phase 1 is blind.

## 1. Why this sample and what it is used for

The sample is drawn from the 4,599 segments that both models processed successfully. It is stratified by **divergence layer**, i.e. by how the two models' frame sets relate in a segment:

| Stratum | Meaning | Sampled |
| --- | --- | --- |
| `agree_full` | Both models assign exactly the same signed frames | 60 |
| `agree_none` | Both models find no frame | 20 |
| `threshold_one_empty` | One model frames the segment, the other finds no frame | 50 |
| `threshold_nested` | One model's frames are contained in the other's | 50 |
| `polarity_conflict` | Both see the same family with different polarity | 50 |
| `substitution_partial` | Some families shared, others replaced | 25 |
| `substitution_full` | No family in common | 25 |
| `random` | Random check sample from the remaining segments | 20 |

The coders do **not** see the stratum. Rows are shuffled, and one segment is drawn per document. The gold standard produced here is used to estimate (a) the precision of frames on which the models agree, (b) whether frames proposed by only one model are real, (c) which model is closer to human reading in each layer, and (d) why models diverge.

## 2. Phase 1: blind coding (each coder alone)

**Do not consult** the model outputs, the interactive network, the manifest, or the other coder until both sheets are complete. Use only the segment text and title in the sheet, and the `codebook` tab.

Before coding the sample, both coders code a **practice set of 20 segments not in the sample**, compare results, and clarify the rules below. Record any agreed clarification in a dated note at the end of this file. Do not change a clarification once the sample coding has begun.

Fill only the yellow columns. Do not reorder rows, rename columns or edit the text.

### 2.1 Unit and reading

The unit is the **segment** as given, including its title. Read the whole segment before coding. Code what the text does, not what you know about the people or events from other sources. If the segment contains several items, code only what concerns overseas or returned students, and record `multiple_items` under `text_quality`.

### 2.2 Variables

| Column | Values | Rule |
| --- | --- | --- |
| `in_scope` | yes / no / unsure | **yes** if the segment identifies a person, group or organisation as a Chinese student abroad, returned student, study-abroad alumni body or foreign-trained personnel, or discusses study abroad as a policy or public question. **no** if the match is accidental (travellers, foreigners studying, a passing name). |
| `text_quality` | ok / truncated / multiple_items / ocr_noise / other | The most serious problem that affects reading. |
| `genre` | opinion_debate / news_report / policy_regulation / biography_notice / advertisement_other | The dominant form of the segment, regardless of the pipeline's label. |
| `frame_<family>` | none / positive / negative / both | One column per family. See 2.3. |
| `evidence_<family>` | free text | Required whenever the frame column is not `none`. Copy the **shortest verbatim passage** that carries the frame, as it appears in the text. |
| `ambiguity` | none / irony / ambivalent / unclear_referent | **irony**: the literal sense is reversed; **ambivalent**: the text praises and blames in the same breath; **unclear_referent**: it is unclear whether the evaluation concerns students. |
| `confidence` | 1 / 2 / 3 | 1 = guess, 2 = defensible, 3 = clear. One value for the whole row. |
| `notes` | free text | Anything an adjudicator should know. Short. |

### 2.3 When is a frame present?

A frame is present only when the text **emphasises** an aspect of overseas students or study abroad in a way that directs interpretation, evaluation, causal attribution or a normative judgment (Entman 1993). Apply these rules in order:

1. **Topic is not frame.** Mentioning money, a foreign country, hardship or a reform does not by itself create the economic, diplomacy, victimhood or modernization frame. A notice of a scholarship amount is not an economic frame; an editorial calling the scholarship a waste of public funds is economic (negative).
2. **The evaluation must bear on students or on study abroad.** A text that criticises a warlord and mentions a returned student in passing is not a moral frame about students.
3. **Each family is judged independently.** Code every family that meets the threshold. Do not rank frames; do not code a family because another one is present.
4. **Polarity is the direction of the representation of students or study abroad**, not the mood of the events. Sympathetic depiction of students who suffer discrimination is victimhood **positive**. Students depicted as a threat or as exploiters is victimhood **negative**.
5. **`both`** only when the text makes two distinct evaluative claims in the same family (e.g. praises Japan-trained teachers and condemns short-course graduates). Ambivalence within a single claim is coded with the dominant direction and `ambiguity = ambivalent`.
6. **Irony**: code the intended sense and set `ambiguity = irony`. If you cannot decide what is intended, code `none` for that family, `ambiguity = irony`, and explain in `notes`.
7. **Neutral administrative text** (regulations, lists of names, results of examinations) is normally `none` in every family unless it contains explicit justification or judgment.

Boundary cases between families that recur:

| Pair | Decision rule |
| --- | --- |
| economic vs modernization | Cost, waste, funding or return on investment → economic. Whether training produces useful reform or expertise → modernization. Both if both claims are made. |
| patriotism vs diplomacy | Loyalty and national duty of students → patriotism. Students as representatives, intermediaries or targets of foreign influence → diplomacy. |
| moral vs patriotism | Personal conduct and character (careerism, corruption, discipline) → moral. Loyalty or betrayal of the nation → patriotism. |
| victimhood vs economic | Students' financial hardship told sympathetically → victimhood (positive); the burden on state or families → economic (negative). Both may apply. |

The **frame label** (NOT_FRAMED, SINGLE_FRAME, MULTIPLE_FRAMES) is not coded by hand. It is derived from the frame columns, counting each family-polarity combination once, exactly as for the models.

### 2.4 Time

Expect 3 to 6 minutes per segment, longer for long segments in classical Chinese. Code in sessions of no more than 90 minutes. Record unexpected difficulties in `notes` rather than revising earlier rows.

## 3. Agreement and adjudication

When both sheets are complete, run:

```bash
python scripts/validation/adjudicate.py agreement --dir validation --coders A B
```

This writes `agreement_report.csv` (Krippendorff's alpha and percentage agreement for every variable, plus the derived label) and `adjudication.xlsx`. Report alpha **before** adjudication in the paper.

In `adjudication.xlsx`, the `final_*` columns are pre-filled where the coders agree and highlighted where they disagree. The two coders meet, discuss each highlighted cell with the text in front of them, and enter the agreed value. If they cannot agree, a third reader decides, or the value most consistent with section 2.3 is chosen and the disagreement is recorded in `adjudication_notes`. Never edit the original coder sheets after this step.

Then run:

```bash
python scripts/validation/adjudicate.py evaluate --dir validation
```

## 4. Phase 2: diagnosing divergence (unblinded)

Only after the gold standard is final, open `phase2_unblinded/diagnosis_sheet.xlsx`. It lists the threshold and interpretive strata with both models' frames and explanations. For each row, compare each model with the gold standard and code up to two causes:

| Cause | Use when |
| --- | --- |
| `lexical_cue_not_frame` | A model assigned a frame because a topic word appears (fees, a foreign country, hardship) without framing |
| `codebook_boundary` | The models chose neighbouring families for the same passage (see boundary table) |
| `polarity_stance` | The models read the direction of the evaluation differently, without irony |
| `irony_missed` | A model took an ironic or rhetorical passage literally |
| `off_topic_segment` | The segment is not about students; one model framed it anyway |
| `text_quality` | Truncation, merged items or OCR noise caused the divergence |
| `classical_language` | The divergence turns on classical syntax, allusion or unpunctuated text |
| `both_readings_defensible` | Gold standard aside, both models' readings are reasonable |
| `model_error_other` | Any other clear error; explain in `diagnosis_notes` |

`closer_to_gold` records which model's frame set is closer to the gold standard (A, B, both or neither). `evaluate` tabulates causes by layer in `eval_causes.csv`.

## 5. Reporting

Report, with intervals: Krippendorff's alpha per family; precision of consensus frames; precision of frames proposed by one model only; F1 per model and family, weighted to the corpus; the distribution of causes by layer. State that the sample is stratified and give the weights. Archive the coder sheets, the adjudication file and `sample_design.json` with the paper's data release.

## Clarifications agreed during the practice round

(Date, rule, example identifier.)
