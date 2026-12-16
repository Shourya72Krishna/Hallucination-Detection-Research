# Week 8 — Person 1 (Core Methodology & Novelty Lead)
Tasks per Execution Plan: (1) take Person 3's Week 7 generalisation matrix, (2) analyse where/why transfer degrades, (3) earliest-reliable-detection curve, (4) failure analysis by hallucination type + 3–5 examples for Person 4, (5) cross-check one Week 7 number.

**Status:** (1), (2), (5) done. (3) done at the level the existing data allows (HaluEval, prefix-pooled); the per-example ERDP version is a ready, tested script that must run in your Colab session. (4) is **not done**: it needs per-example probe scores and HaluEval hallucination types, neither of which is in the shared folder (see §4).

---
## 1. Cross-check of Person 3's Week 7 numbers (PASS, with one file problem)
- Recomputed all 36 cells of `generalisation_matrix.csv` (2 models × 2 probes × 9 cells) from the raw `generalisation_per_seed.csv` (mean and sd over seeds 42–46, at the logged layer): **36/36 match** (mean ±0.0005, sd ±0.001). Example: Qwen, logreg, TruthfulQA→HaluEval, layer 16: logged 0.391, recomputed 0.391.
- Layer selection: the layer logged for each of the 12 same-dataset cells equals the argmax of mean **source-validation** AUROC in the raw file (12/12). No test-set layer selection.
- **File problem:** `WEEK_7/generalisation_per_seed.csv` in the shared folder has **720 rows and Qwen only**. The copy inside `week7_final_outputs.zip` has **1,440 rows (both models)**, which is the count in Person 3's log. Ask Person 3 to delete/replace the loose file so nobody cross-checks Llama against a missing file. All numbers above use the zip copy.
- Output: `week8_crosscheck_week7.csv`.

## 2. Where and why cross-dataset transfer degrades
**Facts (Table III):** 0/24 off-diagonal cells are confidently above chance; most are *below* 0.5; worst: HaluEval→TruthfulQA 0.327 (Llama), 0.402 (Qwen). Mass-mean is as bad (e.g. 0.351, 0.357).

**New check — a words-only classifier fails the same way** (TF-IDF + logistic regression on the answer text, no language model, same splits; `week8_transfer_probe_vs_words.png`):

| train \ test | TQA | HE | SQA |
|---|---|---|---|
| TruthfulQA | **0.813** | 0.457 | 0.548 |
| HaluEval | 0.458 | **0.688** | 0.483 |
| SimpleQA | 0.465 | 0.517 | **0.560** |

TruthfulQA↔HaluEval is ~0.46 for the bag-of-words model and ~0.33–0.42 for the probes, so the reversal exists at the surface-text level. Interpretation (to be stated as a hypothesis, not proven): **what separates true from false is dataset-specific** and even points the opposite way. TruthfulQA falsehoods are short human-written misconceptions; HaluEval falsehoods are fluent ChatGPT text; SimpleQA "false" means Qwen's own wrong answer (96.5% of rows). A direction learned in one setting is not a general "this is false" direction.

Supporting diagnostics:
- **Question-only classifier:** TruthfulQA 0.517 (≈ chance by construction, each question appears with both labels), HaluEval 0.677 (vs probe 0.717), SimpleQA 0.654 (but only 23 positive test rows). On HaluEval the question text alone carries most of the signal.
- **Class rates differ:** true share is 52.5% (TQA), 81.9% (HE), 3.5% (SQA); a probe trained at one base rate is scored against another (AUROC is rate-free, but the learned direction is not).
- **Length is not the explanation:** answer-length AUROC vs label on test is 0.53 / 0.48 / 0.54.
- **Layer 0 transfers equally badly** (e.g. 0.42–0.55 off-diagonal), so deeper layers do not rescue transfer.
- **Reading values below 0.5:** an AUROC of 0.33 means the ranking is reversed (1−0.33 = 0.67), i.e. a *consistent* but opposite direction, not noise. Do not describe such cells as "random".
- SimpleQA-as-target cells have CIs of ±0.1 (23 positives) and carry no weight alone.

**What we cannot say yet:** whether training on a mixture of datasets fixes it (planned, not run), or whether larger models transfer.

## 3. Earliest-reliable-detection curve (central figure)
File: `week8_detection_curve.png`, data: `week8_detection_curve_table.csv`. Built from Person 3's Week 6 sweep, HaluEval only, best layer per k chosen on validation, x-axis converted from "k tokens" to **mean % of the answer seen** (HaluEval mean length 110 tokens, so k=1 is 1.2% of the answer, k=128 is 93%).

Headline numbers (logistic regression):
- Qwen: 0.710 at 1.2% of the answer vs 0.720 whole answer (**95% of the above-chance signal already at the first token**); reaches 0.720 at 4.8%.
- Llama: 0.712 at 1.2% vs 0.695 whole answer (the first-token score is not lower than the whole-answer score).
- Probe vs words-only (layer 0): the gap is largest at the start (Qwen k=1: +0.060, 95% CI −0.002 to +0.114, **not** significant; k=8 and k=16 are significant) and shrinks to ≈0 by the whole answer (−0.002 [−0.054, +0.050]).
- Honest reading: the curve is **flat**. It does not show a signal that *builds up* as the answer is read; it shows information present from the first token, and the question-only test says much of it comes from the question. This is consistent with the paper's discussion and should be kept that way.

Caveats to resolve before this is called final:
1. **`k=128` and `all` are identical to 16 decimals** in `sweep_best_curve.csv` (e.g. Qwen logreg test 0.7204572803850782 for both). In the sweep code `all` is meant to come from the whole-answer pooled file, and 33% of HaluEval answers exceed 128 tokens, so the two should differ slightly. Either the pooled file was built over the first 128 tokens, or the table was mislabeled. Check with `np.abs(pooled[halu_idx] - prefix128).max()` on the Colab session. Until then, "whole answer" in the curve = "first 128 tokens (93% of the average answer)".
2. Error bars are the sd over 5 seeds only (different 80% train subsamples), which understates test-set uncertainty. Use the bootstrap CIs (`sweep_bootstrap_*.csv`) for any claim of difference.
3. Only HaluEval; TruthfulQA and SimpleQA answers average 9 and 6 tokens, so a prefix curve there is meaningless. The paper's plan says the curve is cross-model and cross-dataset; state clearly that it is cross-model, single-dataset.
4. HaluEval answers are ChatGPT text teacher-forced through our models, not the models' own generations. "Detection while generating" is therefore not shown directly.
5. Spec v1's per-example ERDP (prediction stays correct to the end) is stricter than AUROC-vs-prefix; with AUROC ≈ 0.72 expect a high "never reliable" rate. Run `week8_erdp_failure.py` (tested on synthetic shards; it found and I fixed one indexing bug) to get median normalised ERDP and the failure rate. Report the failure rate prominently.

## 4. Failure analysis by hallucination type — blocked
Needs (a) per-example probe scores (not saved by any Week 5–7 notebook) and (b) a hallucination type per HaluEval row. `labeled_dataset_v1.csv` has no type column and Spec v2's `hallucination_spans` was not carried into it; the `halueval_samples.jsonl` in Week 3 holds sampled answers for the entropy baselines, not types. Plan: run `week8_erdp_failure.py` (writes `failure_cases.csv`: 5 most confident misses and 5 most confident false alarms per model), then join the HaluEval type/span fields from the original dataset on `question` and hand 3–5 cases to Person 4. Until then, nothing here should be cited as a type-level finding.

## 5. Paper text suggestions (for Person 4)
- Add to Results F: "A bag-of-words classifier on the answer text shows the same pattern (TruthfulQA→HaluEval 0.46, HaluEval→TruthfulQA 0.46), so the reversed transfer is present at the surface-text level."
- Keep the conclusion: promising as a within-domain flag; unproven as a general detector.
- Fix wording: Fig. 2 and §IV-D call the last point "whole answer"; align with caveat 1 once checked.

## 6. Work-log entries (paste into Team Work Log, Week 8, Core Methodology)
1. *Take Person 3's Week 7 generalisation results* — Reviewed matrix, checks, per-seed file and heatmap; found loose per-seed CSV has 720 rows/Qwen only vs 1,440 in the zip. Key: 36 cells, 0/24 off-diagonal above chance.
2. *Cross-check Week 7* — Recomputed all 36 matrix cells from raw per-seed scores and the 12 validation-selected layers. All match (≤0.0005).
3. *Transfer-failure analysis* — Added TF-IDF words-only transfer matrix and question-only classifier. Words-only TQA↔HE 0.46; HE question-only 0.677; reversal exists without the model.
4. *Earliest-reliable-detection curve* — Rebuilt curve on % of answer seen. Qwen logreg 0.710 at 1.2% vs 0.720 whole; flat; flagged k=128 = all identity.
5. *ERDP + failure-case script* — Wrote and synthetic-tested `week8_erdp_failure.py`; real run and type-level analysis pending Colab shards.
