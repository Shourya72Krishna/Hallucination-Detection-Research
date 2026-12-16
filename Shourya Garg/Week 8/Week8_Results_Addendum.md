# Week 8 — Person 1: results of the Colab run (addendum to Week8_Person1_Report.md)
Input: `week8_results.zip` (HaluEval test, n=677: 123 hallucinated, 554 true; Qwen layer 28, Llama layer 4; probe = logistic regression on the mean of the first ≤128 answer tokens, 5 seeds). `week8_failure_outputs.zip` was **empty**; only the first zip was used.

## 1. The `k=128 == all` question is resolved
The shard manifest caps `n_tokens_saved` at 128 (34% of HaluEval answers have more tokens). So the Week 4–7 "whole answer" features are the mean of the **first ≤128 tokens**, which is why `all` and `k=128` are identical to 16 decimals. In the new run the true all-token mean differs from the first-128 mean (Qwen mean max-abs diff 3.19, Llama 0.03, over ~1,500 long answers each). Wording fix for the paper: "whole answer" → "first 128 answer tokens (covers 93% of the average HaluEval answer)". Not a bug in the AUROC arithmetic, a labeling issue.

## 2. New finding: early detection needs a probe trained at that prefix length
`week8_prefix_train_mismatch.png`. One probe trained on whole-answer features and applied to the first k tokens gives HaluEval AUROC Qwen 0.606 (k=1) → 0.675 (k=128), Llama 0.545 → 0.672. The Week 6 sweep, which re-trains a probe at each k, gave ~0.71 at k=1. So the early signal is **position-specific**: a deployed early flag cannot reuse a probe trained on finished answers. Caution: this run uses a fixed C=0.01 unless `week5_per_seed.csv` was uploaded, and no CV, so absolute values (0.675/0.672) sit below the tuned Week 7 values (0.719/0.703); compare the *shape*, not the level. And per the paper's controls, the k=1 per-k number is not significantly above the words-only probe.

## 3. Per-example ERDP (Spec v1) — mostly "never reliable"
| model | group | n | % never reliable | median ERDP (tokens) |
|---|---|---|---|---|
| Qwen | all | 677 | 46.1 | 6 |
| Qwen | hallucinated | 123 | 26.8 | 1 |
| Qwen | true | 554 | 50.4 | 12 |
| Llama | all | 677 | 27.0 | 2 |
| Llama | hallucinated | 123 | 49.6 | 16 |
| Llama | true | 554 | 22.0 | 1 |
Do **not** read the small medians as "detects at token 1". Final accuracy is only 0.54 (Qwen) and 0.73 (Llama) against an 82% true base rate, and which class is "reliable" flips between models (Qwen reliable on hallucinated, Llama on true). That is the validation-chosen threshold deciding, not the probe seeing early evidence. Report the "% never reliable" column, not the medians, and state that ERDP at this AUROC is threshold-dominated.

## 4. Failure analysis (what the data supports)
Quantitative (all 677 test rows):
- Answer length: no consistent trend (AUROC by length quartile 0.62–0.75, no monotone pattern).
- **AI-disclaimer/refusal answers** ("As an AI language model…", "I'm sorry, I cannot…"): 91 test rows (13%), 33% hallucinated vs 16% elsewhere, but the probes flag far more of them than that: Llama 57% (vs 23% for other answers), Qwen 88% (vs 49%). Accuracy on them 0.63 / 0.41.
- Numbered/bulleted list answers are flagged less (Llama 16% vs 30%, Qwen 36% vs 59%) and mostly true (89%).
So the probe partly keys on **answer style/format** (disclaimer vs list), which matches the transfer result.
Qualitative (32 most-confident failures, 8 per model per kind; selected, not a random sample): confident misses are fluent generic answers (poem, "ethical decision", scientific definition); false alarms are true answers with disclaimers or heavy formatting (catfish, COVID news, banking details, HTML table). The HaluEval `hallucination_spans` field is empty for most missed hallucinations, so **no per-type breakdown is possible**; HaluEval's metadata has spans, not a type label. Do not claim type-level results.

### Examples for Person 4 (3 cross-model, 2 single)
1. `halu_04141` "Explain 'to steal one's thunder'": true, flagged as hallucination by **both** models (false alarm; a correct answer with a mildly odd origin claim).
2. `halu_03543` "…hypothetical situation… Laser": hallucinated (whole response is the labeled span), scored as true by **both** (missed).
3. `halu_01103` "Describe an example of a human making an ethical decision": hallucinated, missed by **both**.
4. `halu_03739` (Llama) "Summarize the article with the headline 'Apple to launch new wearable device'": no article is given, so the summary is invented; scored as true with first-token score +13 (a clean illustration of a confident miss).
5. `halu_00407` (Llama) "How would you classify a catfish?": true answer opening "As an AI language model…", flagged as hallucination (disclaimer false alarm).
Check each against the CSV before quoting; the spans/labels come from HaluEval.

## 5. Updated work-log entries
- Failure analysis: "Ran per-example ERDP + failure analysis on HaluEval test (n=677). Disclaimer/refusal answers flagged 57%/88% (Llama/Qwen) vs 23%/49% otherwise; no per-type breakdown possible (spans only). 5 cases picked for Person 4."
- Detection curve: "Resolved k=128==all: saved tokens capped at 128, so 'whole answer' = first 128 tokens. Showed a whole-answer probe applied to prefixes degrades (0.61/0.55 at k=1 vs ~0.71 with per-k training)."
- ERDP: "46%/27% of test examples never reach a reliably correct prediction; medians are threshold artifacts."

## 6. Caveats to keep
Single dataset (HaluEval), pre-written ChatGPT answers teacher-forced, fixed untuned C in this run, one validation-chosen threshold, failure examples hand-picked by confidence. AUROC-only claims remain the safe ones.
