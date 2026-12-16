# Sweep Design (Week 5, Person 1) - for Person 3 to run

## 1. What question does the sweep answer?
How early in an answer, and at which layer inside the model, does the probe start to detect a hallucination reliably?
This sweep produces the data for the paper's main figure (the earliest-reliable-detection curve).

## 2. What we vary (the three "knobs")
| Knob | Values |
|---|---|
| Layer | 0, 4, 8, 12, 16, 20, 24, 28 (layer 0 = just the word embeddings) |
| How much of the answer the probe sees | the first 1, 2, 4, 8, 16, 32, 64, 128 answer tokens, plus "all" (the whole answer) as a reference |
| Probe | mass-mean, and logistic regression (C chosen by cross-validation in Week 5) |

Both models (Qwen2.5-1.5B, Llama-3.2-3B). For each setting the probe sees the **average** of the activations over the first k tokens. If an answer is shorter than k tokens, all of its tokens are used.

## 3. Why only HaluEval?
Token position only means something for long answers. HaluEval answers average about 110 tokens. TruthfulQA answers average about 9 and SimpleQA about 6. So the sweep runs on HaluEval only.

## 4. Why layer 0 is inside the sweep (the "words only" control)
Layer 0 has no real computation, only the words themselves. In Week 5 it already scored about 0.70 on HaluEval. At every k, the sweep reports how much the best layer beats layer 0. If the gain is small, the probe is mostly reading wording, and the paper must say so. If the gain grows with k, the model really builds a truth signal as it reads more of the answer.

## 5. Fixed rules (same as the earlier protocols)
- 5 seeds (42-46); each seed trains on a different 80% of the train split; validation and test splits never change.
- The best layer for each k is chosen on the **validation** split only. The number reported is that layer's **test** AUROC (mean +/- std).
- Report all differences with the paired bootstrap rule (significance_protocol.md).

## 6. What you get at the end
- `sweep_best_curve.csv`: one row per model, probe and k: best layer, test AUROC, layer-0 AUROC, gain over layer 0
- `sweep_layer_k_table.csv`: every layer and k
- `sweep_results_per_seed.csv`: raw per-seed results
- `sweep_curve.png`: AUROC against k, one panel per model

## 7. How to run
1. Open `week6_sweep.ipynb` in the **same Colab session** that holds `/content/full_extraction`. It needs the `shards/` folders (about 12 GB for Qwen and 24 GB for Llama). They are too big for Drive, so they exist only in the session that ran the extraction.
2. If that session is gone, rerun `full_extraction_clean.ipynb` first. It is resumable, but it takes a long time, so plan for it.
3. Run the cells top to bottom. No GPU is needed.
4. Time: roughly 30 to 90 minutes (an estimate, mostly the logistic-regression fits and reading the shards).
5. Log the four output files in the shared sheet.

## 8. Known limits
- Averaging the first k tokens is a proxy for "the probe has read k tokens". The exact per-token curve (one prediction per position) comes later from the best configuration found here.
- Only the first 128 answer tokens are stored, so k stops at 128.
- HaluEval answers are written by ChatGPT, not by Qwen or Llama. The curve says how early the signal shows up when the model reads an answer; it does not yet say anything about the model's own generations.
