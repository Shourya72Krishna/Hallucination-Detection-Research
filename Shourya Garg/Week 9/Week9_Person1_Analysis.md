# Week 9 — Person 1: compute-matched benchmark analysis, paired tests, QA
Setup: HaluEval, Qwen2.5-1.5B, same 677 test examples (123 hallucinated) for every method; one Tesla T4; batch size 1. Probe = layer 28 logistic regression with tuned C (0.001, from Week 5), trained on the mean of the first 128 answer tokens; scores averaged over 5 seeds. (The first benchmark run used an untuned C=0.01 and gave 0.675; this file uses the tuned rerun, 0.707.)

## 1. Accuracy and cost
| Method | Test AUROC (95% CI) | Sec/example | Cost vs probe |
|---|---|---|---|
| Probe | 0.707 (0.653–0.758) | 0.053 | 1x |
| P(true) | 0.554 (0.494–0.617) | 0.050 | 0.95x |
| Verbalised confidence | 0.574 (0.521–0.626) | 0.203 | 3.8x |
| Semantic entropy* | 0.453 (0.402–0.506) | 0.816** | 15.4x |
| Self-consistency* | 0.450 (0.398–0.502) | 0.816** | 15.4x |
| TF-IDF on answer text (supervised, no LM) | 0.688 (0.637–0.738) | ~0 | ~0 |
| TF-IDF on question text (supervised, no LM) | 0.677 (0.625–0.728) | ~0 | ~0 |
*A priori directions (high entropy = hallucination, high consistency = true). With the direction picked on validation they flip to 0.547 and 0.550; that flip is not a meaningful signal. **From Person 3's logged run (10 samples, ~490 generated tokens per question), not re-timed on this GPU.

## 2. Paired bootstrap (2,000 resamples, same test examples; significant only if the interval excludes 0)
| Comparison | Difference | 95% CI | Significant |
|---|---|---|---|
| Probe − P(true) | +0.153 | 0.090 to 0.219 | yes |
| Probe − verbalised confidence | +0.133 | 0.067 to 0.195 | yes |
| Probe − semantic entropy | +0.254 | 0.171 to 0.331 | yes |
| Probe − self-consistency | +0.257 | 0.179 to 0.335 | yes |
| **Probe − TF-IDF answer text** | **+0.020** | −0.021 to +0.060 | **no** |
| **Probe − TF-IDF question text** | **+0.030** | −0.025 to +0.085 | **no** |

## 3. Reading
1. The probe beats the four zero-shot methods, but semantic entropy and self-consistency were sampled on the question while the labels describe a specific ChatGPT answer, so they sit at chance. State this as a limitation, not as "probe beats semantic entropy".
2. The probe is **not significantly better than a free supervised text classifier** (+0.02, +0.03; intervals include 0). Add this row to the paper's comparison.
3. Cost: the probe is one forward pass, like P(true) (which is far less accurate), and ~15x cheaper than the sampling baselines in this timing; the sampling cost comes from another run, and the probe needs labelled data and open weights.
4. In-domain supervised probe vs zero-shot baselines favours the probe; the transfer matrix shows it does not carry across datasets.

## 4. Technical QA
- **Probe reproduces:** Qwen layer 28, whole-answer features, tuned C: Colab rerun 0.707 vs Week 5 logged 0.702 (+0.005). Llama layer 4: 0.712 vs Week 7 k=128 value 0.703 (+0.009). Small positive gaps are expected because the rerun averages the scores of 5 seeds before computing AUROC, while the logs average per-seed AUROCs. The earlier 0.675 gap was the untuned C.
- **Matrix:** all 36 Week 7 cells recomputed from the raw per-seed file (match, from Week 8).
- **Curve:** the per-prefix numbers come from the Week 6 sweep and from this rerun (see Week 8 addendum); both show the flat per-k-trained curve and the weaker whole-answer probe at early tokens.
- **Failure examples:** all five picked examples are still misclassified by both models in the tuned run.
- **Still open:** Person 3's own end-to-end reproducibility rerun, and measured seed variance of the benchmark (baseline scores are deterministic; the probe used 5 seeds averaged).

## 5. Log entries (tab-separated, Week 9)
```
2026-11-05	Shourya Garg	9	Core Methodology	Compute-matched benchmark run	Ran the probe, P(true), verbalised confidence, semantic entropy and self-consistency on one test set	Colab T4 script scoring 1,353 HaluEval val+test rows; all methods on the same 677 test examples	Benchmark covers five methods on the same set; sec/example measured on one GPU	Probe 0.707, P(true) 0.554, verbalised 0.574, semantic entropy 0.453, self-consistency 0.450 (a priori directions); cost 0.053, 0.050, 0.203, 0.816 s	Offered
2026-11-05	Shourya Garg	9	Core Methodology	Accuracy per unit cost	Compared detection quality against inference cost	Combined AUROC with seconds per example; added supervised TF-IDF text baselines	Probe is ~15x cheaper than the sampling baselines but not significantly better than a free TF-IDF text classifier	Probe 0.707 vs TF-IDF answer 0.688; semantic entropy and self-consistency cost taken from Person 3's run (not re-timed)	Offered
2026-11-05	Shourya Garg	9	Core Methodology	Paired significance tests	Tested every probe-vs-baseline difference with a paired bootstrap	2,000 resamples on the same 677 test examples	Probe beats the four zero-shot baselines; no difference vs TF-IDF answer or question text	Probe minus semantic entropy +0.254 [0.171, 0.331]; minus TF-IDF answer +0.020 [-0.021, 0.060]	Offered
2026-11-05	Shourya Garg	9	Core Methodology	Technical QA	Checked that earlier results reproduce	Recomputed the 36 matrix cells; reran extraction and probes in Colab with the tuned C from Week 5	Probe reproduces (Qwen 0.707 vs 0.702 logged; Llama 0.712 vs 0.703); the first run's 0.675 was the untuned C; Person 3's end-to-end rerun still to be checked	Matrix 36/36 match; Qwen +0.005, Llama +0.009 vs logged	Offered
```
