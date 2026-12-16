# Significance Test Protocol (Week 4, Person 1)

## 1. The problem this solves (simple words)

Say our probe scores 0.70 and a baseline scores 0.55. Is our probe really better, or did it just get lucky on this particular test set?

Our test sets are small. For example, SimpleQA has only 23 "true" examples in its test split. With so few examples, a gap of 0.05 or even 0.10 can appear by pure luck. So we never say "A is better than B" just because A's number is bigger. We run a **significance test** first.

## 2. The test we use: paired bootstrap

**Bootstrap in one line:** pretend we could re-run the experiment many times, by re-drawing the test set at random (with repeats) from the test examples we already have.

**Steps:**
1. We have a test set of N examples. Both methods (A and B) have a score for every example.
2. Draw N examples at random **with replacement** (some examples appear twice, some not at all). This is one "resample".
3. On this resample, compute AUROC for A and AUROC for B, and subtract: `diff = AUROC(A) - AUROC(B)`.
4. Repeat 1,000 times. We now have 1,000 values of `diff`.
5. Sort them. The 25th smallest and the 975th smallest form the **95% interval**.

**"Paired"** means A and B are always scored on the **same** resampled examples each time. This is fairer, because both methods face the same easy and hard examples.

## 3. The rule (decides if a difference is real)

- If the 95% interval is **entirely above 0** (for example [+0.04, +0.19]) then A is really better than B.
- If it is **entirely below 0** then B is really better than A.
- If the interval **contains 0** (for example [-0.03, +0.12]) then we **cannot** say they are different. We write "no significant difference".

A difference is never called "real" in the paper without passing this rule.

## 4. What we compare

For each model (Qwen, Llama) and each dataset:
- mass-mean probe vs logistic regression probe
- each probe vs a length-only baseline (answer length alone, to make sure the probe is not just detecting short vs long answers)
- On HaluEval only: each probe vs semantic entropy and vs self-consistency

## 5. Fixed settings (nobody changes these)

- Resamples: 1,000
- Metric: AUROC
- Interval: 95% percentile interval
- Probe scores: the average of the 5 seed runs (seeds 42-46) per test example, from the layer chosen on validation
- Baseline direction (which way "more risky" points) is decided on the validation split, never the test split
- Report format: `diff = +0.15, 95% CI [+0.09, +0.21]`

## 6. Important warning

We run many comparisons. If you test 20 things at the 95% level, about 1 will look "significant" by pure chance. So in the paper we only highlight the few comparisons we planned in advance (probe vs semantic entropy and self-consistency, mass-mean vs logistic regression). The rest are reported as extra detail.
