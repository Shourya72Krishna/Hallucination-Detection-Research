# Seed Protocol (Week 4, Person 1)

## 1. What is a seed? (in very simple words)

Computers cannot pick truly random numbers. When a program needs "randomness" (for example, to shuffle data or to choose starting values for a model), it uses a **starting number** and then follows a fixed formula to make numbers that *look* random.

That starting number is called a **seed**.

- Same seed = the program makes the **same "random" choices every time**.
- Different seed = the program makes **different "random" choices**.

**Real-life example:** Imagine shuffling a deck of cards. If somebody tells you "shuffle it exactly like I did with shuffle number 42", you get the same order every time. If they say "use shuffle number 43", you get a different order. The shuffle number is the seed.

## 2. Why does our project need seeds?

Machine learning results change a little depending on random choices: which examples the model sees, in what order, and what values it starts with.

Because of this, **one run can be lucky or unlucky.** Example: we run a probe once and get a score of 0.70. Was it truly 0.70, or did we just get a lucky shuffle? With one run, we cannot know.

So we do two things:
1. **Fix the seeds**, so anyone can repeat our experiment and get the same numbers (this is called *reproducibility*).
2. **Run 5 different seeds**, and report the average and the spread, so we know the result is not just luck.

## 3. The rule

**Every important number in our paper is reported as: mean +/- std, over 5 seeds.**

- **Seeds we use:** 42, 43, 44, 45, 46 (always the same five, nobody changes them)
- **Mean** = the average of the 5 results.
- **Std** (standard deviation) = how much the 5 results differ from each other. Small std means the result is stable. Big std means it changes a lot from run to run.

**Example:** the 5 runs give 0.69, 0.70, 0.71, 0.70, 0.70. We report: `0.700 +/- 0.007`. A reader sees the score is about 0.70 and very stable.

We never report a number from a single run.

## 4. What exactly does a seed change in our project?

1. **Which part of the training data the probe learns from.** For each seed, the probe trains on a different random 80% of the training split. (Why: the mass-mean probe has no randomness by itself. If we did not do this, all 5 seeds would give the exact same number and std would be zero, which would tell us nothing.)
2. **Starting values and data order** for the logistic regression probe and the small neural-network (MLP) probe.
3. **Random sampling** inside the baseline methods (semantic entropy and self-consistency both sample several answers from the model).

## 5. What does NOT change between seeds

- The 70/15/15 train/validation/test split from Spec v1 stays **fixed**.
- The **validation and test data are identical** for all 5 seeds.

Why: if the test data changed with each seed, we would not be comparing like with like. We want only the training randomness to change.

## 6. Other rules that go with it

- **Std type:** use the sample standard deviation (ddof=1 in numpy).
- **Format:** 3 decimal places, like `0.699 +/- 0.012`.
- **Layer plots:** the accuracy-per-layer graphs must show std as error bars.
- **Logging (Person 3):** log all 5 seeds as 5 separate rows in the Accuracy/AUROC tab, not only the mean.
- **Choosing the best layer:** choose it using the **validation** split only. Then report that layer's **test** number. Never choose the layer by looking at test results, because that gives an unfairly good score.

## 7. How to use it in code

The file `seed_protocol.py` does all of this:

```python
from seed_protocol import run_seeds, fmt

# my_probe_fn(train_idx, seed) trains a probe and returns its test AUROC
mean, std, per_seed = run_seeds(my_probe_fn, idx_train)
print(fmt(mean, std))     # example output: 0.699 +/- 0.012
```
