# Cross-Dataset Generalisation Matrix: Design (Week 6, Person 1)

## 1. What question does it answer?
A probe learns from one dataset. Does it still work on a different dataset it has never seen? If yes, the probe has found something general. If it only works on its own dataset, it may be reading that dataset's habits (wording, style, topics) and not a general truth signal.

## 2. What we do
1. Pick a **source** dataset (TruthfulQA, HaluEval or SimpleQA).
2. Train the probe on the source dataset's **train** split only. The scaler (the step that rescales the numbers) is also fitted on this data only.
3. Choose the layer using the source dataset's **validation** split only.
4. Test the trained probe, with no changes, on the **test** split of every dataset: the other two (cross-dataset) and its own (the reference).
5. Repeat for the 3 sources, 2 models (Qwen, Llama) and 2 probes (mass-mean, logistic regression), with 5 seeds each (42-46).

"Cold" means nothing is re-tuned on the target dataset: no new layer, no new settings, no extra training.

## 3. How to read the result
A 3 x 3 table per model and probe. Rows = trained on, columns = tested on. The diagonal is the same-dataset score; the other six cells are the cross-dataset scores. Each cell is AUROC, mean +/- std over 5 seeds, with a 95% interval from resampling the test set.

A cross-dataset cell counts as "above chance" only if the whole 95% interval is above 0.5.

## 4. Controls that are built in
- **Layer 0 (just the words).** Every cell also shows layer 0's score. If layer 0 transfers as well as the best layer, the probe is carrying wording, not a truth signal.
- **Answer length only.** Every cell also shows a probe that only knows how long the answer is.
- **Same-dataset checks from Week 5** (run on the diagonal with the paired bootstrap): is logistic regression really better than mass-mean? Does the best layer really beat layer 0?

## 5. Warnings to keep in mind
- The datasets label different things: TruthfulQA marks correct and incorrect answer texts, HaluEval marks ChatGPT's hallucinations, SimpleQA marks Qwen's own answers by an automatic rule. Weak transfer may mean the labels differ, not that the probe is bad.
- The class rates differ a lot (SimpleQA is about 3.5% true), which is why we use AUROC and never accuracy.
- Any cell where **SimpleQA is the test set** is noisy: its test split has only 23 true examples. Do not draw conclusions from it alone.
- This is a first look, not proof. A probe can only be called general if it passes the controls above in several cells.

## 6. What you get at the end
- `generalisation_matrix.csv`: every cell with layer, AUROC, interval, layer-0 and length-only scores
- `generalisation_checks.csv`: the two Week 5 checks
- `generalisation_per_seed.csv`: raw per-seed scores
- `generalisation_heatmap.png`: the matrices as a picture (Person 2 can restyle it)

## 7. How to run
1. Upload `generalisation_matrix.ipynb` to Colab (CPU is fine).
2. Put `small_outputs.zip` into `/content/` (or the already-unzipped files in `/content/full_extraction/`). The notebook unzips it.
3. Run the cells top to bottom. About 10 to 25 minutes (an estimate; there is no cross-validation, only 240 probe fits).
4. Log the CSVs in the Generalisation Matrix tab of the shared sheet.
