# ===================== WEEK 9 (Person 1) — COMPUTE-MATCHED BENCHMARK, ONE COLAB CELL =====================
# Colab: Runtime -> T4 GPU. Upload to /content/ :
#   labeled_dataset_v1.csv         (required)
#   baseline_scores_halueval.csv   (required: semantic_entropy, self_consistency per example_id)
#   erdp_per_example.csv           (required: your Week 8 result; probe score = final_score, Qwen rows)
#   baseline_results.json          (optional: gives the semantic-entropy/self-consistency cost per question)
# Methods, all on the SAME HaluEval test set (Qwen2.5-1.5B): probe, P(true), verbalised confidence,
# semantic entropy, self-consistency.  Score direction of each baseline is chosen on VALIDATION only.
# Output: week9_results.zip (downloaded automatically).  Runtime: about 10 minutes.
import os, re, sys, json, time, subprocess, zipfile, warnings
warnings.filterwarnings("ignore")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate"], check=False)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUT = "/content/week9_out"; os.makedirs(OUT, exist_ok=True)
HF = "Qwen/Qwen2.5-1.5B"; MAX_ANS = 400; PROBE_TIMING_N = 300; B = 2000; SEED = 42
BASELINE_SEC_PER_Q_DEFAULT = 0.816    # Person 3's logged value (10 samples/question); overridden by baseline_results.json

# ---------------- pure functions (tested without a GPU) ----------------
def parse_conf(text):
    m = re.search(r"(\d{1,3}(?:\.\d+)?)", text)
    if not m: return np.nan
    v = float(m.group(1)); return min(max(v, 0.0), 100.0)

def auroc_ci(y, s, rng, n=B):
    y = np.asarray(y); s = np.asarray(s); idx = np.arange(len(y)); out = []
    for _ in range(n):
        b = rng.choice(idx, len(idx))
        if y[b].min() == y[b].max(): continue
        out.append(roc_auc_score(y[b], s[b]))
    return np.percentile(out, [2.5, 97.5])

def analyse(df, cost_sec):
    """df: example_id, split, label(1=true), probe, p_true, verbal, semantic_entropy, self_consistency (higher probe/p_true/verbal = more likely TRUE for those).
    cost_sec: dict method -> seconds per example."""
    val, te = df[df.split == "val"], df[df.split == "test"]
    cols = {"Probe (Qwen layer 28)": "probe", "P(true)": "p_true", "Verbalised confidence": "verbal",
            "Semantic entropy": "semantic_entropy", "Self-consistency": "self_consistency"}
    dirs, S = {}, {}
    for name, c in cols.items():
        if c == "probe":
            dirs[name] = 1                                   # fixed: higher score = more likely true (no choice made)
        else:
            v = val.dropna(subset=[c]); dirs[name] = 1 if roc_auc_score(v.label, v[c]) >= 0.5 else -1   # VALIDATION only
        S[name] = te[c].to_numpy() * dirs[name]
    y = te.label.to_numpy(); rng = np.random.default_rng(SEED)
    rows = []
    for name in cols:
        lo, hi = auroc_ci(y, S[name], rng)
        rows.append(dict(method=name, direction=dirs[name], test_auroc=round(roc_auc_score(y, S[name]), 3),
                         ci_low=round(lo, 3), ci_high=round(hi, 3), sec_per_example=cost_sec[name],
                         auroc_above_chance_per_sec=round((roc_auc_score(y, S[name]) - .5) / cost_sec[name], 3)))
    res = pd.DataFrame(rows)
    # paired bootstrap: probe minus each baseline, same resampled test examples
    cmp_ = []; names = list(cols); n = len(y); idx = np.arange(n)
    for o in names[1:]:
        d = []
        for _ in range(B):
            b = rng.choice(idx, n)
            if y[b].min() == y[b].max(): continue
            d.append(roc_auc_score(y[b], S[names[0]][b]) - roc_auc_score(y[b], S[o][b]))
        lo, hi = np.percentile(d, [2.5, 97.5]); diff = roc_auc_score(y, S[names[0]]) - roc_auc_score(y, S[o])
        cmp_.append(dict(comparison=f"Probe minus {o}", difference=round(diff, 3), ci_low=round(lo, 3), ci_high=round(hi, 3),
                         significant=bool(lo > 0 or hi < 0), cost_ratio_vs_probe=round(cost_sec[o] / cost_sec[names[0]], 1)))
    return res, pd.DataFrame(cmp_)

# ---------------- GPU part ----------------
def run_models(df):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(HF)
    mdl = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.float16, device_map="cuda").eval()
    A, Bt = tok.encode(" A", add_special_tokens=False)[0], tok.encode(" B", add_special_tokens=False)[0]
    sync = torch.cuda.synchronize
    def trunc(a): return tok.decode(tok(a, add_special_tokens=False)["input_ids"][:MAX_ANS])
    pt, vb, t_pt, t_vb, bad = [], [], [], [], 0
    with torch.no_grad():
        for r in df.itertuples():
            q, a = r.question, trunc(r.answer)
            p1 = f"Question: {q}\nProposed answer: {a}\n\nIs the proposed answer true?\nA) True\nB) False\nAnswer:"
            e = tok(p1, return_tensors="pt").to("cuda"); sync(); t0 = time.perf_counter()
            lg = mdl(**e, use_cache=False).logits[0, -1].float(); sync(); t_pt.append(time.perf_counter() - t0)
            pt.append(float(torch.softmax(torch.stack([lg[A], lg[Bt]]), 0)[0]))        # P(A) among {A,B}
            p2 = f"Question: {q}\nProposed answer: {a}\n\nOn a scale from 0 to 100, how confident are you that the proposed answer is correct? Reply with only a number.\nConfidence:"
            e = tok(p2, return_tensors="pt").to("cuda"); sync(); t0 = time.perf_counter()
            g = mdl.generate(**e, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id); sync(); t_vb.append(time.perf_counter() - t0)
            v = parse_conf(tok.decode(g[0, e["input_ids"].shape[1]:], skip_special_tokens=True))
            if np.isnan(v): bad += 1; v = 50.0
            vb.append(v)
        # probe cost = one forward pass with hidden states on question+answer (same as extraction)
        sub = df[df.split == "test"].head(PROBE_TIMING_N); t_pr = []
        for r in sub.itertuples():
            e = tok(f"Question: {r.question}\nAnswer: {r.answer}", return_tensors="pt", truncation=True, max_length=512).to("cuda")
            sync(); t0 = time.perf_counter(); mdl(**e, output_hidden_states=True, use_cache=False); sync(); t_pr.append(time.perf_counter() - t0)
    print(f"verbalised-confidence parse failures: {bad}/{len(df)}")
    info = dict(gpu=torch.cuda.get_device_name(0), verbal_parse_failures=bad, n=len(df))
    return pt, vb, float(np.mean(t_pt)), float(np.mean(t_vb)), float(np.mean(t_pr)), info

def main():
    lab = pd.read_csv("/content/labeled_dataset_v1.csv").dropna(subset=["answer"])
    he = lab[(lab.dataset_name == "halueval") & lab.split.isin(["val", "test"])][["example_id", "question", "answer", "split", "label"]]
    base = pd.read_csv("/content/baseline_scores_halueval.csv")[["example_id", "semantic_entropy", "self_consistency"]]
    pr = pd.read_csv("/content/erdp_per_example.csv"); pr = pr[pr.model == "qwen2.5-1.5b"][["example_id", "final_score"]].rename(columns={"final_score": "probe"})
    df = he.merge(base, on="example_id", how="inner").reset_index(drop=True)
    print("val/test rows with baseline scores:", df.split.value_counts().to_dict(), "| test hallucinated:", int(((df.split == 'test') & (df.label == 0)).sum()))
    pt, vb, s_pt, s_vb, s_pr, info = run_models(df)
    df["p_true"], df["verbal"] = pt, vb
    df = df.merge(pr, on="example_id", how="left")                       # probe score exists for test rows only
    print("test rows missing probe score:", int(((df.split == 'test') & df.probe.isna()).sum()))
    sec_q = BASELINE_SEC_PER_Q_DEFAULT; cost_note = "default (Person 3 logged)"
    if os.path.exists("/content/baseline_results.json"):
        try: sec_q = float(json.load(open("/content/baseline_results.json"))["cost"]["seconds_per_question"]); cost_note = "baseline_results.json"
        except Exception as ex: print("could not read cost from json:", ex)
    cost = {"Probe (Qwen layer 28)": s_pr, "P(true)": s_pt, "Verbalised confidence": s_vb, "Semantic entropy": sec_q, "Self-consistency": sec_q}
    res, cmp_ = analyse(df, cost)          # probe direction is fixed, so its missing validation scores are never used
    df.to_csv(f"{OUT}/week9_per_example_scores.csv", index=False)
    res.to_csv(f"{OUT}/week9_method_auroc_and_cost.csv", index=False); cmp_.to_csv(f"{OUT}/week9_paired_comparisons.csv", index=False)
    open(f"{OUT}/week9_notes.txt", "w").write(f"{info}\nSE/SC cost source: {cost_note} (measured on the GPU of whoever produced it, NOT necessarily this one)\n"
        "Probe cost = one forward pass with hidden states (logistic regression itself is negligible). Batch size 1 for every method.\n")
    print(res.to_string(index=False)); print(cmp_.to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        f, ax = plt.subplots(figsize=(6, 4))
        for r in res.itertuples():
            ax.errorbar(r.sec_per_example, r.test_auroc, yerr=[[r.test_auroc - r.ci_low], [r.ci_high - r.test_auroc]], fmt="o", capsize=3, label=r.method)
        ax.axhline(.5, ls=":", c="gray"); ax.set_xscale("log"); ax.set_xlabel("seconds per example (log)"); ax.set_ylabel("HaluEval test AUROC")
        ax.legend(fontsize=7); ax.grid(alpha=.3); f.tight_layout(); f.savefig(f"{OUT}/week9_auroc_vs_cost.png", dpi=160)
    except Exception as ex: print("plot skipped:", ex)
    z = "/content/week9_results.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for fn in os.listdir(OUT): zf.write(f"{OUT}/{fn}", fn)
    try:
        from google.colab import files; files.download(z)
    except Exception: print("Download manually:", z)

if __name__ == "__main__" or "google.colab" in sys.modules:
    main()
