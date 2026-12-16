import os, warnings, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

DIR = "/content/full_extraction"
PROBE_MODELS = ["qwen2.5-1.5b", "llama-3.2-3b"]
DATASETS = ["truthfulqa", "halueval", "simpleqa"]
LAYERS = [0, 4, 8, 12, 16, 20, 24, 28]
SEEDS = [42, 43, 44, 45, 46]
TRAIN_FRAC, LR_C, B = 0.8, 0.01, 1000
BASELINE_CSV = "/content/baseline_scores_halueval.csv"   # Person 3's file (optional)

layer_tbl = pd.read_csv(f"{DIR}/task2_layer_table.csv")
def best_layer(m, d, p):                       # layer chosen on VALIDATION only
    t = layer_tbl[(layer_tbl.model == m) & (layer_tbl.dataset == d) & (layer_tbl.probe == p)]
    return int(t.loc[t.val_mean.idxmax(), "layer"])

def sub(idx, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=int(len(idx) * TRAIN_FRAC), replace=False))

def seed_avg_scores(Xl, y, tr, te, probe):     # average of 5 seeds' z-scored test scores
    out = np.zeros(len(te))
    for seed in SEEDS:
        trs = sub(tr, seed); Xtr, ytr = Xl[trs], y[trs]
        if probe == "mass_mean":
            s = Xl[te] @ (Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0))
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=LR_C, max_iter=300, class_weight="balanced")).fit(Xtr, ytr)
            s = clf.decision_function(Xl[te])
        out += (s - s.mean()) / (s.std() + 1e-12)
    return out / len(SEEDS)

def paired_boot(y, a, b, B=B, seed=0):         # same resampled examples for both scores
    rng = np.random.default_rng(seed); n = len(y); diffs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max(): continue
        diffs.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return roc_auc_score(y, a), roc_auc_score(y, b), lo, hi

base = pd.read_csv(BASELINE_CSV).drop_duplicates("example_id").set_index("example_id") if os.path.exists(BASELINE_CSV) else None
if base is None: print("Baseline CSV not found -> skipping probe-vs-semantic-entropy comparisons (upload it to /content).")

rows = []
for m in PROBE_MODELS:
    X = np.load(f"{DIR}/pooled_{m}.npy", mmap_mode="r")
    man = pd.read_csv(f"{DIR}/manifest_{m}.csv")
    y, split, ds = man.label.values, man.split.values, man.dataset_name.values
    lenf = np.log1p(man.n_tokens.values).reshape(-1, 1)
    for d in DATASETS:
        tr = np.where((ds == d) & (split == "train"))[0]; te = np.where((ds == d) & (split == "test"))[0]
        yte = y[te]; S = {}
        for p in ["mass_mean", "logreg"]:
            li = LAYERS.index(best_layer(m, d, p))
            S[p] = seed_avg_scores(np.asarray(X[:, li, :], dtype=np.float32), y, tr, te, p)
        S["length_only"] = LogisticRegression(class_weight="balanced").fit(lenf[tr], y[tr]).decision_function(lenf[te])
        if d == "halueval" and base is not None:
            ids = man.example_id.values[te]
            if set(ids) <= set(base.index):
                vb = base[base.split == "val"]
                for col, name in [("semantic_entropy", "semantic_entropy"), ("sc_risk", "self_consistency")]:
                    sign = 1 if roc_auc_score(vb.label, -vb[col]) >= 0.5 else -1      # orient on VAL
                    S[name] = sign * -base.loc[ids, col].values.astype(float)
            else:
                print("Baseline IDs do not cover this model's HaluEval test split; skipping baselines.")
        pairs = [("mass_mean", "logreg"), ("mass_mean", "length_only"), ("logreg", "length_only")]
        pairs += [(a, b) for a in ["mass_mean", "logreg"] for b in ["semantic_entropy", "self_consistency"] if b in S]
        for a, b in pairs:
            aa, ab, lo, hi = paired_boot(yte, S[a], S[b])
            rows.append(dict(model=m, dataset=d, A=a, B=b, auroc_A=round(aa, 3), auroc_B=round(ab, 3),
                             diff=round(aa - ab, 3), ci95=f"[{lo:+.3f}, {hi:+.3f}]",
                             significant="YES" if (lo > 0 or hi < 0) else "no"))
        print("done", m, d)

out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(f"{DIR}/task4_significance.csv", index=False)
