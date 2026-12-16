"""
Week 4 (Person 3) - activation extraction runner, built to Spec v2 and the REAL labeled_dataset_v1.csv
(columns: example_id, dataset_name, question, answer, label, split, source, label_method).

Commands:
  python week4_extract.py stats  --data labeled_dataset_v1.csv
  python week4_extract.py run    --model qwen2.5-1.5b --dataset halueval --limit 50      # mini run first
  python week4_extract.py run    --model qwen2.5-1.5b --dataset halueval                  # full job
  python week4_extract.py verify --model qwen2.5-1.5b --dataset halueval

Storage knobs (ask Person 1 before changing from Spec v2 defaults):
  --layers all|every4   Spec v2 default rule when over quota = every4 (0,4,...,28)
  --dtype  fp32|fp16    Spec v2 says fp32. fp16 halves storage -> needs Person 1's OK.
  --cap    N            max answer tokens cached. NOT in Spec v2 -> needs Person 1's OK.

TODO items to match Person 1's pipeline: build_prompt(), tokenization/BOS handling.
SimpleQA: the CSV already contains the model-generated answer and its label, so we teacher-force
THAT text (re-generating would break the label). Ask Person 2 which model generated it.
"""
import argparse, os, json, time, subprocess, csv, datetime
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = {"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
          "llama-3.2-3b": "meta-llama/Llama-3.2-3B"}  # gated: accept licence + huggingface-cli login
HIDDEN = {"qwen2.5-1.5b": 1536, "llama-3.2-3b": 3072}
LAYER_SETS = {"all": list(range(29)), "every4": list(range(0, 29, 4))}
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}


def build_prompt(question):
    # TODO: replace with Person 1's exact prompt template
    return f"Question: {question}\nAnswer:"


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def load_clean(path, dataset=None):
    df = pd.read_csv(path)
    bad = df[df.answer.isna() | (df.answer.astype(str).str.strip() == "")]
    if len(bad):
        print(f"WARNING dropping {len(bad)} rows with empty answer: {bad.example_id.tolist()}  (log in notes + tell Person 2)")
    df = df.drop(bad.index)
    return df[df.dataset_name == dataset] if dataset else df


def cmd_stats(a):
    df = load_clean(a.data)
    tok = AutoTokenizer.from_pretrained(MODELS["qwen2.5-1.5b"])
    df["ntok"] = [len(tok(" " + str(x), add_special_tokens=False).input_ids) for x in df.answer]
    print(df.groupby("dataset_name").ntok.describe(percentiles=[.5, .95]).round(1))
    print("\nStorage (GB) = layers x tokens x hidden x bytes. Qwen / Llama / total")
    for cap in [32, 64, 128, 10**6]:
        T = np.minimum(df.ntok, cap).sum()
        for lname, L in [("all29", 29), ("every4", 8)]:
            for dname, b in [("fp32", 4), ("fp16", 2)]:
                q, l = L * T * 1536 * b / 1e9, L * T * 3072 * b / 1e9
                print(f"cap={cap if cap < 10**6 else 'none':>5}  {lname:6s} {dname}  {q:7.1f} / {l:7.1f} / {q+l:7.1f}")


def cmd_run(a):
    layers, dtype = LAYER_SETS[a.layers], DTYPES[a.dtype]
    df = load_clean(a.data, a.dataset)
    if a.limit:
        df = df.sample(n=min(a.limit, len(df)), random_state=0)
    out_dir = f"cache/{a.model}/{a.dataset}"
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODELS[a.model])
    model = AutoModelForCausalLM.from_pretrained(MODELS[a.model], torch_dtype=torch.float16, device_map="auto").eval()
    failed, t0 = [], time.time()
    for _, r in df.iterrows():
        path = f"{out_dir}/{r.example_id}.pt"
        if os.path.exists(path):
            continue  # resumable
        try:
            with torch.no_grad():
                p = tok(build_prompt(r.question), return_tensors="pt").input_ids.to(model.device)
                ans = tok(" " + str(r.answer), add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)[:, :a.cap]
                out = model(torch.cat([p, ans], 1), output_hidden_states=True)
                hs = torch.stack([out.hidden_states[l][0, p.shape[1]:] for l in layers]).to(dtype).cpu()  # [L,T,H]
            torch.save({"example_id": r.example_id, "dataset_name": r.dataset_name, "model_name": a.model,
                        "split": r.split, "source": r.source, "layer_indices": layers,
                        "hidden_state": hs, "label": int(r.label)}, path)
        except Exception as e:
            failed.append({"id": r.example_id, "error": str(e)[:200]})
            torch.cuda.empty_cache()
    mins = (time.time() - t0) / 60
    json.dump(failed, open(f"{out_dir}/failed.json", "w"), indent=1)
    files = [f for f in os.listdir(out_dir) if f.endswith(".pt")]
    size = sum(os.path.getsize(f"{out_dir}/{f}") for f in files) / 1e9
    row = dict(week=4, run_date=datetime.date.today(), commit_hash=git_hash(), model=a.model, dataset=a.dataset,
               n_examples=len(df), n_cached=len(files), n_failed=len(failed), n_corrupted="run verify",
               runtime_min=round(mins, 1), gpu_type=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               platform=a.platform, cache_size_gb=round(size, 2),
               notes=f"layers={a.layers} dtype={a.dtype} cap={a.cap} " + json.dumps(failed[:3]))
    new = not os.path.exists("runtime_log_week4.csv")
    with open("runtime_log_week4.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


def cmd_verify(a):
    df = load_clean(a.data, a.dataset).set_index("example_id")
    out_dir = f"cache/{a.model}/{a.dataset}"
    files = [f for f in os.listdir(out_dir) if f.endswith(".pt")]
    bad, mism = [], 0
    for f in files:
        try:
            x = torch.load(f"{out_dir}/{f}")
            h = x["hidden_state"]
            assert h.ndim == 3 and h.shape[0] == len(x["layer_indices"]) and h.shape[2] == HIDDEN[a.model], f"shape {tuple(h.shape)}"
            assert h.shape[1] >= 1, "no tokens"
            assert torch.isfinite(h.float()).all(), "NaN/inf"
            mism += int(int(df.loc[x["example_id"], "label"]) != x["label"])
        except Exception as e:
            bad.append((f, str(e)[:100]))
    print(f"cached {len(files)} / expected {len(df)} | corrupted {len(bad)} | label mismatch {mism}")
    for b in bad[:10]:
        print(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "run", "verify"])
    ap.add_argument("--data", default="labeled_dataset_v1.csv")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--dataset", choices=["truthfulqa", "halueval", "simpleqa"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--layers", choices=list(LAYER_SETS), default="every4")
    ap.add_argument("--dtype", choices=list(DTYPES), default="fp32")
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--platform", default="kaggle")
    a = ap.parse_args()
    {"stats": cmd_stats, "run": cmd_run, "verify": cmd_verify}[a.cmd](a)
