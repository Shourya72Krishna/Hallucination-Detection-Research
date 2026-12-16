"""Seed protocol (Week 4). Every reported number = mean +/- std over these 5 seeds."""
import random, numpy as np
try:
    import torch
except ImportError:
    torch = None

SEEDS = [42, 43, 44, 45, 46]
TRAIN_FRAC = 0.8   # each seed trains on a different 80% subsample of the train split

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def train_subsample(idx_train, seed, frac=TRAIN_FRAC):
    """Seeded subsample of train indices. Val/test splits are never touched."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx_train, size=int(len(idx_train) * frac), replace=False))

def run_seeds(fn, idx_train, seeds=SEEDS):
    """fn(train_idx, seed) -> float metric (e.g. AUROC). Returns (mean, std, per_seed)."""
    vals = []
    for s in seeds:
        set_seed(s)
        vals.append(fn(train_subsample(idx_train, s), s))
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), vals

def fmt(mean, std):
    return f"{mean:.3f} +/- {std:.3f}"

if __name__ == "__main__":   # quick self-test
    idx = np.arange(1000)
    m, s, v = run_seeds(lambda tr, seed: 0.7 + 0.01 * np.random.rand(), idx)
    print(fmt(m, s), v)
