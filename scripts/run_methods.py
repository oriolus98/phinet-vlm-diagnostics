"""
Run every method from the embedding cache.

  zs : zero-shot, for every prompt set in prompts.py
  vp : visual prototypes                    (1-16 shots, 30 trials)
  cp : combined prototypes, all 3 fusions   (1-16 shots, 30 trials, alpha=0.5)
  ta : Tip-Adapter, alpha/beta grid on val  (16 shots, 30 trials)

Every row stores accuracy, macro F1 and per-class recall.

Class order (it decides which support images a seed draws):
  --split original : each original script's order, so published trials are
                     reproduced exactly
  any other split  : one order for all methods, so methods share the same
                     support sets per trial (needed for paired tests)

Usage
    # reproduce the paper's combined prototypes and Tip-Adapter (check)
    python run_methods.py --split original --methods cp ta --compare
    # final results
    python run_methods.py --split main --methods zs vp cp ta --grid extended
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cachelib import CLASS_ORDER, class_order, load_task, load_text
from prompts import PROMPT_SETS, REPRODUCTION_ONLY, paper_zs_set

TASKS = [f"task{i}" for i in range(1, 9)]
SHOTS = [1, 2, 4, 8, 16]
N_TRIALS, GLOBAL_SEED, CP_ALPHA = 30, 42, 0.5
GRIDS = {
    "original": ([0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                 [0.1, 0.5, 1.0, 5.0, 10.0, 20.0]),
    "extended": ([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
                 [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]),
}
# prompt set used in the few-shot methods (combined prototypes, Tip-Adapter).
# Everything else uses table4. siglip_400M (16-token limit) uses its short set;
# on the original split, its Tip-Adapter uses the exact published prompts.
def fs_set(model, split, method):
    if model != "siglip_400M":
        return "table4"
    if split == "original" and method == "ta":
        return "siglip400m_ta"
    return "siglip_short"


def seed_of(trial, n):
    return GLOBAL_SEED + trial * 100 + n * 10000


# ── metrics ───────────────────────────────────────────────────────────────────
def metrics(y, p, classes):
    y, p = np.asarray(y), np.asarray(p)
    rec = {c: float((p[y == k] == k).mean()) for k, c in enumerate(classes)}
    f1s = []
    for k in range(len(classes)):
        tp = ((p == k) & (y == k)).sum()
        fp = ((p == k) & (y != k)).sum()
        fn = ((p != k) & (y == k)).sum()
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return {"accuracy": float((y == p).mean()), "f1": float(np.mean(f1s)),
            "recall_per_class": json.dumps(rec)}


def stack(data, split, classes):
    X = torch.cat([data[split][c] for c in classes])
    y = sum(([k] * len(data[split][c]) for k, c in enumerate(classes)), [])
    return X, y


def sample_support(data, classes, n, seed):
    rng = random.Random(seed)
    out = []
    for c in classes:
        tr = data["train"][c]
        out.append(tr[rng.sample(range(len(tr)), min(n, len(tr)))])
    return out


# ── methods ───────────────────────────────────────────────────────────────────
def run_zs(m, t, data, emb):
    classes, rows = CLASS_ORDER[t], []
    X, y = stack(data, "test", classes)
    for pset, sdict in PROMPT_SETS.items():
        if t not in sdict or pset in REPRODUCTION_ONLY:
            continue
        txt = load_text(m, pset, t, emb)
        T = torch.stack([txt[c] for c in classes])
        rows.append({"model": m, "task": t, "prompt_set": pset,
                     "paper_set": pset == paper_zs_set(m),
                     **metrics(y, (X @ T.T).argmax(1).tolist(), classes)})
    return rows


def run_vp(m, t, data, split, order):
    classes, rows = order("visual_prototype"), []
    X, y = stack(data, "test", classes)
    for n in SHOTS:
        for tr in range(N_TRIALS):
            sup = sample_support(data, classes, n, seed_of(tr, n))
            P = torch.cat([F.normalize(s.mean(0, keepdim=True), dim=-1) for s in sup])
            rows.append({"model": m, "task": t, "n_shots": n, "trial": tr,
                         "seed": seed_of(tr, n),
                         **metrics(y, (X @ P.T).argmax(1).tolist(), classes)})
    return rows


def run_cp(m, t, data, emb, order, split):
    classes, rows = order("combined_prototype"), []
    txt = load_text(m, fs_set(m, split, "cp"), t, emb)
    T = torch.stack([txt[c] for c in classes])
    X, y = stack(data, "test", classes)
    st = X @ T.T
    for n in SHOTS:
        for tr in range(N_TRIALS):
            sup = sample_support(data, classes, n, seed_of(tr, n))
            V = torch.cat([F.normalize(s.mean(0, keepdim=True), dim=-1) for s in sup])
            C = F.normalize(CP_ALPHA * T + (1 - CP_ALPHA) * V, dim=-1)
            sv = X @ V.T
            preds = {"avg_prototype": (X @ C.T).argmax(1),
                     "avg_similarity": (CP_ALPHA * st + (1 - CP_ALPHA) * sv).argmax(1),
                     "max_similarity": torch.max(st, sv).argmax(1)}
            for fusion, p in preds.items():
                rows.append({"model": m, "task": t, "fusion_strategy": fusion,
                             "n_shots": n, "trial": tr, "seed": seed_of(tr, n),
                             **metrics(y, p.tolist(), classes)})
    return rows


def ta_logits(Q, K, L, T, a, b):
    return a * (torch.exp(-b * (1.0 - Q @ K.T)) @ L) + Q @ T.T


def run_ta(m, t, data, emb, order, grid, split):
    classes, rows = order("tip_adapter"), []
    A, B = GRIDS[grid]
    txt = load_text(m, fs_set(m, split, "ta"), t, emb)
    T = torch.stack([txt[c] for c in classes])
    Xv, yv = stack(data, "val", classes)
    Xt, yt = stack(data, "test", classes)
    yv_t = torch.tensor(yv)
    for tr in range(N_TRIALS):
        sup = sample_support(data, classes, 16, seed_of(tr, 16))
        K = torch.cat(sup)
        L = torch.cat([F.one_hot(torch.full((len(s),), k), len(classes)).float()
                       for k, s in enumerate(sup)])
        best = (-1.0, A[0], B[0])
        for a in A:                       # same loop order and strict '>' as
            for b in B:                   # the original scripts (tie-breaking)
                acc = (ta_logits(Xv, K, L, T, a, b).argmax(1) == yv_t).float().mean().item()
                if acc > best[0]:
                    best = (acc, a, b)
        va, a, b = best
        p = ta_logits(Xt, K, L, T, a, b).argmax(1).tolist()
        rows.append({"model": m, "task": t, "n_shots": 16, "trial": tr,
                     "seed": seed_of(tr, 16), "best_alpha": a, "best_beta": b,
                     "val_accuracy": va, "grid": grid,
                     "alpha_at_edge": a in (A[0], A[-1]),
                     "beta_at_edge": b in (B[0], B[-1]),
                     **metrics(yt, p, classes)})
    return rows


# ── comparison with the published results (split original only) ──────────────
def compare(out_dir, unified):
    U = pd.read_csv(unified)
    keys = {"cp": ("combined_prototype", ["model", "task", "fusion_strategy", "n_shots", "trial"]),
            "ta": ("tip_adapter", ["model", "task", "trial"]),
            "vp": ("visual_prototype", ["model", "task", "n_shots", "trial"])}
    for short, (method, k) in keys.items():
        p = os.path.join(out_dir, f"{short}.csv")
        if not os.path.exists(p):
            continue
        R = pd.read_csv(p)
        ref = U[U["method"] == method][k + ["accuracy"]]
        M = R.merge(ref, on=k, suffixes=("", "_paper"))
        print(f"\n=== {method}: cache vs paper ===")
        for (m, t), g in M.groupby(["model", "task"]):
            d = (g["accuracy"] - g["accuracy_paper"]).abs()
            if d.max() > 0.005:
                print(f"  {m:16s} {t}: {int((d > 0.005).sum())}/{len(g)} rows differ, "
                      f"max {d.max():.3f}, mean acc cache {g['accuracy'].mean():.3f} "
                      f"vs paper {g['accuracy_paper'].mean():.3f}")
        print(f"  ({len(M)} rows compared; only (model, task) pairs with a "
              f"difference > 0.5 pp are listed)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="original")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--methods", nargs="+", default=["zs", "vp", "cp", "ta"],
                    choices=["zs", "vp", "cp", "ta"])
    ap.add_argument("--grid", choices=list(GRIDS), default="original")
    ap.add_argument("--emb", default="embeddings/")
    ap.add_argument("--out", default="results_revision/")
    ap.add_argument("--compare", action="store_true",
                    help="compare with the published results (split original)")
    ap.add_argument("--unified", default="results/all_results_unified.csv")
    a = ap.parse_args()

    out_dir = os.path.join(a.out, a.split)
    os.makedirs(out_dir, exist_ok=True)
    models = a.models or sorted(d for d in os.listdir(a.emb)
                                if os.path.exists(os.path.join(a.emb, d, "text.pt")))
    rows = {k: [] for k in a.methods}

    for m in models:
        for t in a.tasks:
            data = load_task(m, t, a.split, a.emb)
            if a.split == "original":
                order = lambda method, m=m, t=t: class_order(t, m, method)
            else:
                order = lambda method, t=t: CLASS_ORDER[t]
            if "zs" in rows: rows["zs"] += run_zs(m, t, data, a.emb)
            if "vp" in rows: rows["vp"] += run_vp(m, t, data, a.split, order)
            if "cp" in rows: rows["cp"] += run_cp(m, t, data, a.emb, order, a.split)
            if "ta" in rows: rows["ta"] += run_ta(m, t, data, a.emb, order, a.grid, a.split)
            print(f"{m:16s} {t} done", flush=True)

    for k, r in rows.items():
        name = f"{k}.csv" if k != "ta" else f"ta_{a.grid}.csv"
        pd.DataFrame(r).to_csv(os.path.join(out_dir, name), index=False)
        if k == "ta" and a.grid == "original":   # name used by compare()
            pd.DataFrame(r).to_csv(os.path.join(out_dir, "ta.csv"), index=False)
    print(f"\nSaved to {out_dir}")
    if a.compare:
        compare(out_dir, a.unified)


if __name__ == "__main__":
    main()
