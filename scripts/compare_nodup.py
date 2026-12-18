"""
Compare the main results with and without near-duplicates (read-only, seconds).

    python compare_nodup.py --a main --b no_near_duplicates

1. Mean accuracy and balanced accuracy over the ten models (16 shots), both
   splits and the difference b - a (pp)
2. Paired-test counts (better / n.s. / worse) on both splits, from
   tables/significance.csv of each split (run analyze_revision.py first)
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--a", default="main")
ap.add_argument("--b", default="no_near_duplicates")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
pd.set_option("display.width", 220)

NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"


def means(split):
    d = os.path.join(a.dir, split)
    zs = pd.read_csv(os.path.join(d, "zs.csv"))
    zs = zs[[r.prompt_set == main_set(r.model) for r in zs.itertuples()]]
    vp = pd.read_csv(os.path.join(d, "vp.csv")); vp = vp[vp.n_shots == 16]
    cp = pd.read_csv(os.path.join(d, "cp.csv"))
    cp = cp[(cp.n_shots == 16) & (cp.fusion_strategy == a.fusion)]
    ta = pd.read_csv(os.path.join(d, "ta_extended.csv"))
    out = {}
    for k, df in (("ZS", zs), ("VP", vp), ("CP", cp), ("TA", ta)):
        df = df.copy()
        df["bal"] = [sum(v := json.loads(x).values()) / len(v) for x in df.recall_per_class]
        g = df.groupby(["task", "model"])[["accuracy", "bal"]].mean().groupby("task").mean()
        out[(k, "acc")] = 100 * g.accuracy
        out[(k, "bal")] = 100 * g.bal
    t = pd.DataFrame(out); t.index = [NAMES[i] for i in t.index]
    return t


A, B = means(a.a), means(a.b)
print(f"=== 1. Mean over models, 16 shots (%): {a.a} | {a.b} | difference ===")
for metric in ("acc", "bal"):
    print(f"\n{'Accuracy' if metric == 'acc' else 'Balanced accuracy'}")
    rows = {}
    for k in ("ZS", "VP", "CP", "TA"):
        rows[f"{k} {a.a}"] = A[(k, metric)]
        rows[f"{k} {a.b}"] = B[(k, metric)]
        rows[f"{k} diff"] = B[(k, metric)] - A[(k, metric)]
    print(pd.DataFrame(rows).round(1).to_string())


def counts(split):
    s = pd.read_csv(os.path.join(a.dir, split, "tables", "significance.csv"))
    c = s.groupby(["comparison", "task"]).result.value_counts().unstack(fill_value=0)
    return c.reindex(columns=["better", "n.s.", "worse"], fill_value=0).astype(str).agg("/".join, axis=1)


print(f"\n=== 2. Paired tests, models better/n.s./worse: {a.a} -> {a.b} ===")
ca, cb = counts(a.a), counts(a.b)
t = pd.DataFrame({a.a: ca, a.b: cb})
t["changed"] = (t[a.a] != t[a.b]).map({True: "<--", False: ""})
print(t.to_string())
