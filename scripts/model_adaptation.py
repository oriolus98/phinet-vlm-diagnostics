"""
Do models differ in how much they gain from adaptation, and does zero-shot
accuracy predict it? (read-only, seconds)

    python model_adaptation.py --split main

Per task, at 16 shots:
  1. spread of accuracy across the ten models (range and SD, pp) for each method:
     does adaptation make the models more similar?
  2. Spearman rank correlation, across the ten models, between zero-shot
     accuracy and the accuracy after adaptation: does the zero-shot ranking
     predict the adapted ranking?
  3. which model is best before and after adaptation
"""
import argparse
import os

import pandas as pd
from scipy.stats import spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
pd.set_option("display.width", 200)

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6", "task7", "task8"]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"

zs = pd.read_csv(os.path.join(d, "zs.csv"))
zs = zs[[r.prompt_set == main_set(r.model) for r in zs.itertuples()]]
vp = pd.read_csv(os.path.join(d, "vp.csv")); vp = vp[vp.n_shots == 16]
cp = pd.read_csv(os.path.join(d, "cp.csv"))
cp = cp[(cp.n_shots == 16) & (cp.fusion_strategy == a.fusion)]
ta = pd.read_csv(os.path.join(d, "ta_extended.csv"))
A = {k: 100 * df.groupby(["task", "model"]).accuracy.mean()
     for k, df in (("ZS", zs), ("VP", vp), ("CP", cp), ("TA", ta))}

rows1, rows2, rows3 = [], [], []
for t in TASKS:
    acc = pd.DataFrame({k: v.loc[t] for k, v in A.items()})
    r1 = {"task": NAMES[t]}
    for k in A:
        r1[f"{k} range"] = acc[k].max() - acc[k].min()
        r1[f"{k} SD"] = acc[k].std()
    rows1.append(r1)
    r2 = {"task": NAMES[t]}
    for k in ("VP", "CP", "TA"):
        r2[f"rho ZS-{k}"] = spearmanr(acc["ZS"], acc[k]).statistic
    rows2.append(r2)
    rows3.append({"task": NAMES[t], **{f"best {k}": f"{acc[k].idxmax()} ({acc[k].max():.1f})"
                                     for k in A}})

print("=== 1. Spread across the ten models (pp) ===")
print(pd.DataFrame(rows1).set_index("task").round(1).to_string())
print("\n=== 2. Spearman correlation across models: zero-shot vs adapted accuracy ===")
print(pd.DataFrame(rows2).set_index("task").round(2).to_string())
print("\n=== 3. Best model per method (descriptive) ===")
print(pd.DataFrame(rows3).set_index("task").to_string())
