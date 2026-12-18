"""
Variability across trials (read-only, seconds).

    python trial_sd.py --split main

1. Within-model standard deviation over the 30 trials (accuracy, pp), averaged
   over the ten models: sensitivity to which support images are sampled.
   Combined prototypes at every shot count, visual prototypes and Tip-Adapter
   at 16 shots. Also the largest within-model value.
2. Width of the figure bands: standard deviation over all models and trials
   of a family (what the shaded bands show), at 1 and 16 shots.
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
pd.set_option("display.width", 200)

NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
FAMILY = lambda m: "TIPSv2" if m.startswith("tipsv2") else "OpenCLIP" if m.startswith("openclip") else "SigLIP"

vp = pd.read_csv(os.path.join(d, "vp.csv"))
cp = pd.read_csv(os.path.join(d, "cp.csv")); cp = cp[cp.fusion_strategy == a.fusion]
ta = pd.read_csv(os.path.join(d, "ta_extended.csv"))


def within(df, by):
    sd = 100 * df.groupby(by + ["model"]).accuracy.std()      # per model, over trials
    g = sd.groupby(by)
    return g.mean(), g.max()


print("=== 1. Within-model SD over trials (pp): mean over models [max over models] ===")
m, x = within(cp, ["task", "n_shots"])
t1 = (m.round(1).astype(str) + " [" + x.round(1).astype(str) + "]").unstack("n_shots")
t1.columns = [f"CP {c}" for c in t1.columns]
for name, df in (("VP 16", vp[vp.n_shots == 16]), ("TA 16", ta)):
    m, x = within(df, ["task"])
    t1[name] = m.round(1).astype(str) + " [" + x.round(1).astype(str) + "]"
t1.index = [NAMES[t] for t in t1.index]
print(t1.to_string())

print("\n=== 2. Figure band width: SD over models and trials of each family (pp), CP ===")
cp = cp.assign(family=cp.model.map(FAMILY))
b = 100 * cp[cp.n_shots.isin([1, 16])].groupby(["task", "family", "n_shots"]).accuracy.std()
b = b.unstack(["n_shots", "family"]).round(1)
b.index = [NAMES[t] for t in b.index]
print(b.to_string())
