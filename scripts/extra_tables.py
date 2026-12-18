"""
Extra tables for the revision (read-only, seconds).

    python extra_tables.py --split main

A. Tip-Adapter hyperparameters (extended grid): median [IQR], share at each
   end of the grid, and medians per model family
B. Spalling condition per model: accuracy, macro-F1 and recall of each class
   for zero-shot, combined prototypes and Tip-Adapter (16 shots)
C. All tasks: per-class recall, balanced accuracy (mean recall), macro-F1 and
   accuracy, mean over models, for each method (16 shots)
D. All tasks: models where a method is below zero-shot, by accuracy, by
   balanced accuracy and by macro-F1 (mean over trials, no test)
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
pd.set_option("display.width", 220)

NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
FAMILY = lambda m: "OpenCLIP" if m.startswith("openclip") else "TIPSv2" if m.startswith("tipsv2") else "SigLIP"
main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"
A_MIN, A_MAX, B_MIN, B_MAX = 0.05, 50, 0.1, 100

zs = pd.read_csv(os.path.join(d, "zs.csv"))
zs = zs[[r.prompt_set == main_set(r.model) for r in zs.itertuples()]].copy()
zs["trial"] = 0
vp = pd.read_csv(os.path.join(d, "vp.csv")); vp = vp[vp.n_shots == 16]
cp = pd.read_csv(os.path.join(d, "cp.csv"))
cp = cp[(cp.n_shots == 16) & (cp.fusion_strategy == a.fusion)]
ta = pd.read_csv(os.path.join(d, "ta_extended.csv"))
METHODS = {"ZS": zs, "VP": vp, "CP": cp, "TA": ta}


def with_recall(df):
    rec = pd.DataFrame([json.loads(x) for x in df.recall_per_class], index=df.index)
    out = pd.concat([df[["model", "task", "trial", "accuracy", "f1"]], rec], axis=1)
    out["bal_acc"] = rec.mean(axis=1)
    return out


R = {k: with_recall(v) for k, v in METHODS.items()}

# A ───────────────────────────────────────────────────────────────────────────
print("=== A. Tip-Adapter hyperparameters, extended grid (n = 300 per task) ===")
q = lambda s, p: s.quantile(p)
rows = []
for t, g in ta.groupby("task"):
    al, be = g.best_alpha, g.best_beta
    rows.append({"task": NAMES[t],
                 "alpha med [IQR]": f"{al.median():g} [{q(al,.25):g}-{q(al,.75):g}]",
                 "a=0.05 %": 100 * (al == A_MIN).mean(), "a=50 %": 100 * (al == A_MAX).mean(),
                 "beta med [IQR]": f"{be.median():g} [{q(be,.25):g}-{q(be,.75):g}]",
                 "b=0.1 %": 100 * (be == B_MIN).mean(), "b=100 %": 100 * (be == B_MAX).mean()})
print(pd.DataFrame(rows).set_index("task").round(1).to_string())
fam = ta.assign(family=ta.model.map(FAMILY))
for p in ("best_alpha", "best_beta"):
    print(f"\nMedian {p} per family:")
    t2 = fam.groupby(["task", "family"])[p].median().unstack()
    t2.index = [NAMES[t] for t in t2.index]
    print(t2.to_string())

# B ───────────────────────────────────────────────────────────────────────────
print("\n=== B. Spalling per model, 16 shots (%; recall non-spalling / spalling) ===")
rows = []
for m in sorted(zs.model.unique()):
    r = {"model": m}
    for k in ("ZS", "CP", "TA"):
        g = R[k][(R[k].task == "task3") & (R[k].model == m)].mean(numeric_only=True)
        r[f"{k} acc"] = 100 * g.accuracy
        r[f"{k} F1"] = 100 * g.f1
        r[f"{k} rec"] = f"{100*g.non_spalling:.1f}/{100*g.spalling:.1f}"
        r[f"{k} gap"] = 100 * (g.non_spalling - g.spalling)
    rows.append(r)
sp = pd.DataFrame(rows).set_index("model")
print(sp.round(1).to_string())
for k in ("ZS", "CP", "TA"):
    print(f"{k}: mean gap (non-spalling minus spalling recall) {sp[k+' gap'].mean():.1f} pp; "
          f"models favouring spalling: {(sp[k+' gap'] < 0).sum()}/{len(sp)}")

# C ───────────────────────────────────────────────────────────────────────────
print("\n=== C. Per-class recall, balanced accuracy, macro-F1, accuracy (%; mean over models) ===")
for t in sorted(NAMES):
    block = {}
    for k, df in R.items():
        g = df[df.task == t].groupby("model").mean(numeric_only=True).mean()
        block[k] = 100 * g.drop(labels=["trial"], errors="ignore")
    tab = pd.DataFrame(block).dropna(how="all")
    classes = [c for c in tab.index if c not in ("accuracy", "f1", "bal_acc")]
    tab = tab.loc[classes + ["bal_acc", "f1", "accuracy"]].rename(
        index={"bal_acc": "balanced acc", "f1": "macro-F1"})
    print(f"\n{NAMES[t]}")
    print(tab.round(1).to_string())

# D ───────────────────────────────────────────────────────────────────────────
print("\n=== D. Models below zero-shot: accuracy / balanced acc / macro-F1 ===")
rows = []
for t in sorted(NAMES):
    base = R["ZS"][R["ZS"].task == t].set_index("model")
    r = {"task": NAMES[t]}
    for k in ("VP", "CP", "TA"):
        g = R[k][R[k].task == t].groupby("model").mean(numeric_only=True)
        r[k] = " / ".join(str(int((g[c] < base[c]).sum())) for c in ("accuracy", "bal_acc", "f1"))
    rows.append(r)
print(pd.DataFrame(rows).set_index("task").to_string())
