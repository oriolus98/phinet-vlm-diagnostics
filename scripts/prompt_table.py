"""
Prompt sensitivity: LaTeX table + the descriptive-prompt check.

Reads results_revision/<split>/zs.csv (zero-shot under every prompt set).

1. Table: mean zero-shot accuracy over the 10 models for each prompt set, and
   how much each model's accuracy moves between sets (mean and max range).
2. Descriptive vs Table 4 prompts (spalling, component type), per model:
   accuracy difference and, for spalling, per-class recall.

Usage
    python prompt_table.py --split main
"""
import argparse
import json
import os

import pandas as pd

NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling Condition",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
SETS = [("table4", "Table 4"), ("siglip_thisis", "``this is''"),
        ("siglip_short", "Shortened"), ("descriptive", "Descriptive")]

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
a = ap.parse_args()

zs = pd.read_csv(os.path.join(a.dir, a.split, "zs.csv"))
acc = zs.pivot_table(index=["task", "model"], columns="prompt_set", values="accuracy")

# ── 1. table ──────────────────────────────────────────────────────────────────
mean_set = acc.groupby("task").mean()
rng = acc.max(axis=1) - acc.min(axis=1)          # per model, across its sets
rng_mean = rng.groupby("task").mean()
rng_max = rng.groupby("task").max()
rng_argmax = rng.groupby("task").idxmax().map(lambda k: k[1])

print("=== Mean zero-shot accuracy over models, per prompt set; range per model (pp) ===")
show = mean_set[[s for s, _ in SETS if s in mean_set]].copy()
show["range mean pp"] = 100 * rng_mean
show["range max pp"] = 100 * rng_max
show["max range model"] = rng_argmax
show.index = [NAMES[t] for t in show.index]
print(show.round(3).to_string())

print("\n--- LaTeX ---")
cols = [s for s, _ in SETS if s in mean_set]
heads = " & ".join(f"\\textbf{{{lab}}}" for s, lab in SETS if s in mean_set)
print(r"\begin{table}[t]")
print(r"\caption{Zero-shot sensitivity to the prompt set. Columns 2--5: mean accuracy over "
      r"the ten models for each prompt set (Descriptive exists only for spalling condition "
      r"and component type). Last two columns: change in a model's accuracy across the "
      r"prompt sets it was evaluated with (max $-$ min), averaged over models and for the "
      r"most sensitive model, in percentage points.}")
print(r"\label{tab:prompt_sensitivity}")
print(r"\centering\small")
print(r"\begin{tabular}{l" + "c" * len(cols) + "cc}")
print(r"\toprule")
print(r"\textbf{Task} & " + heads + r" & \textbf{Range (mean)} & \textbf{Range (max)} \\")
print(r"\midrule")
for t in sorted(mean_set.index):
    vals = [("--" if pd.isna(mean_set.loc[t, s]) else f"{mean_set.loc[t, s]:.3f}") for s in cols]
    print(f"{NAMES[t]} & " + " & ".join(vals)
          + f" & {100*rng_mean[t]:.1f} & {100*rng_max[t]:.1f} \\\\")
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")

# ── 2. descriptive vs Table 4 ────────────────────────────────────────────────
print("\n=== Descriptive minus Table 4 prompts, per model (accuracy, pp) ===")
for t in ["task3", "task6"]:
    d = (acc.loc[t, "descriptive"] - acc.loc[t, "table4"]) * 100
    print(f"\n{NAMES[t]}: {int((d > 0).sum())}/{len(d)} models better with descriptive, "
          f"{int((d < 0).sum())}/{len(d)} worse; mean {d.mean():+.1f} pp, "
          f"range {d.min():+.1f} to {d.max():+.1f}")
    print(d.round(1).to_string())

print("\n=== Spalling per-class recall (non_spalling / spalling), per model ===")
sp = zs[zs.task == "task3"].copy()
sp["rec"] = sp["recall_per_class"].map(json.loads)
for m, g in sp.groupby("model"):
    r = {row.prompt_set: row.rec for row in g.itertuples()}
    line = "  ".join(f"{s}: {100*r[s]['non_spalling']:.0f}/{100*r[s]['spalling']:.0f}"
                     for s, lab in SETS if s in r)
    print(f"  {m:16s} {line}")
