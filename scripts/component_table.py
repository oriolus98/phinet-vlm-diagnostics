"""
Numbers for the component-type subsection (task6), read-only.

Reads results_revision/<split>/{zs,vp,cp,ta_extended,ta_original}.csv and
tables/significance.csv (from analyze_revision.py).

Prints
  1. per model: zero-shot (main prompt set), VP / CP (avg_similarity) / TA at
     16 shots (mean and std over 30 trials), differences to zero-shot in pp,
     and the Holm-corrected Wilcoxon result of each method vs zero-shot
  2. per model: zero-shot accuracy under every prompt set
  3. mean over models per number of shots (VP and CP): does more data help?
  4. per-class recall (mean over models; VP/CP/TA also mean over trials)
  5. Tip-Adapter under the original vs extended grid, per model

Usage
    python component_table.py --split main
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--task", default="task6")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
T = a.task
pd.set_option("display.width", 200)

main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"
zs_all = pd.read_csv(os.path.join(d, "zs.csv"))
zs_all = zs_all[zs_all.task == T]
zs = zs_all[zs_all.apply(lambda r: r.prompt_set == main_set(r.model), axis=1)].set_index("model")
vp = pd.read_csv(os.path.join(d, "vp.csv")); vp = vp[vp.task == T]
cp = pd.read_csv(os.path.join(d, "cp.csv"))
cp = cp[(cp.task == T) & (cp.fusion_strategy == a.fusion)]
tae = pd.read_csv(os.path.join(d, "ta_extended.csv")); tae = tae[tae.task == T]
tao_path = os.path.join(d, "ta_original.csv")
tao = pd.read_csv(tao_path) if os.path.exists(tao_path) else None
if tao is not None:
    tao = tao[tao.task == T]
sig_path = os.path.join(d, "tables", "significance.csv")
sig = pd.read_csv(sig_path) if os.path.exists(sig_path) else pd.DataFrame(
    columns=["comparison", "task", "model", "result"])
sig = sig[sig.task == "Component Type"]


def res(comp_prefix, m):
    s = sig[sig.comparison.str.startswith(comp_prefix) & (sig.model == m)]
    return s.result.iloc[0] if len(s) else "?"


# 1 ───────────────────────────────────────────────────────────────────────────
rows = []
for m in sorted(zs.index):
    r = {"model": m, "ZS": 100 * zs.loc[m, "accuracy"], "ZS_F1": 100 * zs.loc[m, "f1"]}
    for name, df, pref in [("VP", vp, "Visual Proto vs ZS"),
                           ("CP", cp, "Combined"),
                           ("TA", tae, "Tip-Adapter vs ZS")]:
        g = df[(df.model == m) & (df.n_shots == 16)]["accuracy"]
        r[name] = 100 * g.mean()
        r[name + "_sd"] = 100 * g.std()
        r[name + "-ZS"] = r[name] - r["ZS"]
        r[name + "_sig"] = res(pref, m)
    rows.append(r)
t1 = pd.DataFrame(rows).set_index("model")
print("=== 1. Per model, 16 shots (accuracy %, diff in pp, Holm-Wilcoxon vs ZS) ===")
print(t1.round(1).to_string())
print("\nMean over models:")
print(t1[["ZS", "VP", "CP", "TA", "VP-ZS", "CP-ZS", "TA-ZS"]].mean().round(1).to_string())
print("Best model ZS:", t1.ZS.idxmax(), round(t1.ZS.max(), 1))

# 2 ───────────────────────────────────────────────────────────────────────────
print("\n=== 2. Zero-shot accuracy per prompt set (%) ===")
print((100 * zs_all.pivot_table(index="model", columns="prompt_set",
                                 values="accuracy")).round(1).to_string())

# 3 ───────────────────────────────────────────────────────────────────────────
print("\n=== 3. Mean over models per number of shots (%) ===")
curve = pd.DataFrame({
    "VP": 100 * vp.groupby(["n_shots", "model"]).accuracy.mean().groupby("n_shots").mean(),
    "CP": 100 * cp.groupby(["n_shots", "model"]).accuracy.mean().groupby("n_shots").mean()})
curve["ZS"] = t1.ZS.mean()
print(curve.round(1).to_string())

# 4 ───────────────────────────────────────────────────────────────────────────
def recall(df, by_trial):
    rec = pd.DataFrame([json.loads(x) for x in df.recall_per_class], index=df.index)
    rec["model"] = df.model.values
    per_model = rec.groupby("model").mean() if by_trial else rec.set_index("model")
    return 100 * per_model.mean()

print("\n=== 4. Per-class recall, mean over models (%) ===")
print(pd.DataFrame({"ZS": recall(zs.reset_index(), False),
                    "VP": recall(vp[vp.n_shots == 16], True),
                    "CP": recall(cp[cp.n_shots == 16], True),
                    "TA": recall(tae, True)}).round(1).to_string())

# 5 ───────────────────────────────────────────────────────────────────────────
if tao is not None:
    print("\n=== 5. Tip-Adapter original vs extended grid (accuracy %) ===")
    t5 = pd.DataFrame({"ZS": t1.ZS,
                       "TA_orig": 100 * tao.groupby("model").accuracy.mean(),
                       "TA_ext": 100 * tae.groupby("model").accuracy.mean()})
    t5["orig-ZS"] = t5.TA_orig - t5.ZS
    t5["ext-ZS"] = t5.TA_ext - t5.ZS
    print(t5.round(1).to_string())
    print("Models with TA below ZS: original",
          int((t5["orig-ZS"] < 0).sum()), "/ extended", int((t5["ext-ZS"] < 0).sum()))
else:
    print("\n(ta_original.csv not found: section 5 skipped)")
