"""
Build the revised tables from results_revision/<split>/ .

Outputs (CSV in <dir>/tables/, plus a printed summary):
  progression.csv     best model per method and task at 16 shots
                      (combined prototypes with one FIXED fusion, no selection)
  cp_fusions.csv      combined prototypes: every fusion, best model and
                      mean over models
  mean_over_models.csv  every method averaged over all models
  taxonomy.csv        zero-shot vs best adaptation gain per task
  significance.csv    paired Wilcoxon per model: each method vs zero-shot,
                      and Tip-Adapter vs combined prototypes (Holm-corrected
                      across the models of each task and comparison)
  sig_summary.csv     per task: how many models are significantly better /
                      not different / worse than zero-shot
  hyperparams.csv     Tip-Adapter alpha/beta mean, std, share at grid edge
  hyperparams_family.csv  mean alpha per model family
  prompt_sensitivity.csv  zero-shot per model, task and prompt set
  per_class_recall.csv    per-class recall of the best configuration of
                          every method, all tasks

Usage
    python analyze_revision.py --split main --fusion avg_similarity
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TASKS = [f"task{i}" for i in range(1, 9)]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode",
         "task6": "Component Type", "task7": "Damage Level", "task8": "Damage Type"}
FAMILY = lambda m: ("TIPSv2" if m.startswith("tipsv2") else
                    "OpenCLIP" if m.startswith("openclip") else "SigLIP")


def main_zs_set(model):
    return "siglip_short" if model == "siglip_400M" else "table4"


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def best_model(df, task):
    g = df[df["task"] == task].groupby("model")["accuracy"].agg(["mean", "std"])
    m = g["mean"].idxmax()
    return m, g.loc[m, "mean"], g.loc[m, "std"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="main")
    ap.add_argument("--dir", default="results_revision/")
    ap.add_argument("--fusion", default="avg_similarity",
                    help="the ONE fusion strategy reported in the main table")
    ap.add_argument("--ta", default="ta_extended.csv")
    a = ap.parse_args()

    d = os.path.join(a.dir, a.split)
    out = os.path.join(d, "tables")
    os.makedirs(out, exist_ok=True)
    zs_all = pd.read_csv(os.path.join(d, "zs.csv"))
    vp = pd.read_csv(os.path.join(d, "vp.csv"))
    cp_all = pd.read_csv(os.path.join(d, "cp.csv"))
    ta = pd.read_csv(os.path.join(d, a.ta))

    zs = zs_all[zs_all.apply(lambda r: r["prompt_set"] == main_zs_set(r["model"]), axis=1)]
    vp16, cp16 = vp[vp.n_shots == 16], cp_all[cp_all.n_shots == 16]
    cp16f = cp16[cp16.fusion_strategy == a.fusion]
    methods = {"Zero-shot": zs, "Visual Proto": vp16,
               f"Combined Proto ({a.fusion})": cp16f, "Tip-Adapter": ta}

    # ── progression ──────────────────────────────────────────────────────────
    rows = []
    for t in TASKS:
        r = {"task": NAMES[t]}
        for name, df in methods.items():
            m, mu, sd = best_model(df, t)
            r[name] = mu
            r[name + " std"] = sd
            r[name + " model"] = m
        best = max(methods, key=lambda k: r[k])
        r["best method"] = best
        rows.append(r)
    prog = pd.DataFrame(rows)
    prog.to_csv(os.path.join(out, "progression.csv"), index=False)
    print("\n=== Best accuracy per task (16 shots, best model per method) ===")
    print(prog[["task"] + list(methods) + ["best method"]].round(3).to_string(index=False))

    # ── combined prototypes: every fusion ────────────────────────────────────
    fus = []
    for t in TASKS:
        for f, g in cp16[cp16.task == t].groupby("fusion_strategy"):
            mm = g.groupby("model")["accuracy"].mean()
            fus.append({"task": NAMES[t], "fusion": f, "best_model": mm.idxmax(),
                        "best": mm.max(), "mean_over_models": mm.mean()})
    fus = pd.DataFrame(fus)
    fus.to_csv(os.path.join(out, "cp_fusions.csv"), index=False)
    print("\n=== Combined prototypes per fusion (16 shots; best model / mean over models) ===")
    print(fus.pivot(index="task", columns="fusion", values="best").reindex(
        [NAMES[t] for t in TASKS]).round(3).to_string())

    # ── mean over models (no model selection) ────────────────────────────────
    mom = pd.DataFrame({name: df.groupby(["task", "model"])["accuracy"].mean()
                        .groupby("task").mean() for name, df in methods.items()})
    mom.index = [NAMES[t] for t in mom.index]
    mom.to_csv(os.path.join(out, "mean_over_models.csv"))
    print("\n=== Mean over all models (no model selection) ===")
    print(mom.round(3).to_string())

    # ── taxonomy ─────────────────────────────────────────────────────────────
    adapt = [k for k in methods if k != "Zero-shot"]
    tax = prog[["task", "Zero-shot"]].copy()
    tax["best adapted"] = prog[adapt].max(axis=1)
    tax["best adapted method"] = prog[adapt].idxmax(axis=1)
    tax["gain pp"] = 100 * (tax["best adapted"] - tax["Zero-shot"])
    tax.to_csv(os.path.join(out, "taxonomy.csv"), index=False)
    print("\n=== Taxonomy: zero-shot vs best adaptation ===")
    print(tax.round(3).to_string(index=False))

    # ── significance (paired per model; trials share support sets on main) ────
    zs_acc = zs.set_index(["model", "task"])["accuracy"]
    comps = {"Visual Proto vs ZS": (vp16, None),
             f"Combined ({a.fusion}) vs ZS": (cp16f, None),
             "Tip-Adapter vs ZS": (ta, None),
             f"Tip-Adapter vs Combined ({a.fusion})": (ta, cp16f)}
    sig = []
    for comp, (A, B) in comps.items():
        for t in TASKS:
            block = []
            for m in sorted(A[A.task == t].model.unique()):
                x = A[(A.task == t) & (A.model == m)].sort_values("trial")["accuracy"].values
                if B is None:
                    if (m, t) not in zs_acc.index:
                        continue
                    diff = x - zs_acc[(m, t)]
                else:
                    y = B[(B.task == t) & (B.model == m)].sort_values("trial")["accuracy"].values
                    if len(y) != len(x):
                        continue
                    diff = x - y
                p = 1.0 if np.allclose(diff, 0) else wilcoxon(diff).pvalue
                block.append({"comparison": comp, "task": NAMES[t], "model": m,
                              "mean_diff_pp": 100 * diff.mean(), "p": p})
            if block:
                for r, ph in zip(block, holm([r["p"] for r in block])):
                    r["p_holm"] = ph
                    r["result"] = ("better" if ph < 0.05 and r["mean_diff_pp"] > 0 else
                                   "worse" if ph < 0.05 else "n.s.")
                sig += block
    sig = pd.DataFrame(sig)
    sig.to_csv(os.path.join(out, "significance.csv"), index=False)
    summ = (sig.groupby(["comparison", "task", "result"]).size()
               .unstack("result", fill_value=0)
               .reindex(columns=["better", "n.s.", "worse"], fill_value=0))
    summ.to_csv(os.path.join(out, "sig_summary.csv"))
    print("\n=== Paired Wilcoxon, Holm-corrected: number of models better / n.s. / worse ===")
    print(summ.to_string())

    # ── Tip-Adapter hyperparameters ──────────────────────────────────────────
    hp = ta.groupby("task").agg(alpha_mean=("best_alpha", "mean"),
                                alpha_std=("best_alpha", "std"),
                                alpha_median=("best_alpha", "median"),
                                alpha_at_edge=("alpha_at_edge", "mean"),
                                beta_mean=("best_beta", "mean"),
                                beta_std=("best_beta", "std"),
                                beta_median=("best_beta", "median"),
                                beta_at_edge=("beta_at_edge", "mean"))
    hp.index = [NAMES[t] for t in hp.index]
    hp.to_csv(os.path.join(out, "hyperparams.csv"))
    print("\n=== Tip-Adapter alpha / beta (share of trials at a grid edge) ===")
    print(hp.round(2).to_string())
    hpf = (ta.assign(family=ta.model.map(FAMILY))
             .groupby(["task", "family"])["best_alpha"].mean().unstack())
    hpf.index = [NAMES[t] for t in hpf.index]
    hpf.to_csv(os.path.join(out, "hyperparams_family.csv"))
    print("\nMean alpha per family:")
    print(hpf.round(2).to_string())

    # ── prompt sensitivity ───────────────────────────────────────────────────
    ps = zs_all.pivot_table(index=["task", "model"], columns="prompt_set",
                            values="accuracy")
    ps.to_csv(os.path.join(out, "prompt_sensitivity.csv"))
    rng = ps.max(axis=1) - ps.min(axis=1)
    print("\n=== Zero-shot prompt sensitivity: max - min accuracy across prompt sets (pp) ===")
    print((100 * rng.groupby("task").agg(["mean", "max"]))
          .rename(index=NAMES).round(1).to_string())

    # ── per-class recall, best configuration of each method ─────────────────
    pcr = []
    for name, df in methods.items():
        for t in TASKS:
            m, _, _ = best_model(df, t)
            rec = (df[(df.task == t) & (df.model == m)]["recall_per_class"]
                   .map(json.loads).apply(pd.Series))
            for c in rec.columns:
                pcr.append({"task": NAMES[t], "method": name, "model": m,
                            "class": c, "recall_mean": rec[c].mean(),
                            "recall_std": rec[c].std() if len(rec) > 1 else 0.0})
    pcr = pd.DataFrame(pcr)
    pcr.to_csv(os.path.join(out, "per_class_recall.csv"), index=False)
    print("\n=== Per-class recall (best model per method), e.g. Spalling ===")
    print(pcr[pcr.task == "Spalling"].pivot(index="method", columns="class",
                                            values="recall_mean").round(3).to_string())

    print(f"\nAll tables saved in {out}")


if __name__ == "__main__":
    main()
