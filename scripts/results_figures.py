"""
Main-results outputs for the revision (read-only, seconds).

    python results_figures.py --split main

Writes to results_revision/<split>/tables/ and results_revision/<split>/figs/:
  sig_effect.tex       comparisons between methods: mean difference over models
                       (pp) and number of models better / n.s. / worse
  per_model.tex        accuracy of every model, task and method (appendix)
  learning_curves.pdf  combined prototypes vs shots per model family, with
  learning_curves.png  zero-shot (dotted) and Tip-Adapter at 16 shots (stars)
and prints the family means used in the text about the figure.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--fusion", default="avg_similarity")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
tdir, fdir = os.path.join(d, "tables"), os.path.join(d, "figs")
os.makedirs(fdir, exist_ok=True)
pd.set_option("display.width", 200)

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6", "task7", "task8"]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
LONG = dict(NAMES, task3="Spalling Condition")
FAMILY = lambda m: "TIPSv2" if m.startswith("tipsv2") else "OpenCLIP" if m.startswith("openclip") else "SigLIP"
main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"
STYLE = {"TIPSv2": dict(color="#2196F3", ls="-", marker="o"),
         "SigLIP": dict(color="#4CAF50", ls="--", marker="s"),
         "OpenCLIP": dict(color="#FF9800", ls="-.", marker="^")}
SHOTS = [1, 2, 4, 8, 16]

zs = pd.read_csv(os.path.join(d, "zs.csv"))
zs = zs[[r.prompt_set == main_set(r.model) for r in zs.itertuples()]]
vp = pd.read_csv(os.path.join(d, "vp.csv"))
cp = pd.read_csv(os.path.join(d, "cp.csv")); cp = cp[cp.fusion_strategy == a.fusion]
ta = pd.read_csv(os.path.join(d, "ta_extended.csv"))
for df in (zs, vp, cp, ta):
    df["family"] = df.model.map(FAMILY)

# ── 1. significance + effect size ────────────────────────────────────────────
sig = pd.read_csv(os.path.join(tdir, "significance.csv"))
COMPS = [("Visual Proto vs ZS", "VP $-$ ZS"),
         (f"Combined ({a.fusion}) vs ZS", "CP $-$ ZS"),
         ("Tip-Adapter vs ZS", "TA $-$ ZS"),
         (f"Tip-Adapter vs Combined ({a.fusion})", "TA $-$ CP")]
rows, plain = [], []
for t in TASKS:
    cells, pcells = [], []
    for comp, _ in COMPS:
        s = sig[(sig.comparison == comp) & (sig.task == NAMES[t])]
        n = s.result.value_counts()
        cnt = f"{n.get('better', 0)}/{n.get('n.s.', 0)}/{n.get('worse', 0)}"
        cells.append(f"${s.mean_diff_pp.mean():+.1f}$ & {cnt}")
        pcells.append(f"{s.mean_diff_pp.mean():+5.1f} ({cnt})")
    rows.append(f"{LONG[t]} & " + " & ".join(cells) + r" \\")
    plain.append(f"{LONG[t]:20s} " + "   ".join(pcells))
head = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{h}}}}}" for _, h in COMPS)
rules = "".join(rf"\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}" for i in range(4))
tex = rf"""\begin{{table*}}[t]
\caption{{Paired comparisons between methods at 16 shots. For each pair, the first column gives the
difference in accuracy averaged over the ten models (percentage points), and the second the number of
models for which the first method is significantly better / not significantly different / significantly
worse (paired Wilcoxon signed-rank test over 30 trials, Holm-corrected across the ten models, $\alpha = 0.05$).
ZS: zero-shot; VP: visual prototypes; CP: combined prototypes; TA: Tip-Adapter.}}
\label{{tab:sig_effect}}
\centering\small
\begin{{tabular}}{{l cc cc cc cc}}
\toprule
& {head} \\
{rules}
\textbf{{Task}} & $\Delta$ & B/N/W & $\Delta$ & B/N/W & $\Delta$ & B/N/W & $\Delta$ & B/N/W \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(tdir, "sig_effect.tex"), "w").write(tex)
print("=== 1. Mean difference over models (pp) and better/n.s./worse ===")
print(f"{'':20s} " + "   ".join(f"{h.replace(' $-$ ', '-'):>14s}" for _, h in COMPS))
print("\n".join(plain))

# ── 2. per-model table ───────────────────────────────────────────────────────
acc = {"Zero-shot": zs.groupby(["model", "task"]).accuracy.mean(),
       "Visual prototypes": vp[vp.n_shots == 16].groupby(["model", "task"]).accuracy.mean(),
       "Combined prototypes": cp[cp.n_shots == 16].groupby(["model", "task"]).accuracy.mean(),
       "Tip-Adapter": ta.groupby(["model", "task"]).accuracy.mean()}
lines = []
for i, (meth, s) in enumerate(acc.items()):
    tab = (100 * s).unstack("task")[TASKS]
    if i:
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{meth}}}}} \\")
    for m, r in tab.iterrows():
        lines.append(rf"\texttt{{{m.replace('_', chr(92) + '_')}}} & " +
                     " & ".join(f"{v:.1f}" for v in r) + r" \\")
SHORT = ["Scene", "Damage state", "Spalling", "Material", "Collapse", "Component", "Damage level", "Damage type"]
cols = " & ".join(rf"\textbf{{{n}}}" for n in SHORT)
tex = rf"""\begin{{table*}}[t]
\caption{{Accuracy (\%) of every model on every task at 16 shots (zero-shot: one evaluation per model;
other methods: mean over 30 trials). Standard deviations over trials are available in the code
repository.}}
\label{{tab:per_model}}
\centering\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{l cccccccc}}
\toprule
\textbf{{Model}} & {cols} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(tdir, "per_model.tex"), "w").write(tex)

# ── 3. learning curves ───────────────────────────────────────────────────────
fig, axes = plt.subplots(4, 2, figsize=(10, 13))
summary = []
for ax, t in zip(axes.flat, TASKS):
    for fam, st in STYLE.items():
        c = cp[(cp.task == t) & (cp.family == fam)].groupby("n_shots").accuracy
        mu, sd = c.mean().reindex(SHOTS), c.std().reindex(SHOTS)
        ax.plot(SHOTS, mu, color=st["color"], ls=st["ls"], marker=st["marker"],
                lw=2, ms=4, label=fam)
        ax.fill_between(SHOTS, mu - sd, mu + sd, color=st["color"], alpha=0.15, lw=0)
        z = zs[(zs.task == t) & (zs.family == fam)].accuracy.mean()
        ax.axhline(z, color=st["color"], ls=":", lw=1, alpha=0.8)
        tt = ta[(ta.task == t) & (ta.family == fam)].accuracy
        off = {"TIPSv2": -0.25, "SigLIP": 0.0, "OpenCLIP": 0.25}[fam]
        ax.errorbar(16 + off, tt.mean(), yerr=tt.std(), fmt="*", color=st["color"],
                    ms=8, capsize=2, lw=1)
        summary.append({"task": NAMES[t], "family": fam, "ZS": z,
                        **{f"CP{n}": mu[n] for n in SHOTS}, "TA16": tt.mean()})
    ax.set_title(NAMES[t], fontweight="bold", fontsize=10)
    ax.set_xticks(SHOTS)
    ax.set_xlabel("Shots per class", fontsize=8)
    ax.set_ylabel("Accuracy", fontsize=8)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.3)
handles = [Line2D([], [], color=st["color"], ls=st["ls"], marker=st["marker"], lw=2,
                  label=f"{fam} (combined prototypes)") for fam, st in STYLE.items()]
handles += [Line2D([], [], color="grey", ls=":", lw=1, label="Zero-shot"),
            Line2D([], [], color="grey", ls="none", marker="*", ms=8,
                   label="Tip-Adapter (16 shots)")]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(fdir, f"learning_curves.{ext}"), dpi=200)
print(f"\nFigure written to {fdir}/learning_curves.pdf/.png")

print("\n=== 3. Family means used in the figure (accuracy %) ===")
s = pd.DataFrame(summary).set_index(["task", "family"])
print((100 * s).round(1).to_string())
first = {}
for (t, fam), r in s.iterrows():
    above = [n for n in SHOTS if r[f"CP{n}"] > r.ZS]
    first[(t, fam)] = above[0] if above else "never"
print("\nFirst shot count at which combined prototypes exceed zero-shot (family means):")
print(pd.Series(first).unstack().to_string())
