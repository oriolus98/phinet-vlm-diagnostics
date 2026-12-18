"""
Zero-shot table and text-similarity diagnostics (read-only, seconds, CPU).

    python zeroshot_text.py --split main

Writes to results_revision/<split>/tables/ and results_revision/<split>/figs/:
  zeroshot.tex             zero-shot accuracy per model and task (main prompt set),
                           same layout as the original Table (tab:zeroshot)
  text_sim_heatmaps.pdf/png  pairwise cosine similarity between class text
                           embeddings, one representative model per family
and prints every number used in the text (Sections 4.1 and 5.2).
"""
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from cachelib import CLASS_ORDER, load_text

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
ap.add_argument("--emb", default="embeddings/")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
tdir, fdir = os.path.join(d, "tables"), os.path.join(d, "figs")
os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
pd.set_option("display.width", 220)

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6", "task7", "task8"]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling Condition",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
FAMILIES = [("TIPSv2", ["tipsv2_l14", "tipsv2_so400M"]),
            ("SigLIP / SigLIP~2", ["siglip2_400M", "siglip2_86M", "siglip2_giant",
                                   "siglip_400M", "siglip_base"]),
            ("OpenCLIP", ["openclip_vitg14", "openclip_vith14", "openclip_vitb32"])]
MODELS = [m for _, ms in FAMILIES for m in ms]
REPRESENTATIVE = ["tipsv2_l14", "siglip_400M", "openclip_vitg14"]
ABSENCE = {"task2": "unharmed", "task3": "non_spalling", "task5": "none",
           "task7": "undamaged", "task8": "undamaged"}
main_set = lambda m: "siglip_short" if m == "siglip_400M" else "table4"
label = lambda c: c.replace("_", " ").capitalize()

# ── 1. zero-shot table ───────────────────────────────────────────────────────
zs = pd.read_csv(os.path.join(d, "zs.csv"))
zs = zs[[r.prompt_set == main_set(r.model) for r in zs.itertuples()]]
Z = 100 * zs.pivot_table(index="model", columns="task", values="accuracy")[TASKS]
best = Z.max()
lines = []
for fam, ms in FAMILIES:
    lines.append(r"\midrule")
    for i, m in enumerate(ms):
        first = rf"\multirow{{{len(ms)}}}{{*}}{{{fam}}}" if i == 0 else ""
        cells = [rf"\textbf{{{v:.1f}}}" if np.isclose(v, best[t]) else f"{v:.1f}"
                 for t, v in Z.loc[m].items()]
        lines.append(f"{first}  & \\texttt{{{m.replace('_', chr(92) + '_')}}} & "
                     + " & ".join(cells) + r" \\")
tex = r"""\begin{table*}[t]
\caption{Zero-shot accuracy (\%) per model and task, with the main prompt set of each model
(Table~\ref{tab:prompts}; shortened prompts for \texttt{siglip\_400M}). Bold indicates the best
result per task across all models.}
\label{tab:zeroshot}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccccccc}
\toprule
\textbf{Family} & \textbf{Model}
  & \textbf{Scene} & \textbf{Damage} & \textbf{Spalling}
  & \textbf{Material} & \textbf{Collapse} & \textbf{Component}
  & \textbf{Damage} & \textbf{Damage} \\
  & & \textbf{Level} & \textbf{State} & \textbf{Condition}
  & \textbf{Type} & \textbf{Mode} & \textbf{Type}
  & \textbf{Level} & \textbf{Type} \\
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open(os.path.join(tdir, "zeroshot.tex"), "w").write(tex)

print("=== 1. Zero-shot accuracy (%), main prompt set ===")
show = Z.loc[MODELS].copy(); show.columns = [NAMES[t] for t in TASKS]
print(show.round(1).to_string())
print("\nBest per task:", ", ".join(f"{NAMES[t]}: {Z[t].idxmax()} {Z[t].max():.1f}" for t in TASKS))
print("Mean over models:", ", ".join(f"{NAMES[t]} {Z[t].mean():.1f}" for t in TASKS))
fam = {"TIPSv2": ["tipsv2_l14", "tipsv2_so400M"],
       "SigLIP 1": ["siglip_400M", "siglip_base"],
       "SigLIP 2": ["siglip2_400M", "siglip2_86M", "siglip2_giant"],
       "OpenCLIP": ["openclip_vitg14", "openclip_vith14", "openclip_vitb32"]}
print("\nPer family (mean / best):")
ft = pd.DataFrame({f: [f"{Z.loc[ms, t].mean():.1f} / {Z.loc[ms, t].max():.1f}" for t in TASKS]
                   for f, ms in fam.items()}, index=[NAMES[t] for t in TASKS])
print(ft.to_string())

# ── 2. text similarity ───────────────────────────────────────────────────────
def sim_matrix(m, t):
    emb = load_text(m, main_set(m), t, a.emb)
    cls = CLASS_ORDER[t]
    E = torch.stack([emb[c].float() for c in cls])
    E = E / E.norm(dim=1, keepdim=True)
    return cls, (E @ E.T).numpy()


S = {(m, t): sim_matrix(m, t) for m in MODELS for t in TASKS}
off = lambda M: M[~np.eye(len(M), dtype=bool)]
print("\n=== 2a. Mean off-diagonal text similarity (main prompt set) ===")
t2 = pd.DataFrame({NAMES[t]: [off(S[(m, t)][1]).mean() for m in MODELS] for t in TASKS},
                  index=MODELS)
print(t2.round(2).to_string())
print("\n=== 2b. Max off-diagonal text similarity ===")
t3 = pd.DataFrame({NAMES[t]: [off(S[(m, t)][1]).max() for m in MODELS] for t in TASKS},
                  index=MODELS)
print(t3.round(2).to_string())

print("\n=== 2c. Pairs per model for the tasks discussed in the text ===")
for t in ("task3", "task6", "task7", "task8", "task2", "task5"):
    cls = CLASS_ORDER[t]
    pairs = list(itertools.combinations(range(len(cls)), 2))
    rows = {m: [S[(m, t)][1][i, j] for i, j in pairs] for m in MODELS}
    df = pd.DataFrame(rows, index=[f"{cls[i]}-{cls[j]}" for i, j in pairs]).T
    print(f"\n{NAMES[t]}")
    print(df.round(2).to_string())

print("\n=== 2d. Absence class: mean similarity to the other classes ===")
t4 = {}
for t, absent in ABSENCE.items():
    cls = CLASS_ORDER[t]; k = cls.index(absent)
    t4[f"{NAMES[t]} ({absent})"] = [np.delete(S[(m, t)][1][k], k).mean() for m in MODELS]
t4 = pd.DataFrame(t4, index=MODELS)
t4["mean"] = t4.mean(axis=1)
print(t4.round(2).to_string())

# ── 3. heatmaps (original layout: tasks in rows, three models in columns) ────
fig, axes = plt.subplots(len(TASKS), 3, figsize=(11, 30))
for r, t in enumerate(TASKS):
    for c, m in enumerate(REPRESENTATIVE):
        ax = axes[r, c]
        cls, M = S[(m, t)]
        im = ax.imshow(M, cmap="RdYlGn_r", vmin=0.45, vmax=1.0)
        for i in range(len(cls)):
            for j in range(len(cls)):
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.9 or v < 0.5 else "black")
        names = [label(x) for x in cls]
        ax.set_xticks(range(len(cls))); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(cls))); ax.set_yticklabels(names, fontsize=7)
        if r == 0:
            ax.set_title(m, fontweight="bold", fontsize=9)
        if c == 0:
            ax.set_ylabel(NAMES[t], fontweight="bold", fontsize=8)
fig.suptitle("Pairwise cosine similarity between class text embeddings\n"
             "(red = high similarity = hard to discriminate)", fontsize=10)
fig.tight_layout(rect=(0, 0, 0.9, 0.98))
cax = fig.add_axes([0.92, 0.3, 0.015, 0.4])
fig.colorbar(im, cax=cax)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(fdir, f"text_sim_heatmaps.{ext}"), dpi=200)
print(f"\nFigure written to {fdir}/text_sim_heatmaps.pdf/.png; table to {tdir}/zeroshot.tex")
