"""
Combined prototypes: comparison of the three fusion strategies (read-only, seconds).

    python fusion_table.py --split main

Mean accuracy over the ten models (no model selection) at 1 and 16 shots for
each fusion strategy, and the number of models for which each strategy gives
the highest accuracy at 16 shots. Writes results_revision/<split>/tables/fusion.tex
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="main")
ap.add_argument("--dir", default="results_revision/")
a = ap.parse_args()
d = os.path.join(a.dir, a.split)
tdir = os.path.join(d, "tables"); os.makedirs(tdir, exist_ok=True)
pd.set_option("display.width", 200)

TASKS = ["task1", "task2", "task3", "task4", "task5", "task6", "task7", "task8"]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling Condition",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
FUS = ["avg_prototype", "avg_similarity", "max_similarity"]
SHORT = {"avg_prototype": "AP", "avg_similarity": "AS", "max_similarity": "MS"}

cp = pd.read_csv(os.path.join(d, "cp.csv"))
m = 100 * cp.groupby(["task", "fusion_strategy", "n_shots", "model"]).accuracy.mean()
mean = m.groupby(["task", "fusion_strategy", "n_shots"]).mean()

rows, tex = [], []
for t in TASKS:
    r = {"task": NAMES[t]}
    for n in (1, 16):
        for f in FUS:
            r[f"{SHORT[f]} {n}"] = mean.loc[(t, f, n)]
    per_model = m.loc[t].xs(16, level="n_shots").unstack("fusion_strategy")[FUS]
    wins = per_model.idxmax(axis=1).value_counts()
    r["wins 16 (AP/AS/MS)"] = "/".join(str(int(wins.get(f, 0))) for f in FUS)
    rows.append(r)
    vals = [f"{r[f'{SHORT[f]} {n}']:.1f}" for n in (1, 16) for f in FUS]
    tex.append(f"{NAMES[t]} & " + " & ".join(vals) + f" & {r['wins 16 (AP/AS/MS)']} \\\\")

out = pd.DataFrame(rows).set_index("task")
print("=== Combined prototypes per fusion: mean accuracy over models (%) ===")
print(out.round(1).to_string())

table = r"""\begin{table}[t]
\caption{Combined prototypes with the three fusion strategies (Section~\ref{sec:methods_adaptation}):
accuracy (\%) averaged over the ten models at 1 and 16 shots per class, and number of models for
which each strategy gives the highest accuracy at 16 shots. AP: average prototype; AS: average
similarity (used in the main results); MS: maximum similarity.}
\label{tab:fusion}
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l ccc ccc c}
\toprule
& \multicolumn{3}{c}{\textbf{1 shot}} & \multicolumn{3}{c}{\textbf{16 shots}} & \textbf{Best for} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
\textbf{Task} & AP & AS & MS & AP & AS & MS & \textbf{AP/AS/MS} \\
\midrule
""" + "\n".join(tex) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(tdir, "fusion.tex"), "w").write(table)
print(f"\nTable written to {tdir}/fusion.tex")
