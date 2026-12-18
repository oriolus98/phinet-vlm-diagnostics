"""
Near-duplicate check between splits (read-only, CPU, minutes).

For every validation and test image, finds the most similar training image
(cosine similarity of cached image embeddings) and reports how many exceed
several thresholds. An embedding threshold alone cannot tell a resized copy
from two similar photographs, so the script also draws, per task, example
pairs at decreasing similarity: look at them to see from which similarity
the pairs are really the same photograph.

    python near_duplicates.py --model openclip_vitg14
    python near_duplicates.py --model tipsv2_l14      # second opinion

Writes to results_revision/near_duplicates/<model>/:
  pairs.csv              every val/test image with similarity >= the lowest threshold
  montage_<task>.png     example pairs per similarity band (left: val/test, right: train)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openclip_vitg14")
ap.add_argument("--emb", default="embeddings/")
ap.add_argument("--data", default="data/")
ap.add_argument("--out", default="results_revision/near_duplicates/")
ap.add_argument("--thresholds", nargs="+", type=float, default=[0.90, 0.95, 0.97, 0.99])
ap.add_argument("--per-band", type=int, default=4, help="example pairs per band in the montage")
a = ap.parse_args()
out = os.path.join(a.out, a.model)
os.makedirs(out, exist_ok=True)

TASKS = [f"task{i}" for i in range(1, 9)]
NAMES = {"task1": "Scene Level", "task2": "Damage State", "task3": "Spalling Condition",
         "task4": "Material Type", "task5": "Collapse Mode", "task6": "Component Type",
         "task7": "Damage Level", "task8": "Damage Type"}
TH = sorted(a.thresholds)


def flatten(cache, split):
    embs, rows = [], []
    for c, v in cache[split].items():
        embs.append(v["emb"].float())
        rows += [(split, c, f) for f in v["files"]]
    E = torch.cat(embs)
    return E / E.norm(dim=1, keepdim=True), rows


def tile(task, split, cls, f, size=160):
    p = os.path.join(a.data, task, split, cls, f)
    return Image.open(p).convert("RGB").resize((size, size))


summary, all_pairs = [], []
for t in TASKS:
    cache = torch.load(os.path.join(a.emb, a.model, f"{t}.pt"), weights_only=False)["splits"]
    Etr, rtr = flatten(cache, "train")
    for s in ("val", "test"):
        E, rows = flatten(cache, s)
        best_sim, best_idx = [], []
        for i in range(0, len(E), 4096):
            S = E[i:i + 4096] @ Etr.T
            v, j = S.max(dim=1)
            best_sim.append(v); best_idx.append(j)
        sim = torch.cat(best_sim).numpy(); idx = torch.cat(best_idx).numpy()
        df = pd.DataFrame({"task": t, "split": s,
                           "class": [r[1] for r in rows], "file": [r[2] for r in rows],
                           "train_class": [rtr[k][1] for k in idx],
                           "train_file": [rtr[k][2] for k in idx], "sim": sim})
        r = {"task": NAMES[t], "split": s, "n": len(df)}
        for th in TH:
            hit = df[df.sim >= th]
            r[f">={th}"] = f"{len(hit)} ({100 * len(hit) / len(df):.2f}%)"
            r[f"same label >={th}"] = f"{100 * (hit['class'] == hit.train_class).mean():.0f}%" if len(hit) else "-"
        summary.append(r)
        all_pairs.append(df[df.sim >= TH[0]])

    # montage: test pairs from the top band down to just below the lowest threshold
    bands = list(zip([1.01] + TH[::-1], TH[::-1] + [TH[0] - 0.05]))
    E, rows = flatten(cache, "test")
    S = (E @ Etr.T).max(dim=1)
    full = pd.DataFrame({"class": [r[1] for r in rows], "file": [r[2] for r in rows],
                         "train_class": [rtr[k][1] for k in S.indices.numpy()],
                         "train_file": [rtr[k][2] for k in S.indices.numpy()],
                         "sim": S.values.numpy()})
    picks = []
    for hi, lo in bands:
        b = full[(full.sim < hi) & (full.sim >= lo)].sort_values("sim", ascending=False)
        if len(b):
            take = b.iloc[np.linspace(0, len(b) - 1, min(a.per_band, len(b))).astype(int)]
            picks += [(lo, hi, row) for _, row in take.iterrows()]
    if picks:
        W, H = 2 * 160 + 30, 160 + 34
        canvas = Image.new("RGB", (W * a.per_band, H * len(bands)), "white")
        draw = ImageDraw.Draw(canvas)
        col = {}
        for lo, hi, row in picks:
            band = bands.index((hi, lo))
            k = col.get(band, 0); col[band] = k + 1
            x, y = k * W, band * H
            canvas.paste(tile(t, "test", row["class"], row.file), (x, y))
            canvas.paste(tile(t, "train", row.train_class, row.train_file), (x + 170, y))
            draw.text((x + 2, y + 162), f"sim {row.sim:.3f}  {row['class']} / {row.train_class}", fill="black")
        canvas.save(os.path.join(out, f"montage_{t}.png"))
    print(f"{NAMES[t]} done", flush=True)

pd.concat(all_pairs).to_csv(os.path.join(out, "pairs.csv"), index=False)
print(f"\n=== Val/test images whose most similar training image exceeds each threshold ({a.model}) ===")
print(pd.DataFrame(summary).set_index(["task", "split"]).to_string())
print(f"\nPairs written to {out}/pairs.csv; example pairs per band in {out}/montage_<task>.png")
print("Montage rows, top to bottom: similarity bands", ", ".join(f"[{lo:.2f}, {min(hi,1):.2f})" for hi, lo in bands))
