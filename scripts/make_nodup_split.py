"""
Make a split without near-duplicates (read-only on the data, seconds).

Starts from splits/main/<task>.json and removes every validation and test image
whose most similar training image (pairs.csv from near_duplicates.py) has a
cosine similarity >= --threshold. Training images are untouched, so every
trial draws exactly the same support sets as in main.

    python make_nodup_split.py --pairs results_revision/near_duplicates/openclip_vitg14/pairs.csv \
                               --threshold 0.97 --name no_near_duplicates

Writes splits/<name>/<task>.json and prints how many images were removed.
Then:  python run_methods.py --split no_near_duplicates ...   (results in results_revision/no_near_duplicates/)
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True)
ap.add_argument("--threshold", type=float, default=0.97)
ap.add_argument("--src", default="main")
ap.add_argument("--name", default="no_near_duplicates")
ap.add_argument("--splits", default="splits/")
a = ap.parse_args()

pairs = pd.read_csv(a.pairs)
drop = pairs[pairs.sim >= a.threshold]
os.makedirs(os.path.join(a.splits, a.name), exist_ok=True)

print(f"Removing val/test images with a training near-duplicate (sim >= {a.threshold})")
for t in [f"task{i}" for i in range(1, 9)]:
    d = json.load(open(os.path.join(a.splits, a.src, f"{t}.json")))
    gone = {(r.split, r.cls, r.file) for r in drop[drop.task == t].rename(columns={"class": "cls"}).itertuples()}
    removed = {"val": 0, "test": 0}
    for s in ("val", "test"):
        for c, ids in d["splits"][s].items():
            # ids are [original_split, filename]; on main the original split is s itself
            keep = [x for x in ids if (x[0], c, x[1]) not in gone]
            removed[s] += len(ids) - len(keep)
            d["splits"][s][c] = keep
    d["meta"] = dict(d.get("meta", {}), derived_from=a.src,
                     removed_near_duplicates=removed, threshold=a.threshold, pairs=a.pairs)
    json.dump(d, open(os.path.join(a.splits, a.name, f"{t}.json"), "w"), indent=1)
    n_test = sum(len(v) for v in d["splits"]["test"].values())
    print(f"  {t}: removed {removed['val']} val, {removed['test']} test; {n_test} test images left")
print(f"\nWritten to {os.path.join(a.splits, a.name)}/")
