"""
Export the splits in terms of the original PHI-Net arrays (read-only).

prepare_all.py names the PNGs it writes by class and position (00000.png, ...),
so those names mean nothing outside this pipeline. This script reproduces the
exact split of prepare_all.py from the label arrays alone and writes, for
every image, where it comes from in the official release:

    task, npy_file (X_train / X_test), npy_index, label, split, png, near_duplicate

`near_duplicate` marks the validation/test images removed in the control
experiment (from a pairs.csv of near_duplicates.py and the same threshold).
With --verify N it also decodes N random images per task from the arrays and
checks that they are pixel-identical to the PNGs on disk.

    python export_split_index.py --raw raw/ --data data/ --out split_index/ \
        --pairs results_revision/near_duplicates/openclip_vitg14/pairs.csv --threshold 0.97 \
        --verify 20
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from prepare_all import LABELS, MEAN_BGR, SEED, channel_stats, detect, find, labels_of

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--data", default="data/")
ap.add_argument("--out", default="split_index/")
ap.add_argument("--pairs", default=None)
ap.add_argument("--threshold", type=float, default=0.97)
ap.add_argument("--verify", type=int, default=0, help="images per task to check against the PNGs")
ap.add_argument("--tasks", nargs="+", default=list(LABELS))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

dups = set()
if a.pairs:
    p = pd.read_csv(a.pairs)
    p = p[p.sim >= a.threshold]
    dups = {(r.task, r.split, r.cls, r.file) for r in p.rename(columns={"class": "cls"}).itertuples()}

for t in a.tasks:
    f = {k: find(a.raw, f"{t}_{k}.npy") for k in ("X_train", "y_train", "X_test", "y_test")}
    ytr, yte = labels_of(np.load(f["y_train"])), labels_of(np.load(f["y_test"]))
    y = np.concatenate([ytr, yte])
    n_tr, n = len(ytr), len(y)
    names = LABELS[t]

    # exactly the split of prepare_all.py
    idx = np.arange(n)
    tmp, test, y_tmp, y_test = train_test_split(idx, y, test_size=0.8, stratify=y, random_state=SEED)
    train, val, y_train, y_val = train_test_split(tmp, y_tmp, test_size=0.5, stratify=y_tmp,
                                                  random_state=SEED)
    rows = []
    for s, (ids, ys) in {"train": (train, y_train), "val": (val, y_val), "test": (test, y_test)}.items():
        for k, name in enumerate(names):
            for j, i in enumerate(ids[ys == k]):
                png = f"{j:05d}.png"
                rows.append({"task": t,
                             "npy_file": f"{t}_X_train.npy" if i < n_tr else f"{t}_X_test.npy",
                             "npy_index": int(i if i < n_tr else i - n_tr),
                             "label": name, "split": s, "png": png,
                             "near_duplicate": (t, s, name, png) in dups})
    df = pd.DataFrame(rows).sort_values(["npy_file", "npy_index"])
    df.to_csv(os.path.join(a.out, f"{t}.csv"), index=False)
    summary = df.groupby("split").agg(images=("png", "size"), near_duplicates=("near_duplicate", "sum"))
    print(f"{t}: {n} images -> " + ", ".join(f"{s} {r.images} ({r.near_duplicates} near-dup)"
                                             for s, r in summary.iterrows()))

    # files on disk must match the counts, and (optionally) the pixels
    for s in ("train", "val", "test"):
        for name in names:
            d = os.path.join(a.data, t, s, name)
            if os.path.isdir(d):
                on_disk = len([x for x in os.listdir(d) if x.endswith(".png")])
                expected = int(((df.split == s) & (df.label == name)).sum())
                assert on_disk == expected, f"{t}/{s}/{name}: {on_disk} PNGs, expected {expected}"
    if a.verify:
        X = {"train": np.load(f["X_train"], mmap_mode="r"), "test": np.load(f["X_test"], mmap_mode="r")}
        order, mean = detect(*channel_stats([X["train"], X["test"]]))
        for _, r in df.sample(min(a.verify, len(df)), random_state=0).iterrows():
            arr = X["train" if r.npy_file.endswith("X_train.npy") else "test"][r.npy_index]
            img = np.rint(arr.astype(np.float64) + mean)
            img = np.clip(img[..., ::-1] if order == "BGR" else img, 0, 255).astype(np.uint8)
            png = np.asarray(Image.open(os.path.join(a.data, t, r.split, r.label, r.png)).convert("RGB"))
            assert np.array_equal(img, png), f"{t}: {r.npy_file}[{r.npy_index}] != {r.split}/{r.label}/{r.png}"
        print(f"   verified {min(a.verify, len(df))} random images pixel by pixel")
print(f"\nWritten to {a.out}")
