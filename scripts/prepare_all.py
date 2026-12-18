"""
Step 0: PHI-Net .npy files -> data/<task>/{train,val,test}/<class>/NNNNN.png

The PHI-Net arrays are stored "caffe-style": float32, channels in BGR order,
with the ImageNet channel means (B 103.939, G 116.779, R 123.68) subtracted.
This script undoes exactly that (adds the means back, BGR -> RGB, rounds to
integers), so the PNGs are the original photographs. The channel order is
detected from the per-channel minima and the script stops if the data do not
look like that.

The split is the same as prepare_dataset.py: train + test concatenated in that
order, stratified 80% test, then 50/50 train/val, random_state=42, files
numbered per class in split order.

Usage
    python prepare_all.py --raw raw/ --out data/ --tasks task1
    python prepare_all.py --raw raw/ --dry-run --tasks task5    # stats only
"""
import argparse
import json
import os

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

# README label index -> folder name used by the pipeline
LABELS = {
    "task1": ["object", "pixel", "structure"],             # O, P, S
    "task2": ["damaged", "unharmed"],                      # D, UD
    "task3": ["non_spalling", "spalling"],                 # NSP, SP
    "task4": ["other", "steel"],                           # OM, ST
    "task5": ["global", "none", "partial"],                # GC, NC, PC
    "task6": ["beam", "column", "other", "wall"],
    "task7": ["heavy", "minor", "moderate", "undamaged"],  # HvD, MiD, MoD, UD
    "task8": ["combined", "flexural", "undamaged", "shear"],  # COMB, FLEX, UD, SHEAR
}
MEAN_BGR = np.array([103.939, 116.779, 123.68])            # Keras 'caffe' preprocessing
SEED, CHUNK = 42, 512


def find(raw, name):
    hits = [os.path.join(r, name) for r, _, fs in os.walk(raw) if name in fs]
    if len(hits) != 1:
        raise SystemExit(f"{name}: expected 1 file under {raw}, found {len(hits)}: {hits}")
    return hits[0]


def labels_of(y):
    y = np.asarray(y)
    return np.argmax(y, axis=1) if y.ndim == 2 else y.astype(int)


def channel_stats(arrays):
    mins, maxs = np.full(3, np.inf), np.full(3, -np.inf)
    for X in arrays:
        for s in range(0, len(X), CHUNK):
            c = np.asarray(X[s:s + CHUNK])
            mins = np.minimum(mins, c.min(axis=(0, 1, 2)))
            maxs = np.maximum(maxs, c.max(axis=(0, 1, 2)))
    return mins, maxs


def detect(mins, maxs):
    """Return (order, mean in array channel order)."""
    for order, mean in (("BGR", MEAN_BGR), ("RGB", MEAN_BGR[::-1])):
        if np.allclose(-mins, mean, atol=0.01):
            if not np.allclose(maxs, 255 - mean, atol=0.01):
                print(f"  note: channel maxima {maxs} differ from 255 - mean {255 - mean}")
            return order, mean
    raise SystemExit(f"per-channel minima {mins} do not match caffe-style means: "
                     f"stop and check the data")


def prepare(task, raw, out, dry):
    f = {k: find(raw, f"{task}_{k}.npy") for k in ("X_train", "y_train", "X_test", "y_test")}
    Xtr = np.load(f["X_train"], mmap_mode="r")
    Xte = np.load(f["X_test"], mmap_mode="r")
    y = np.concatenate([labels_of(np.load(f["y_train"])), labels_of(np.load(f["y_test"]))])
    n_tr, n = len(Xtr), len(Xtr) + len(Xte)
    names = LABELS[task]
    assert len(y) == n, f"{task}: {n} images but {len(y)} labels"
    assert set(np.unique(y)) <= set(range(len(names))), f"{task}: labels {np.unique(y)}"

    mins, maxs = channel_stats([Xtr, Xte])
    order, mean = detect(mins, maxs)

    idx = np.arange(n)
    tmp, test, y_tmp, y_test = train_test_split(idx, y, test_size=0.8, stratify=y,
                                                random_state=SEED)
    train, val, y_train, y_val = train_test_split(tmp, y_tmp, test_size=0.5,
                                                  stratify=y_tmp, random_state=SEED)
    splits = {"train": (train, y_train), "val": (val, y_val), "test": (test, y_test)}

    print(f"\n{task}: {n} images ({n_tr} train + {n - n_tr} test in the .npy files), "
          f"shape {Xtr.shape[1:]}, {Xtr.dtype}")
    print(f"  per-channel min {np.round(mins, 3)}, max {np.round(maxs, 3)} -> {order}, "
          f"means added back {mean}")
    for k, name in enumerate(names):
        print(f"  {k}: {name:13s} {int((y == k).sum()):6d}")

    def image(i):
        return Xtr[i] if i < n_tr else Xte[i - n_tr]

    info = {"source": {k: os.path.relpath(v, raw) for k, v in f.items()},
            "n_images": int(n), "shape": list(Xtr.shape[1:]), "dtype": str(Xtr.dtype),
            "channel_min": mins.tolist(), "channel_max": maxs.tolist(),
            "stored_order": order, "mean_added": mean.tolist(),
            "label_map": dict(enumerate(names)), "counts": {}}
    max_err = 0.0
    for s, (ids, ys) in splits.items():
        info["counts"][s] = {}
        for k, name in enumerate(names):
            sel = ids[ys == k]
            info["counts"][s][name] = int(len(sel))
            if dry:
                continue
            d = os.path.join(out, task, s, name)
            os.makedirs(d, exist_ok=True)
            for start in range(0, len(sel), CHUNK):
                X = np.stack([image(i) for i in sel[start:start + CHUNK]]).astype(np.float64)
                X += mean
                R = np.rint(X)
                max_err = max(max_err, float(np.abs(X - R).max()))
                if order == "BGR":
                    R = R[..., ::-1]
                R = np.clip(R, 0, 255).astype(np.uint8)
                for j, img in enumerate(R):
                    Image.fromarray(img).save(os.path.join(d, f"{start + j:05d}.png"),
                                              compress_level=1)
        print(f"  {s:5s}: " + ", ".join(f"{c} {v}" for c, v in info["counts"][s].items()))

    if not dry:
        info["max_rounding_error"] = max_err
        print(f"  largest distance to an integer pixel value: {max_err:.5f} "
              f"({'OK: original 8-bit images recovered' if max_err < 0.01 else 'CHECK THIS'})")
        with open(os.path.join(out, task, "split_info.json"), "w") as fh:
            json.dump(info, fh, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder holding the extracted PHI-Net zips")
    ap.add_argument("--out", default="data/")
    ap.add_argument("--tasks", nargs="+", default=list(LABELS))
    ap.add_argument("--dry-run", action="store_true", help="print stats and counts, write nothing")
    a = ap.parse_args()
    for t in a.tasks:
        if not a.dry_run and os.path.isdir(os.path.join(a.out, t)):
            raise SystemExit(f"{os.path.join(a.out, t)} exists: move it away first")
        prepare(t, a.raw, a.out, a.dry_run)


if __name__ == "__main__":
    main()
