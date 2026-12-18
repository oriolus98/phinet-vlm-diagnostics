"""
Define data splits as file lists, without moving any image.

  splits/original/<task>.json  : the current data/ folders, as they are
  splits/main/<task>.json        : one protocol for all tasks
      - tasks in --keep   : identical to original (already stratified 10/10/80)
      - tasks in --resplit: all images pooled, exact duplicates removed,
        stratified 80% test, then 50/50 train/val, random_state=42
        (the same procedure as prepare_dataset.py)

An image is identified by (orig_split, class, filename), because filenames
such as 00000.png repeat across folders. These ids match the embedding cache,
so experiments only need to look embeddings up by id.

Usage
    python make_splits.py --report              # class proportions, no writing
    python make_splits.py                       # write original/ and main/
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

TASKS = [f"task{i}" for i in range(1, 9)]
SPLITS = ["train", "val", "test"]
IMG_EXT = (".png", ".jpg", ".jpeg")
SEED = 42


def get_split_path(data_path, task, split):
    base = os.path.join(data_path, task)
    if "images" in os.listdir(base):
        return os.path.join(base, "images", split)
    return os.path.join(base, split)


def scan(data, task):
    """Current folders -> list of (split, class, filename)."""
    items = []
    for split in SPLITS:
        base = get_split_path(data, task, split)
        if not os.path.isdir(base):
            continue
        for cls in sorted(os.listdir(base)):
            d = os.path.join(base, cls)
            if os.path.isdir(d):
                items += [(split, cls, f) for f in sorted(os.listdir(d))
                          if f.lower().endswith(IMG_EXT)]
    return items


def report(task, items):
    by = defaultdict(Counter)
    for s, c, _ in items:
        by[s][c] += 1
    classes = sorted({c for _, c, _ in items})
    total = sum(sum(v.values()) for v in by.values())
    print(f"\n{task}: " + ", ".join(
        f"{s} {sum(by[s].values())} ({sum(by[s].values())/total:.0%})"
        for s in SPLITS if s in by))
    for c in classes:
        props = [by[s][c] / max(sum(by[s].values()), 1) for s in SPLITS if s in by]
        flag = "" if max(props) - min(props) < 0.005 else "   <- not stratified"
        print(f"  {c:14s} " + "  ".join(f"{p:6.1%}" for p in props) + flag)


def pixel_md5(path):
    with Image.open(path) as im:
        return hashlib.md5(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


def find_duplicates(data, task, items):
    """Group images with identical decoded pixels. Returns only groups of >1."""
    groups = defaultdict(list)
    for s, c, f in items:
        groups[pixel_md5(os.path.join(get_split_path(data, task, s), c, f))].append((s, c, f))
    return {h: g for h, g in groups.items() if len(g) > 1}


def write_dup_report(out, task, dups):
    path = os.path.join(out, f"duplicates_{task}.csv")
    with open(path, "w") as fh:
        fh.write("group,hash,kind,orig_split,class,filename\n")
        for i, (h, g) in enumerate(sorted(dups.items())):
            kind = ("label_conflict" if len({c for _, c, _ in g}) > 1 else
                    "across_splits" if len({s for s, _, _ in g}) > 1 else
                    "within_split")
            for s, c, f in g:
                fh.write(f"{i},{h},{kind},{s},{c},{f}\n")
    return path


def resplit(data, task, items, dups, mode):
    """Stratified 10/10/80 over the pooled images.

    mode 'report' : no image excluded (duplicates are only listed)
    mode 'exact'  : keep one copy of each same-label duplicate group;
                    label-conflict groups are left untouched
    mode 'exact+conflicts' : as 'exact', and drop ALL copies of
                    label-conflict groups
    """
    drop, kinds = set(), Counter()
    for g in dups.values():
        conflict = len({c for _, c, _ in g}) > 1
        kinds["label_conflict" if conflict else
              "across_splits" if len({s for s, _, _ in g}) > 1 else "within_split"] += 1
        g = sorted(g, key=lambda x: (x[1], SPLITS.index(x[0]), x[2]))
        if conflict:
            if mode == "exact+conflicts":
                drop.update(g)
        elif mode in ("exact", "exact+conflicts"):
            drop.update(g[1:])            # identical pixels, same label
    pool = sorted((x for x in items if x not in drop),
                  key=lambda x: (x[1], SPLITS.index(x[0]), x[2]))
    labels = [c for _, c, _ in pool]
    rest, test, y_rest, _ = train_test_split(
        pool, labels, test_size=0.8, stratify=labels, random_state=SEED)
    train, val = train_test_split(
        rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    print(f"  {task}: {len(items)} images; duplicate groups: "
          f"{kinds['across_splits']} across splits, "
          f"{kinds['within_split']} within a split, "
          f"{kinds['label_conflict']} with conflicting labels; "
          f"dedup={mode} -> {len(drop)} images excluded")
    return {"train": train, "val": val, "test": test}, {
        "n_images": len(items), "n_used": len(pool), "dedup": mode,
        "groups_across_splits": kinds["across_splits"],
        "groups_within_split": kinds["within_split"],
        "groups_label_conflict": kinds["label_conflict"],
        "n_excluded": len(drop)}


def to_json(split_lists):
    # {split: {class: [[orig_split, filename], ...]}}
    out = {}
    for s, lst in split_lists.items():
        d = defaultdict(list)
        for os_, c, f in lst:
            d[c].append([os_, f])
        out[s] = {c: sorted(v) for c, v in sorted(d.items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/")
    ap.add_argument("--out", default="splits/")
    ap.add_argument("--resplit", nargs="*", default=["task2", "task3", "task4", "task6"],
                    help="tasks to pool and re-split; pass --resplit with no task to keep all")
    ap.add_argument("--keep", nargs="*", default=["task1", "task5", "task7", "task8"])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dedup", choices=["report", "exact", "exact+conflicts"],
                    default="report",
                    help="report: exclude nothing, only list duplicates (default); "
                         "exact: keep one copy of same-label duplicates; "
                         "exact+conflicts: also drop images with conflicting labels")
    a = ap.parse_args()

    scanned = {t: scan(a.data, t) for t in TASKS}
    for t in TASKS:
        report(t, scanned[t])
    if a.report:
        return

    for v in ("original", "main"):
        os.makedirs(os.path.join(a.out, v), exist_ok=True)

    print("\nWriting splits:")
    for t in TASKS:
        items = scanned[t]
        orig = {s: [x for x in items if x[0] == s] for s in SPLITS}
        meta_o = {"task": t, "source": "data/ folders as found", "n_images": len(items)}
        json.dump({"meta": meta_o, "splits": to_json(orig)},
                  open(os.path.join(a.out, "original", f"{t}.json"), "w"), indent=1)

        if t in a.resplit:
            dups = find_duplicates(a.data, t, items)
            rep = write_dup_report(a.out, t, dups)
            new, info = resplit(a.data, t, items, dups, a.dedup)
            print(f"    duplicate list: {rep}")
            meta = {"task": t, "protocol": "pooled, stratified 80% test then "
                    "50/50 train/val, random_state=42", **info}
        else:
            new = orig
            dups = find_duplicates(a.data, t, items)
            rep = write_dup_report(a.out, t, dups)
            kinds = Counter("label_conflict" if len({c for _, c, _ in g}) > 1 else
                            "across_splits" if len({s for s, _, _ in g}) > 1 else
                            "within_split" for g in dups.values())
            print(f"  {t}: kept as is; {len(items)} images; duplicate groups: "
                  f"{kinds['across_splits']} across splits, "
                  f"{kinds['within_split']} within a split, "
                  f"{kinds['label_conflict']} with conflicting labels -> {rep}")
            meta = {"task": t, "protocol": "unchanged from original "
                    "(prepare_dataset.py, stratified 10/10/80, random_state=42)",
                    "n_images": len(items),
                    "groups_across_splits": kinds["across_splits"],
                    "groups_within_split": kinds["within_split"],
                    "groups_label_conflict": kinds["label_conflict"]}
        json.dump({"meta": meta, "splits": to_json(new)},
                  open(os.path.join(a.out, "main", f"{t}.json"), "w"), indent=1)

    print("\nmain class proportions:")
    for t in a.resplit:
        d = json.load(open(os.path.join(a.out, "main", f"{t}.json")))["splits"]
        report(t, [(s, c, f) for s in d for c in d[s] for _, f in d[s][c]])
    print(f"\nDone. Split files in {a.out}original/ and {a.out}main/")


if __name__ == "__main__":
    main()
