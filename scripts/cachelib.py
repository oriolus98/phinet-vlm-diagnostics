"""
Shared helpers: load cached image embeddings for any split definition.

    from cachelib import load_task
    data = load_task("tipsv2_l14", "task3", split="main")
    data["train"]["spalling"]  -> tensor (n, dim)

split="original" uses the cached folders exactly as they were encoded.
Any other name reads splits/<name>/<task>.json (made by make_splits.py)
and looks each image up by its id (orig_split, class, filename).
"""
import json
import os

import torch

SPLITS = ["train", "val", "test"]

# class order used by the ORIGINAL scripts. It matters: classes are sampled
# in this order from one seeded RNG, so a different order draws different
# support images.
CLASS_ORDER = {
    "task1": ["pixel", "object", "structure"],
    "task2": ["damaged", "unharmed"],
    "task3": ["non_spalling", "spalling"],
    "task4": ["other", "steel"],
    "task5": ["global", "partial", "none"],
    "task6": ["beam", "column", "other", "wall"],
    "task7": ["heavy", "minor", "moderate", "undamaged"],
    "task8": ["combined", "flexural", "shear", "undamaged"],
}
# visual-prototype scripts for OpenCLIP and SigLIP used another task8 order
TASK8_ALT = ["flexural", "shear", "combined", "undamaged"]


def class_order(task, model=None, method=None):
    if (task == "task8" and method == "visual_prototype"
            and model is not None and not model.startswith("tipsv2")):
        return TASK8_ALT
    return CLASS_ORDER[task]


def load_text(model, prompt_set, task, emb_dir="embeddings/"):
    """Return {class: tensor (dim,)} for one prompt set (see prompts.py)."""
    t = torch.load(os.path.join(emb_dir, model, "text.pt"), weights_only=False)
    return t["sets"][prompt_set][task]


def _load_cache(model, task, emb_dir):
    return torch.load(os.path.join(emb_dir, model, f"{task}.pt"),
                      weights_only=False)["splits"]


def load_task(model, task, split="original", emb_dir="embeddings/",
              split_dir="splits/"):
    """Return {split: {class: tensor (n, dim)}} with rows in a fixed order."""
    cache = _load_cache(model, task, emb_dir)
    if split == "original":
        return {s: {c: v["emb"] for c, v in cache[s].items()}
                for s in SPLITS if s in cache}

    # id -> embedding row
    index = {}
    for s, classes in cache.items():
        for c, v in classes.items():
            for i, f in enumerate(v["files"]):
                index[(s, c, f)] = (s, c, i)

    spec = json.load(open(os.path.join(split_dir, split, f"{task}.json")))["splits"]
    out = {}
    for s, classes in spec.items():
        out[s] = {}
        for c, ids in classes.items():
            rows = [index[(os_, c, f)] for os_, f in ids]   # KeyError = mismatch
            out[s][c] = torch.stack([cache[a][b]["emb"][i] for a, b, i in rows])
    return out
