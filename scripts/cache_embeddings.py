"""
Step 1 of the revision pipeline: cache image embeddings.

For every (model, task) it saves
    <out>/<model>/<task>.pt
containing, for each split (train / val / test) and each class folder:
    emb   : float32 tensor (n_images, dim), L2-normalised
    files : list of filenames, in the SAME sorted order as the original scripts

Embeddings are stored per folder NAME, not per class index, because the
original scripts used different class orders (e.g. task8). The next step
re-applies each original script's class order, so seeded sampling
reproduces the published trials exactly.

Usage
    python cache_embeddings.py --list
    python cache_embeddings.py --models tipsv2_l14 tipsv2_so400M
    python cache_embeddings.py --models all --tasks task3 task6
Resumable: existing output files are skipped unless --overwrite.
"""
import argparse
import os
import platform
import time

import torch
import torch.nn.functional as F
from PIL import Image

SPLITS = ["train", "val", "test"]
TASKS = [f"task{i}" for i in range(1, 9)]
IMG_EXT = (".png", ".jpg", ".jpeg")

# ── model registry ────────────────────────────────────────────────────────────
# verified=True -> loading/preprocessing/pooling copied from the scripts that
#                  produced the published few-shot results:
#   TIPSv2:   tipsv2_visual_prototypes.py, tipsv2_few_shot.py, tip_adapter_tipsv2.py
#   OpenCLIP: openclip_visual_prototype.py, openclip_full_prototypes.py,
#             tip_adapter_openclip.py
#   SigLIP:   siglip_visual_prototype.py, siglip400M_visual_prototype.py,
#             siglip_full_prototypes.py, tip_adapter_siglip_all.py,
#             tip_adapter_siglip400M.py
REGISTRY = {
    "tipsv2_l14":      dict(family="tipsv2",   id="google/tipsv2-l14",      verified=True),
    "tipsv2_so400M":   dict(family="tipsv2",   id="google/tipsv2-so400m14", verified=True),
    "openclip_vitg14": dict(family="openclip", id="hf-hub:laion/CLIP-ViT-g-14-laion2B-s12B-b42K", verified=True),
    "openclip_vith14": dict(family="openclip", id="hf-hub:laion/CLIP-ViT-H-14-laion2B-s32B-b79K", verified=True),
    "openclip_vitb32": dict(family="openclip", id="hf-hub:laion/CLIP-ViT-B-32-laion2B-s34B-b79K", verified=True),
    "siglip_400M":     dict(family="siglip",   id="google/siglip-so400m-patch14-224",     verified=True),
    "siglip_base":     dict(family="siglip",   id="google/siglip-base-patch16-224",       verified=True),
    "siglip2_86M":     dict(family="siglip",   id="google/siglip2-base-patch16-224",      verified=True),
    "siglip2_400M":    dict(family="siglip",   id="google/siglip2-so400m-patch14-224",    verified=True),
    # few-shot scripts did NOT pre-resize (only the zero-shot script did)
    "siglip2_giant":   dict(family="siglip",   id="google/siglip2-giant-opt-patch16-256", verified=True,
                            pre_resize=None),
}


# ── encoders: each returns L2-normalised float32 CPU tensors ─────────────────
class TIPSv2Encoder:
    def __init__(self, cfg, device):
        from torchvision import transforms
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(cfg["id"], trust_remote_code=True).eval().to(device)
        self.transform = transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
        ])
        self.desc = "Resize(448,448)+ToTensor; encode_image().cls_token[:,0,:]"

    @torch.no_grad()
    def __call__(self, imgs):
        x = torch.stack([self.transform(im) for im in imgs]).to(self.device)
        out = self.model.encode_image(x)
        return F.normalize(out.cls_token[:, 0, :], dim=-1).float().cpu()


class OpenCLIPEncoder:
    def __init__(self, cfg, device):
        import open_clip
        self.device = device
        # identical call to the original scripts: (model, train_tf, eval_tf)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(cfg["id"])
        self.model = self.model.eval().to(device)
        self.desc = "open_clip create_model_and_transforms eval preprocess; encode_image()"

    @torch.no_grad()
    def __call__(self, imgs):
        x = torch.stack([self.preprocess(im) for im in imgs]).to(self.device)
        return F.normalize(self.model.encode_image(x), dim=-1).float().cpu()


class SigLIPEncoder:
    def __init__(self, cfg, device):
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.model = AutoModel.from_pretrained(cfg["id"]).eval().to(device)
        self.processor = AutoProcessor.from_pretrained(cfg["id"])
        self.pre_resize = cfg.get("pre_resize")
        self.desc = (f"AutoProcessor; vision_model().pooler_output; "
                     f"pre_resize={self.pre_resize}")

    @torch.no_grad()
    def __call__(self, imgs):
        if self.pre_resize:
            imgs = [im.resize(self.pre_resize) for im in imgs]
        inputs = self.processor(images=imgs, return_tensors="pt").to(self.device)
        feats = self.model.vision_model(**inputs).pooler_output
        return F.normalize(feats, dim=-1).float().cpu()


ENCODERS = {"tipsv2": TIPSv2Encoder, "openclip": OpenCLIPEncoder, "siglip": SigLIPEncoder}


# ── data helpers (identical logic to the original scripts) ───────────────────
def get_split_path(data_path, task, split):
    base = os.path.join(data_path, task)
    if "images" in os.listdir(base):
        return os.path.join(base, "images", split)
    return os.path.join(base, split)


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def encode_folder(encoder, folder, batch_size):
    files = list_images(folder)
    chunks = []
    for i in range(0, len(files), batch_size):
        imgs = []
        for f in files[i:i + batch_size]:
            with Image.open(os.path.join(folder, f)) as im:
                imgs.append(im.convert("RGB"))
        chunks.append(encoder(imgs))
    emb = torch.cat(chunks, dim=0) if chunks else torch.empty(0)
    return emb, files


def versions():
    v = {"python": platform.python_version(), "torch": torch.__version__}
    for mod in ("transformers", "open_clip", "torchvision", "PIL"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            pass
    return v


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--data", default="data/")
    ap.add_argument("--out", default="embeddings/")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="1 reproduces the original scripts exactly")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for name, cfg in REGISTRY.items():
            flag = "verified  " if cfg["verified"] else "UNVERIFIED"
            print(f"{flag}  {name:16s} {cfg['id']}")
        return

    names = list(REGISTRY) if args.models == ["all"] else args.models
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f"Unknown models: {unknown}. Use --list.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"Device: {device} ({gpu})  batch_size={args.batch_size}")

    for name in names:
        cfg = REGISTRY[name]
        todo = [t for t in args.tasks
                if args.overwrite or not os.path.exists(
                    os.path.join(args.out, name, f"{t}.pt"))]
        if not todo:
            print(f"\n{name}: all requested tasks cached, skipping")
            continue
        if not cfg["verified"]:
            print(f"\nWARNING: {name} preprocessing is UNVERIFIED")

        print(f"\nLoading {name} ({cfg['id']})...")
        enc = ENCODERS[cfg["family"]](cfg, device)
        os.makedirs(os.path.join(args.out, name), exist_ok=True)

        for task in todo:
            t0 = time.time()
            splits = {}
            for split in SPLITS:
                base = get_split_path(args.data, task, split)
                if not os.path.isdir(base):
                    print(f"  {task}/{split}: missing, skipped")
                    continue
                splits[split] = {}
                for folder in sorted(os.listdir(base)):
                    path = os.path.join(base, folder)
                    if not os.path.isdir(path):
                        continue
                    emb, files = encode_folder(enc, path, args.batch_size)
                    splits[split][folder] = {"emb": emb, "files": files}

            counts = {s: {f: len(v["files"]) for f, v in d.items()}
                      for s, d in splits.items()}
            payload = {
                "model": name, "model_id": cfg["id"], "task": task,
                "splits": splits,
                "meta": {
                    "preprocess": enc.desc,
                    "verified": cfg["verified"],
                    "batch_size": args.batch_size,
                    "device": gpu,
                    "versions": versions(),
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "counts": counts,
                },
            }
            out_path = os.path.join(args.out, name, f"{task}.pt")
            tmp = out_path + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, out_path)   # atomic: no half-written files
            dim = next(iter(next(iter(splits.values())).values()))["emb"].shape[-1]
            print(f"  {task}: dim={dim}  {counts}  ({time.time() - t0:.0f}s)")

        del enc
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
