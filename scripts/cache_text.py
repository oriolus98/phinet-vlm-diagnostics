"""
Cache text embeddings for every prompt set in prompts.py.

Writes embeddings/<model>/text.pt:
    {"sets": {set_name: {task: {class: tensor (dim,)}}},
     "prompts": {set_name: {task: {class: prompt}}}, "meta": {...}}

Text encoding replicates the original scripts per family:
  TIPSv2   : model.encode_text(list_of_str)
  OpenCLIP : open_clip tokenizer + model.encode_text
  SigLIP   : processor(padding="max_length", max_length=L, truncation=True)
             + model.text_model(...).pooler_output ; L=16 for siglip_400M, else 64
A prompt longer than the token limit is truncated, as in the originals,
and reported.

Usage
    python cache_text.py --models all
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from cache_embeddings import REGISTRY
from prompts import PROMPT_SETS

MAX_LEN = {"siglip_400M": 16}


def encoder(name, device):
    cfg = REGISTRY[name]
    fam = cfg["family"]
    if fam == "tipsv2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(cfg["id"], trust_remote_code=True).eval().to(device)
        return lambda txt: m.encode_text(txt)
    if fam == "openclip":
        import open_clip
        m, _, _ = open_clip.create_model_and_transforms(cfg["id"])
        m = m.eval().to(device)
        tok = open_clip.get_tokenizer(cfg["id"])
        return lambda txt: m.encode_text(tok(txt).to(device))
    from transformers import AutoModel, AutoProcessor
    m = AutoModel.from_pretrained(cfg["id"]).eval().to(device)
    proc = AutoProcessor.from_pretrained(cfg["id"])
    L = MAX_LEN.get(name, 64)

    def enc(txt):
        for t in txt:
            n = len(proc.tokenizer(t)["input_ids"])
            if n > L:
                print(f"    note: truncated to {L} tokens ({n}): {t}")
        inp = proc(text=txt, return_tensors="pt", padding="max_length",
                   max_length=L, truncation=True).to(device)
        return m.text_model(**inp).pooler_output
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--out", default="embeddings/")
    a = ap.parse_args()
    names = list(REGISTRY) if a.models == ["all"] else a.models
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for name in names:
        print(f"\n{name}")
        enc = encoder(name, device)
        sets = {}
        with torch.no_grad():
            for sname, sdict in PROMPT_SETS.items():
                sets[sname] = {}
                for task, cls_prompts in sdict.items():
                    classes = list(cls_prompts)
                    e = F.normalize(enc([cls_prompts[c] for c in classes]), dim=-1)
                    sets[sname][task] = {c: e[i].float().cpu() for i, c in enumerate(classes)}
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        torch.save({"sets": sets, "prompts": PROMPT_SETS,
                    "meta": {"model_id": REGISTRY[name]["id"],
                             "max_length": MAX_LEN.get(name, 64),
                             "created": time.strftime("%Y-%m-%d %H:%M:%S")}},
                   os.path.join(a.out, name, "text.pt"))
        print(f"  saved {len(sets)} prompt sets")
        del enc
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
