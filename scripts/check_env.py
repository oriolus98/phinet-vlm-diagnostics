"""
Check the environment before running anything long.

    python check_env.py            # login node: packages, versions, model files
    srun -p gpu --gres=gpu:1 --time=00:10:00 python check_env.py   # GPU node

What it checks
  1. every package the pipeline imports, with its version
  2. torch: CUDA build, whether a GPU is visible, a small matmul on it
  3. every model's files are in the Hugging Face cache (works offline), and
     its processor / tokenizer loads
  4. TIPSv2: its remote model code imports and builds (random weights, no
     download), which is where unexpected extra packages show up
"""
import importlib
import os
import sys

ok = True


def fail(msg):
    global ok
    ok = False
    print("  FAIL", msg)


print("=== 1. packages ===")
print(f"  python {sys.version.split()[0]}")
for mod in ["numpy", "pandas", "scipy", "sklearn", "PIL", "torch", "torchvision",
            "transformers", "open_clip", "huggingface_hub", "sentencepiece",
            "google.protobuf", "timm"]:
    try:
        m = importlib.import_module(mod)
        print(f"  {mod:16s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        fail(f"{mod}: {e}")

print("\n=== 2. torch / CUDA ===")
import torch
print(f"  torch built with CUDA {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}")
    x = torch.randn(1024, 1024, device="cuda")
    print(f"  matmul on GPU ok: {float((x @ x).sum()):.1f}")
else:
    print("  no GPU visible (expected on the login node; NOT expected on a GPU node)")

print("\n=== 3. model files (offline) ===")
os.environ["HF_HUB_OFFLINE"] = "1"
print(f"  HF_HOME = {os.environ.get('HF_HOME', '(not set: ~/.cache/huggingface)')}")
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoProcessor
from cache_embeddings import REGISTRY

for name, cfg in REGISTRY.items():
    repo = cfg["id"].removeprefix("hf-hub:")
    try:
        snapshot_download(repo, local_files_only=True)
        if cfg["family"] == "siglip":
            AutoProcessor.from_pretrained(repo)
        elif cfg["family"] == "openclip":
            import open_clip
            open_clip.get_tokenizer(cfg["id"])
        print(f"  {name:16s} ok")
    except Exception as e:
        fail(f"{name}: {type(e).__name__}: {e}")

print("\n=== 4. TIPSv2 remote code ===")
for name in ["tipsv2_l14", "tipsv2_so400M"]:
    repo = REGISTRY[name]["id"]
    try:
        conf = AutoConfig.from_pretrained(repo, trust_remote_code=True)
        AutoModel.from_config(conf, trust_remote_code=True)
        print(f"  {name:16s} code imports and builds")
    except Exception as e:
        fail(f"{name}: {type(e).__name__}: {e}")

print("\nALL OK" if ok else "\nSOMETHING FAILED: paste this output")
