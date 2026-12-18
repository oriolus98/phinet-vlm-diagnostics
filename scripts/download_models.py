"""
Download every model's files into the Hugging Face cache, on a node WITH
internet (the login node). Nothing is loaded into memory.

    python download_models.py

Skips weight formats the pipeline never loads (TensorFlow, Flax, ONNX, ...).
Safe to rerun: files already downloaded are not fetched again.
Afterwards, jobs on compute nodes can use  export HF_HUB_OFFLINE=1
"""
from huggingface_hub import snapshot_download

from cache_embeddings import REGISTRY

SKIP = ["*.msgpack", "*.h5", "tf_model*", "flax_model*", "*.onnx", "*.ot",
        "*.tflite", "*.mlmodel", "coreml/*", "onnx/*", "openvino/*"]

for name, cfg in REGISTRY.items():
    repo = cfg["id"].removeprefix("hf-hub:")
    print(f"{name:16s} {repo} ...", flush=True)
    path = snapshot_download(repo, ignore_patterns=SKIP)
    print(f"{'':16s} -> {path}", flush=True)
print("\nAll models downloaded.")
