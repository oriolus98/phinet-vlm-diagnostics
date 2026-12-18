# VLM adaptation for post-disaster structural damage assessment (PHI-Net)

Code, data splits and results for:

> Oriol Chacón-Albero, Jaume Jordán, Vicent Botti, Vicente Julian. *A Diagnostic Study of Vision-Language Model Adaptation to Post-Disaster
> Structural Damage Assessment under Data Scarcity*.  2027.

The study compares zero-shot classification (ZS), visual prototypes (VP), combined
visual–text prototypes (CP) and Tip-Adapter (TA) for 10 vision-language models on the
8 PHI-Net tasks. It uses 1–16 labelled images per class and 30 trials per setting.

## Repository layout

    scripts/    every python script used for the paper, in pipeline order (below)
    slurm/      the SLURM job scripts used on the cluster (prep, splits, embed, methods, nodup)
    splits/     split index: one CSV per task, mapping every image to the PHI-Net arrays
    results/
      main/                 per-trial results on the main split
      no_near_duplicates/   the same, with near-duplicate val/test images removed
      near_duplicates/      pairs.csv: most similar training image for every val/test image
    requirements.txt        pip freeze of the environment used

The PHI-Net images, the model weights and the cached embeddings are not included.

## Data

PHI-Net is distributed by its authors: [https://apps.peer.berkeley.edu/phi-net/download/], under license CC BY-NC-SA 4. Download the
release and extract every zip into one folder (e.g. `raw/`). The layout inside does not
matter, and tasks split over two zips are fine.

## Split index (`splits/`)

`splits/<task>.csv` has one row per image:

| column | meaning |
|---|---|
| `task` | task1 … task8 |
| `npy_file`, `npy_index` | source array in the official release (`X_train` / `X_test`) and position in it |
| `label` | class label |
| `split` | train / val / test |
| `png` | file name written by `prepare_all.py` |
| `near_duplicate` | val/test image removed in the near-duplicate control (cosine ≥ 0.97) |

The split pools the official train and test arrays and makes a stratified 10/10/80
(train/val/test) split with `random_state=42`. `prepare_all.py` regenerates it exactly.
The CSVs let you use the same split without this pipeline. They were written by
`export_split_index.py`, which also checked 20 images per task for pixel identity with
the PNGs.

## Environment

Python 3.11, PyTorch 2.14.1 (CUDA 12.6 build), transformers 5.27.1, open_clip 4.3.0;
full list in `requirements.txt`. We used an NVIDIA H100 (80 GB) for the embeddings.
Everything after that runs on CPU.

    conda create -n phinet python=3.11 && conda activate phinet
    pip install -r requirements.txt
    export HF_HOME=/path/with/space/hf_cache     # about 72 GB for the 10 models

The two TIPSv2 models load their model code from the Hugging Face Hub
(`trust_remote_code=True`). We used these revisions: `google/tipsv2-l14` at
`52847a71eb02a3082c370fbcd98cd799687bd4d0` and `google/tipsv2-so400m14` at
`9b102a53330ded7d64a5ba5d743fbf333f23fc95`. To get the same code, pass
`revision=<hash>` to `from_pretrained`. These are the checkpoints used for each model:

| model | checkpoint |
|---|---|
| tipsv2_l14 | `google/tipsv2-l14` |
| tipsv2_so400M | `google/tipsv2-so400m14` |
| openclip_vitg14 | `laion/CLIP-ViT-g-14-laion2B-s12B-b42K` |
| openclip_vith14 | `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` |
| openclip_vitb32 | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` |
| siglip_400M | `google/siglip-so400m-patch14-224` |
| siglip_base | `google/siglip-base-patch16-224` |
| siglip2_86M | `google/siglip2-base-patch16-224` |
| siglip2_400M | `google/siglip2-so400m-patch14-224` |
| siglip2_giant | `google/siglip2-giant-opt-patch16-256` |

## Pipeline

Run everything from one project folder, with `scripts/` on the path, e.g.
`python scripts/prepare_all.py ...`. The scripts in `slurm/` run the same steps as jobs.
Edit the paths, partition and time in them before use.

**0. Models and environment check** (login node, internet access)

    python download_models.py
    python check_env.py                                    # packages, versions, model files
    srun -p gpu --gres=gpu:1 --time=00:10:00 python check_env.py

**1. Images.** Decodes the PHI-Net arrays into `data/taskN/{train,val,test}/<class>/*.png`.

    python prepare_all.py --raw raw/ --dry-run             # counts only
    python prepare_all.py --raw raw/ --out data/

The arrays are stored Caffe-style (BGR, ImageNet channel means subtracted).
`prepare_all.py` inverts this exactly. The class names come from the PHI-Net README
label tables.

**2. Split files** (CPU, a few minutes)

    python make_splits.py --report
    python make_splits.py --resplit --keep task1 task2 task3 task4 task5 task6 task7 task8

These commands write `splits/main/<task>.json`. That is the split of step 1 for all
tasks, with no images re-split. These JSON files are what the later scripts read.
Optional: export the CSV index in `splits/` (needs step 6 for the `near_duplicate` column):

    python export_split_index.py --raw raw/ --data data/ --out splits/ \
        --pairs results_revision/near_duplicates/openclip_vitg14/pairs.csv \
        --threshold 0.97 --verify 20

**3. Image embeddings** (GPU; resumable, one job per model with `--models ...`)

    python cache_embeddings.py --list
    python cache_embeddings.py --models all --batch-size 32

**4. Text embeddings** (GPU or CPU)

    python cache_text.py --models all

**5. Methods** (CPU, from the cached embeddings)

    python run_methods.py --split main --methods zs vp cp ta --grid extended

These commands write per-trial results to `results_revision/main/`; `results/main/` in
this repo is a copy of that folder. The support set of trial *t* with *n* shots is
drawn with seed `42 + 100·t + 10000·n`. ZS, VP, CP and TA therefore see the same images
in every trial, so they can be compared in paired tests. The validation split is the
same in all trials.

CP uses a fixed fusion, average similarity with weight 0.5. Tip-Adapter's α and β are
chosen on the validation split from the grid α ∈ {0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10,
20, 50} × β ∈ {0.1, 0.5, 1, 2, 5, 10, 20, 50, 100} (`--grid extended`).

**6. Near-duplicate control**

    python near_duplicates.py --model openclip_vitg14
    python make_nodup_split.py --pairs results_revision/near_duplicates/openclip_vitg14/pairs.csv \
                               --threshold 0.97 --src main --name no_near_duplicates
    python run_methods.py --split no_near_duplicates --methods zs vp cp ta --grid extended
    python compare_nodup.py --a main --b no_near_duplicates

`near_duplicates.py` takes the OpenCLIP ViT-G/14 embeddings. For every validation and
test image it finds the most similar training image (cosine similarity). It also writes
montages of example pairs in similarity bands. We chose the threshold 0.97 by looking
at those montages. `make_nodup_split.py` removes the val/test images at or above the
threshold and leaves the training images untouched. The support sets are therefore
identical to those on `main`.

**7. Tables and figures** (CPU, seconds; all read `results_revision/<split>/`)

| script | output |
|---|---|
| `analyze_revision.py --split main --fusion avg_similarity` | main results table and paired Wilcoxon tests (Holm across models) |
| `extra_tables.py --split main` | full per-model tables (appendix) |
| `results_figures.py --split main` | learning-curve figure |
| `trial_sd.py --split main` | across-trial standard deviations |
| `model_adaptation.py --split main` | per-model gains over zero-shot |
| `zeroshot_text.py --split main` | text-embedding similarities and zero-shot analysis |
| `prompt_table.py --split main` | prompt-sensitivity table |
| `component_table.py --split main` | component-type case study (per-class recall) |
| `fusion_table.py --split main` | comparison of fusion strategies |


## License

The code (`scripts/`, `slurm/`) is released under the MIT License (see `LICENSE`).

`splits/` and `results/` are derived from PHI-Net and are released under the same
license as the dataset, CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
PHI-Net images are not included in this repository and remain under their own terms.


## Citation

```bibtex
@article{chacon2026diagnostic_vlm_phinet,
  title   = {A Diagnostic Study of Vision--Language Model Adaptation to Post--Disaster
> Structural Damage Assessment under Data Scarcity},
  author  = {Chacón-Albero, Oriol and
                  Jordán, Jaume and
                  Botti, Vicent and
                  Julian, Vicente},
  year    = {2027}
}
```
