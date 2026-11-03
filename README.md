<div align="center">

# Aligning Forest and Trees in Images & Long Captions<br>for Visually Grounded Understanding

[![arXiv](https://img.shields.io/badge/arXiv-2602.02977-b31b1b.svg)](https://arxiv.org/abs/2602.02977)
[![PDF](https://img.shields.io/badge/PDF-Download-FF6F00.svg)](https://arxiv.org/pdf/2602.02977)
[![Project](https://img.shields.io/badge/Project-Page-4285F4.svg)](https://byeongju.me/CAFT/)
[![Models](https://img.shields.io/badge/Models-HuggingFace-FFD21E.svg)](https://huggingface.co/byeongju-woo/CAFT)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Byeongju Woo](https://byeongju.me/), [Zilin Wang](https://wayne2wang.github.io/), [Byeonghyun Pak](https://byeonghyunpak.github.io/), [Sangwoo Mo](https://sites.google.com/view/sangwoomo), [Stella X. Yu](https://web.eecs.umich.edu/~stellayu/)

</div>

CAFT (**C**ross-domain **A**lignment of **F**orests and **T**rees) jointly learns local text-region alignment at intermediate representations and global image-text alignment at the final representation, discovering localized part semantics in long captions before composing them into a global image-text representation. Trained on 30M image-text pairs, CAFT achieves state-of-the-art performance on six long-text retrieval benchmarks.

---

## Environment Setup

Two environments are supported.

| | Paper environment | Recent environment (this branch, `main`) |
|---|---|---|
| Code | tag [`v1.0-paper`](https://github.com/ByeongJuWoo/CAFT/tree/v1.0-paper) (original, unmodified) | `main` |
| System | Ubuntu 22.04, 8x NVIDIA A100 80GB (Ampere) | Ubuntu 24.04, NVIDIA RTX 5090 (Blackwell) |
| Software | Python 3.8, PyTorch 2.4.1, CUDA 11.6, DGL 1.1.3 | Python 3.10, PyTorch 2.7.1, CUDA 12.8, no DGL |

**To reproduce the paper's numbers exactly, use the `v1.0-paper` tag** (`git checkout v1.0-paper`) and follow the conda / Docker instructions in that tag's README. Its code is untouched.

### Recent environment (`main`)

DGL provides no prebuilt wheels for PyTorch >= 2.7 / CUDA 12.8, which RTX 50-series GPUs (sm_120) require. `main` therefore drops the DGL dependency; the only code changes relative to the tag are:

- `dgl.geometry.farthest_point_sampler` is replaced by a pure-PyTorch `farthest_point_sampler` in `src/flair/cast_models/graph_pool.py`.
- `torch.load(..., weights_only=False)` in `src/flair/factory.py` and `src/flair/cast_models/castv2.py` (the default changed in PyTorch 2.6).

```bash
conda create -n caft python=3.10 pip
conda activate caft
pip install -U pip
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Checked on this environment (RTX 5090, CAFT-30M):

- RefCOCO / RefCOCO+ / RefCOCOg val zero-shot mIoU with `src/notebooks/refcoco_eval.ipynb`: 26.50 / 24.39 / 30.48 (the notebook's reference values: 26.47 / 24.38 / 30.48).
- MSCOCO val2017 retrieval, part-level score only (`--alpha 1.0`): I2T R@1 66.9, T2I R@1 52.6 (paper, Table 10: 67.1 / 52.6).
- Training runs and converges on a small DreamLIP-3M subset (about 19k images, batch size 128).
- Not checked: multi-GPU training, resuming from a checkpoint, the DCI / DOCCI / ShareGPT4V / Urban1k / IIW retrieval benchmarks, and bit-for-bit agreement of the new sampler with DGL's on ties. Use the tag when exact reproduction matters.
- The provided inference scripts use `--batch-size 128`, which assumes an 80GB GPU. On a 32GB GPU, MSCOCO retrieval ran with `--batch-size 8 --eval-img-batch-size 8`, and training with `--batch-size 128`.

## Datasets

Expected data folder structure is as follows:

```
/path/to/data/
├── dreamlip3m/    # CC3M-DreamLIP webdataset shards
├── dreamlip12m/   # CC12M-DreamLIP webdataset shards
├── dreamlip15m/   # YFCC15M-DreamLIP webdataset shards
├── checkpoints/   # model checkpoints (*.pt)
└── eval/          # retrieval eval sets: dci/, docci/, share4v/, Urban1k/, imageinwords/, mscoco/, ...
```

- [Training data setup](datasets/TRAIN_DATASETS.md)
- [Evaluation data setup](datasets/EVAL_DATASETS.md)

## Checkpoints

Download checkpoints from [Hugging Face](https://huggingface.co/byeongju-woo/CAFT). Default is **CAFT-30M**, while subsets (3M, 12M, 15M) are also released.

## Quick Demos

Coming soon (in [notebook files](src/notebooks)):
- Measure image-text similarity
- Attention map visualization
- Test-time adaptation

## Inference

Run any script under `src/` (e.g. `bash inference.sh`) after preparing the eval datasets above.

| Script | Note |
|---|---|
| `inference.sh` | Default setting |
| `inference_wholeonly.sh` | Whole score only setting |
| `inference_topk.sh` | Top-K reranking setting |

Default blends the whole score and part score with `alpha=0.3` as a weighted sum, while Top-K reranking only applies the weighted sum over the top-K whole-score candidates.

### Zero-shot referring segmentation (RefCOCO)

Run `src/notebooks/refcoco_eval.ipynb`. On first run it builds the val manifests with [`datasets/build_refcoco_manifest.py`](datasets/build_refcoco_manifest.py) and downloads the images and checkpoint. It needs `pycocotools` and `pyarrow` (included in `requirements.txt` on `main`; for the paper environment, `pip install pycocotools pyarrow`).

## Train

Run any script under `src/` (e.g. `bash CAFT_30M.sh`) after preparing the training data above. All models are trained with 8 A100s (80GB each). 

| Script | Data | GPU Hours |
|---|---|---|
| `CAFT_3M.sh` | DreamLIP-3M (CC3M images) | 98.6 |
| `CAFT_12M.sh` | DreamLIP-12M (CC12M images) | 340.0 |
| `CAFT_15M.sh` | DreamLIP-15M (YFCC15M images) | 476.0 |
| **`CAFT_30M.sh`** | **DreamLIP-30M (DreamLIP 3M+12M+15M)** | **915.2** |

Sample training curves: [CAFT-3M.log](src/checkpoints/CAFT-3M.log).

## Acknowledgements

This codebase builds on [FLAIR](https://github.com/ExplainableML/flair) for the training/inference code and long-text retrieval evaluation protocol, and on [CAST](https://github.com/twke18/CAST) for the vision backbone. We also use [SFCN](https://github.com/fuy34/superpixel_fcn) for superpixel segmentation, and thank [DreamLIP](https://github.com/zyf0619sjtu/DreamLIP) for the long-caption datasets used to train CAFT.

## Citation

```bibtex
@article{woo2026caft,
  title={Aligning Forest and Trees in Images \& Long Captions for Visually Grounded Understanding},
  author={Woo, Byeongju and Wang, Zilin and Pak, Byeonghyun and Mo, Sangwoo and Yu, Stella X.},
  journal={arXiv preprint arXiv:2602.02977},
  year={2026}
}
```
