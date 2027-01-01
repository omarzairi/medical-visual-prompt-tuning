<p align="center">
  <img src="docs/assets/banner.svg" alt="Medical Visual Prompt Tuning — one frozen Vision Transformer, three medical diagnoses" width="100%">
</p>

<p align="center">
  <a href="https://github.com/omarzairi/medical-visual-prompt-tuning/actions/workflows/ci.yml"><img src="https://github.com/omarzairi/medical-visual-prompt-tuning/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.3+">
  <img src="https://img.shields.io/badge/timm-ViT--B%2F16-FFD21E?logo=huggingface&logoColor=black" alt="timm ViT-B/16">
  <img src="https://img.shields.io/badge/license-MIT-22c55e" alt="MIT license">
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/omarzairi/medical-visual-prompt-tuning/blob/main/notebooks/00_kaggle_quickstart.ipynb"><img src="https://kaggle.com/static/images/open-in-kaggle.svg" alt="Open in Kaggle"></a>
</p>

<p align="center">
  <b>Can one frozen foundation model learn to read chest X-rays, brain MRIs and skin lesions<br>
  while training less than 1% of its parameters?</b>
</p>

---

## Overview

Big pretrained **Vision Transformers** see millions of natural images, but medical images look nothing
like ImageNet, and labelled medical data is scarce. Fine-tuning all ~86M weights of a ViT for every new
task is expensive and easily overfits.

This project takes **one ViT-B/16 pretrained on ImageNet-21k, freezes it completely**, and teaches it
**three diagnosis tasks at once** by learning only a few **visual prompt tokens** per task (inserted next
to the image patches at every layer) plus one small classification head per task:

| Task | Dataset | Output |
|---|---|---|
| 🫁 Lung pathologies on chest X-rays | ChestX-ray14 (NIH) | 14 labels, multi-label |
| 🧠 Brain tumour regions on MRI slices | BraTS2020 | 4 classes |
| 🔬 Skin lesion type on dermoscopy | HAM10000 | 7 classes |

We then compare this **Visual Prompt Tuning (VPT)** approach with full fine-tuning, linear probing and
adapter layers, and look at **where the model looks** with attention maps and Grad-CAM.

> Course project — **ENICAR**, Advanced AI · Data Mining · Computer Vision.
> Full subject (in French): [`docs/Projet2_DM_IAA_CV.pdf`](docs/Projet2_DM_IAA_CV.pdf).

## Contents

- [How it works](#how-it-works)
- [Research questions](#research-questions)
- [Methods compared](#methods-compared)
- [Knowing when it does not know](#knowing-when-it-does-not-know)
- [Demo](#demo)
- [Datasets](#datasets)
- [Quickstart](#quickstart)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Reproduce the experiments](#reproduce-the-experiments)
- [Results](#results)
- [References](#references)
- [Team](#team)

## How it works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: frozen ViT-B/16 with task-specific prompt tokens and three task heads" width="85%">
</p>

1. The image is cut into 16 × 16 patches (196 tokens for a 224 × 224 image), embedded, and given
   **positional embeddings**, exactly as in the pretrained ViT.
2. A set of **learnable prompt tokens for the current task** is inserted right after the `[CLS]` token.
3. **VPT-Deep:** before every one of the 12 frozen transformer blocks, the previous prompts are
   replaced by a fresh set $`P^{(i)}_{\mathrm{task}}`$. Only these prompts and the task heads receive gradients.
4. The final `[CLS]` token goes to the head of the current task (LayerNorm + Linear).

The sequence entering the first block, and the prompts of block $`i`$:

```math
z_0 = \left[ x_{\mathrm{cls}} ;\ P^{(0)}_{\mathrm{task}} ;\ E(x) + E_{\mathrm{pos}} \right],
\qquad P^{(i)}_{\mathrm{task}} \in \mathbb{R}^{N_p \times 768},\quad i = 0, \dots, 11
```

With 10 prompt tokens per block this trains about **0.3M parameters for all three tasks — 0.35% of
the network** — while the ~86M backbone weights stay untouched and shared.

> **A note on the subject's sample code.** It concatenates `[CLS, prompts, patches]` without adding the
> ViT's positional embeddings, which silently breaks a pretrained ViT. Our implementation
> ([`models/visual_prompt.py`](models/visual_prompt.py)) adds them first and inserts prompts afterwards;
> a regression test checks that with zero prompts the model reproduces the backbone exactly.

## Research questions

| | Hypothesis | How we test it |
|---|---|---|
| **H1** | Prompt learning reaches **~95% of full fine-tuning** performance with **~1% of the trainable parameters**. | AUC / macro-F1 per task vs. trainable parameters, for the 4 methods. |
| **H2** | Training the three tasks **together** helps each task (knowledge transfer). | One multi-task VPT model vs. three single-task VPT models. |
| **H3** | Attention maps of the prompt model are **more interpretable** than those of full fine-tuning. | Attention rollout / Grad-CAM side by side, plus the share of the heatmap inside BraTS tumour masks. |

## Methods compared

<p align="center">
  <img src="docs/assets/methods.svg" alt="Full fine-tuning, linear probing, visual prompt tuning and adapters: what is trained and what is frozen" width="90%">
</p>

All four share the same backbone, data, heads, training loop and metrics, so the comparison is fair.
Metrics per task: accuracy, balanced accuracy, macro-F1, AUC-ROC — plus trainable parameters,
training time and peak GPU memory.

### Newer foundation models

Everything above uses a ViT-B/16 trained on ImageNet. Two newer encoders of the same size can take its place, with the
same prompts and the same images:

| Encoder | Learned from | Licence |
|---|---|---|
| ViT-B/16 (default) | ImageNet-21k photos with labels | Apache-2.0 |
| [DINOv3](https://arxiv.org/abs/2508.10104) | 1.7 billion web images, no labels | DINOv3 licence |
| [BiomedCLIP](https://arxiv.org/abs/2303.00915) | 15 million figures and captions from medical articles | MIT |

DINOv3 gives each patch its position by rotating it. Our prompts get no rotation; otherwise they would take the
positions of the first patches (checked in `tests/test_modern_backbones.py`).

```bash
python -m experiments.run_ablations --study backbones      # not part of --study all
```

First check, **not a result**: frozen features and a linear classifier, trained on 280 skin images and tested on 143.

| Encoder | Balanced accuracy | AUC |
|---|---|---|
| ViT-B/16 | 0.71 | 0.93 |
| DINOv3 | 0.67 | 0.92 |
| BiomedCLIP | 0.69 | 0.92 |

The differences are too small for 143 images to say which is best. The full study will tell.

## Knowing when it does not know

A classifier always answers, even for a photo of a cat. A medical one should not. After training, and without
retraining anything, a small layer fitted on the validation split adds four behaviours:

```mermaid
flowchart LR
    I["Any image"] --> F["Frozen ViT<br/>feature"]
    F --> R{"Close to one of<br/>the 3 exams?"}
    R -- no --> X["Refused"]
    R -- "yes: that task's prompts" --> M["VPT model<br/>+ calibration"]
    M --> L{"How many diagnoses<br/>are still possible?"}
    L -- one --> A["Answer<br/>+ heatmap"]
    L -- several --> D["List them,<br/>ask a doctor"]
```

| Behaviour | Method | Measured by |
|---|---|---|
| Finds the exam by itself | Mahalanobis distance to each task's features | images sent to the right task |
| Refuses unknown images | the same distance, with a limit set on validation images | refusal rate and AUC on everyday photos, and on each modality when its task is removed |
| Honest probabilities | temperature scaling | calibration error before / after |
| Lists what it cannot rule out | conformal prediction, one threshold **per diagnosis** | how often the true label is in the list (target 90%), for the rarest class too |

One threshold per diagnosis matters here: with a single one, the list could miss most melanomas and still look 90%
right, because two thirds of the skin images are harmless moles.

**First check on real images** (28 December 2026). The router only uses the frozen ViT, so it can be tested before
any training. It was fitted on 60 images per task, with limits set on 40, then tested on 40 others per task and 60
everyday photos:

| Test images | Sent to the right task | Refused |
|---|---|---|
| Chest X-rays | 75% | 25% |
| Brain MRI slices (3 patients) | 100% | 0% |
| Skin lesions | 95% | 5% |
| Everyday photos (Imagenette) | — | **100%** |

No image went to a wrong task. With one exam removed from the router, all 40 of its images were refused, for each of
the three. Too many X-rays are refused; the sample is small, and the full study on the frozen splits will replace
these numbers.

```bash
python -m experiments.reliability --run runs/h2_multi_s42 --ood <folder of other images> \
    --data-root $(cat data/processed/data_roots.txt)
```

### When an MRI sequence is missing

Not every patient gets the same MRI sequences. We train the same model twice, on complete exams and with one or two
of FLAIR, T1ce and T2 hidden on half of the training slices, then test both on the 7 possible sets of sequences.

```bash
python -m experiments.run_ablations --study sequences
python -m experiments.missing_sequences --runs runs
```

Results come with the final runs.

### When the image quality drops

Another scanner changes contrast, brightness, noise and sharpness. This test alters the test images in these four
ways, at three strengths, and measures the AUC, the share of images refused, and how often the true diagnosis is
still in the list. The case to look for: a falling AUC with few refusals, where the model is wrong without saying so.

```bash
python -m experiments.scanner_shift --run runs/h2_multi_s42     # after experiments.reliability
```

Results come with the final runs (`notebooks/04_final_runs.ipynb` does it after training). The changes are simulated:
they do not replace a test on images from another hospital.

## Demo

Drop an image: the page detects the exam, answers or refuses, and shows where the model looked (Grad-CAM).

![Skin lesion: possibly melanoma, two diagnoses still possible, needs a doctor](docs/assets/demo-skin.png)

| Brain MRI | Not a medical image: refused |
|---|---|
| ![Brain MRI: possibly enhancing tumour](docs/assets/demo-mri.png) | ![Pixel art: unknown image, refused](docs/assets/demo-refused.png) |

Black bars are the diagnoses still possible, grey bars the ones the model rules out. The red flag only appears
when the model is not sure or refuses.

<sub>Real answers from a **small preview model**, not our final results: a linear probe trained on 280 skin images
and 240 MRI slices. Both medical images come from the test split, were chosen as clear examples, and the first
diagnosis is the true label. Images: HAM10000 `ISIC_0025097` (Tschandl et al. 2018, CC BY-NC 4.0) and BraTS2020;
screenshots show them resized, with a heatmap added.</sub>

You can also paste a web link to an image or a video instead of uploading a file.

### Similar confirmed cases

Under the answer, the demo shows the three training images that look most like yours, from three different patients,
with their confirmed diagnosis. A doctor can compare them by eye. Build the search first:

```bash
python -m experiments.similar_cases --run runs/h2_multi_s42
```

It also measures how often those cases share the diagnosis of the test image, next to cases picked at random.
`cases.npz` contains dataset images: keep it on your machine.

### For AI agents

With `--mcp`, an AI assistant can call the model as a tool ([Model Context Protocol](https://modelcontextprotocol.io)).
It sends an image and gets the possible diagnoses, the similar cases, or a refusal.

```bash
python -m app.demo --run runs/h2_multi_s42 --mcp       # http://127.0.0.1:7860/gradio_api/mcp/
```

### Video and camera

The same model reads two frames per second, skips the blurry ones and gives one answer for the whole video.

![Video of a brain MRI: possibly enhancing tumour, with the tumour probability of every frame](docs/assets/demo-video.png)

- **Skin and X-ray:** the answer is the mean over the frames. **Brain MRI:** every frame is another slice, so only the
  three most suspicious slices in a row count. Otherwise the healthy slices would hide the tumour.
- **Images the model does not know are refused**, even if you choose the exam yourself.
- **Camera:** the answer covers the last 8 images. The model learned from dermoscope images, so it will refuse many
  ordinary webcam pictures.

<sub>Same preview model. The video shows the real scan of BraTS2020 test patient 240, slice after slice. A brain MRI
video from another hospital, with other sequences and the skull visible, was refused: the model only knows scans
prepared like BraTS2020. The 90% guarantee of the diagnosis list was made for single images, not for videos.</sub>

### Live scan

Replays a brain MRI slice by slice, on patients the model never saw. The timeline fills up as the model reads:
bars are the tumour probability, the red line marks the slices where doctors outlined a tumour.

![Live scan: the tumour probability rises on the slices outlined by the doctors](docs/assets/demo-scan.png)

- **Hide a sequence** (FLAIR, T1ce, T2) to see how the answer changes when an exam is incomplete.
- **Left/right difference** shows where one half of the brain is brighter than the other, without any model.
- **Agreement (AUC)** compares the timeline with the outlines, slice by slice.

<sub>Same preview model as above. AUC 0.96 for the patient shown, but only about 0.72 for the other test patient we
tried: the final model still has to be measured on all test patients.</sub>

The demo needs a trained run and the `reliability.npz` written by the command above. `--scans` is optional and takes
the preprocessed BraTS2020 folder.

```bash
pip install -r requirements-demo.txt
python -m app.demo --run runs/h2_multi_s42 --scans data/processed/brats2020   # --share for a public link
```

## Datasets

| Dataset | Images | Task | Frozen split (train / val / test) | Get it |
|---|---|---|---|---|
| **ChestX-ray14** | 112,120 X-rays · 30,805 patients | 14 pathologies, multi-label | 17,760 / 1,864 / 5,369 images, by patient | Kaggle `nih-chest-xrays/data` · [NIH](https://nihcc.app.box.com/v/ChestXray-NIHCC) |
| **BraTS2020** | 369 patients, 3D MRI → 2D slices | 4 tumour classes | 257 / 56 / 56 patients | Kaggle `awsaf49/brats20-dataset-training-validation` · [UPenn](https://www.med.upenn.edu/cbica/brats2020/data.html) |
| **HAM10000** | 10,015 dermoscopy images | 7 lesion types | 6,959 / 1,529 / 1,527 images, by lesion | Kaggle `kmader/skin-cancer-mnist-ham10000` · [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) |

No dataset is stored in this repo. Labels, preprocessing, patient-level splits, licenses and pitfalls:
**[docs/DATASETS.md](docs/DATASETS.md)**.

## Quickstart

### On Kaggle (recommended — free GPU, no download)

1. Click **Open in Kaggle** above (or upload [`notebooks/00_kaggle_quickstart.ipynb`](notebooks/00_kaggle_quickstart.ipynb)).
2. **Add Input** → `kmader/skin-cancer-mnist-ham10000`; **Settings** → GPU on, Internet on.
3. Run all cells: it clones this repo and trains a linear probe on HAM10000 with the frozen ViT.

### Locally

```bash
git clone https://github.com/omarzairi/medical-visual-prompt-tuning.git
cd medical-visual-prompt-tuning
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision                           # pick the CUDA or CPU build for your machine
pip install -r requirements.txt
python -m pytest -q                                     # offline tests, ~1 min on CPU
```

Download data (needs a Kaggle API token, see [docs/DATASETS.md](docs/DATASETS.md)) and train:

```bash
python -m data.download_datasets --dataset ham10000
python -m training.train --config configs/ham10000_linear_probe.yaml
python -m training.train --config configs/ham10000_linear_probe.yaml --set method=vpt_deep n_prompts=10 lr=1e-3
# few-shot: train on 10% of the training lesions (patients for the other tasks); val and test stay whole
python -m training.train --config configs/ham10000_linear_probe.yaml --set method=vpt_deep train_fraction=0.1
```

Every run writes `runs/<run_name>/results.json` (metrics, trainable parameters, training images, time, GPU memory) and
`best.pt` (only the trained weights — a VPT checkpoint is about 1 MB). Add `--set wandb=true` to log to
Weights & Biases.

## Project structure

```
medical-visual-prompt-tuning/
├── configs/                  YAML experiment configs (base.yaml + one file per experiment)
├── data/
│   ├── download_datasets.py  ✅ Kaggle download for the three datasets
│   ├── common.py             ✅ task registry (ids, classes) + image transforms
│   ├── ham10000_loader.py    ✅ HAM10000 with lesion-level split and class weights
│   ├── chestxray_loader.py   ✅ ChestX-ray14, multi-label, patient split
│   ├── brats_loader.py       ✅ BraTS2020, 3D volumes → 2D slices, keeps masks, patient split
│   ├── prepare_all.py        ✅ finds the 3 raw datasets and prepares them for training
│   ├── few_shot.py           ✅ few-shot subsets of a training split (train_fraction), by patient or lesion
│   └── splits/               frozen train/val/test splits (CSV)
├── models/
│   ├── vit_backbone.py       ✅ frozen timm ViT-B/16
│   ├── base.py               ✅ MultiTaskModel: forward(x, task_id)
│   ├── multi_task_head.py    ✅ one LayerNorm + Linear head per task
│   ├── linear_probe.py       ✅ baseline 2
│   ├── visual_prompt.py      ✅ VPT-Deep (proposed) · ✅ VPT-Shallow
│   ├── full_finetune.py      ✅ baseline 1 (backbone lr 1e-5, heads 1e-3)
│   └── adapter_layers.py     ✅ baseline 3 (AdaptFormer, one adapter set per task)
├── training/
│   ├── train.py              ✅ single entry point: python -m training.train --config ...
│   ├── engine.py             ✅ AdamW + cosine, AMP, round-robin multi-task batches, checkpoints
│   ├── config.py · tracker.py  ✅ YAML configs with overrides · JSONL + W&B logging
│   └── train_baseline.py · train_prompt.py · train_adapter.py   ✅ method-specific entry points
├── evaluation/
│   ├── metrics.py            ✅ accuracy, balanced acc., macro-F1, AUC, params, time, GPU memory
│   ├── interpretability.py   ✅ attention rollout, Grad-CAM, tumour-mask overlap score
│   ├── reliability.py        ✅ image router, temperature scaling, conformal lists of diagnoses
│   ├── error_analysis.py     ✅ confusion matrices, per-class scores, most confident mistakes
│   └── prompt_analysis.py    ✅ prompt norms per block, task similarity, [CLS] attention on prompts
├── app/
│   ├── video.py              ✅ video or camera → one steady answer
│   ├── links.py              ✅ open an image or a video from a web link
│   ├── scan.py               ✅ MRI slice by slice, hidden sequences, left/right difference
│   ├── predictor.py          ✅ one image → exam, possible diagnoses, heatmap, or a refusal
│   └── demo.py               ✅ the web page (Gradio)
├── experiments/
│   ├── reliability.py        ✅ routing, refusal, calibration and coverage of a trained run
│   ├── h2_multitask_vs_single.py  ✅ multi-task vs single-task table (H2)
│   ├── missing_sequences.py  ✅ incomplete MRI exams: with or without hidden sequences in training
│   ├── similar_cases.py      ✅ similar confirmed cases: build the search, measure it
│   ├── backbones.py          ✅ DINOv3 and BiomedCLIP against the default encoder
│   ├── scanner_shift.py      ✅ AUC and refusals when the image quality drops
│   ├── xai_brats.py          ✅ BraTS heatmaps + tumour-overlap score (H3)
│   ├── multitask_sampling.py ✅ multi-task balancing ablation: equal vs sqrt vs proportional
│   ├── error_analysis.py     ✅ python -m experiments.error_analysis runs/<run_name>
│   ├── run_ablations.py      ✅ runs one study or all of them, can be shared between machines
│   └── compare_methods.py    ✅ H1 table (4 methods × 3 tasks), ablation tables, both figures
├── notebooks/                00 Kaggle quickstart ✅ · 01 data exploration · 02 baselines · 03 prompt analysis ✅ · 04 final runs ✅
├── tests/                    pytest suite, runs offline on CPU in CI
└── docs/                     subject PDF, dataset guide, contribution guide, figures
```

✅ ready to use · 🔲 to build — each stub explains what to implement and the pitfalls to avoid.

## Roadmap

The six-week plan from the subject:

```mermaid
flowchart LR
    W1["<b>Week 1</b><br/>State of the art<br/>+ dataset setup"] --> W2["<b>Week 2</b><br/>ViT baseline<br/>+ metrics"]
    W2 --> W3["<b>Week 3</b><br/>Visual prompts<br/>full architecture"]
    W3 --> W4["<b>Week 4</b><br/>Multi-task<br/>training"]
    W4 --> W5["<b>Week 5</b><br/>Comparative<br/>experiments"]
    W5 --> W6["<b>Week 6</b><br/>Interpretability<br/>+ report + demo"]
```

- [x] Shared code base: configs, training loop, metrics, VPT-Deep, HAM10000 pipeline, CI
- [x] ChestX-ray14 and BraTS2020 loaders (patient-level splits)
- [x] VPT-Shallow (prompts at the input only)
- [x] Baselines: full fine-tuning, adapters
- [x] Multi-task training loop (task sampling, loss weights, shared prompts)
- [ ] Ablation runs (number of prompts, few-shot 1% / 10% / 100%, multi-task balancing)
- [x] Interpretability tools: attention rollout, Grad-CAM, tumour-mask overlap score
- [x] Reliability layer: automatic exam detection, refusal, calibration, lists of possible diagnoses
- [x] Demo (upload an image → prediction + heatmap, or a refusal)
- [ ] Final runs on Kaggle, results table and report

## Reproduce the experiments

Each question has its configs and its analysis script. Final numbers use seeds 42, 43 and 44
(`--set seed=43 run_name=...`).

| Question | Train | Analyse |
|---|---|---|
| **H1** methods | `python -m experiments.run_ablations --study h1` (`configs/{linear_probe,adapter,full_finetune}_multitask.yaml`; VPT-Deep = `configs/h2_multitask.yaml`) | `python -m experiments.compare_methods --runs runs` |
| BraTS ablations (prompt count, shallow vs deep, few-shot) | `python -m experiments.run_ablations --study ablation` (`configs/abl_*_brats2020.yaml`) | `python -m experiments.compare_methods --runs runs` |
| **H2** multi-task vs. single-task | `configs/h2_multitask.yaml`, `configs/h2_single_<task>.yaml` | `python -m experiments.h2_multitask_vs_single --runs runs` |
| **H3** interpretability | `configs/full_finetune_brats2020.yaml` and a VPT-Deep run on BraTS2020 | `python -m experiments.xai_brats --runs <run> <run> --data-root <slices>` |
| Newer foundation models | `python -m experiments.run_ablations --study backbones` | `python -m experiments.backbones --runs runs` |
| Missing MRI sequences | `python -m experiments.run_ablations --study sequences` | `python -m experiments.missing_sequences --runs runs` |
| Can it be trusted? | an `h2_multi` run | `python -m experiments.reliability --run runs/h2_multi_s42` |
| Where does a model fail? | any run | `python -m experiments.error_analysis runs/<run_name>` |

**All of it at once, on Kaggle:** [`notebooks/04_final_runs.ipynb`](notebooks/04_final_runs.ipynb) prepares the
data and trains the 75 runs, shared between 4 accounts. The same from a terminal:

```bash
python -m data.prepare_all --inputs <folder with the 3 raw datasets> --out data/processed
python -m experiments.run_ablations --study all --shard 1/4 --max-hours 11 --data-root $(cat data/processed/data_roots.txt)
```

The exact training command is at the top of each config file.

## Results

*Scores to be filled with real runs* (mean ± std over 3 seeds, test split). Trainable parameters are
counted on the 3-task models, heads included.

<p align="center">
  <img src="docs/assets/parameters.svg" alt="Trainable parameters per method on a log scale: full fine-tuning 85.8M, adapters 3.59M, VPT-Deep 0.30M, VPT-Shallow 0.05M, linear probing 0.02M" width="85%">
</p>

Trained with `python -m experiments.run_ablations --study h1` (and `--study ablation` for the BraTS
ablations: prompt count, shallow vs deep, few-shot 1% / 10% / 100%); the score table is written by
`python -m experiments.compare_methods --runs runs`. The VPT-Deep row is H2's multi-task run
(`h2_multi_s<seed>`, 5 shared + 5 own prompts), not a separate H1 run. Full fine-tuning gets fewer
updates than the other methods because it costs much more per step (10 epochs at batch 32 instead of
30): in the ablations, 1,000 updates against 3,000.

| Method | Trainable params | ChestX-ray14<br/>mean AUC | BraTS2020<br/>macro-F1 | HAM10000<br/>macro-F1 | Train time | Peak GPU mem |
|---|---|---|---|---|---|---|
| Full fine-tuning | 85.8M (100%) | — | — | — | — | — |
| Adapters (AdaptFormer) | 3.59M (4.02%) | — | — | — | — | — |
| **VPT-Deep (ours)** | **0.30M (0.35%)** | — | — | — | — | — |
| VPT-Shallow | 0.05M (0.05%) | — | — | — | — | — |
| Linear probing | 0.02M (0.03%) | — | — | — | — | — |

## References

1. Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021 — [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
2. Jia et al., *Visual Prompt Tuning*, ECCV 2022 — [arXiv:2203.12119](https://arxiv.org/abs/2203.12119) · [code](https://github.com/KMnP/vpt)
3. Chen et al., *AdaptFormer: Adapting Vision Transformers for Scalable Visual Recognition*, NeurIPS 2022 — [arXiv:2205.13535](https://arxiv.org/abs/2205.13535)
4. Zhou et al., *Learning to Prompt for Vision-Language Models* (CoOp), IJCV 2022 — [arXiv:2109.01134](https://arxiv.org/abs/2109.01134)
5. Wang et al., *MedCLIP: Contrastive Learning from Unpaired Medical Images and Text*, EMNLP 2022 — [code](https://github.com/RyanWangZf/MedCLIP)
6. Kirillov et al., *Segment Anything*, ICCV 2023 — [arXiv:2304.02643](https://arxiv.org/abs/2304.02643)
7. Abnar & Zuidema, *Quantifying Attention Flow in Transformers*, ACL 2020 — [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
8. Selvaraju et al., *Grad-CAM*, ICCV 2017 — [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) · [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)
9. Wang et al., *ChestX-ray8*, CVPR 2017 — [arXiv:1705.02315](https://arxiv.org/abs/1705.02315) · Menze et al., *BRATS*, IEEE TMI 2015 · Tschandl et al., *HAM10000*, Scientific Data 2018 — [arXiv:1803.10417](https://arxiv.org/abs/1803.10417)
10. Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*, NeurIPS 2018 — [arXiv:1807.03888](https://arxiv.org/abs/1807.03888)
11. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017 — [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
12. Sadinle et al., *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*, JASA 2019 — [arXiv:1609.00451](https://arxiv.org/abs/1609.00451)

Tools: [timm](https://github.com/huggingface/pytorch-image-models) · [PyTorch](https://pytorch.org) · [Weights & Biases](https://wandb.ai) · [nibabel](https://nipy.org/nibabel)

## Team

<table>
  <tr>
    <td align="center"><a href="https://github.com/omarzairi"><img src="https://github.com/omarzairi.png?size=120" width="90" alt="Omar Zairi"><br><sub><b>Omar Zairi</b></sub></a></td>
    <td align="center"><a href="https://github.com/emnathouabtia"><img src="https://github.com/emnathouabtia.png?size=120" width="90" alt="Emna Thouabtia"><br><sub><b>Emna Thouabtia</b></sub></a></td>
    <td align="center"><a href="https://github.com/arijchabbouh"><img src="https://github.com/arijchabbouh.png?size=120" width="90" alt="Arij Chabbouh"><br><sub><b>Arij Chabbouh</b></sub></a></td>
    <td align="center"><a href="https://github.com/nourbribech"><img src="https://github.com/nourbribech.png?size=120" width="90" alt="Nour Bribech"><br><sub><b>Nour Bribech</b></sub></a></td>
  </tr>
</table>

Want to contribute? Read **[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)**.

## License

Code: [MIT](LICENSE). The datasets are **not** part of this repository and keep their own terms
(HAM10000: CC BY-NC 4.0; ChestX-ray14: NIH terms with attribution; BraTS2020: research use with
citation) — see [docs/DATASETS.md](docs/DATASETS.md). This is a research/teaching project, **not a
medical device**: do not use it for clinical decisions.
