# Datasets

The project uses three public medical imaging datasets, one per task. **No image is ever committed to
this repository**: the files are far too large for git (ChestX-ray14 alone is about 45 GB) and each
dataset has its own terms of use. You either attach them to a Kaggle notebook (recommended) or
download them with the script in `data/download_datasets.py`.

| | ChestX-ray14 | BraTS2020 | HAM10000 |
|---|---|---|---|
| **Task id / name** | `0` · `chestxray14` | `1` · `brats2020` | `2` · `ham10000` |
| **Modality** | Frontal chest X-ray | Brain MRI (T1, T1ce, T2, FLAIR) | Dermoscopy photograph |
| **Our task** | 14 pathologies, **multi-label** | 4-class slice classification | 7-class classification |
| **Size** | 112,120 images · 30,805 patients · ~45 GB | 369 training patients (3D NIfTI) | 10,015 images · 7,470 lesions |
| **Kaggle slug** | `nih-chest-xrays/data` (5% sample: `nih-chest-xrays/sample`) | `awsaf49/brats20-dataset-training-validation` | `kmader/skin-cancer-mnist-ham10000` |
| **Official source** | [NIH Clinical Center](https://nihcc.app.box.com/v/ChestXray-NIHCC) | [UPenn CBICA — BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/data.html) | [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) |
| **Terms** | No restrictions on use; attribution required (cite Wang et al. 2017, link the NIH site) | Research use; cite the BraTS papers listed on the data page | CC BY-NC 4.0 (non-commercial, attribution) |
| **Split by** | patient (`Patient ID`) | patient | lesion (`lesion_id`) |
| **Main metric** | mean AUC over the 14 labels | macro-F1, balanced accuracy | macro-F1, balanced accuracy |
| **Loader** | `data/chestxray_loader.py` ✅ | `data/brats_loader.py` ✅ | `data/ham10000_loader.py` ✅ |

✅ implemented · 🔲 to build (the stub's docstring says exactly what to do)

---

## Option A — Kaggle notebooks (recommended, no download)

1. Create a Kaggle account and **verify your phone number** (required for GPU and internet).
2. Open [`notebooks/00_kaggle_quickstart.ipynb`](../notebooks/00_kaggle_quickstart.ipynb) with the
   "Open in Kaggle" badge in the README, or create a new notebook.
3. In the right panel: **Add Input** → search the slug → add it. Datasets appear under
   `/kaggle/input/<dataset-name>/`.
4. **Settings** → Accelerator **GPU (P100 or T4×2)**, Internet **on**.
5. Point the config at the input folder with an override:

```bash
python -m training.train --config configs/ham10000_linear_probe.yaml \
    --set data_root.ham10000=/kaggle/input/skin-cancer-mnist-ham10000
```

Kaggle gives every account about 30 GPU-hours per week and stops sessions after 12 hours: save
checkpoints (the training loop already does) and start on subsets.

## Option B — local download (Kaggle API)

1. On kaggle.com → **Settings → API → Create New Token**. This downloads `kaggle.json`.
2. Put it in `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`).
   **Never commit it** (it is in `.gitignore`).
3. Download:

```bash
python -m data.download_datasets --dataset ham10000            # ~10k skin images
python -m data.download_datasets --dataset chestxray14 --sample # 5% sample (~5.6k X-rays) to start
python -m data.download_datasets --dataset brats2020
python -m data.download_datasets --dataset all --dry-run        # print the commands only
```

Files land in `data/raw/<dataset>/` (git-ignored).

---

## Per-dataset notes

### ChestX-ray14 (NIH)

- **Labels** (multi-label, an image can have several, or none = "No Finding"):
  Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax,
  Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia.
  The target is a 14-dim float vector; loss is `BCEWithLogitsLoss`.
- **Split by patient.** The dataset ships `train_val_list.txt` and `test_list.txt`, which are
  already patient-disjoint: use them, then split `train_val` by `Patient ID` for validation.
- Images are 1024 × 1024 grayscale: convert to RGB (3 identical channels) and resize to 224 once,
  then save the resized copies (`data/processed/`) — every later run gets much faster.
- Start with the Kaggle 5% sample, then a 20–30k image subset; full fine-tuning on all 112k images
  is out of reach of the free GPU quota.
- **The split is frozen** in `data/splits/chestxray14_split.csv` (seed 42): whole patients drawn at random
  up to 25,000 images, then the official test list and a 10% patient-level validation split. 17,760 train /
  1,864 val / 5,369 test images (5,608 / 624 / 637 patients), no patient in two splits. Same result as
  `python -m data.chestxray_loader --root <full dataset> --max-images 25000`.
- Rare labels are very rare in it: Hernia has 36 / 2 / 30 positive images and Pneumonia 187 / 12 / 99, so
  their validation AUC is noisy. Read the per-label test AUC, not only the mean.

### BraTS2020 (brain tumours)

- The data is **3D segmentation** (one NIfTI file per modality + a mask per patient). We turn it into
  **2D axial slice classification**:
  - input: stack FLAIR / T1ce / T2 of one slice as the 3 channels;
  - label: the most severe tumour region present in that slice's mask —
    `3` enhancing tumour (mask label 4) if any, else `1` necrotic / non-enhancing core (mask label 1),
    else `2` edema (mask label 2), else `0` no tumour.
  - Why this rule: it follows the nested regions BraTS evaluates (whole tumour ⊃ tumour core ⊃
    enhancing tumour), and enhancement is visible in the T1ce channel. Labelling by the region with
    the most pixels turned most tumour slices into "edema" (edema covers the largest area), whatever
    core or enhancing tumour they showed. Report macro-F1 next to accuracy: classes can still be imbalanced.
- **Keep the masks**: they make the interpretability score possible (how much of the attention map
  falls inside the tumour).
- Drop the top and bottom slices with no brain, and balance tumour vs. no-tumour slices.
- Split by patient, never by slice. Read volumes with `nibabel`.
- **Preprocess once** (the loader trains from 2D slices, not from NIfTI). `/kaggle/input` is
  read-only, so write the slices to a writable folder and point the config at it:

```bash
python -m data.brats_loader --root /kaggle/input/brats20-dataset-training-validation \
    --out /kaggle/working/brats2020          # images/, masks/, index.csv + data/splits/brats2020_split.csv
python -m training.train --config configs/h2_single_brats2020.yaml \
    --set data_root.brats2020=/kaggle/working/brats2020
```

- Each modality is z-scored per volume on brain voxels (nonzero in FLAIR, T1ce or T2), clipped to
  [-5, 5], the brain rescaled to [1, 255]; the background stays 0. `index.csv` keeps the pixel count of
  each tumour region per slice, so a new class definition only changes `label_from_counts`, with no
  reprocessing.
- Kaggle copy: the validation folders have no mask and are skipped; BraTS20_Training_355's mask is
  named `W39_1998.09.19_Segm.nii` and is picked up; patients with missing files are skipped with a warning.

### HAM10000 (skin lesions)

- **Classes** (`dx` column): `akiec` actinic keratoses · `bcc` basal cell carcinoma ·
  `bkl` benign keratosis · `df` dermatofibroma · `mel` melanoma · `nv` melanocytic nevi ·
  `vasc` vascular lesions.
- **Heavily imbalanced**: `nv` is ~67% of the images. A model that always says "nevus" gets 67%
  accuracy, so always report **macro-F1 and balanced accuracy**. The loader computes class weights
  from the training split.
- Several images show the same lesion: **split by `lesion_id`** (the loader does this).
- The Kaggle copy contains the images twice (`HAM10000_images_part_*` and `ham10000_images_part_*`);
  the loader reads rows from the metadata CSV, so duplicates are harmless.
- **The split is frozen** in `data/splits/ham10000_split.csv` (seed 42, by lesion, 70/15/15:
  6,959 train / 1,529 val / 1,527 test images, no lesion in two splits). Training uses it
  automatically, whatever `seed` the run has, so every method and seed is tested on the same images.
  It was made from `HAM10000_metadata.csv` alone (the images are not needed):
  `python -m data.ham10000_loader --root <folder with HAM10000_metadata.csv>`.

---

## Shared rules

- Every dataset returns `(image: FloatTensor[3, 224, 224], label, task_id)`.
- Normalise with the backbone's own mean/std (`timm.data.resolve_model_data_config`), which the
  training script does for you.
- Splits are saved as CSV files in `data/splits/` and committed, with the seed used.

## Citations

- Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks*, CVPR 2017.
- Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)*, IEEE TMI 2015;
  Bakas et al., *Advancing The Cancer Genome Atlas glioma MRI collections*, Scientific Data 2017;
  Bakas et al., *Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation*, arXiv 2018.
- Tschandl et al., *The HAM10000 dataset*, Scientific Data 2018.
