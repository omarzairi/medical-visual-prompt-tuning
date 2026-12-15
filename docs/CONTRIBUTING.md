# Contributing

How we work together on this repo. Short version: **branch → small commits → pull request →
green CI + one review → merge.**

## 1. Set up once

```bash
git clone https://github.com/omarzairi/medical-visual-prompt-tuning.git
cd medical-visual-prompt-tuning
python -m venv .venv            # Python 3.10+
# Windows: .venv\Scripts\activate   ·   macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
python -m pytest -q             # everything should pass before you start
```

Heavy training runs happen on Kaggle (see [DATASETS.md](DATASETS.md)); your laptop only needs to run
the tests.

## 2. Branches

`main` is protected: nobody pushes to it directly. Create a branch per piece of work:

```
<type>/<area>-<short-description>
feat/data-chestxray-loader
feat/models-adapters
fix/training-amp-cpu
docs/readme-results
```

## 3. Commits

Small, one concern per commit, [Conventional Commits](https://www.conventionalcommits.org/) style:

```
<type>(<scope>): <imperative summary>

feat(data): add ChestX-ray14 loader with patient split
fix(metrics): skip absent classes in AUC
test(models): cover adapter parameter count
docs(readme): add linear-probe results
```

Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `ci`.

## 4. Pull requests

1. Push your branch and open a PR into `main`.
2. CI (`tests`) must be green: it runs `python -m pytest -q` on CPU.
3. **One teammate reviews and approves.** The reviewer runs the code if it touches training.
4. Merge with "Squash and merge" or "Rebase and merge"; delete the branch.

A good PR is small enough to review in 15 minutes and says *why* in its description.

## 5. The shared interfaces (do not break them)

Everything plugs together through three contracts. Tests enforce them.

| Piece | Contract |
|---|---|
| **Dataset** | `dataset[i] → (image: FloatTensor[3, 224, 224], label, task_id: int)`. `label` is a `LongTensor[]` (class index) for BraTS and HAM10000, a `FloatTensor[14]` (multi-hot) for ChestX-ray14. |
| **Model** | subclass `models.base.MultiTaskModel`, implement `features(x, task_id) → FloatTensor[B, D]`; `forward(x, task_id)` returns the task's logits. |
| **Run** | one YAML file in `configs/` (inherits `configs/base.yaml`), launched with `python -m training.train --config <file> [--set key=value ...]`. Results land in `runs/<run_name>/results.json`. |

Task ids are fixed: `0` ChestX-ray14 · `1` BraTS2020 · `2` HAM10000 (`data/common.py`).

### Adding a dataset loader

1. Implement the class in its stub file (`data/chestxray_loader.py`, `data/brats_loader.py`).
2. Register it in `data/__init__.py::build_dataset`.
3. Add a test with a tiny synthetic copy of the dataset layout (see `tests/conftest.py`), checking
   the item contract and that **no patient appears in two splits**.
4. Save the split as `data/splits/<dataset>_split.csv` and commit it.

### Adding an adaptation method

1. Implement it in its stub file (`models/full_finetune.py`, `models/adapter_layers.py`,
   `VPTShallow` in `models/visual_prompt.py`).
2. Register it in `models/__init__.py::build_model`.
3. Test the output shapes for the three tasks and **which parameters are trainable**
   (use `vit_tiny_patch16_224` with `pretrained=False` so tests stay fast and offline).
4. Add a config in `configs/`.

## 6. Experiments and results

- Every run writes `runs/<run_name>/results.json` (metrics, trainable parameters, time, GPU memory)
  and, with `wandb: true`, logs to the shared Weights & Biases project `medical-visual-prompt-tuning`.
- Fix the seed (`seed: 42` by default) and never change a committed split.
- Report macro-F1 / AUC, never accuracy alone (HAM10000 is ~67% one class).

## 7. Never commit

Datasets (`data/raw/`, `data/processed/`), checkpoints (`*.pt`), `runs/`, `wandb/`, `kaggle.json`,
`.env`, virtual environments, notebook outputs with patient images. `.gitignore` covers these — if
`git status` shows one of them, stop and ask.
