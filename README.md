# DPSGD Subgroup Disparity

Reproduction and analysis of disparate impact in Differentially-Private Stochastic Gradient Descent (DPSGD), following Esipova et al. (ICLR 2023). Site: <https://kacp3rrr.github.io/dpsgd-subgroup-disparity/>

## Setup

**Requirements:**

- [uv](https://docs.astral.sh/uv/). It manages Python 3.12 and every package for you.
- [Quarto](https://quarto.org/docs/get-started/) ≥ 1.5, only needed to build the site.

```bash
# 1. Install uv (skip if already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh        # Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Create .venv with Python 3.12 + all dependencies, including Jupyter and pytest (pinned in uv.lock)
uv sync

# 3. Check it worked
uv run python -c "import torch, opacus; print(torch.__version__, torch.cuda.is_available())"
uv run pytest             # 9 tests, a few seconds
```

On Linux and Windows, PyTorch installs with CUDA 12.8. This version is required for RTX 50-series GPUs, and it also runs on CPU-only machines. On macOS it installs from PyPI.

If you open the notebooks in an editor (e.g. VS Code) rather than `uv run jupyter lab`, select `.venv/bin/python` as the kernel. Other interpreters lack `ipykernel` and the package.

**Data** is downloaded into `data/` (gitignored) the first time a dataset is loaded. Viewing or building the site doesn't need it.

| Dataset | Source | Size |
|---|---|---|
| MNIST | torchvision | ~65 MB |
| UCI Adult | archive.ics.uci.edu | ~6 MB |
| Folktables (ACS 2018, California) | census.gov via `folktables`, SHA-256 checked | ~255 MB |

## Usage

```bash
uv run jupyter lab        # work on notebooks in notebooks/
uv run pytest             # run tests
uv run python scripts/sweep.py --dataset adult   # (re)train 3 methods x 5 seeds into results/adult/ (~15 min CPU; MNIST: use a GPU)
quarto preview            # live-preview the site
quarto render             # build the site into _site/
```

**How results flow:**

- **Training.** Every run is saved as JSON under `results/`. `scripts/sweep.py` and the notebooks reuse a saved run when its config matches and train only what is missing. A non-preset learning rate is stored as its own variant (e.g. `lr0.1/`, `n5000_lr0.2/`), so it never overwrites a preset run. Run `uv run python scripts/sweep.py --help` for all options.
- **Mechanism page.** Its training logs and ablations are cached in `results/mechanism/`. They are defined in `notebooks/03_mechanism.ipynb`, not in the package. Regenerating the ablations needs a CUDA GPU.
- **Rendering.** The site renders from the outputs saved in each notebook (`execute: enabled: false` in `_quarto.yml`), so `quarto render` needs neither Python nor a GPU. After changing results, re-run the notebook and save it to update its page.
- **Publishing.** Pushing to `main` publishes the site to GitHub Pages via `.github/workflows/publish.yml`.

**Retraining every run on the site** (a GPU is recommended for MNIST and Folktables):

```bash
uv run python scripts/sweep.py --dataset mnist              # or: adult
uv run python scripts/sweep.py --dataset folktables_sex     # natural sex ratio; add --balance for balanced
uv run python scripts/sweep.py --dataset folktables_sex --n-train 5000 10000 25000 50000 100000   # size sweep
uv run python scripts/sweep.py --dataset folktables_race
uv run python scripts/sweep.py --dataset folktables_sex --n-train 25000 --methods dpsgd global_adapt --target-epsilon 0.5 1 2 8   # ε sweep
# matched learning rate (for Folktables, add the same --n-train / --balance options)
uv run python scripts/sweep.py --dataset mnist --methods nonprivate dpsgd --lr 0.1
uv run python scripts/sweep.py --dataset adult --methods nonprivate dpsgd --lr 0.2
uv run python scripts/sweep.py --dataset folktables_sex --methods nonprivate dpsgd --lr 0.2
```

## Layout

```
dpsgd-subgroup-disparity/
├── index.qmd                  # site: Home
├── conclusions.qmd            # site: Conclusions (findings, limitations, reproducibility, references)
├── about.qmd                  # still rendered, but not linked from the navbar
├── _quarto.yml                # site config: render list, navbar, execution off
├── notebooks/                 # one notebook per site page; they call the package
│   ├── 01_mnist_class_imbalance.ipynb
│   ├── 02_adult_subgroup_disparity.ipynb
│   ├── 03_mechanism.ipynb     # clipping, alignment and ablation measured inside training
│   └── 05_folktables.ipynb
├── src/dpdisparity/           # importable package
│   ├── config.py              # paper hyperparameters (Esipova et al., App. B), published numbers, paths
│   ├── models.py              # paper architectures (MNIST CNN, tabular MLP)
│   ├── train.py               # one training loop: non-private, DP-SGD, Global-Adapt (Opacus)
│   ├── global_adapt.py        # DPSGD-Global-Adapt optimizer
│   ├── runner.py              # load or train runs; result paths
│   ├── analysis.py            # seed aggregation, privacy costs and gaps
│   ├── metrics.py  plots.py   # per-group metrics; site figures
│   └── data/                  # MNIST, Adult and Folktables loaders
├── scripts/sweep.py           # CLI for multi-seed runs
├── results/
│   ├── legacy/                # frozen outputs from the initial runs (shown by default on MNIST/Adult)
│   ├── mnist/  adult/         # reruns from this repo; lr0.1/ and lr0.2/ hold the matched-learning-rate runs
│   ├── folktables/            # {sex,race}/[balanced|n<N>|n25000_eps<E>|..._lr0.2]/
│   └── mechanism/             # in-training logs and ablations for the Mechanism page
├── figures/                   # static figures (Esipova et al., Fig. 2)
├── theme/                     # site styles (light / dark)
├── tests/                     # pytest checks
└── data/                      # raw dataset downloads (gitignored)
```
