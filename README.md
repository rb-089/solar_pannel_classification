# Lightweight CNNs for Edge Solar Panel Inspection: experiment code

This project reproduces every experiment in the paper *Benchmarking Lightweight
Convolutional Neural Networks for Edge-Deployable Solar Panel Fault and Soiling
Detection*. One command does all of this:

1. Creates a stratified 70/15/15 train/validation/test split of the Kaggle *Solar Panel
   Images* dataset (six classes) and counts the images per class.
2. Fine-tunes **MobileNetV3-Small**, **SqueezeNet 1.1** and **ShuffleNetV2 x0.5** from
   ImageNet weights. Training uses AdamW (lr 3e-4, weight decay 1e-4), cosine annealing,
   batch size 32, at most 20 epochs, and stops early after 5 epochs without improvement.
3. Measures test accuracy, macro-F1, per-class precision/recall/F1 and confusion matrices.
4. Benchmarks each model on the **CPU at batch size 1**:
   - parameters and MACs (thop)
   - model file size in fp32 and after PyTorch **INT8 dynamic quantization**
   - latency (mean, median and p95 over 100 runs after 15 warm-up runs, repeated in 3
     alternating rounds) and throughput
   - **accuracy after quantization**
   - **peak memory**, measured in a fresh process
5. Writes ready-to-paste **LaTeX tables**, **figures**, and a `paper_numbers.md` sheet
   with every number the paper needs, including your CPU and the dataset counts.

---

## 1. What you need

- Windows 10/11, Linux or macOS.
- **Python 3.10, 3.11 or 3.12** (3.11 recommended). Check with `python --version`.
- About 3 GB of free disk space.
- An internet connection for the first run. It downloads PyTorch, the dataset, and the
  ImageNet weights (a few MB per model).
- A GPU is optional. Training runs on the CPU if there is no NVIDIA GPU. Benchmarks always
  run on the CPU, as described in the paper.

## 2. Install

Open a terminal in this folder (the one that contains `run_all.py`).

**Windows (Command Prompt):**

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision          # macOS
# Linux, CPU only:  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> If you have an NVIDIA GPU and want faster training, install the CUDA build of PyTorch
> instead. Pick your options on https://pytorch.org/get-started/locally/ and copy the
> command it shows. The CPU build works fine; training is just slower.

## 3. Download the dataset

**Option A, in the browser:**

1. Go to https://www.kaggle.com/datasets/pythonafroz/solar-panel-images. You need a free
   Kaggle account.
2. Click **Download**. You get a zip file.
3. Extract it into the `data` folder of this project, so the class folders end up
   somewhere inside `data/` (see `data/README.md`).

**Option B, Kaggle command line** (needs a Kaggle API token in
`~/.kaggle/kaggle.json`):

```bash
pip install kaggle
kaggle datasets download -d pythonafroz/solar-panel-images -p data --unzip
```

## 4. Check the setup

```bash
python check_setup.py --data data
```

This checks the packages, finds the dataset, prints your CPU, and downloads the three
ImageNet weight files. Fix anything marked `MISSING` or `FAILED` before continuing.

## 5. Quick smoke test (2–5 minutes)

```bash
python run_all.py --data data --smoke-test
```

This trains each model for one epoch on two batches and runs a very short benchmark. It
only proves the pipeline works end to end; **its numbers are meaningless**. Its output goes
to `outputs_smoke/`.

## 6. Full run

```bash
python run_all.py --data data
```

On Windows you can also double-click `run_all.bat`.

For trustworthy timing numbers:

- plug in the laptop charger and set the power mode to *Best performance*
- close the browser and other heavy programs
- do not use the computer while the "latency" lines are being printed

**How long it takes:** this depends on your machine. Training on a typical laptop CPU
takes roughly 5–30 minutes per model, and much less with a GPU. Benchmarking takes a few
minutes per model.

**Optional, but recommended for a stronger paper:** repeat training with three seeds and
report mean ± standard deviation:

```bash
python run_all.py --data data --seeds 42 43 44
```

The data split stays the same; only the training randomness changes.

## 7. What you get

Everything goes into `outputs/`:

| File | Contents |
|---|---|
| `paper_numbers.md` | **Start here.** Every number for the paper: hardware, dataset counts, accuracy, F1, size, MACs, latency, INT8 effect, memory, timing noise |
| `tables/paper_tables.tex` | LaTeX tables: dataset, classification, deployment, quantization, per-class F1 |
| `tables/summary.csv`, `tables/per_class.csv`, `tables/dataset_stats.csv` | The same data as spreadsheets |
| `figures/fig_results.pdf` / `.png` | The paper's Figure 2 (accuracy vs. F1, accuracy vs. latency, relative cost) |
| `figures/confusion_matrices.png` | Confusion matrix of each model |
| `figures/per_class_f1.png` | F1 per class and model (shows which class ShuffleNetV2 gets wrong) |
| `figures/training_curves.png` | Loss and validation accuracy per epoch |
| `metrics/*.json` | Raw results for each model and seed |
| `checkpoints/*.pt` | Trained weights |
| `hardware.json`, `config.json`, `splits.csv`, `run_log.txt` | What was run, on what, with which split |

If you change only the plotting code, rebuild the tables and figures without retraining:

```bash
python -m src.report --out outputs
```

## 8. Updating the paper

Your measured numbers **will differ** from the numbers in the current draft. Hardware,
library versions and training randomness all change them. The paper must report the numbers
from your own run, so replace every value with the ones in `outputs/paper_numbers.md`, and
copy the tables from `outputs/tables/paper_tables.tex`. Also check that the statements in
the text still hold. For example, "MobileNetV3-Small is the most accurate" or "SqueezeNet is
the slowest" might not be true in your run.

## 9. Other commands

```bash
# classify one image with a trained model
python predict.py --image some_panel.jpg
python predict.py --image some_panel.jpg --model shufflenet_v2_x0_5 --int8

# benchmark again without retraining (reuses outputs/checkpoints)
python run_all.py --data data --skip-train

# only some models, or fixed CPU threads for timing
python run_all.py --data data --models mobilenet_v3_small shufflenet_v2_x0_5
python run_all.py --data data --threads 4
```

All options: `python run_all.py --help`.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `py` or `python` not found (Windows) | Install Python from python.org and tick **Add python.exe to PATH** |
| PowerShell refuses to run `activate` | Use Command Prompt instead, or run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| `Could not load ImageNet weights` | The first run needs internet. The weights are then cached (Windows: `%USERPROFILE%\.cache\torch`) |
| `No class folders with images were found` | The zip was not extracted into `data/`; see `data/README.md` |
| `splits.csv was made from a different dataset folder` | You moved the dataset. Delete `outputs/splits.csv` and `outputs/splits_meta.json`, or use `--out outputs2` |
| Out of memory during training | `--batch-size 16` (mention the change in the paper) |
| Training is very slow | Use a GPU, or train on Google Colab and copy `outputs/checkpoints` back, then run `--skip-train` **on your PC** so the timing reflects your CPU |
| Memory probe warning | The other results are still valid; run again with `--skip-train` or report memory as not measured |
| `NoQEngine` or quantization error on ARM (Raspberry Pi, Apple silicon) | Already handled by choosing `qnnpack`; update PyTorch if it still appears |

## 11. Project layout

```
run_all.py          full pipeline (entry point)
check_setup.py      environment and dataset check
predict.py          classify a single image
src/config.py       all hyperparameters (match the paper)
src/data.py         dataset discovery, stratified split, class counts
src/torch_data.py   PyTorch dataset, augmentation, data loaders
src/models.py       the three networks with a six-way output layer
src/train.py        training loop with early stopping
src/evaluate.py     accuracy, macro-F1, per-class metrics, confusion matrix
src/benchmark.py    size, MACs, latency, INT8 quantization, memory probe launcher
src/memprobe.py     measures peak memory in a separate process
src/report.py       tables, figures, paper_numbers.md
```
