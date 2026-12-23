# CLAUDE.md

Acoustic side-channel attack (ASCA) research project: recognize keystrokes from keyboard sound. Purpose is defensive and educational; use only public datasets and self-recorded data.

**Current goal (Dec 21 2026): stage 1 of the new plan, reproduce Paper B's MOAT trained and tested on R-ASCA Clean only, 63 keys (Table III row 1: 87.57%).** R-ASCA Clean was recorded on a MacBook Pro 14" M3, the same keyboard as Chen's MacBook Pro 14" M3 Pro. Next stages, not started: record 10–15 typists on that laptop with the same protocol, measure the drop on unseen typists, then improve (normalization of loudness, augmentation that imitates typists, contrastive learning, k-means on embeddings). The four CoAtNet targets below are trained and evaluated on val; their test runs wait for the user. Out of scope: Swin, CNN, Paper A, LLM correction. The full earlier notes are kept in `draft/CLAUDE_history.md`; they are history, not instructions.

## Stage 1: MOAT on R-ASCA Clean (decided Dec 21 2026)

* Target: Table III row 1, MOAT trained on Clean, tested on Clean, full keyboard: test top-1 **87.57%** (148 of 169 clips). The paper's "top-5 98.22%" is really top-4 (their `train_model.py` logs `test_acc5 = res[4]`, the top-4 value); the true top-5 is **98.82%** (167 of 169, their notebook's `test_acc10_custom_mac`). The 36-key row (70.00%) is a different MOAT (`bigger`, no window, CosineAnnealingLR) and is not a target now.
* Their run (`notebooks/evaluation.ipynb`, `custom_mac_all` table): `moat_bigger_window_adam_chained_lr_0.0001_wd_0.05_...`, dataset `custom_mac` (= our `rasca_clean`), special keys on (= `all63`). It is the best of 13 configurations in that table, picked on test, so the number is optimistic. In the same table their CoAtNet-4 (`bigger2`, chained) gets 86.39% and CoAtNet-3 77.51%.
* Model (`configs/train_moat3_window.yaml`, `src/keystroke/models/moat.py`): their `bigger_window`: embed_dim 256, depths [3, 5, 9, 3], channels [256, 512, 768, 1024], head size 32 (`num_heads: 32`), window 16, attn_drop and drop 0.3, Kaiming init. 117,240,055 parameters with 63 classes. Our module names match theirs and a test checks that their `state_dict` gives the same outputs in ours (needs `timm`, else skipped). Kept from their code: the 4 x 4 and 2 x 2 attention maps are zero-padded to the 16 x 16 window without a mask; `attn_drop` is never applied.
* Training: as CoAtNet-4 (Adam, L2 0.05, lr 1e-4, chained scheduler, patience 51, max 1500 epochs, seed 42). Batch size 32 by their rule (580 train clips). `last.pt` ~1.4 GB.
* Made identical to theirs on Dec 23 2026 (after an independent review): the attention bias tables use timm 0.6.13's `trunc_normal_` (it draws differently from torch's), and the val loss used for early stopping is theirs (`train.val_loss: authors`: sum of per-batch mean losses / clips). With the same seed our initial weights equal theirs exactly (a test checks it). What cannot be made identical: they set the seed after building the model and the augmentation, so their initial weights and stretch rates are not reproducible; class order (ours `labels.yaml`, theirs sorted folder names) only permutes the head's random rows.

```bash
python scripts/train.py --config configs/train_moat3_window.yaml --auto-resume \
  --set run.name=repro_moat3_window_rasca_clean_all63 data.subset=rasca_clean data.class_set=all63
```

## Reference paper

**Paper B (R-ASCA):** Przybytniowska, Żychowski and Mańdziuk, "Deep Learning for Acoustic Side-Channel Attacks on Keyboards. Sterile vs. Noisy Environments", IJCNN 2026 (`docs/ASCA_IJCNN2026.pdf`). Code and data: `github.com/przybytniowskaj/KeystrokeDetection` (MIT license), pinned at commit `1ef4724` (`source` in `configs/data.yaml`).

## The four targets

| # | Result in Paper B | Model | Train on (`data.subset` × `data.class_set`) | Evaluated on | Target (test top-1) |
|---|---|---|---|---|---|
| 1 | SOTA on Practical (text, Sec. IV-A) | CoAtNet-3 | `public` × `alnum36` | test of `practical` | 95.23% (their notebook: 95.00) |
| 2 | Table I, alphanumeric | CoAtNet-3 | `public` × `alnum36` (same model as 1) | test of `public` | 92.21% |
| 3 | Table I, full keyboard | CoAtNet-3 | `public` × `all63` | test of `public` | 90.94% |
| 4 | Table II, full R-ASCA | CoAtNet-4 (their `bigger2`, "chained" scheduler) | `rasca_all` × `all63` | test of `rasca_all`, per environment | 84.72% overall, 95.27% Clean |

* `public` = Practical (Harrison Phone + Zoom) + MKA + Noiseless. `rasca_all` = the four R-ASCA environments.
* 95.23% is not in their notebook; the closest saved number is their `public` × `alnum36` model on Practical (95.00%; `all63` gives 93.33%). So results 1 and 2 come from one training run.
* Their notebook also has CoAtNet-3 on `rasca_all` × `all63`: 84.45% overall, 96.45% Clean (not in the paper; Table II reports MOAT Large and CoAtNet-4 only), trained with the "chained" scheduler. Our run `20261128-170045_repro_rasca_all_all63` is that model but with `CosineAnnealingLR`, which may explain part of the gap (81.80% val). It is not one of the four targets.
* Result 4 in their notebook (`notebooks/evaluation.ipynb`, R-ASCA full keyboard): `coatnet_bigger2_adam_chained_lr_0.0001_...`, 84.72% overall, 95.27% Clean, 87.77% Dishwasher.

### Status (Nov 29 2026)

| Run | Config | Task | Status | Val top-1 |
|---|---|---|---|---|
| `20261128-090946_coatnet3_repro` | `train_coatnet3.yaml` | `public` × `all63` (result 3) | completed | 90.93% |
| `20261128-170045_repro_rasca_all_all63` | `train_coatnet3.yaml` | `rasca_all` × `all63` (CoAtNet-3, notebook number above) | completed | 81.80% (Clean 96.7) |
| `20261203-092436_repro_public_alnum36` | `train_coatnet3.yaml` | `public` × `alnum36` (results 1 and 2) | completed | 88.79% (Practical 87.04) |
| `20261204-070632_repro_coatnet4_rasca_all_all63` | `train_coatnet4.yaml` | `rasca_all` × `all63` (result 4) | completed | 83.33% (Clean 95.12) |
| not run yet | `train_moat3_window.yaml` | `rasca_clean` × `all63` (stage 1, Table III row 1) | to train | |

**Order of work:** first all trainings (evaluated on val only). The test split is evaluated only after all four models are trained, once per final model (`scripts/test.py <run folder> --final`). Do not run tests before the user asks.

## What to run

Always pass the config and set `data.subset` and `data.class_set` explicitly (the configs' defaults differ). On Colab, put the same values in the settings cell of `notebooks/colab_train.ipynb` (`CONFIG`, `SETS`).

```bash
# Results 1 + 2: CoAtNet-3, public, 36 keys
python scripts/train.py --config configs/train_coatnet3.yaml --auto-resume \
  --set run.name=repro_public_alnum36 data.subset=public data.class_set=alnum36
# Result 3: ALREADY TRAINED (20261128-090946_coatnet3_repro). Do not run it again; for the record only:
# python scripts/train.py --config configs/train_coatnet3.yaml --set run.name=coatnet3_repro data.subset=public data.class_set=all63
# Result 4: CoAtNet-4 (their bigger2, chained scheduler), R-ASCA, 63 keys
python scripts/train.py --config configs/train_coatnet4.yaml --auto-resume \
  --set run.name=repro_coatnet4_rasca_all_all63 data.subset=rasca_all data.class_set=all63
```

Batch sizes come from the authors' rule (`batch_size: auto`): 128 for all three tasks (train clips: `public` × `alnum36` 2,258; `public` × `all63` 2,755, fixed to 128 by `batch_size_saved`; `rasca_all` × `all63` 2,358).

## Our code, not theirs (decided Nov 29 2026)

* We train with **our own code** (`src/keystroke/`), not the authors' scripts. It already reproduces their pipeline: same CoAtNet layers and module names (`authors_layout: true` gives outputs identical to their model with the same weights), same spectrograms, normalization, augmentation, optimizer, scheduler and stopping rules. Using their code would give the same results and lose our Colab resume, dashboards and final-test guard.
* **No retraining is needed** for the two completed runs: they already used these settings.
* **No published weights exist** for Paper B (no checkpoints in their repo, no link in the paper or README). Every model is trained by us.
* Their code is MIT-licensed. Files that follow it are listed in `THIRD_PARTY_NOTICES.md` with their license text; keep that file when copying or publishing those files, and cite the paper.

## Reproduction settings (the authors' code wins over their paper text)

Decided Nov 25 2026: where Paper B's text and code disagree, the code wins, including their attention layout bug.

* **CoAtNet-3** (`configs/train_coatnet3.yaml`): their `bigger` config, 76.4M parameters: blocks [6, 8, 10, 2] (s1–s4), channels [64, 192, 384, 512, 1024] (s0–s4), head size 32, dropout 0.3, `authors_layout: true` (their reshapes that mix positions and channels; outputs identical to their model with their weights), Kaiming init. The paper's "[2,4,12,2] blocks" is not what their code builds.
* **CoAtNet-4** (`configs/train_coatnet4.yaml`): their `coatnet_bigger2`, found Nov 29 2026 in their `notebooks/tested_architectures.ipynb` (it is not in their `configs/config.yaml`): blocks [5, 7, 9, 3] (s1–s4; their list [3, 5, 7, 9, 3] starts with the stem), channels [192, 256, 512, 768, 1024] (s0–s4). It has exactly 133,573,596 parameters with 36 classes in their summary and in ours (the paper's 133.6M; a test checks it). Same head size, dropout, layout and init as CoAtNet-3. `last.pt` is ~1.6 GB.
* **Training** (both): Adam with L2 0.05 on all parameters (their run script; the paper says AdamW), lr 1e-4, cross-entropy, no AMP, best epoch by val top-1, stop when val loss or val top-1 has not improved for 51 epochs, max 1500 epochs, seed 42.
* **Scheduler, as in each of their saved runs** (stepped once per epoch): CoAtNet-3 on `public` (results 1–3): `CosineAnnealingLR` T_max 20, eta_min 1e-7 (`scheduler: cosine`). CoAtNet-4 on `rasca_all` (result 4): their "chained" scheduler (`scheduler: chained`): `ChainedScheduler` of `CosineAnnealingWarmRestarts(T_0=20, T_mult=1, eta_min=0)` and `PolynomialLR(total_iters=1500, power=0.7)`, the same torch classes in the same order as their `train_model.py` (a test checks the learning rates against theirs, including after a resume). The paper only says "CosineAnnealingWarmRestarts".
* **Features** (`configs/features_rasca.yaml`, `features/authors.py`): whole clip (no window, no resampling: Noiseless 44.1 kHz is treated as 22 kHz, as in their code), waveform z-score with their `waveform_stats_alnum.csv` (training subset's row for training and the val loss; each clip's own folder row for evaluation, as their test loaders do), 64-mel power spectrogram, FFT 512 / hop 128 (1024 / 256 for clips over 0.5 s, i.e. Harrison), log2, first 64 frames or zero padding. Train only: time stretch (two rates 0.8–0.9 and 1.2–1.3 drawn once per run, p = 0.8), four masks with p = 0.4 filled with 0. No time shift (their `TimeShifting` is never used).
* **Known differences from their code:** MKA's `lctrl` is our `ctrl` and `all63` always has 63 outputs (theirs: the keys in the training folders); order of random draws; their top-5 logging bug is not copied; their stats file has identical `practical` and `noiseless` rows (a copy error), kept as is. Their `partial_wd` (no weight decay on norms and biases) is `false` in their config; "partial_wd" appears in every CoAtNet run name whatever the setting, so we keep it off.

## Rules

* Never commit data, audio or checkpoints (`data/`, `*.pt`, `checkpoints/` are git-ignored). Run results are committed without checkpoints (`results/runs/`); local runs go to `results/local/` (git-ignored). Weights: `best.pt` is copied from Drive to `D:/acoustic-keystroke/checkpoints/<run_id>/best.pt` (`weights_root` in `configs/data.yaml`) with `python scripts/fetch_weights.py <Drive download> [--run <run_id>]`.
* All hyperparameters live in `configs/`, not in code. One variable per run; every run logs its full config.
* Training runs evaluate on val only (`train.py` refuses `evaluate.split=test`). `scripts/test.py <run folder> --final` is the only script that reads test: completed runs only, once per run, one model per task (subset, class set, split scheme) per run root.
* Only the authors' pipeline is in `src/`. `build_dataset`, `make_normalizer` and `make_augment` refuse any features config without `frontend: authors`.
* Do not move code back from `draft/` unless the user asks.

## Layout

* `src/keystroke/data/`: manifest loading and subsets (`subsets.py`, incl. the unused `time_ordered` split scheme), labels (`labels.py`, `configs/labels.yaml`: `alnum36` is the first 36 entries of `all63`), `AuthorsDataset` (`dataset.py`).
* `src/keystroke/features/authors.py`: the authors' spectrogram pipeline, stats and augmentation.
* `src/keystroke/models/`: `coatnet.py` (CoAtNet with module names matching theirs, so their `state_dict` loads), `moat.py` (MOAT, the same), `training.py` (optimizer, scheduler, early stopping, checkpoints, resume).
* `src/keystroke/segmentation/peaks.py`: used by `scripts/preprocess.py` only.
* `src/keystroke/eval/`: metrics, run folders and history (`runs.py`), dashboards, checkpoint evaluation and the final-test guard (`checkpoint.py`).
* `scripts/`: `fetch_data.py`, `build_manifest.py`, `preprocess.py`, `train.py`, `test.py`, `fetch_weights.py`, `sync_results.py`.
* `configs/`: `data.yaml`, `labels.yaml`, `features_rasca.yaml`, `train_coatnet3.yaml`, `train_coatnet4.yaml`, `train_moat3_window.yaml`.
* `draft/` (moved out Nov 29 2026; not imported by anything in `src/`, `scripts/` or `tests/`): our own pipeline (`features/spectrogram.py`, `normalize.py`, `augment.py`, `noise.py`, `data/dataset_own.py`, `configs/features.yaml`, `scripts/compute_train_stats.py`, `tests/test_features_own.py`, `notebooks/01_spectrograms.ipynb`), the small CNN (`models/small_cnn.py`, `configs/train.yaml`), empty `correction/` and `nextword/` packages, `ROADMAP.md`, and the old `CLAUDE_history.md`. Code there would need its imports fixed to run again.

## Setup

Python 3.12. `pip install -e ".[dev]"`, then:
0. `python scripts/fetch_data.py`: downloads the authors' repo at the pinned commit into `data/raw/KeystrokeDetection/` (skipped if already there).
1. `python scripts/build_manifest.py`: writes `data/processed/manifest.csv` (one row per clip, all datasets).
2. `python scripts/preprocess.py`: writes `manifest_processed.csv` (adds `row`, the index used by the code, and `contrast_db`, used for the "weak clips" breakdown) and `waveforms.npy` (no longer read by the reproduction).
3. `python -m pytest`

## Colab (GPU training)

`notebooks/colab_train.ipynb`: open it in Colab from GitHub, T4 runtime, edit only the settings cell, Run all.
1. Colab clones `main` from GitHub, never a local copy: push code changes first. Token: a fine-grained token for this repo only (Contents: Read and write) in Colab secrets as `GITHUB_TOKEN`.
2. The notebook mounts Drive, clones or pulls, runs `pip install -e .` and Setup steps 0–2 on the runtime's disk, then `scripts/train.py --config {CONFIG} --auto-resume --set {SETS} run.root={RUN_ROOT}`.
3. Runs go to Drive (`RUN_ROOT = /content/drive/MyDrive/acoustic-keystroke/runs`). After a disconnect: reconnect and Run all with the settings unchanged; `--auto-resume` continues the unfinished run with the same config from its `last.pt`.
4. After training, the last cell copies every run in `RUN_ROOT` without checkpoints to `results/runs/` and pushes (`results: <run_id> (<status>)`). Locally: `git pull`, open `results/runs/dashboard.html`.
5. Drive space: CoAtNet-3 `last.pt` ~0.9 GB, CoAtNet-4 ~1.6 GB. Each checkpoint replaces `last.pt` (and `best.pt`), and Drive moves the replaced file to its trash, which still counts against the quota. So the notebook (the cell after the Drive mount, which asks for Google sign-in) runs a background thread that permanently deletes trashed `last.pt` / `best.pt` files in folders named `checkpoints` every 3 minutes. Delete `last.pt` from Drive once the run is completed and `best.pt` is on the PC.

## Runs and dashboards

Each run gets `<run.root>/<YYYYmmdd-HHMMSS>_<name>/` with `config.yaml` (all configs + git commit), `run.json` (status, timing, best epoch, headline metrics, training facts), `history.csv` (per epoch), per evaluation set `eval_<split>_<subset>.json`, `confusion_*.csv`, `predictions_*.csv` (top-k keys and probabilities per clip), and `dashboard.html`. `<run.root>/dashboard.html` and `history.csv` cover all runs.

## Data facts

* All clips are already cut and split by the authors (per key, rounded down: ~66.5/13/20.5, not the paper's 70/15/15). The continuous recordings are not in their repo.
* R-ASCA: MacBook Pro 14" (M3) built-in microphone, 63 keys, Clean 872 / Outdoor 846 / Dishwasher 918 / Washing Machine 911 clips. Harrison (`practical/`): MacBook Pro 16" (2021), 36 keys, Phone 897 (`mac_live_*`) + Zoom 891 (`mac_zoom_*`). MKA: MacBook, 61 keys (`fn`, `start` are in no class set), 1,719 clips. Noiseless: 42 keys, 44.1 kHz, 593 clips.
* Sample IDs are `dataset/environment/split/key/index` (file names repeat across environments).
