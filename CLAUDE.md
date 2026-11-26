the first phase focuses on turning the raw audio into structured features and establishing an initial classification baseline.

Data:
the data was taken from https://github.com/przybytniowskaj/KeystrokeDetection/tree/main/R-ASCA
Clean (872 samples)
Outdoor Noise (846 samples)
Washing Machine (911 samples)
Dishwasher (918 samples)

Origin Hardware: The R-ASCA dataset was recorded on a MacBook Pro (14-inch, M3) using its built-in internal microphone.
partitions: train / validation / test, pre-divided by the authors. The paper says 70/15/15; the repo is ~66.5/13/20.5 (see Phase 2, Step 2).
tresholds: the final energy threshold the authors' segmentation reached for each recording (see Phase 2, Step 1). Not used.

Second dataset: Harrison et al. 2023 (Paper A's "Phone" and "Zoom", Paper B's "Practical"), already included in the same folder as `practical/`: 1,788 clips (897 Phone + 891 Zoom), 36 keys (a–z, 0–9), MacBook Pro 16" (2021).

Two more public MacBook datasets, also in the same folder, used by Paper B for its noise-free benchmark (Table I): `mka/` (MKA, Rawf et al. 2024, Data in Brief 57:110949; MacBook part of a multi-keyboard collection; 1,719 clips, 61 keys) and `noiseless/` (N. C. Duy, "Keystroke Noiseless Final Data", Kaggle `nguyencaoduy/keystroke-noiseless-final`, from the CSA Singapore AI CTF; 593 clips, 42 keys, 44.1 kHz). The authors' copies are already cut and split, so nothing is downloaded from Kaggle.


# CLAUDE.md

Acoustic side-channel attack (ASCA) research project: recognize keystrokes from keyboard sound, correct the recovered text with an LLM, and add an English statistical next-word predictor. Purpose is defensive and educational; use only public datasets and self-recorded data.

## Rules
- Never commit data, audio or checkpoints (`data/`, `*.pt`, `checkpoints/` are git-ignored). Run results are committed without checkpoints: Colab runs are copied to `results/runs/` (decided Oct 2026); local runs go to `results/local/` (git-ignored).
- All hyperparameters live in `configs/`, not in code.
- Build and verify one stage at a time on a small sample before moving on.
- One variable per experiment; log config and metrics for every run.
- Normalization statistics come from the train split only; val/test are never augmented.
- **The test split is only for the final model** (decided Nov 25 2026). Training runs and experiments evaluate on val; `train.py` refuses `evaluate.split=test`. `python scripts/test.py <run folder> --final` is the only script that evaluates on test: completed runs only, once per run, one model per task (subset, class set, split scheme) per run root, other seeds of that model allowed (`eval/checkpoint.py`). The October runs were evaluated and compared on test before this rule.
- **CoAtNet only** (decided Nov 23 2026): no CNN runs, experiments or comparisons unless the user asks for one specifically. This replaces every earlier "Next" step below that uses the small CNN; its code and past results stay as a record. Always pass `--config configs/train_coatnet3.yaml` (the default `train.yaml` is the small CNN).
- **R-ASCA reproduction: where Paper B's text and code disagree, the code wins** (decided Nov 25 2026), including the attention layout bug. Our own ideas (time shift, our masks, `per_clip` normalization, fixed window, AdamW, noise) are single-change experiments after it. See "R-ASCA reproduction" in Phase 3.

## Pipeline (one package per stage, under `src/keystroke/`)
- `data/`: manifest, labels, subsets, PyTorch Dataset
- `segmentation/`: cut audio into one clip per keystroke (energy peaks)
- `features/`: log-mel spectrograms, normalization and augmentation
- `models/`: key classifiers (CNN baseline, CoAtNet, ViT)
- `correction/`: turn per-key predictions into text and correct it with an LLM
- `nextword/`: statistical (n-gram) next-word predictor
- `eval/`: metrics (`metrics.py`), run folders + history (`runs.py`), HTML dashboards (`dashboard.py`); later Levenshtein, BLEU/ROUGE/METEOR

Other folders: `configs/` (experiment configs), `scripts/` (entry points), `notebooks/` (exploration), `tests/`.

## Setup
Python 3.12. `pip install -e .`, then:
0. `python scripts/fetch_data.py`: downloads the authors' repo at the pinned commit (`source` in `configs/data.yaml`) into `data/raw/KeystrokeDetection/` (~1.5 min, skipped if already there)
1. `python scripts/build_manifest.py`: writes `data/processed/manifest.csv`
2. `python scripts/preprocess.py`: writes `waveforms.npy` + `manifest_processed.csv`
3. `python scripts/compute_train_stats.py`: train-only normalization stats
4. `python -m pytest`
5. Notebooks: `pip install -e ".[notebooks]"` (matplotlib, ipykernel).

## Colab (GPU training)
`notebooks/colab_train.ipynb` (open it in Colab from GitHub, T4 runtime, Run all). Colab fetches the data itself, so nothing is uploaded by hand.
1. Push the code first: Colab clones `main` from GitHub, never the local copy. The repo is private: a fine-grained token (this repo only, Contents: Read and write, so results can be pushed; see 5) in Colab secrets as `GITHUB_TOKEN`, never printed or stored in `.git/config`.
2. The notebook mounts Drive, clones or pulls, runs `pip install -e .` (Colab already has torch/torchaudio) and Setup steps 0–3 on the runtime's local disk.
3. The settings cell holds `CONFIG`, `SETS` (`--set` overrides) and `RUN_ROOT` (on Drive: `/content/drive/MyDrive/acoustic-keystroke/runs`). Runs go to Drive because the runtime is temporary. `GIT_NAME`/`GIT_EMAIL` author the results commits.
4. **Disconnects:** `scripts/train.py --auto-resume` continues the newest unfinished run in `run.root` with exactly the same train and features config (`run.root` aside) and a `last.pt`; otherwise it starts a new run. After a disconnect: reconnect and Run all with the settings unchanged. A run cut off this way stays `running` in `run.json` until resumed.
5. **Results on GitHub:** after training, the last code cell resets the Colab clone to the newest `main`, copies every run in `RUN_ROOT` **without checkpoints** (`scripts/sync_results.py`, `export_results` in `eval/runs.py`) plus `history.csv` and `dashboard.html` into `results/runs/`, commits (`results: <run_id> (<status>)`) and pushes (3 tries). It runs even when training failed. Needs `GITHUB_TOKEN` with Contents: Read and write (this repo only). `best.pt` and `last.pt` stay on Drive only. Locally: `git pull`, then open `results/runs/dashboard.html`. A run cut off by a disconnect is published only after it is resumed and finishes.
6. **Drive space:** CoAtNet-3's `last.pt` is ~0.8 GB and is replaced every `checkpoint_every` epochs; replaced files may go to Drive's trash and still count against storage. Check the trash after the first long run.

# Acoustic Side-Channel Attack (ASCA) Implementation Roadmap

## Overview of the Two Models
* **Model 1 (Acoustic Classifier):** Hybrid vision architecture (CoAtNet-3) trained on individual keystrokes to classify acoustic spectrograms into key labels and probabilities.
* **Model 2 (Sentence Sequence Model):** Temporal sequence model (Encoder + CTC head) trained on continuous audio sequences of full sentences to decode streams directly without manual keystroke slicing.
* **Post-Processing (Language Corrector):** Large Language Model (LLM) applied at the very end to contextually denoise the predicted output into clean text.

---

## Phase 1: Environment Setup and Tooling

**Goal:** a working, reproducible environment that can run every stage used by the two reference papers, plus the raw data and reference code on disk. No model training happens in this phase.

**Reference papers:**
* **[A] EchoCrypt:** Ayati et al., arXiv:2504.11622 (2025). Source of the Harrison-data setup (Phone/Zoom, synthetic Gaussian noise), LLM correction (few-shot prompting and QLoRA fine-tuning of Llama-3.2-3B) and text metrics. Code: `github.com/seyyedaliayati/EchoCrypt`.
* **[B] R-ASCA:** Przybytniowska, Żychowski and Mańdziuk, IJCNN 2026. Source of the dataset, the segmentation and spectrogram settings, and the models (CoAtNet-3, MOAT, Swin). Code and data: `github.com/przybytniowskaj/KeystrokeDetection`.

**Datasets:** R-ASCA (real noise), Harrison 2023 (clean, Phone and Zoom), MKA and Noiseless (clean). All are in the same folder (`configs/data.yaml`). Plan: `ROADMAP.md`.


### Data and Reference Code
Data: `python scripts/fetch_data.py` (into `data/raw/`, git-ignored). The same download includes Paper B's code (`data/raw/KeystrokeDetection/src/`), for reading only. Other reference repos (EchoCrypt, now at `github.com/Botacin-s-Lab/EchoCrypt`) go in `data/external/`, also read-only.

| Source | Contents | Used in |
|---|---|---|
| R-ASCA, `github.com/przybytniowskaj/KeystrokeDetection` (`R-ASCA/`) | MacBook Pro 14" (M3), Clean / Outdoor / Washing Machine / Dishwasher (3,547 samples), pre-made splits and thresholds | All audio work (Phases 2–5) |
| Harrison 2023, same folder (`practical/`) | MacBook Pro 16" (2021), 36 keys, Phone and Zoom recordings, clean (1,788 samples) | Paper A reproduction; pretraining and cross-dataset tests |
| MKA (Rawf et al. 2024), same folder (`mka/`) | MacBook, 61 keys (incl. `fn`, `start`), clean (1,719 samples) | Paper B Table I (`public` subset); pretraining |
| Noiseless (Duy, Kaggle), same folder (`noiseless/`) | MacBook, 42 keys, clean, 44.1 kHz (593 samples) | Paper B Table I (`public` subset); pretraining |

---

## Phase 2: Data Preparation & Preprocessing (R-ASCA and Harrison Datasets)

### Step 1: Data Structuring
* **Location:** `scripts/fetch_data.py` downloads the authors' repo at a pinned commit (`source` in `configs/data.yaml`: `przybytniowskaj/KeystrokeDetection` @ `1ef4724`, 2026-01-07) into `data/raw/KeystrokeDetection/`; `raw_root` points to its `R-ASCA/`. Code reads paths from the config and never hard-codes them. Verified: byte-identical (MD5 of all 5,335 clips) to the earlier manual download.
* **Already segmented:** each `.wav` is one keystroke. The continuous recordings are not in the repo, so no segmentation step is needed. `tresholds/` holds the final energy threshold the authors' segmentation reached for each recording (one number per line, no labels) and is not used.
* **Use every dataset folder:** the four `custom_*` folders (R-ASCA), `practical` (Harrison), `mka` and `noiseless`. Paper B's noise-free results (Table I, incl. the 95.23% on Practical) are trained on Practical + MKA + Noiseless combined, so these two are needed to reproduce it.
* **MKA and Noiseless:** one environment each, named like the dataset (`mka`, `noiseless`). MKA's `lctrl` is stored as `ctrl` (a MacBook has one control key; `key_aliases` in `configs/data.yaml`, original name in `raw_key`); the authors' code keeps them as two classes. MKA's `fn` and `start` are in no class set (the authors also drop them with `exclude_few_special_keys`). The authors' left/right key merge (`MAP` in their `constants/loading.py`) is commented out, so their classes are the folder names.
* **Harrison (`practical/`):** 22,000 Hz mono, already cut, 36 keys. Phone and Zoom share one folder and differ only by file prefix: `mac_live_*` = Phone, `mac_zoom_*` = Zoom. R-ASCA files also start with `mac_live_`, so the dataset is identified by folder, not by prefix. Keep Phone and Zoom as separate sets, as Paper A does.
* **Shared labels:** one key-to-index mapping for both datasets. Only the 36 alphanumeric keys exist in both, so any experiment that mixes the datasets uses 36 classes.

| Repo folder | Environment | Clips |
|---|---|---|
| `custom_mac` | Clean | 872 |
| `custom_open_window` | Outdoor Noise | 846 |
| `custom_dishwasher` | Dishwasher | 918 |
| `custom_washing_machine` | Washing Machine | 911 |

* **Format:** all clips are mono, 22,000 Hz except Noiseless (44,100 Hz, resampled to 22,000 Hz in `preprocess.py`; the authors' code does not resample it but computes the mel spectrogram as if it were 22 kHz). No byte-identical duplicates were found across splits.
* **Classes:** 63 keys per environment: `a–z`, `0–9`, plus 27 others (`space`, `enter`, `tab`, `caps`, `esc`, `delete`, `lshift`/`rshift`, `ctrl`, `lalt`/`ralt`, `lcmd`/`rcmd`, arrows, punctuation). Support two class sets: **36 alphanumeric** and **all 63**. There is no uppercase class, because Shift is its own keystroke.
* **Class imbalance:** 8–15 clips per key per environment (median 15). The smallest is `slash` in Clean, with 8.
* **Unique sample IDs:** file names repeat across environments (`mac_live_a_3.wav` is in all four), so each ID must be `dataset/environment/split/key/index` (for Harrison, environment = `phone` or `zoom`).
* **Manifest:** build one CSV (`path, dataset, environment, split, key, raw_key, index, n_samples, duration`) covering all datasets, and run every later step from it.

### Step 2: Splits


| Environment | Train | Val | Test | Total |
|---|---|---|---|---|
| Clean | 580 (66.5%) | 123 (14.1%) | 169 (19.4%) | 872 |
| Outdoor Noise | 562 (66.4%) | 97 (11.5%) | 187 (22.1%) | 846 |
| Dishwasher | 610 (66.4%) | 120 (13.1%) | 188 (20.5%) | 918 |
| Washing Machine | 606 (66.5%) | 116 (12.7%) | 189 (20.7%) | 911 |
| **Total** | **2,358 (66.5%)** | **456 (12.9%)** | **733 (20.7%)** | **3,547** |
| Harrison Phone | 609 (67.9%) | 108 (12.0%) | 180 (20.1%) | 897 |
| Harrison Zoom | 603 (67.7%) | 108 (12.1%) | 180 (20.2%) | 891 |
| MKA | 1,180 (68.6%) | 236 (13.7%) | 303 (17.6%) | 1,719 |
| Noiseless | 393 (66.3%) | 82 (13.8%) | 118 (19.9%) | 593 |

* The paper states 70/15/15. The repo's split is about 66.5/13/20.5.  We will check this difference later; for now, using the repo as-is. (Explained: the split is done per key and rounded down, e.g. 15 presses → 10/2/3. See "Later Fixes" at the end of this file.)
* The test set has about 3 clips per key per environment, so per-environment accuracy is noisy. Report mean ± std over several seeds.
* The Dataset filters by environment, so it can build the three training sets needed for the asymmetric-generalization test: **clean only**, **noisy only** (3 noisy environments) and **all four**. Done: `subsets` in `configs/data.yaml` (see Step 5).

### Step 3: Handling Clip Length
Clips have different lengths, and the length depends on the environment:

| Length (samples) | Duration | Clips | Mostly from |
|---|---|---|---|
| 8,998 | 0.409 s | 1,714 | Clean, Dishwasher |
| 10,010 | 0.455 s | 856 | Washing Machine |
| 10,494 | 0.477 s | 797 | Outdoor Noise |
| < 8,998 | 0.20–0.40 s | 167 | all (trimmed at the edges) |
| 19,998 | 0.909 s | 1,752 | Harrison (Phone and Zoom) |
| 8,008 | 0.364 s | 1,571 | MKA (the rest of MKA is shorter) |
| 10,850 (after resampling) | 0.493 s | 593 | Noiseless |

* **Fix the waveform length before the spectrogram**, using the same length for every environment and both datasets. Otherwise clip length tells the model which environment it is in.
* Recommended: 8,064 samples (0.367 s). With `n_fft=512` and `hop_length=128`, this gives exactly 64 time frames, so the 64×64 spectrogram needs no crop or pad.
* **Why clips look like this:** the authors cut each clip from 5,000 samples before their detected peak to 4,000–5,500 after (per R-ASCA environment; Harrison: 10,000 on each side), then trimmed leading/trailing silence. So the keystroke sits ~40–46% into the clip and lengths vary.
* **Done (`scripts/preprocess.py`, `segmentation/peaks.py`):** find the peak of a moving-average energy curve (256 samples), place it 3,300 samples (0.15 s) from the window start, and slide the window back inside the clip when it would run past an edge. 1,840 clips end up with the peak elsewhere than 0.15 s (slid or padded). Clips shorter than 8,064 samples are zero-padded evenly on both sides (131 clips). Output: `waveforms.npy` + `manifest_processed.csv` (adds `n_samples_resampled`). With MKA and Noiseless: 7,647 × 8,064; all 1,719 MKA clips are padded (8,008 < 8,064, so at least 28 samples per side), and 472 Noiseless clips have their peak earlier than 0.15 s. Settings in `preprocess` in `configs/data.yaml`.
* **Do not pad after the log.** The reference code pads the log-mel spectrogram with zeros, but log(0 power) is a large negative number, so a 0 in log space looks like loud energy rather than silence.
* The fixed length, `n_fft`, `hop_length` and `n_mels` go in a config file.
* **Decision: data is used as-is.** All clips are kept; the window is placed on the energy peak (`segmentation/peaks.py`). Needed anyway to compare with Paper B, whose numbers include the same clips.
* **Checked by ear (one-off peak check, Oct 2026; the tool was removed afterwards):** most clips have a clear keystroke (median peak 18–44 dB above the clip's background). Weak clips (< 10 dB) are almost all in R-ASCA's noisy environments: clean 5, dishwasher 15, outdoor 50, washing machine 117 (37 of them in test). Harrison: none.
* **Quiet keys, not only bad clips:** in Clean, `up`, `backslash`, `bracketclose`, `delete`, `down`, `right` are ~10–12 dB softer than letters, and noisy-environment background is ~8 dB louder than Clean, so these keys sit just above the noise. Some weak clips still have an audible keystroke; others contain only noise (label noise from the authors' segmentation, see "Later Fixes"). In those, the peak may land on noise, sometimes at the clip edge.
* **Consequences for later phases:** `per_clip` normalization removes loudness, which is real information about quiet keys; test `global` against it. Report accuracy per key. For the LLM corrector, pass top-k candidates so context can choose among quiet keys; `delete` is an edit, not a character.

### Step 4: Audio to Spectrogram Conversion
* `LogMel` (`features/spectrogram.py`): 22 kHz, `n_fft=512`, `hop_length=128`, 64 mels, `center=True` → 1 + 8064 // 128 = 64 frames, so 64×64 with no crop or pad. Settings in `configs/features.yaml`.
* Log scale is `10*log10(M + eps)` (dB). The reference repos use `log2`; the two differ only by a constant factor, which z-score normalization removes.
* **Normalization** (`normalization.mode` in `configs/features.yaml`): `per_clip` (default) or `global`.
* **Global stats, train split only:** `python scripts/compute_train_stats.py` writes `data/processed/stats/<subset>__<class_set>.json` (mean, std, spectrogram settings) from `split == train` rows only. Loading refuses stats computed with different spectrogram settings. Evaluation always uses the stats of the *training* subset (e.g. clean-train stats on noisy test).

### Step 5: PyTorch Dataset & Data Augmentation Pipeline
* `build_dataset(...)` / `KeystrokeDataset` (`data/dataset.py`): waveform → (time shift) → log-mel → normalize → (masks). Items are a `(1, 64, 64)` spectrogram + class index. Computed on the fly (~0.5 ms per clip); nothing augmented is stored.
* **Augmentation, train split only** (`augmentation` in `configs/features.yaml`; `build_dataset` refuses it for val/test): circular time shift up to ±15% of the waveform; 2 time + 2 frequency masks, each with p = 0.4, width 1–6 frames (time) / 1–7 mel bins (frequency); **time stretch p = 0.8 (on since Nov 25 2026**, with the frequency width 6 → 7; runs before that used p = 0 and width 6). Noise stays off by default (p = 0), turned on per run with `--set features.augmentation.<name>.p=...`:
  * **Time stretch** (`time_stretch`): the mel power spectrogram (before the log) is resampled in time by a rate drawn per clip from [0.8, 1.2], around the loudest frame, wrapping at the edges. Linear interpolation between frames, which is exactly what the authors' torchaudio `TimeStretch` does on a real-valued mel spectrogram (checked: difference 5e-7). Theirs draws its two rates (0.8–0.9 and 1.2–1.3) **once per dataset**, so every clip gets one of two fixed rates for the whole run; ours draws a new rate per clip. A phase vocoder on the waveform was tried and dropped: it smears the keystroke transient (loudest frame −2 to −4 dB, RMS ×0.6–0.8 on real clips), so stretched clips would also be quieter.
  * **Gaussian noise** (`noise`): white noise on the waveform after the time shift, SNR drawn per clip from [0, 40] dB relative to the clip's power (covers Paper A's test levels). Unlike `gaussian_noise` (a fixed test condition), it is redrawn every epoch.
  * **Real-noise mixing** (`real_noise`, `features/noise_bank.py`, built Nov 2026, not yet trained with): real background added to the waveform after the time shift, SNR uniform in [0, 30] dB; planned p = 0.7, off by default. Two sources, 50/50: (a) R-ASCA stretches before the keystroke (train clips of the run's split scheme only, 3 noisy environments, ~139 s in total), several of one environment joined with crossfades; (b) ESC-50 (pinned commit, CC BY-NC, 6,699 windows), without `keyboard_typing` and `mouse_click`. Stretches with a burst > 5 dB above their median are dropped (often the key press, when the energy peak is the release), and clips with contrast < 15 dB are not used. MUSAN (~11 GB) and DEMAND not used. For `rasca_clean` training or leave-one-environment-out, the bank must not hold the test environments: set `noise.rasca.environments` in `configs/data.yaml` and rebuild, or use only ESC-50 (`sources.rasca=0`).
* Order in `KeystrokeDataset`: time shift → real noise → Gaussian noise → mel power → time stretch → log → normalize → masks.
* `--set` with a `features.` prefix changes features.yaml for one run (recorded in its config.yaml).
* Masks are applied **after** normalization and filled with 0 (= the mean). A 0 in log-mel space before normalization is a loud value, not silence.
* **Authors' version, for comparison** (`KeystrokeDetection/src/utils/loading.py`): circular time shift of 0 to +30% (one direction only); 2 frequency + 2 time masks with p = 0.4 and widths up to 3–6; `log2` then pad/crop the spectrogram to 64×64 (padding after the log); waveform z-score with one mean/std per dataset read from `waveform_stats_*.csv` (not documented whether train-only).
* **Subsets** (`subsets` in `configs/data.yaml`, `data/subsets.py`): `rasca_clean`, `rasca_noisy` (outdoor, dishwasher, washing_machine), `rasca_all`, `harrison_phone`, `harrison_zoom`, `mka`, `noiseless`, and the authors' training groups (`include` lists): `public` (MKA + Practical + Noiseless, Paper B Table I), `public_rasca_clean` (+ Clean), `public_rasca_all` (+ all four R-ASCA), crossed with class set (`alnum36` / `all63`) and split. Filters use the manifest environment names (`clean`, `outdoor`, …), not the `custom_*` folder names. A key keeps the same index in both class sets, so `alnum36` needs no remapping.

### Step 6: Dealing with the Small Dataset
3,547 clips spread over 63 keys × 4 environments gives only ~37 training clips per key (~9 if training on Clean only). Options, roughly from cheapest to most work:
1. **Augmentation** (Step 5): the main defence, as in the paper.
2. **Noise mixing:** cut the quiet part before each keystroke in the noisy clips to build a bank of real background noise. Add it to Clean training clips at random signal-to-noise ratios (SNRs). This creates new noisy examples from real R-ASCA noise. Take noise only from training clips.
3. **Mixup:** blend two training spectrograms and their labels. This is a standard regularizer for small audio datasets.
4. **Pretrained weights:** start from ImageNet-pretrained CoAtNet/Swin from `timm` instead of random weights.
5. **Model size and regularization:** compare a small model (CoAtNet-0 or a simple CNN) with CoAtNet-3, because 76M parameters on ~2.4k clips can overfit. Use weight decay, label smoothing and early stopping.
6. **Class-balanced sampling or loss weights:** handles the 8–15 clips per key.
7. **36 classes first:** start with the alphanumeric task, which has fewer and better-represented classes.
8. **More data (later, optional):** record extra sessions on your own keyboard.

Change one thing per experiment, so the effect of each option can be measured.
* **Decision:** only augmentation (option 1) is built in Phase 2. Options 2–8 are experiments, so they are built in Phase 3, one at a time, against the working baseline.

### Phase 2 status
* **Phase 2 is done.** Steps 1–5 (manifest, splits, fixed-length clips, log-mel, train-only stats, Dataset + augmentation, subsets); data checked by ear and kept as-is (Step 3); plus:
  1. **Spectrogram check** (`notebooks/01_spectrograms.ipynb`): windows, log-mel, `per_clip` vs `global`, augmentation, noise levels, quiet vs loud key. Press and release are both visible in most windows (~0.1–0.15 s apart). Some slid windows put the keystroke near the window end (e.g. `r_asca/outdoor/train/up/10`), cutting off the release. Zero padding shows as a −100 dB block, but the 131 padded clips are spread over many keys (at most 8% of any key, `up`) and all four R-ASCA environments (19–44 each), so padding does not give away the key.
  2. **Synthetic Gaussian noise** for Paper A (`features/noise.py`, `gaussian_noise` in `configs/features.yaml`): added to the waveform at a set SNR relative to the clip's own power; a test condition usable on any split, reproducible per clip. EchoCrypt: the paper says S + η·N(0,1) on the waveform; the code builds noisy training audio with η·std(S)·N(0,1) on the waveform, but its sentence tests (the reported results) add η·N(0,1) to the unnormalized log2 mel image. Their η is tied to their settings (44.1 kHz, n_fft 2048, hop 300), so we use the waveform version as SNR = −20·log10(η): Phone 38.4 / 32.4 / 24.4 dB, Zoom 20 / 6 / 0 dB. They tuned η for ~95/85/70% character accuracy; **recalibrate our SNRs in Phase 3** to hit the same accuracies. Phone energy is almost all in the lowest mel bins, so white noise covers its upper bands even at high SNR.
  3. **Data source pinned** (`scripts/fetch_data.py`): the authors' repo at a fixed commit, downloaded the same way locally and on Colab (see "Colab" above).
  4. **Time-ordered split** (`data.split_scheme` in `configs/train.yaml`, `data/subsets.py`): same per-recording train/val/test sizes as the repo split, but the earliest presses go to train and the last to test. Train stats exist for both schemes (`<subset>__<class_set>__time_ordered.json`). The silence test (pre-keystroke audio only) is an evaluation transform and is built in Phase 3 with the model.


---

## Phase 3: Model 1 — Training on Individual Keystrokes

### Before starting
* **Compute:** no GPU on the local machine (`torch.cuda.is_available()` is False); training runs on Google Colab. Local runs only for small smoke tests.
* **Baseline first:** a small CNN (or CoAtNet-0) on `rasca_all` × `alnum36` to prove the train/eval loop end to end, before CoAtNet-3 (~76M parameters, trained from scratch as in Paper B; pretrained weights are a later experiment, ROADMAP Extension 5).
* **Run logging: done** (see "Runs and dashboards" below).
* **Training script: done** (see "Training script" below). Smoke-tested on CPU only; not yet run on Colab or on the full data.
* **First experiment:** `per_clip` vs `global` normalization (loudness matters for quiet keys, see Phase 2, Step 3).

### Training script
* `python scripts/train.py [--config configs/train.yaml] [--set key=value ...]`: trains, then loads the best epoch (lowest val loss) and evaluates every `evaluate.subsets` set on val through `Run.log_eval` (test: `scripts/test.py`). `--set` overrides one train.yaml value for this run (key must exist; recorded in the run's config.yaml).
* **Models:** `MODELS` registry in `models/__init__.py`; `model.name` picks one, `model.params` go to its constructor. `small_cnn` (`models/small_cnn.py`): 4 stages of 2× conv3x3-BN-ReLU + max pool, global average pool, dropout, linear; 1.18M parameters. `coatnet` (`models/coatnet.py`): see Phase 3, Step 1.
* **Loop** (`models/training.py`): AdamW, `CosineAnnealingWarmRestarts` stepped per epoch (T_0 = 20, T_mult = 1, eta_min = 1e-7: the cosine part of the authors' "chained" scheduler; their PolynomialLR decay is not used), AMP on GPU only, early stopping on val loss. Per epoch: train loss/top-1, val loss/top-1/top-5/macro F1, lr, epoch time.
* **Checkpoints** in `<run folder>/checkpoints/` (`--auto-resume`: see "Colab" above): `last.pt` (model, optimizer, scheduler, AMP scaler, early-stopping state, all RNG states; every `train.checkpoint_every` epochs, written atomically) and `best.pt` (weights only). `python scripts/train.py --resume <run folder>` continues with the config saved in that folder, drops epochs logged after the checkpoint (`Run.rewind`), and lists each resume in `run.json` (`resumed`). Test: resuming gives bit-identical weights to uninterrupted training.
* **Augmentation randomness:** `Augment` uses torch's global RNG (no fixed generator), which the DataLoader reseeds per worker per epoch. A fixed generator would be copied unchanged into each worker and repeat the same shifts and masks every epoch.
* **Smoke test** (CPU, Oct 2026): `--set run.name=smoke data.max_clips=200 train.max_epochs=5 train.num_workers=0` takes ~4 s/epoch. Train loss went 3.81 → 3.39 and val loss 3.61 → 3.56 (chance = ln 36 ≈ 3.58). A run killed after epoch 5 (with 2 workers) and resumed reached epoch 8 with one continuous history, finished as `completed`, and wrote all eval files.
* **First Colab runs** (T4, Oct 2026, small CNN, `rasca_all` × `alnum36`, seed 0, ~3 s/epoch): repo split, best epoch 195 of 245: test top-1 92.2%, top-5 98.6%, macro F1 0.923. Time-ordered split, best epoch 216 of 266: 89.4%, 97.2%, 0.895. Strong overfitting (train top-1 99%, val 86–88%). The 2.8-point drop is within single-seed noise (±1.3 points on 423 clips) and does not test recording identity: both splits take train and test from the same recording.
* **First CoAtNet-3 run** (T4, Oct 17 2026, `train_coatnet3.yaml` unchanged, `rasca_all` × `alnum36`, seed 0, ~11 s/epoch, 46 min): best epoch 140 of 190, test top-1 **81.3%** (small CNN 92.2%, same settings; a rerun of the small CNN reproduced 92.2% exactly), top-5 97.2%, macro F1 0.812, ECE 0.136 (CNN 0.022). Per environment: clean 94.0, dishwasher 79.6, outdoor 72.0, washing machine 80.6. Errors are mostly physically adjacent keys (0→9, 6→7, x→c, t→g, q→w). Likely causes: Kaiming init (start loss 47, ~30 epochs to reach chance), not fitting train (92.5% at best epoch), and early stopping on val loss while val top-1 still rose (84.4% at epoch 156; overconfident). **Next:** data experiments (global norm, stretch, noise, time-ordered) on the small CNN; CoAtNet-3 fixes one at a time, starting with `model.params.kaiming_init=false`.
* **Data experiments on the small CNN** (Oct 17 2026, seed 0, one change each vs the 92.2% baseline; test top-1 / best val loss): global norm 92.4 / 0.233 (weak clips 47→67%, but only ~15 clips); time stretch p 0.8: 92.2 / 0.203; **Gaussian noise p 0.5: 95.3 / 0.162** (val top-1 92.6→95.9, all noisy environments up 3–5 points); time-ordered split 89.4 / 0.371 (identical to the Oct 10 run; drop mostly in outdoor, washing machine and weak clips). Only noise is a clear gain. **Next:** confirm noise with seeds 1 and 2 (baseline and noise each); if it holds, make `noise.p: 0.5` the default (new baseline). Then the silence test and leave-one-environment-out (Later Fixes 1 and 3) for the real leakage size.
* **Focus moved to CoAtNet-3 on all the data** (Oct 27 2026; the CNN runs and `train.yaml` stay as they are). Fetch checked against GitHub: the pinned commit is still `main` HEAD, and all 7,684 files of its tree (7,647 clips in 7 folders) are on disk with matching sizes; nothing is in Git LFS. `train_coatnet3.yaml` now trains on `public_rasca_all` × `all63`: 5,113 / 985 / 1,506 train / val / test clips (7,604; only MKA's `fn`/`start`, 43 clips, are left out, as the authors do). It evaluates `public_rasca_all`, `rasca_all`, `harrison_phone`, `harrison_zoom`, `mka` and `noiseless`. The Colab notebook's default `CONFIG` is now `train_coatnet3.yaml`. CPU smoke test passes (63 classes, all six eval sets). Not comparable to the Oct 17 CoAtNet-3 run (81.3%, `rasca_all` × `alnum36`): both data and class set changed. Expect epochs ~2× longer (~5.1k train clips vs 2.4k).

### R-ASCA reproduction (built Nov 25 2026, not trained yet; replaces the settings decisions in Steps 1 and 2 below)
* **Configs:** `train_coatnet3.yaml` + `features_rasca.yaml` (chosen by `features_config` in the train config; `features/authors.py`, `AuthorsDataset`). `features.yaml` stays our own pipeline. One model per table and key set: Table I `public`, Table II `rasca_all`, Table III `rasca_clean` and `rasca_noisy`, each `alnum36` and `all63`. `public_rasca_all` is in no table.
* **Model and training:** CoAtNet-3 = their `bigger` (76.4M), `authors_layout: true`, Adam (L2 0.05 on all parameters), `CosineAnnealingLR` T_max 20, batch size `auto` (their rule; 128 for `public` × `all63`), no AMP, best.pt by val accuracy, stop when val loss or val accuracy has not improved for 51 epochs, max 1500 epochs, seed 42.
* **Features:** whole clip (no peak window, no resampling), waveform z-score, FFT 512 / hop 128 (1024 / 256 for clips over 0.5 s), log2, first 64 frames or zeros. Train: stretch (two rates drawn once per run), masks filled with 0. No time shift: their `TimeShifting` class is never used.
* **Normalization stats** are read from their `waveform_stats_alnum.csv` (train clips only: recomputing from the train split matches the R-ASCA and MKA rows). Training and the val loss use the training subset's row; evaluation sets use each clip's own folder row, as their test loaders do (so the evaluated folder must be known). Its `practical` and `noiseless` rows are identical, a copy error (recomputed stds: 0.0349 and 0.0028); kept.
* **Left different:** MKA's `lctrl` is our `ctrl` and the head always has 63 outputs in `all63` (theirs: the keys in the training folders); the order of random draws; their top-5 logging bug. `public` `all63` gives batch size 256 by their published rule, but the saved run name says 128: **128 is used** (decided Nov 26 2026, `batch_size_saved` in `train_coatnet3.yaml`).
* **Targets:** their CoAtNet-3 test top-1 (%), from `notebooks/evaluation.ipynb`, which also holds rows the paper leaves out:

| Train on | alnum36 | all63 |
|---|---|---|
| `public`: all / Practical / MKA / Noiseless | 92.21 / 95.00 / 83.89 / 97.06 | 90.94 / 93.33 / 85.08 / 98.31 |
| `rasca_all`: all / clean / outdoor / dishwasher / washing | 74.70 / 92.00 / 65.42 / 71.30 / 71.30 | 84.45 / 96.45 / 78.07 / 84.04 / 80.42 |
| `rasca_clean`: clean / noisy | 47.00 / 4.95 | 77.51 / 11.17 |
| `rasca_noisy`: noisy / clean | 27.86 / 18.00 | 77.30 / 72.78 |

  Some of these runs used the "chained" schedule (`rasca_all` all63; `rasca_clean` and `rasca_noisy` alnum36); ours uses CosineAnnealingLR for all. The paper's Table III "CoAtNet" row is not this model (72.14 / 78.72).

### Runs and dashboards
* **Config:** `configs/train.yaml` (run name/seed, training subset + class set + split scheme, model, optimizer settings from Step 2, evaluation sets). One variable per experiment: copy the file or edit one value, nothing else.
* **Every run** (`eval/runs.py`, used as `with Run.start(train_cfg, data_cfg, features_cfg) as run:`) gets `<run.root>/<YYYYmmdd-HHMMSS>_<name>/` with (`run.root`: `results/local` locally, Drive on Colab; copied to `results/runs/` in git):
  * `config.yaml`: train + data + features + labels configs, git commit (and whether there were uncommitted changes), Python/torch versions, device;
  * `run.json`: status (running / completed / failed / stopped, with the error), timing, best epoch, headline metrics;
  * `history.csv`: one row per epoch (`run.log_epoch(epoch=..., train_loss=..., val_loss=..., ...)`);
  * per evaluation set (`run.log_eval(...)`): `eval_<name>.json` (all measures), `confusion_<name>.csv`, `predictions_<name>.csv` (per clip: sample_id, environment, contrast, true key, top-k keys + probabilities; the input for the LLM corrector later);
  * `dashboard.html`: this run.
* **History:** `<run.root>/dashboard.html` (all runs: filters, metric per run over time, per-environment comparison of up to 3 runs, full table with "changed vs previous run") and `<run.root>/history.csv` (one row per run, every headline measure). Both are rewritten whenever a run starts or finishes; open the HTML files directly in a browser (no server).
* **Measures** (`eval/metrics.py`), for each evaluation set: clips, loss (cross-entropy), top-1, top-k, precision / recall / F1 (macro over keys present, and support-weighted), balanced accuracy, expected calibration error; the same headline measures per environment and for weak (`contrast_db` < `evaluate.weak_contrast_db`) vs clear clips; per key precision / recall / F1 / top-k / support; confusion matrix and most frequent confusions. Per epoch: whatever the training loop logs (planned: train/val loss, top-1, top-5, macro F1, learning rate, epoch time).
* `contrast_db` is a column of `manifest_processed.csv` (written by `preprocess.py`): peak energy over the clip's median energy, in dB.

### Step 1: Model Architecture Definition
* **Decision:** **CoAtNet-3** as in Paper B's text: 76.4M parameters, [2,4,12,2] blocks, from scratch on 1×64×64 input. Structure follows the authors' `coatnet.py`; sizes go in `configs/`, and a test checks the parameter count. Fig. 2 and the repo configs don't match the text, so the text is the target. MOAT and Swin are not built.
* **Built** (`models/coatnet.py`, `configs/train_coatnet3.yaml` = `train.yaml` with only the model, `no_decay_norm_bias: true` and `checkpoint_every: 10` changed): stem 64→30, MBConv stages →15 →8, relative-attention stages →4 →2, average pool, linear. Blocks [2,4,12,2] (s1–s4), widths 64/128/256/512/1024 (s0–s4): **65.7M parameters, not 76.4M.** The paper gives no widths; these are the authors' largest. Their size comments are wrong (their "second", labelled 78M, builds 43.9M), and 76.4M is only reached by arbitrary widths (e.g. 64/64/256/640/768). Decision (Oct 2026): use their widths and record the gap. **Found Nov 25 2026:** their `bigger` config (blocks [4,6,8,10,2], widths 64/192/384/512/1024, the first block count being the stem) builds exactly 76.44M, and `first` exactly 18.73M (the paper's CoAtNet-1); their evaluation notebook numbers `bigger` as 3 (CoAtNet-3). So the "168M" comment and the paper's [2,4,12,2] are wrong, and our 65.7M model is not theirs. **Fixed:** `train_coatnet3.yaml` now builds it (76.4M); see "R-ASCA reproduction" below.
* **Bug in the authors' attention:** they reshape (B, C, H, W) to (B, H·W, C) and split heads with `.view()` without permuting (same in the feed-forward), so each "token" mixes channels of different positions; the relative position bias is therefore not about positions. Ours uses proper per-position tokens; `authors_layout: true` reproduces their reshapes, checked once: with their weights loaded (module names match, `strict=True`), outputs are identical (max difference 0.0). The bug's effect is a one-variable experiment. Also differs from theirs: relative bias not cached in eval mode (their cache goes stale after loading weights), head flattens instead of squeezing. Kept: logits scaled by √(heads·head_size), relative bias from N(0,1), dropout 0.3, Kaiming init (`kaiming_init`, their `init_linear: true`), no weight decay on norms and biases (their `separate_parameters`).
* **Initial loss is ~40–60** (chance 3.6) with the authors' Kaiming init, ~4 with PyTorch's default init. Activations stay < 100 at init, far from fp16 overflow. Kept for the reproduction; `kaiming_init: false` is a later experiment if training is unstable.
* **CPU smoke test** (Oct 2026, 64 clips, 2 epochs): ~6.6 s/epoch; trains, checkpoints and evaluates. `last.pt` is ~0.8 GB (weights + AdamW state).
* Use depth-wise convolutional blocks (`MBConv`) in early stages to capture local spectral transients.
* Use Relative Self-Attention Transformer blocks in later stages to aggregate global receptive fields across the spectrogram.
* Configure a 2D Adaptive Average Pooling layer followed by a fully connected linear classification head matching the number of keystroke classes.

### Step 2: Training Pipeline and Hyperparameters
* **Loss Function:** `torch.nn.CrossEntropyLoss`.
* **Optimizer:** `torch.optim.AdamW`.
* **Learning Rate & Schedule:** **Decision:** lr `1e-4`, weight decay `0.05` (authors' run script; the paper gives neither), `CosineAnnealingWarmRestarts`.
* **Augmentation:** **Decision:** add the paper's time stretching (±20%, p = 0.8) as a config option, alongside our time shift and masks. **Done**, together with Gaussian noise in training (Phase 2, Step 5); time stretch on by default since Nov 25 2026 (the papers' recipe: shift, stretch, masks); Gaussian noise still off, its own experiment. Time shift stays ±15% (Harrison ±40%, EchoCrypt 30–40%, authors' code: its `TimeShifting` class, 0 to +30%, is defined but never used); a wider shift is its own experiment.
* **Batch Size:** 16.
* **Early Stopping:** Monitor validation loss with a patience of 50 epochs.
* Train on GPU using mixed precision (PyTorch AMP) for up to 1000–1100 epochs.

### Step 3: Evaluation Part 1 (Model 1 Keystroke Assessment)
* **Dataset Splits:** Evaluate on the held-out `test` split.
* **Evaluation Tasks:**
  * Clean Test Split: Verify Top-1 and Top-5 accuracy.
  * Cross-Environment Evaluation: Evaluate performance across individual noisy subsets (`Outdoor Noise`, `Washing Machine`, `Dishwasher`).
* **Metrics:**
  * Top-1 Accuracy
  * Top-5 Accuracy
  * Precision, Recall, and F1-Score
  * Multi-class Confusion Matrix (inspect error clustering between physically adjacent keys)

---

## Phase 4: Automated Synthetic Sentence Generation (Optionl, for later)

* **Separate stage, only after Model 1 is trained.** Not part of the Model 1 pipeline; do not start it before Phase 3 is done. It is an extra improvement step: training data for Model 2, ground truth for segmentation, and realistic corrupted text for the LLM corrector. It does not add new information for Model 1 (same clips, different order).
* **Splits:** build train sentences only from train-split clips and test sentences only from test-split clips.
* **No hard joins:** each clip has its own background, so gluing whole clips leaves level jumps a model can use to find keystrokes. Cut the keystroke with a short fade in/out and add it onto one continuous noise bed taken from train clips.
* **IKI:** log-normal, median ~200 ms, σ ≈ 0.5 (Dhakal et al., CHI 2018: mean IKI ~240 ms), clipped to [60 ms, 1.5 s], plus an extra gap after `space` (word boundary). Parameters go in `configs/`. Gaps shorter than a clip give overlap automatically when clips are summed, not concatenated.
* **Text (decided Oct 2026):** a–z, 0–9, `space`, `comma`, `dot`, `delete` (backspace on a Mac) and `enter`: 41 keys, all in R-ASCA only (Harrison has none of the five extra keys). Needs a 41-key class set and a notation for backspace and enter in the transcripts (to fix when the transcripts arrive). The user will provide the sentence transcripts.
* **Accepted algorithm:** (1) text → keys; (2) per key, a clip from the same split, avoiding reuse within a sentence; (3) cut ~0.05 s before / 0.25 s after the stored peak with 5–10 ms raised-cosine fades; (4) onsets from the IKI above, with a random lead silence; (5) overlap-add each keystroke at its onset (peak at the onset); (6) one continuous noise bed from the pre-keystroke parts of train clips of the target environment, crossfaded and looped, mixed at an SNR drawn per sentence; (7) export `.wav`, transcript, and per-keystroke onset times + clip IDs in a manifest.
* **Against memorization** (only ~10 train clips per key per environment, so clips repeat across sentences): generate train sentences on the fly (new ones every epoch; only val/test are fixed files); augment every keystroke instance before placing it (gain ±6 dB, time stretch, masks, Gaussian noise, random cut and fade lengths, random noise-bed offset and SNR); draw clips least-used first; keep test sentences out of the train text corpus and add random-character strings to training so the model cannot rely on spelling; start with the Model 1 backbone frozen. Measure it: CER on sentences from train clips vs test clips (the gap is memorization), CER on random strings (acoustics only), and leave-one-environment-out.
* **How each rule is enforced** (build these with the generator; a rule without a check is not done):
  * *Fresh every epoch:* train sentences come from a Dataset seeded by (run seed, epoch, index), never from files; the export script refuses `split=train`. Test: the same index in two epochs gives different text and audio.
  * *Every instance different:* each placed keystroke records its augmentation draws (gain, stretch rate, cut/fade lengths, noise-bed offset, SNR) in the sentence manifest. Test: the same clip placed twice gives different waveforms.
  * *Least-used first:* a per-clip usage counter, saved to the run folder as a histogram. Test: after N sentences, max/min uses per key stay within a set ratio.
  * *Split isolation (clips):* the generator asserts that every clip's split equals the sentence's split. Test: clip IDs in the test manifest ∩ train clip IDs = ∅.
  * *Split isolation (text):* the corpus is deduplicated after normalization (lowercase, spaces collapsed), then split once into fixed `train/val/test` text files. Test: normalized test ∩ train sentences = ∅.
  * *Random strings:* their share is a config value, counted in each epoch's log. Test: the share in a generated batch matches the config.
  * *Measured every run:* the train-clip sentences, test-clip sentences and random-string sets are fixed evaluation sets in the train config, so the memorization gap is in every run's dashboard.

### Step 1: Sentence Corpus Selection
* Collect standard natural language sentences and shell/code commands (e.g., from the EnglishTense dataset or synthetic command lists).

### Step 2: Realistic Acoustic Concatenation
* For each character in a sentence, sample an isolated audio clip from the corresponding key's recording pool.
* **Inter-Keystroke Interval (IKI):** Sample pauses between keystrokes from a log-normal distribution to replicate natural human typing cadences.
* **Acoustic Overlap (Co-articulation):** Allow the tail end of key $N$ to overlap with the onset strike of key $N+1$ for short intervals.
* **Continuous Background Noise Floor:** Overlay unbroken background ambient noise recordings (from R-ASCA noisy sessions) across the entire stitched timeline.
* Export paired outputs: continuous synthetic `.wav` audio files and their ground-truth text transcripts.

---

## Phase 5: Model 2 — Training the Full-Sentence Sequence Model (Optional , for later)

### Step 1: Model Architecture Adaptation
* Reuse the pre-trained feature-extraction backbone from Model 1 (freezing or fine-tuning early convolutional layers).
* Replace the static single-label classification head with a temporal sequence head:
  * Attach a temporal sequence module (e.g., a Bidirectional LSTM or 1D Temporal Convolution layer) over the feature sequence.
  * Append a Linear layer projecting features to the vocabulary size plus a special `<blank>` token.

### Step 2: Sequence Training Pipeline
* Input multi-second Mel-spectrograms representing entire continuous sentences.
* **Loss Function:** `torch.nn.CTCLoss` (Connectionist Temporal Classification).
* **Optimizer:** AdamW with a reduced learning rate.
* Optimize sequence alignments directly against the ground-truth sentence transcripts without requiring timestamps for individual key clicks.

### Step 3: Acoustic Decoding
* Pass unseen continuous audio into Model 2 to obtain frame-by-frame probability distributions.
* Decode the output using **Beam Search**:
  * Maintain the top-$K$ candidate word sequences.
  * Integrate an auxiliary character- or word-level language model (n-gram or small causal model) to guide the search across acoustic paths.
* Output the highest-scoring candidate text sequence (containing remaining typos and phonetic confusions).

---

## Phase 6: Post-Processing & LLM Correction (Final Step)

### Step 1: Contextual Reconstruction Pipeline
* Take the raw decoded text strings output by Model 2 (which may contain character substitutions, adjacent-key mistakes, or missing spaces).
* Feed the corrupted strings into the Large Language Model corrector.

### Step 2: LLM Correction Methods
* **Approach A (Few-Shot API Prompting):**
  * Pass the raw text to a frontier LLM (e.g., Gemini Pro or GPT-4o).
  * Provide in-context examples showing acoustically corrupted sentences mapped to clean ground-truth sentences.
  * Prompt the model to output strictly the corrected string.
* **Approach B (Fine-Tuned Local LLM via QLoRA):**
  * Use a compact open-source model (e.g., Llama-3.2-3B).
  * Apply 4-bit NormalFloat quantization (BitsAndBytes) and attach Low-Rank Adaptation (LoRA) adapter matrices.
  * Train using PEFT on pairs of corrupted synthetic predictions and ground-truth sentences across varying noise levels.
  * Run locally in zero-shot mode for rapid inference.

---

## Phase 7: Evaluation Part 2 (End-to-End System Evaluation)

### Step 1: Reconstruction Comparison
* Compare output strings across three stages:
  1. Ground-Truth Sentences
  2. Raw Predictions (Output of Model 2 / Beam Search)
  3. LLM-Corrected Output (Final recovered text)

### Step 2: Final Metrics
* **Levenshtein Distance:** Measure edit distance before and after LLM correction.
* **Character Error Rate (CER) & Word Error Rate (WER):** Quantify the reduction in keystroke and word mistakes.
* **BLEU, ROUGE (ROUGE-1, ROUGE-2, ROUGE-L), and METEOR Scores:** Evaluate textual fidelity and semantic overlap between the reconstructed text and ground truth.
* **Statistical Significance Testing:** Perform Wilcoxon signed-rank tests across clean and noisy test subsets to confirm recovery gains.
---

## Later Fixes

### Recording leakage between train and test
* **Problem:** in both datasets each key was recorded as **one audio file per environment** (R-ASCA ~15 presses, Harrison 25). The authors' code (`KeystrokeDetection/src/utils/segmentation.py`) cuts that file into keystrokes, numbers them in time order (our `index` column), shuffles them and splits 70/15/15 **per key**. So train, val and test clips of a key all come from the same recording. A model can partly learn "which recording" (background, level) instead of "which key", which inflates test accuracy.
* **Side finding:** the per-key split rounds down (15 presses → 10/2/3), which is why the repo's split is ~66.5/13/20.5 instead of 70/15/15.
* **Fixes, cheapest first (do 1 and 2 once Model 1 exists):**
  1. **Silence test:** evaluate the model on only the quiet part of each clip before the keystroke. Accuracy clearly above chance (1/63 ≈ 1.6%) measures the leak.
  2. **Time-ordered split:** train on the earlier presses of each key (low `index`), test on the last ones. Compare with the random split to see how much the shuffle inflates results. Built: `data.split_scheme: time_ordered` in `configs/train.yaml`.
  3. **Leave-one-environment-out:** train on three R-ASCA environments, test on the fourth. Test recordings are never heard in training. Use as the main honest evaluation (it also adds an unseen noise type).
  4. **Cross-dataset:** train on R-ASCA alphanumeric keys, test on Harrison (or the reverse). Fully separate, but also a different keyboard and microphone.
  5. **Own recordings (real fix):** several sessions per key, session ID in the file name, and no session in both train and test.

### Label noise from the authors' segmentation
* **Cause:** `KeystrokeDetection/src/utils/segmentation.py` raises or lowers the energy threshold until it finds exactly 15 keystrokes per recording (25 for Harrison). When a quiet key is under loud noise, noise bursts get accepted to reach the count. The authors removed many bad strokes by hand (`keystrokes_to_skip` in `src/constants/segmentation.py`), but not all. The continuous recordings are not in the repo, so such clips can only be marked, not repaired.
* **Possible experiment (optional):** review the weak clips (< 10 dB contrast) and clips with a clear peak at the clip edge, record verdicts in an override file, and train with and without them, changing nothing else.
* **For own recordings:** log the true key-press timestamps with a keylogger while recording, so no threshold guessing is needed; never tune a detector to hit a target count; check recordings by ear or plot right after recording.
