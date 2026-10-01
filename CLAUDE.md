# CLAUDE.md

Acoustic side-channel attack (ASCA) research project: recognize keystrokes from keyboard sound, correct the recovered text with an LLM, and add an English statistical next-word predictor. Purpose is defensive and educational; use only public datasets and self-recorded data.

## Plan
1. Reproduce Ayati et al., EchoCrypt (arXiv:2504.11622) on the Harrison 2023 data with synthetic Gaussian noise.
2. Rerun the pipeline on the Przybytniowska et al. R-ASCA real-noise data (KeystrokeDetection repo).
3. Add the statistical next-word predictor as a correction step.

## Pipeline (one package per stage, under `src/keystroke/`)
- `data/`: loading datasets and labels
- `segmentation/`: cut audio into one clip per keystroke (energy peaks)
- `features/`: log-mel spectrograms and augmentation
- `models/`: key classifiers (CNN baseline, CoAtNet, ViT)
- `correction/`: turn per-key predictions into text and correct it with an LLM
- `nextword/`: statistical (n-gram) next-word predictor
- `eval/`: accuracy, top-k, Levenshtein, BLEU/ROUGE/METEOR

Other folders: `configs/` (experiment configs), `scripts/` (entry points), `notebooks/` (exploration), `tests/`.

## Rules
- Never commit data, audio, checkpoints or results (`data/` and `results/` are git-ignored).
- All hyperparameters live in `configs/`, not in code.
- Build and verify one stage at a time on a small sample before moving on.
- One variable per experiment; log config and metrics for every run.

## Setup
Python 3.12. `pip install -e .`
