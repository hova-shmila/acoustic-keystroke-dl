# acoustic-keystroke-dl

Deep-learning research on **acoustic side-channel attacks (ASCA)**: recognizing which key was pressed from the sound of the keystroke. A spectrogram of each keystroke clip goes into an image classifier (CoAtNet). The purpose is defensive and educational, so we use only public datasets and our own recordings.

**Current goal:** reproduce Paper B's CoAtNet results with our own code: CoAtNet-3 on the clean datasets (36 and 63 keys) and CoAtNet-4 on R-ASCA. Targets, settings and run status are in [`CLAUDE.md`](CLAUDE.md).

## Papers

* **Paper B (reproduced):** J. Przybytniowska, A. Żychowski and J. Mańdziuk, *Deep Learning for Acoustic Side-Channel Attacks on Keyboards. Sterile vs. Noisy Environments*, IJCNN 2026 ([`docs/ASCA_IJCNN2026.pdf`](docs/ASCA_IJCNN2026.pdf)).
  It introduces R-ASCA, keystrokes recorded on a MacBook in four environments (clean, outdoor, dishwasher, washing machine),
  and compares CNNs and vision transformers. Code and data:
  [przybytniowskaj/KeystrokeDetection](https://github.com/przybytniowskaj/KeystrokeDetection) (MIT).
* **Paper A (background):** S. A. Ayati, J. H. Park, Y. Cai and M. Botacin, *Making Acoustic Side-Channel Attacks on Noisy
  Keyboards Viable with LLM-Assisted Spectrograms' "Typo" Correction*, arXiv:2504.11622, 2025
  ([`docs/2504.11622.pdf`](docs/2504.11622.pdf)). It uses vision transformers for keystrokes and LLMs to correct mispredicted text.
* **Harrison et al. (dataset):** J. Harrison, E. Toreini and M. Mehrnezhad, *A Practical Deep Learning-Based Acoustic Side
  Channel Attack on Keyboards*, arXiv:2308.01074, 2023 ([`docs/2308.01074v1.pdf`](docs/2308.01074v1.pdf)). It provides the
  Phone and Zoom recordings ("Practical" in Paper B).

Parts of our code follow the authors' MIT-licensed code of Paper B; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Setup

Requires **Python 3.12**. Run from the project root.

**1. Create and activate a virtual environment** (`.venv/` is git-ignored):

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. (NVIDIA GPU only) install the CUDA build of PyTorch first.** Pick the command for your CUDA version at https://pytorch.org/get-started/locally/, for example:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Skip this step on a machine without an NVIDIA GPU; step 3 installs the CPU build.

**3. Install the project and its dependencies:**

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

To get exactly the versions that were tested, install from the lock file instead (CPU machines only: the lock file pins the CPU build of torch and would replace a CUDA build):

```bash
pip install -r requirements-lock.txt
pip install -e ".[dev]" --no-deps
```

**4. Download the data, build the processed data and run the tests:**

```bash
python scripts/fetch_data.py      # the authors' repo at the pinned commit, into data/raw/
python scripts/build_manifest.py
python scripts/preprocess.py
pytest
```

## Adding a dependency

Add it to `dependencies` in `pyproject.toml` (or to `dev` if only needed for tests), reinstall with `pip install -e ".[dev]"`, and refresh the lock file:

```bash
pip freeze --exclude-editable > requirements-lock.txt
```
