# Roadmap: Reproduce, then Extend

One key classifier, **CoAtNet-3**, for every dataset and experiment (no CNN, MOAT, Swin or ViT runs). First we reproduce what the two papers did, then we extend their work where they stopped. Details for each step (settings, decisions, status) are in `CLAUDE.md`.

* **[A] EchoCrypt** (Ayati et al., 2025): Harrison data (Phone/Zoom), synthetic Gaussian noise, LLM correction (few-shot prompting, QLoRA Llama-3.2-3B), text metrics. Their classifier is a ViT; we use CoAtNet-3.
* **[B] R-ASCA** (Przybytniowska et al., IJCNN 2026): R-ASCA data (4 environments) plus three public clean datasets (Practical = Harrison, MKA, Noiseless), CoAtNet-3, LLM correction with Gemini.

No sentence audio is generated and there is no sentence-level model: the LLM corrects text built from per-keystroke predictions.

**Rule:** training and experiments are judged on val; the test split is used once per final model (`scripts/test.py --final`).

---

## Part 1: Reproduce the papers

### Step 1: CoAtNet-3 on Paper B's data (code built Nov 25 2026, not trained yet)
* As in the authors' **code** (where it disagrees with their paper, the code wins): their `bigger` CoAtNet-3 (76.4M parameters) with their attention layout, Adam (L2 0.05), CosineAnnealingLR (T_max 20), lr 1e-4, their spectrograms (whole clip, waveform z-score, log2, 64×64) and augmentation (time stretch, masks), best epoch by val accuracy, patience 51, up to 1500 epochs, seed 42. Config: `configs/train_coatnet3.yaml` + `configs/features_rasca.yaml`.
* One model per training subset and class set (8 models), several seeds each, reported as mean ± std. Targets: their CoAtNet-3 test top-1 from `notebooks/evaluation.ipynb`:

| Paper B result | Train subset | alnum36 | all63 |
|---|---|---|---|
| Table I: noise-free benchmark | `public` (Practical + MKA + Noiseless) | 92.21 | 90.94 |
| Table II: full R-ASCA | `rasca_all` | 74.70 | 84.45 |
| Table III: trained on clean, tested on noisy | `rasca_clean` | 4.95 | 11.17 |
| Table III: trained on noisy, tested on clean | `rasca_noisy` | 18.00 | 72.78 |

* **First run:** `public` × `all63` (target 90.94%). If it lands far off, fix that before training the other seven.

### Step 2: CoAtNet-3 on Harrison Phone and Zoom (Paper A's setup)
* Train CoAtNet-3 separately on `harrison_phone` and `harrison_zoom` (Paper A keeps them apart).
* Test with synthetic Gaussian noise at three levels per set. Paper A chose its noise levels so the classifier reaches about 95 / 85 / 70% character accuracy. Our spectrograms differ from theirs, so their exact noise amounts don't carry over: we pick our own SNRs that give the same three accuracies (on val), then use those levels for the LLM step.

### Step 3: LLM correction (Papers A and B)
* **Input text:** for each sentence of a text corpus, take one clip per character, classify it, and join the predicted keys. No audio is built; the errors are the classifier's own (mostly adjacent and quiet keys).
* **Few-shot prompting:** a strong LLM gets a few corrupted → correct examples and outputs only the corrected text.
* **QLoRA fine-tuning of Llama-3.2-3B** on corrupted → correct pairs. These pairs must not come from clips the classifier was trained on (it is near-perfect on them): use val clips or noise levels from Step 2.
* **Text metrics** as in Paper A: CER, WER, Levenshtein distance, BLEU, ROUGE-1/2/L and METEOR, before and after correction.

### Step 4: Final test
* Each final model is evaluated on test once (`scripts/test.py <run folder> --final`).

---

## Part 2: Extensions (what neither paper does)

| # | Extension | Why it's new |
|---|---|---|
| 1 | **Leakage checks:** a silence-only test, a time-ordered split, leave-one-environment-out | Both papers split clips from the same recording across train and test, so their accuracy may be inflated. We measure by how much. |
| 2 | **LLM correction under real noise** (R-ASCA environments) | Paper A tested correction only with synthetic Gaussian noise on clean Harrison data. |
| 3 | **Top-k candidates to the LLM**, not only the top-1 text | The LLM can choose among likely keys, which helps with quiet keys and keys close together. |
| 4 | **Small-data experiments**, one at a time | Mixup, class balancing, Gaussian noise in training, pretraining on `public` then fine-tuning on R-ASCA, ImageNet-pretrained CoAtNet weights vs from scratch. |
| 5 | **Cross-dataset test:** train on R-ASCA, test on Harrison | A different keyboard and microphone. |
| 6 | **n-gram next-word predictor** | In the project scope, and not in either paper. |
