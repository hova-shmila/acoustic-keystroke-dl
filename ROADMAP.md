# Roadmap: Reproduce, then Extend

There is one key classifier, **CoAtNet**, used for all datasets. First we reproduce what the two papers did, then we extend their work where they stopped. Details for each step (settings, decisions, status) are in `CLAUDE.md`.

* **[A] EchoCrypt** (Ayati et al., 2025): Harrison data (Phone/Zoom), Gaussian noise, LLM correction (few-shot prompting, QLoRA Llama-3.2-3B), text metrics.
* **[B] R-ASCA** (Przybytniowska et al., IJCNN 2026): R-ASCA data (4 environments) plus three public clean datasets (Practical = Harrison, MKA, Noiseless), CoAtNet / MOAT / Swin, LLM correction with Gemini.

---

## Part 1: Reproduce the papers

### Step 1: CNN baseline (a check, not a result)
* A small CNN on `rasca_all × alnum36`.
* Its only job is to prove that training, evaluation, run folders and dashboards work before we spend GPU time. Run it locally on a small sample, then once on Colab.

### Step 2: CoAtNet on Paper B's data
* The same model as Paper B, built from scratch for 1×64×64 log-mel input (reference: `KeystrokeDetection/src/models/coatnet.py`). Their best model is CoAtNet-3 (76.4M parameters, [2,4,12,2] blocks).
* Their settings: AdamW, CosineAnnealingWarmRestarts, early stopping on val loss with patience 50, up to 1000 epochs.
* Reproduce their three result tables, each with both class sets (`alnum36`, `all63`), reporting mean ± std over several seeds:

| Paper B result | Train subset | Test on | Their number (Top-1) |
|---|---|---|---|
| Table I: noise-free benchmark | `public` (Practical + MKA + Noiseless) | `public` test, and Practical test alone | CoAtNet-3: 92.21% (36 keys), 90.94% (all keys); 95.23% on Practical alone |
| Table II: full R-ASCA | `rasca_all` | each R-ASCA environment | 84.72% overall (all keys), but from CoAtNet-4: the paper reports no CoAtNet-3 number for this table |
| Table III: asymmetric generalization | `rasca_clean` / `rasca_noisy` | clean and the three noisy environments | clean → noisy collapses to ~13% (all keys) |

* `public_rasca_clean` and `public_rasca_all` (public data + R-ASCA) are training groups in their code, but no reported result uses them. We keep them for the pretraining experiment (Extension 5).

### Step 3: CoAtNet on Harrison Phone/Zoom (Paper A's data)
* The same CoAtNet, trained separately on `harrison_phone` and `harrison_zoom`.
* Test with Gaussian noise at three levels, with the SNRs recalibrated to reach Paper A's ~95 / 85 / 70% character accuracy.
* Difference from Paper A: they used a ViT, and we use CoAtNet. Harrison et al. 2023 used CoAtNet on this data, so published numbers still exist to compare with.

### Step 4: Generated sentences
* Sentence audio built from keystroke clips: log-normal typing gaps (median ~200 ms), short fades, and one continuous background noise underneath. Train sentences use train clips only; test sentences use test clips only.
* Each sentence is saved with its text and the true position of every keystroke.
* Run CoAtNet on every keystroke and keep its top-k keys and probabilities. Joining the top-1 keys gives raw text with errors.

### Step 5: LLM correction (Paper A)
* **Few-shot prompting:** give a strong LLM a few examples of corrupted text paired with the correct text, and have it output only the corrected text.
* **QLoRA fine-tuning of Llama-3.2-3B:** train it on pairs of CoAtNet's raw output on *train* sentences and the true sentence.
* Text metrics as in Paper A: CER, WER, Levenshtein distance, BLEU, ROUGE-1/2/L and METEOR, measured before and after correction.

---

## Part 2: Extensions (what neither paper does)

| # | Extension | Why it's new |
|---|---|---|
| 1 | **Leakage checks:** a silence-only test, a time-ordered split, leave-one-environment-out | Both papers split clips from the same recording across train and test, so their accuracy may be inflated. We measure by how much. |
| 2 | **LLM correction under real noise** (R-ASCA environments) | Paper A tested correction only with synthetic Gaussian noise on clean Harrison data. |
| 3 | **Top-k candidates to the LLM**, not only the top-1 text | The LLM can choose among likely keys, which helps with quiet keys and keys close together. |
| 4 | **Peak detection on sentence audio**, not only the known keystroke positions | A more honest attack, since an attacker doesn't know where the keystrokes are. |
| 5 | **Small-data experiments**, one at a time | Noise mixing, mixup, class balancing, pretraining on `public` then fine-tuning on R-ASCA, and a **pretrained audio model** (AudioSet: AST / PANNs / BEATs, or ImageNet CoAtNet from `timm`) vs CoAtNet-3 from scratch (literature check first). |
| 6 | **Cross-dataset test:** train on R-ASCA, test on Harrison | A different keyboard and microphone. |
| 7 | **n-gram next-word predictor** | In the project scope, and not in either paper. |