# Momo · Personality-Adaptive Multimodal Voice Assistant

**Master Big Data & Intelligence Artificielle · Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI & Pr. Youssef ES-SAADY  
**Case Study :** Case 3 (`ChaLearn First Impressions V2`, Ouarka et al., 2025)

- **Live interactive deployment:** [https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)
- **Master comparative benchmark (v1 → v4 + v2+):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb)

## Project Overview & System Conception

Momo is a personality-adaptive conversational assistant designed incrementally across four Deep Learning workshops on a single strict experimental protocol (**ChaLearn First Impressions V2**: `6,000` train / `2,000` validation / `2,000` held-out test clips, including `219` completely unseen speakers, with zero test leakage). Each workshop addresses a concrete limitation of the preceding architecture while preserving the same data splits and evaluation metrics (`1 - MAE`, Pearson `r`, `R²`, paired 95% bootstrap confidence intervals, and `100` real ESC-50 non-speech audio perturbations):

1. **Momo v1 (Workshop 2 · MLP Foundations)** — Decoupled residual audio (`994 D`) and text (`298 D`) encoders with a learned modality fusion gate (`537,105` params; `66.6%` audio / `33.4%` text), AdamW + Dropout (`0.35`), and composite Huber + profile-cosine loss (`90.30%`, `r = 0.556`).
2. **Momo v2 (Workshop 3 · Deep Vision & Transfer Learning)** — Converts 15 s speech into 3-channel Log-Mel spectrograms (`128 × 300`), adapts pretrained `ResNet-18/34` with frequency-preserving `stride=(1, 2)` stems plus a multi-scale `1D TextCNN` (`35.7 M` params), and adds OCEAN Grad-CAM interpretability (`90.63%`, `r = 0.595`, best live CPU accuracy).
3. **Momo v3 (Workshop 4 · Deep Generative Models)** — Disentangled Multimodal Product-of-Experts VAE (`z_pers = 48`, `z_ac = 48`, `1.25 M` params per seed) with 2D spectrogram reconstruction for real ESC-50 out-of-distribution gating (`0.893` AUROC for MVAE, `0.905` for DB-VAE) and missing-transcript imputation (`90.36%` at `0%` text).
4. **Momo v4 (Workshop 5 · Deep Reinforcement Learning)** — Multi-turn dialogue policy (`ActorCriticDialoguePolicy`, `20,359` params) coupling `v2` perception and `v3` OOD gating over a relative-calibrated `20 D` belief state (`rel_z`), trained via Pedagogical RL + cyclic $C_5$ symmetry + PPO (`+1.72` return, `0.01` tone flips/conversation, `97.1%` siren/silence refusal, `86.8%` blunder recovery, plus `500/500` CartPole-v1 validation).
5. **Momo v2+ (Offline 4-Stream GPU Extension)** — Quantifies modern pretrained speech/text representations without a camera (`91.13%`, `r = 0.648`), then 4-stream multimodal fusion (Scene, Face, Audio, Text across `18` blocks / `18,718 D`) using `WideCrossAttentionPersonalityModel` (`6,619,566` params: `92.19%`) and full `Momo v2+` (`92.28%`, `r = 0.748`, `R² = 56.0%`, `92.28%` on the `219` unseen speakers).

## Benchmark Summary (ChaLearn First Impressions V2 Held-Out Test · 2,000 clips)

| Version | Architecture | Params | Test `1 - MAE` | Pearson `r` | Unseen (`219`) | Key Contribution | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Baseline** | Constant train mean | `5` | `88.14%` | `0.000` | `88.24%` | Zero-learning floor | - |
| **Momo v1 (W2)** | `MultimodalPersonalityMLP` | `537 k` (`16.2 M` ens.) | `90.30%` | `0.556` | `90.48%` | Learned `67% / 33%` gate + Huber/profile loss | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2 (W3)** | `ResNet-18/34 fp` + `TextCNN` | `35.7 M` | **`90.63%`** | **`0.595`** | **`90.62%`** | Best live CPU accuracy + OCEAN Grad-CAM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3 (W4)** | `DisentangledMultimodalVAE` | `1.25 M` (`3.75 M` ens.) | `90.43%` | `0.571` | `90.58%` | `0.893` ESC-50 AUROC + `90.36%` without text | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4 (W5)** | `ActorCriticDialoguePolicy` (PRL+PPO) | `20,359` | **`+1.72` ret.** | **`0.01` flips** | **`97.1%` sirens** | Balanced multi-turn dialogue + 4-pillar audit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| **Momo v2+ (Audio+Text)** | Pretrained speech + text (GPU) | `2.34 M` (head) | `91.13%` | `0.648` | `91.44%` | Camera-free upper bound (`R² = 42.1%`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| *Reference* | *Ouarka et al. (2025, 4-stream)* | *`194.0 M`* | *`91.70%`* | - | - | *Case study paper (Text `88.33%`, Audio `90.05%`)* | - |
| **Momo v2+ (WideXAttn)** | `WideCrossAttentionPersonalityModel` | `6.62 M` | `92.19%` | `0.740` | `92.17%` | Single 4-stream Transformer (`CI [92.03%, 92.35%]`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| **Momo v2+ (4-Stream)** | `WideXAttn` + `ResMLP` + `MKL-KRR` | `6.62 M` + kernels | **`92.28%`** | **`0.748`** | **`92.28%`** | Full 4-stream fusion (`R² = 56.0%`, `CI [92.12%, 92.44%]`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |

## Repository Structure

- `index.html` & `assets/` — Minimalist live web interface hosted on GitHub Pages, backed by the live inference service (`v1`, `v2`, `v3`, and `v4` switching, real-time OCEAN profile, noise probes, and turn history).
- `notebooks/` — Five standalone French Google Colab notebooks (`v1` through `v4` plus the unified synthesis benchmark) featuring system-design and layer-by-layer architecture diagrams, typed modular PyTorch implementations, paired bootstrap tests, failure-case audits, and zero-setup artifact loading.
- `notebooks/data/` — Frozen evaluation predictions, benchmark summaries, and compact PyTorch checkpoints consumed automatically by the notebooks.
