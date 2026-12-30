# Momo · Unified Multimodal Personality-Adaptive Assistant

**Master Big Data & Intelligence Artificielle · Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI & Pr. Youssef ES-SAADY

Live interactive demo: **[https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)**  
Master Benchmark Handout (v1 to v4): [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb)

## One Unified Fil Rouge Across Workshops 2 to 5

All four Momo versions share the exact same problem, dataset, and anti-leakage evaluation protocol: **ChaLearn First Impressions V2** (`6,000` train / `2,000` val / `2,000` test clips, `219` completely unseen speakers in test, Big Five **OCEAN** traits, **Audio + Text only**, zero camera/video):

| Version | Workshop & Architecture | Test `1 - MAE` | Pearson `r` | `R²` | Unseen (219) | Key Architectural Capability | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Baseline** | Constant Train Mean | `88.14%` | `0.000` | `0.0%` | `88.24%` | Zero individual signal (naive floor) | - |
| **Momo v1** | **W2 · Multimodal Gated ResMLP** | `90.30%` | `0.556` | `31.1%` | `90.48%` | Learned modality gate (`66.6%` Audio / `33.4%` Text), Quantile scaling, Huber+Profile loss | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2** | **W3 · 2D-CNN Transfer (`ResNet-18/34 fp` + `PureTextCNN`)** | **`90.63%`** | **`0.595`** | **`35.5%`** | **`90.62%`** | Frequency-preserving `stride=(1,2)` 2D Mel spectrograms (`[Mel, Δ, Δ²]`) + Grad-CAM (`[+0.18%, +0.49%]` CI vs v1) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3** | **W4 · Disentangled PoE `MVAE` (deployed) / `DB-VAE`** | `90.43%` | `0.571` | `32.8%` | `90.58%` | 2D ConvTranspose reconstruction, missing-ASR imputation (`90.36%` audio-only), Real ESC-50 OOD (`0.893` AUROC; DB-VAE variant `90.45%`, `0.905` AUROC) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4** | **W5 · Deep RL (`PRL + C5-Symmetric PPO` vs `Dueling DQN`)** | **`+1.72` Ret** | **`0.01` Whip** | **`97.1%` Siren** | **`86.8%` Replay** | Multi-turn MDP over balanced relative OCEAN+OOD state (`rel_z`): Pedagogical RL + C5 cyclic symmetry (Val-selected, `P=1.000` CI vs all baselines, balanced `11.6%-23.8%` across all 5 traits) + Lab 2 `CartPole-v1` (`500/500`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| **Momo v2+ (Audio+Text)** | **GPU Foundation Speech+Text (`WavLM` + `W2V-Emo` + `BGE` + `v2`)** | `91.13%` | `0.648` | `42.1%` | `91.44%` | Camera-free foundation ceiling (`[+0.38%, +0.60%]` paired CI vs v2, `P=1.000`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| *Reference* | *Ouarka, Ait Baha, Es-Saady & El Hajji (2025, 194M)* | *`91.70%`* | - | - | - | *4-stream Full Video + Face (`91.05%`) + Scene (`91.19%`) + Audio (`90.05%`) + Text (`88.33%`)* | - |
| **Momo v2+ (`WideXAttn`)** | **4-Stream Cross-Attention Transformer (`6.62M` trainable)** | `92.19%` | `0.740` | `54.9%` | `92.17%` | Single pure PyTorch neural model (`95% CI [92.03%, 92.35%]`) over frozen Vision+Face+Speech+Text foundations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| **Momo v2+ (4-Stream)** | **4-Stream Multimodal (`WideXAttn` + `ResMLP` + `MKL-KRR`)** | **`92.28%`** | **`0.748`** | **`56.0%`** | **`92.28%`** | Text `89.05%`, Audio `91.13%`, Face `91.60%`, Scene `91.75%`, 4-Stream `95% CI [92.12%, 92.44%]` (`O 92.16 · C 92.94 · E 92.31 · A 91.99 · N 92.02`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |

## What Is Inside This Repository

- `index.html` & `assets/`: Minimalist live interactive frontend served on GitHub Pages with seamless live version switching (`v1` to `v4`), Personality Profile Radar, Turn History, per-version live Architecture X-Ray, 1-Click Sentiment & OOD Probes, and Unified Benchmark modal.
- `notebooks/`: 1 Master Benchmark Handout (`momo-benchmark-v1-to-v4-colab.ipynb`) + 4 standalone executed workshop Colab notebooks in clear French prose with inline SVG architecture diagrams, diagnostic ablations, readable landscape charts, and interactive test cells.
- `notebooks/data/`: Verified evaluation and visualization pack allowing every notebook to run standalone on any fresh Colab runtime.
