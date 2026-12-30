# Momo · Unified Multimodal Personality-Adaptive Assistant

**Master Big Data & Intelligence Artificielle · Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI & Pr. Youssef ES-SAADY

Live interactive demo: **[https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)**

## One Unified Fil Rouge Across Workshops 2 to 5

All four Momo versions share the exact same problem, dataset, and anti-leakage evaluation protocol: **ChaLearn First Impressions V2** (`6,000` train / `2,000` val / `2,000` test clips, `219` completely unseen speakers in test, Big Five **OCEAN** traits, **Audio + Text only**, zero camera/video):

| Version | Workshop & Architecture | Test `1 - MAE` | Pearson `r` | `R²` | Unseen (219) | Key Architectural Capability | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Baseline** | Constant Train Mean | `88.14%` | `0.000` | `0.0%` | `88.24%` | Zero individual signal (naive floor) | - |
| **Momo v1** | **W2 · Multimodal Gated ResMLP** | `90.30%` | `0.556` | `31.1%` | `90.48%` | Learned modality gate (`66.6%` Audio / `33.4%` Text), Quantile scaling, Huber+Profile loss | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2** | **W3 · 2D-CNN Transfer (`ResNet-18/34 fp` + `PureTextCNN`)** | **`90.63%`** | **`0.595`** | **`35.5%`** | **`90.62%`** | Frequency-preserving `stride=(1,2)` 2D Mel spectrograms (`[Mel, Δ, Δ²]`) + Grad-CAM (`[+0.18%, +0.49%]` CI vs v1) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3** | **W4 · Disentangled PoE `MVAE` (deployed) / `DB-VAE`** | `90.43%` | `0.571` | `32.8%` | `90.58%` | 2D ConvTranspose reconstruction, missing-ASR imputation (`90.36%` audio-only), Real ESC-50 OOD (`0.893` AUROC; DB-VAE variant `90.45%`, `0.905` AUROC) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4** | **W5 · Deep RL (`PRL + 2-Phase Align PPO` vs `Dueling DQN`)** | **`+0.71` Ret** | **`0.002` Whip** | **`99.3%` Siren** | **`90.5%` Replay** | Multi-turn MDP over 20-D OCEAN+OOD belief state: Pedagogical RL + 2-Phase Alignment PPO + 4-pillar safety & 24-turn horizon evaluation + Lab 2 `CartPole-v1` (`500/500`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| *Reference* | *Ouarka, Ait Baha, Es-Saady & El Hajji (2025, 194M)* | *`91.70%`* | - | - | - | *4-stream Full Video + Face + Audio (`90.05%`) + Text (`88.33%`)* | - |

## What Is Inside This Repository

- `index.html` & `assets/`: Minimalist live interactive frontend served on GitHub Pages with 1-click version switching (`v1` to `v4`), Personality Profile Radar, Turn History, per-version live Architecture X-Ray, 1-Click Probes, and Unified Benchmark modal.
- `notebooks/`: 4 standalone, executed Colab notebooks in clear French prose with inline SVG architecture diagrams, diagnostic ablations, readable landscape charts, and interactive test cells.
- `notebooks/data/`: Verified evaluation and visualization pack allowing every notebook to run standalone on any fresh Colab runtime.
