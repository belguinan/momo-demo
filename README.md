# Momo · Unified Multimodal Personality-Adaptive Assistant

**Master Big Data & Intelligence Artificielle — Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI & Pr. Youssef ES-SAADY

Live interactive demo: **[https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)**

---

## One Unified Fil Rouge Across Workshops 2 to 5

All four Momo versions share the exact same problem, dataset, and anti-leakage evaluation protocol — **ChaLearn First Impressions V2** (`6,000` train / `2,000` val / `2,000` test clips, `219` completely unseen speakers in test, Big Five **OCEAN** traits, **Audio + Text only**, zero camera/video):

| Version | Workshop & Architecture | Test `1 - MAE` | Pearson `r` | `R²` | Unseen (219) | Key Architectural Capability | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **Baseline** | Constant Train Mean | `88.14%` | `0.000` | `0.0%` | `88.24%` | Zero individual signal (naive floor) | — |
| **Momo v1** | **W2 · Multimodal Gated ResMLP** | `90.30%` | `0.556` | `31.1%` | `90.48%` | Learned modality gate (`66.6%` Audio / `33.4%` Text), Quantile scaling, Huber+Profile loss | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2** | **W3 · 2D-CNN Transfer (`ResNet-18/34 fp` + `TextCNN`)** | **`90.63%`** | **`0.595`** | **`35.5%`** | **`90.62%`** | Frequency-preserving `stride=(1,2)` 2D Mel spectrograms (`[Mel, Δ, Δ²]`) + Grad-CAM (`[+0.18%, +0.49%]` CI vs v1) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3** | **W4 · Disentangled PoE `MVAE / DB-VAE`** | `90.45%` | `0.573` | `33.0%` | `90.60%` | 2D ConvTranspose spectrogram reconstruction, missing-ASR imputation (`90.37%` audio-only), Real ESC-50 OOD (`0.905` AUROC) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4** | **W5 · Deep RL Policy (`PPO` + `Dueling DQN`)** | **`+2.23` Ret** | **`0.00` Whip** | **`1.3%` OOD err** | **`76.9%` Align** | Multi-turn MDP over 20-D OCEAN+OOD belief state (beats heuristic `+0.99`, eliminates persona whiplash) + Lab 2 `CartPole-v1` (`500/500`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| *Reference* | *Ouarka, Ait Baha, Es-Saady & El Hajji (2025, 194M)* | *`91.70%`* | — | — | — | *4-stream Full Video + Face + Audio (`90.05%`) + Text (`88.33%`)* | — |

## What's Inside This Repository

- `index.html` & `assets/`: Live interactive frontend served on GitHub Pages with Personality Profile Radar, Turn History, per-version live Architecture X-Ray, and 1-Click Probes (works on Chrome mic or any browser via Text/Probe mode).
- `notebooks/`: 4 standalone, executed, pedagogical Colab notebooks (French academic style, inline SVG diagrams, diagnostic ablations, multi-panel dashboards, and interactive test consoles).
- `notebooks/data/`: Compact (~3 MB) verified evaluation & visualization pack allowing every notebook to execute standalone in one click on any fresh Colab runtime.
