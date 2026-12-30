# Momo · Personality-Adaptive Voice Assistant

**Master Big Data & Intelligence Artificielle · Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI & Pr. Youssef ES-SAADY

- **Live interactive demo:** [https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)
- **Full comparison notebook (v1 to v4 + v2+):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb)

## What This Project Does

Momo listens to a short spoken message (or reads a typed message), estimates the speaker's five Big Five (**OCEAN**) personality impressions, and adapts its tone in real time.

Instead of building separate unrelated projects for each workshop, **every version improves the exact same assistant on the same dataset** (**ChaLearn First Impressions V2**: `6,000` train / `2,000` validation / `2,000` test clips, including `219` completely unseen speakers):

1. **Momo v1 (Workshop 2 · MLP)** — First working baseline from summary voice and text features (`90.30%`).
2. **Momo v2 (Workshop 3 · CNN Transfer)** — Turns the voice into a 2D sound image (spectrogram) and uses pretrained ResNet models plus a text CNN (`90.63%`, best live CPU accuracy).
3. **Momo v3 (Workshop 4 · Generative VAE)** — Reconstructs the voice spectrogram to catch non-speech noise (sirens, silence) and keeps working even when the transcript is empty (`90.43%`, `0.893` noise AUROC).
4. **Momo v4 (Workshop 5 · Deep RL)** — Uses reinforcement learning to keep Momo's tone steady over a multi-turn conversation and ignore brief noises (`+1.72` return, `0.01` sudden tone flips, `97.1%` siren block).
5. **Momo v2+ (Offline GPU Extension)** — Tests pretrained foundation models without a camera (`91.13%`), then with all 4 video streams (`92.28%`, `92.19%` with a single `6.62M`-parameter Cross-Attention Transformer).

## Benchmark Summary (ChaLearn V2 Test · 2,000 clips)

| Version | Model | Test `1 - MAE` | Pearson `r` | Unseen (`219`) | What It Adds | Colab Notebook |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Baseline** | Constant train mean | `88.14%` | `0.000` | `88.24%` | Naive floor (ignores speaker) | - |
| **Momo v1 (W2)** | Voice + Text MLP | `90.30%` | `0.556` | `90.48%` | Balances `67%` voice and `33%` text | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2 (W3)** | ResNet-18/34 + TextCNN | **`90.63%`** | **`0.595`** | **`90.62%`** | Best live CPU accuracy + Grad-CAM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3 (W4)** | Generative VAE (MVAE) | `90.43%` | `0.571` | `90.58%` | `0.893` noise AUROC, `90.36%` without text | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4 (W5)** | Deep RL (PRL + PPO) | **`+1.72` score** | **`0.01` flips** | **`97.1%` sirens** | Steady multi-turn tone + CartPole `500/500` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| **Momo v2+ (Voice+Text)** | Pretrained speech + text (GPU) | `91.13%` | `0.648` | `91.44%` | Camera-free ceiling (`R² = 42.1%`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| *Reference* | *Ouarka et al. (2025, 194M)* | *`91.70%`* | - | - | *Case study paper (4 video streams)* | - |
| **Momo v2+ (WideXAttn)** | Cross-Attn Transformer (`6.62M`) | `92.19%` | `0.740` | `92.17%` | Single 4-stream neural model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| **Momo v2+ (4-Stream)** | WideXAttn + ResMLP + MKL-KRR | **`92.28%`** | **`0.748`** | **`92.28%`** | Full 4-stream model (`R² = 56.0%`, CI `[92.12%, 92.44%]`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |

## Repository Structure

- `index.html` & `assets/` — Live web interface on GitHub Pages. Switch between `v1`, `v2`, `v3`, and `v4` at any time, inspect the Big Five radar, test 1-click presets or noise probes, and review turn history.
- `notebooks/` — Five standalone French Colab notebooks (`v1` through `v4` plus the unified comparison notebook). Every notebook downloads its evaluation data automatically and runs end to end on a fresh Colab session.
- `notebooks/data/` — Saved predictions, metrics, and compact checkpoints used by the notebooks.
