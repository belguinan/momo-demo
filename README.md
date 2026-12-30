# Momo · Assistant vocal adaptatif à la personnalité

**Master Big Data & Intelligence Artificielle · Université Ibn Zohr (2026/2027)**  
**Réalisé par :** Belguinan Noureddine  
**Encadré par :** Pr. Mohamed EL HAJJI et Pr. Youssef ES-SAADY  
**Étude de cas :** Étude de cas n° 3 (ChaLearn First Impressions, Ouarka et al., 2025)

- **Démonstration interactive en direct :** [https://belguinan.github.io/momo-demo/](https://belguinan.github.io/momo-demo/)
- **Synthèse des résultats et réflexion (Video-Article) :** [PDF](reports/synthese-resultats-reflexion-momo.pdf) · [DOCX](reports/synthese-resultats-reflexion-momo.docx)
- **Déclaration relative à l'utilisation de l'IA générative :** [PDF](reports/declaration-utilisation-ia-momo.pdf) · [DOCX](reports/declaration-utilisation-ia-momo.docx)
- **Notebook Benchmark comparatif (v1 → v4 et v2+) :** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb)

---

## Vue d'ensemble du projet

**Momo** est un assistant vocal qui estime les impressions de personnalité Big Five (OCEAN) en temps réel et adapte son registre conversationnel et vocal sans caméra. Les quatre ateliers du module ont été unifiés sur un protocole expérimental unique sans fuite de données (**ChaLearn First Impressions** : `6 000` clips d'entraînement, `2 000` de validation, `2 000` de test gelé dont `219` locuteurs inédits, plus `100` sons non vocaux réels ESC-50) :

1. **Momo v1 (Workshop 2 · MLP)** — Encodeurs résiduels séparés audio (`994 D`) et texte (`298 D`) avec porte de pondération apprise (`537 105` paramètres ; `66,6 %` voix / `33,4 %` texte) : **`90,30 %`**, `r = 0,556`.
2. **Momo v2 (Workshop 3 · CNN 2D transférés)** — Spectrogrammes Log-Mel 3 canaux `(3, 128, 300)` analysés par `ResNet-18/34` à pas anisotrope `stride=(1, 2)` + `TextCNN` multi-échelles (`35,7 M` paramètres) et explicabilité Grad-CAM : **`90,63 %`**, `r = 0,595` (meilleur modèle CPU déployé).
3. **Momo v3 (Workshop 4 · VAE génératif)** — Auto-encodeur variationnel multimodal factorisé (`z_pers = 48 D` en produit d'experts, `z_ac = 48 D`, `1,25 M` paramètres par graine) avec décodeur 2D : **`90,43 %`** (`90,36 %` sans texte) et **`0,893` AUROC** sur 100 bruits ESC-50.
4. **Momo v4 (Workshop 5 · Deep RL)** — Politique acteur-critique (`20 359` paramètres) exploitant la perception `v2` et l'alerte bruit `v3` sur un état calibré `rel_z` (`20 D`), entraînée par Pedagogical RL + symétrie cyclique $C_5$ + PPO : retour **`+1,72`**, **`0,01`** bascule/dialogue, **`97,1 %`** de rejet des sirènes et **`86,8 %`** de reprise après erreur.
5. **Momo v2+ (Extension GPU 4 flux)** — Mesure le plafond sans caméra avec encodeurs vocaux modernes (**`91,13 %`**, `r = 0,648`), puis atteint **`92,19 %`** avec le Transformer unique `WideXAttn` (`6,62 M` paramètres, 29× plus compact que la référence `194 M`) et **`92,28 %`** en fusion 4 flux (`r = 0,748`, `R² = 56,0 %`, `92,28 %` sur les `219` locuteurs inédits).

---

## Comparaison homogène sur ChaLearn Test (2 000 clips)

| Modèle | Entrées (matériel) | Architecture | Paramètres | Test `1 - MAE` | Pearson `r` | Inédits (`219`) | Notebook Colab |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Constante | Aucune (CPU) | Moyenne train | `5` | `88,14 %` | `0,000` | `88,24 %` | — |
| **Momo v1 (W2)** | Voix+Txt (CPU) | MLP résiduel à porte | `537 k` | `90,30 %` | `0,556` | `90,48 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v1-mlp-colab.ipynb) |
| **Momo v2 (W3)** | Voix+Txt (CPU) | ResNet-18/34 fp + TextCNN | `35,7 M` | `90,63 %` | `0,595` | `90,62 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v2-cnn-transfer-colab.ipynb) |
| **Momo v3 (W4)** | Voix+Txt (CPU) | MVAE (PoE + décodeur 2D) | `1,25 M` | `90,43 %` | `0,571` | `90,58 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v3-dbvae-colab.ipynb) |
| **Momo v4 (W5)*** | Voix+Txt (CPU) | Pile v2+v3 + Politique RL | `20 359` | `90,63 %` | `0,595` | `90,62 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-v4-rl-policy-colab.ipynb) |
| v2+ Voix+Txt | Voix+Txt (GPU) | WavLM + W2V-Emo + BGE | `2,34 M` | `91,13 %` | `0,648` | `91,44 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| *Ouarka (2025)* | *4 flux vidéo* | *ViT+VGG+VGGish+LSTM* | *`194,0 M`* | *`91,70 %`* | *N/P* | *N/P* | — |
| v2+ WideXAttn | 4 flux (GPU) | Transformer Cross-Attn | `6,62 M` | `92,19 %` | `0,740` | `92,17 %` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |
| **v2+ Complet** | 4 flux (GPU) | WideXAttn + ResMLP + MKL | `6,62 M` | **`92,28 %`** | **`0,748`** | **`92,28 %`** | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/belguinan/momo-demo/blob/main/notebooks/momo-benchmark-v1-to-v4-colab.ipynb) |

*\*Momo v4 s'appuie sur la perception de `v2` pour la régression et ajoute un contrôleur de dialogue multi-tours évalué ci-dessous sur 1 000 conversations de 8 tours avec 18 % de bruits ESC-50 réels :*

| Contrôleur de dialogue (8 tours, 1 000 conv.) | Retour moyen | Bascules / conv. | Erreur OOD globale | Taux d'adaptation |
| :--- | :---: | :---: | :---: | :---: |
| Règle gloutonne (v1) | `-3,65` | `2,85` | `100,0 %` | `100,0 %` |
| Toujours Neutre | `-0,29` | `0,00` | `0,0 %` | `0,0 %` |
| Heuristique manuelle (v2 / v3) | `+0,09` | `0,13` | `40,5 %` | `55,2 %` |
| PPO seul | `+0,62` | `0,08` | `25,4 %` | `56,9 %` |
| Double Dueling DQN | `+0,64` | `0,18` | `21,6 %` | `70,5 %` |
| **Momo v4 (PRL + C5 + PPO)** | **`+1,72`** | **`0,01`** | **`17,6 %`** | `78,1 %` |

---

## Structure du dépôt

- `index.html` et `assets/` — Interface web déployée sur GitHub Pages (bascule directe `v1` à `v4`, explorateur d'architectures couche par couche, modal Benchmark, tests vocaux et textuels en direct).
- `src/` — Code source Python de production (`live_demo.py`, `momo_unified.py`, `extract_audio.py`, `personality_pipeline.py`, `project_notes.txt`).
- `notebooks/` — Les 5 notebooks Google Colab reproductibles (`v1`, `v2`, `v3`, `v4` et benchmark global) et leurs artéfacts compacts dans `notebooks/data/`.
- `reports/` — Livrables finaux rédigés en PDF et DOCX (synthèse critique au format Video-Article et déclaration d'utilisation de l'IA générative).
