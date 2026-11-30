# Identification automatique de la langue parlée — SVM & MLP

Reconnaître la langue parlée (**Anglais / Français**) à partir d'un extrait audio de **3 secondes**,
en combinant des paramètres **acoustiques**, **prosodiques** et **phonétiques**, puis en comparant un
**SVM** (noyau RBF) et un **MLP**.

*Spoken language identification (English vs French) from 3 s audio windows: noise reduction, MFCC/prosodic/formant features, SVM vs MLP.*

## Pipeline

```
audio 16 kHz → débruitage → détection de la parole → fenêtres 3 s → trames 20 ms
            → 20 paramètres / trame → moyenne + écart-type (40 / fenêtre)
            → séparation chronologique 70/30 → SVM (RBF) + MLP
```

| Étape | Détail |
|---|---|
| Réduction du bruit | passe-haut Butterworth 80 Hz + soustraction spectrale (`noisereduce`, profil de bruit estimé sur les pauses) |
| Détection de la parole | énergie + durée : suppression des fenêtres majoritairement silencieuses |
| Découpage | fenêtres de 3 s (48 000 échantillons) → 150 trames de 20 ms (320 échantillons) |
| Acoustiques | 13 MFCC, taux de passage par zéro (ZCR) |
| Prosodiques | énergie (RMS), intensité (dB), fréquence fondamentale F0 (YIN) |
| Phonétiques | formants F1, F2, F3 (LPC) |
| Évaluation | séparation **chronologique** 70 % / 30 % (évite la fuite de données entre fenêtres voisines), hyperparamètres par validation croisée 5 plis |

## Résultats

| Modèle | Validation croisée | Test (30 % jamais vus) |
|---|---|---|
| SVM (RBF, C = 0.1) | 99.88 % | 100 % |
| MLP (128 → 64) | 99.52 % | 100 % |

**Limite :** un seul locuteur par langue. Le modèle peut donc apprendre en partie la voix et les
conditions d'enregistrement, et pas uniquement la langue. Une évaluation robuste demanderait plusieurs
locuteurs par langue, testés sur des locuteurs absents de l'apprentissage.

## Fichiers

- `projet_langues.ipynb` : notebook complet, déjà exécuté (résultats et figures visibles)
- `parametres_2langues.csv` : base de paramètres (1 ligne = 1 fenêtre de 3 s, 40 paramètres + classe ; 0 = Anglais, 1 = Français)

Les fichiers audio sont dans `../audio/originaux/`.

## Exécution

**Google Colab :** uploader `Babbitt_10_lewis_64kb.mp3` et `francais.mp3` (dossier `audio/originaux/` du dépôt) dans `/content`, décommenter
`!pip install -q librosa noisereduce` dans la première cellule de code, puis *Exécution → Tout exécuter* (~3-5 min).

**En local :** lancer le notebook depuis ce dossier ; il lit les fichiers audio dans `../audio/originaux/`.

```bash
pip install librosa noisereduce scikit-learn pandas matplotlib seaborn tqdm
```

**Changer de langues :** modifier uniquement le dictionnaire `LANGUES` (cellule 1), par exemple
`0: ("Arabe", "arabic.mp3")`.

## Références

Cours de Yassine Ben Ayed (ISIMS Sfax) : *Reconnaissance automatique de la parole* et
*Identification automatique des langues*.
