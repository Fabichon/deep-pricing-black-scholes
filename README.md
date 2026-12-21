# 🧠 Deep Pricing : Approximation de Black-Scholes par Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fabichon/deep-pricing-black-scholes/blob/master/Deep_Pricing_Black_Scholes_NN.ipynb)

## 📊 Description

Ce projet démontre l'utilisation du **Deep Learning** pour approximer la formule de **Black-Scholes** et pricer des options financières de manière quasi-instantanée. Développé dans le cadre d'un portfolio Quant/Data Science pour candidatures en banque d'investissement.

### 🎯 Objectifs

- **Approximation précise** : Reproduire la formule analytique avec un **R² = 0.999987** (RMSE = 0.0848 €, MAE = 0.0640 €)
- **Accélération computationnelle** : Inférence GPU par lot **×5,75 à ×11,88 plus rapide** que Black-Scholes vectorisé (SciPy) et **×19,01 plus rapide** que le même réseau sur CPU
- **Généralisation** : Performance stable sur 12 000 options non vues (test set)

## 🚀 Résultats Clés (NVIDIA GeForce RTX 3090)

- ✅ **R² Score** : **`0.999987`** (explique 99,9987 % de la variance)
- ✅ **Erreur absolue** : **RMSE = `0.0848 €`**, **MAE = `0.0640 €`** (MAE `0.0631 €` sur 100 000 options de benchmark)
- ✅ **Erreur relative** : médiane **`0.331%`** | MAPE **`0.537%`** (`Call ≥ 1€`) / **`0.296%`** (`Call ≥ 5€`)
- ✅ **Erreurs relatives < 1%** : **`96.85%`** sur `Call ≥ 5€` | **`87.64%`** sur `Call ≥ 1€` | `71.07%` en global *(19,8 % des options sont `< 1€`, deep OTM)*
- ✅ **Benchmark (100 000 options, médiane sur 20 runs)** :
  - **NN GPU (pur, float32)** : **`1.20 ms`** (`83,6 M ops/s`) — **×5,73 vs BS**, **×13,13 vs NN CPU**
  - **NN GPU (+ copie `.cpu().numpy()`)** : **`1.28 ms`** (`78,1 M ops/s`) — **×5,35 vs BS**
  - **Black-Scholes (SciPy vectorisé, float64)** : `6.85 ms` (`14,6 M ops/s`)
  - **NN CPU (float32)** : `15.70 ms` (`6,4 M ops/s`) — plus lent que SciPy vectorisé sur CPU
- ✅ **Passage à l'échelle (GPU pur vs SciPy, médiane sur 10 runs)** :
  - `100 000` options : **×5,60** (`6.66 ms` → `1.19 ms`)
  - `1 000 000` options : **×10,93** (`92.21 ms` → `8.44 ms`)
  - `10 000 000` options : **×11,82** (`896.80 ms` → `75.86 ms`)
- ✅ **Greeks via PyTorch `autograd`** (sans ré-entraînement) :
  - **Delta ($\partial C/\partial S$)** : **`R² = 0.997480`**, `MAE = 0.01268`
  - **Vega ($\partial C/\partial \sigma$)** : **`R² = 0.987434`**, `MAE = 1.43818`
  - **Gamma ($\partial^2 C/\partial S^2$)** : **`0.000000`** *(comportement attendu avec ReLU, linéaire par morceaux)*
- ✅ **Non-arbitrage** : `C ≤ S` respecté à **100 %** ; `5.49%`–`5.72%` de violations > `0.01€` sur les bornes inférieures (pire écart `-0.2294€`), typique d'un MLP non contraint.
- ✅ **Architecture** : 2 couches cachées (64 neurones, ReLU activation — 4 609 paramètres)

## 📐 Formule de Black-Scholes

Le prix d'une option Call européenne :

```
C(S, K, T, r, σ) = S·N(d₁) - K·e^(-rT)·N(d₂)

où :
d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
d₂ = d₁ - σ√T
```

## 🛠️ Technologies Utilisées

- **Deep Learning** : PyTorch 2.x
- **Data Science** : NumPy, Pandas, Scikit-Learn
- **Visualisation** : Matplotlib, Seaborn
- **Finance** : SciPy (distributions normales)

## 📂 Structure du Projet

```
deep-pricing-black-scholes/
├── Deep_Pricing_Black_Scholes_NN.ipynb  # Notebook principal (complet, avec résultats GPU)
├── Deep_Pricing_Black_Scholes.py        # Version script Python
├── convergence.png                      # Courbes de convergence (générées par le notebook)
├── predictions_vs_real.png              # Graphique prédictions vs vérité terrain
├── greeks_autograd.png                  # Comparaison Greeks (autograd vs analytique)
├── option_prices_dataset.csv            # Dataset (généré automatiquement, gitignoré)
├── LICENSE                              # Licence MIT
├── README.md                            # Ce fichier
└── requirements.txt                     # Dépendances Python
```

## 🔧 Installation

### 1. Cloner le repository

```bash
git clone https://github.com/Fabichon/deep-pricing-black-scholes.git
cd deep-pricing-black-scholes
```

### 2. Créer un environnement virtuel

```bash
# Avec Anaconda (recommandé)
conda create -n ml_finance python=3.11
conda activate ml_finance

# Ou avec venv
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

## 🚀 Utilisation

### Option 1 : Jupyter Notebook (Interface complète)

```bash
jupyter lab Deep_Pricing_Black_Scholes_NN.ipynb
```

**Important** : Exécutez d'abord la cellule de génération du dataset (cellule 1), puis les cellules suivantes dans l'ordre.

### Option 2 : Script Python (Exécution directe)

```bash
python Deep_Pricing_Black_Scholes.py
```

## 📊 Pipeline d'Entraînement

1. **Génération des données** : 60 000 échantillons via formule Black-Scholes analytique
2. **Preprocessing** : StandardScaler (normalisation z-score)
3. **Architecture** : FFNN (5 → 64 → 64 → 1) avec activations ReLU
4. **Entraînement** : MSE Loss + Adam Optimizer (150 epochs)
5. **Évaluation** : Métriques (R², RMSE, MAE) + Visualisations
6. **Benchmark** : Comparaison vitesse NN vs calcul analytique

## 📈 Résultats Visuels

### Prix Prédits vs Prix Réels

![Predictions](predictions_vs_real.png)

Les points se concentrent sur la diagonale y=x, démontrant l'excellente approximation du modèle.

### Convergence de l'Entraînement

![Convergence](convergence.png)

Convergence rapide sans overfitting (courbes train/test parallèles).

### Greeks par Autodifférentiation PyTorch (`autograd`)

![Greeks Autograd](greeks_autograd.png)

Delta (`R² = 0.99748`) et Vega (`R² = 0.98743`) sont fidèlement retrouvés sans ré-entraînement ; le profil de Delta en escalier illustre directement la nature linéaire par morceaux de l'activation ReLU (d'où Gamma = 0).

## 🎓 Concepts Démontrés

### Finance Quantitative
- Formule de Black-Scholes (pricing d'options européennes)
- Paramètres de marché (volatilité, taux sans risque, maturité)
- Calibration de modèles

### Deep Learning
- Universal Approximation Theorem (Cybenko, 1989)
- Backpropagation et Stochastic Gradient Descent
- Normalisation des features (évite gradient explosion/vanishing)
- ReLU activation (évite vanishing gradient)
- Adam Optimizer (moments adaptatifs)

### Data Science
- Train/Test Split (80/20)
- Métriques de régression (R², MSE, RMSE, MAE)
- Analyse des résidus (normalité, hétéroscédasticité)
- Benchmarking de performance

## 🚀 Applications Pratiques

1. **Trading Haute Fréquence** : Pricing instantané de millions d'options
2. **Calibration de Modèles** : Recherche de volatilité implicite optimisée
3. **Simulations Monte Carlo** : Accélération des simulations massives
4. **Pricing de Dérivés Exotiques** : Apprentissage depuis simulations (pas de formule analytique)

## 📚 Améliorations Futures

- [ ] Architecture plus profonde (3-4 couches cachées)
- [ ] Batch Normalization pour stabilité accrue
- [ ] Learning Rate Scheduling (réduction progressive)
- [ ] Extension aux options Puts et exotiques (asiatiques, barrières)
- [ ] Déploiement en production (ONNX, quantization)
- [ ] Accélération GPU (TensorRT)

## 📖 Références

- **Cybenko (1989)** : *Approximation by superpositions of a sigmoidal function*
- **Hornik et al. (1989)** : *Multilayer feedforward networks are universal approximators*
- **Kingma & Ba (2014)** : *Adam: A Method for Stochastic Optimization*
- **Black & Scholes (1973)** : *The Pricing of Options and Corporate Liabilities*

## 👨‍💻 Auteur

**Portfolio Quant / Data Science**  
Projet développé pour candidatures en finance quantitative (stages Quant Analyst, Data Scientist en banque)

## 📄 License

MIT License - Voir [LICENSE](LICENSE) pour plus de détails.

## 🙏 Remerciements

- PyTorch Team pour le framework Deep Learning
- Anaconda pour la distribution scientifique Python
- La communauté Quant Finance pour les ressources pédagogiques

---

⭐ **Si ce projet vous a aidé, n'hésitez pas à lui donner une étoile !**
