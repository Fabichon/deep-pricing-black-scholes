# 🧠 Deep Pricing : Approximation de Black-Scholes par Deep Learning

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fabichon/deep-pricing-black-scholes/blob/master/Deep_Pricing_Black_Scholes_NN.ipynb)

## 📊 Description

Ce projet démontre l'utilisation du **Deep Learning** pour approximer la formule analytique de **Black-Scholes**, calculer les **Greeks par autodifférentiation (`autograd`)** et auditer les **propriétés de non-arbitrage** d'un réseau de neurones de pricing. Développé dans le cadre d'un portfolio Quant / Data Science pour candidatures en banque d'investissement et gestion d'actifs.

> **Pourquoi Black-Scholes ?** La formule analytique étant en forme fermée (*closed-form*), elle fournit une vérité terrain exacte pour évaluer précision, sensibilités et invariants financiers, avant d'étendre la même démarche aux produits **sans formule fermée** (options exotiques, valorisation Monte Carlo / EDP, modèles à volatilité stochastique).

> ➡️ **La suite de ce projet :** [deep-pricing-asian-options](https://github.com/Fabichon/deep-pricing-asian-options) applique cette démarche aux options asiatiques, avec un réseau entraîné aussi sur les Greeks et un benchmark GPU contre GPU.

### 🎯 Objectifs

- **Approximation précise** : Reproduire la formule analytique avec un **R² = 0.999987** (`RMSE = 0.0848 €`, `MAE = 0.0640 €`) sur 12 000 options non vues
- **Accélération computationnelle (GPU `float32` vs SciPy CPU `float64`)** : Inférence GPU par lot **×5,85 à ×11,52 plus rapide** que Black-Scholes vectorisé sur CPU (et **×17,49** par rapport au même réseau sur CPU)
- **Sensibilités & rigueur financière** : Calcul exact des **Greeks** via `torch.autograd` (Delta, Vega, diagnostic Gamma = 0 sous ReLU) et vérification systématique des **bornes de non-arbitrage**

## 🚀 Résultats Clés (NVIDIA GeForce RTX 3090)

- ✅ **R² Score** : **`0.999987`** (explique 99,9987 % de la variance sur le test set)
- ✅ **Erreur absolue** : **RMSE = `0.0848 €`**, **MAE = `0.0640 €`** (MAE `0.0631 €` sur 100 000 options de benchmark)
- ✅ **Erreur relative** : médiane **`0.331%`** | MAPE **`0.537%`** (`Call ≥ 1€`) / **`0.296%`** (`Call ≥ 5€`)
- ✅ **Erreurs relatives < 1%** : **`96.85%`** sur `Call ≥ 5€` | **`87.64%`** sur `Call ≥ 1€` | `71.07%` en global *(19,8 % des options sont `< 1€`, deep OTM)*
- ✅ **Benchmark (100 000 options, médiane sur 20 runs)** :
  - **NN GPU (pur, `float32`)** : **`1.20 ms`** (`83,4 M ops/s`) — **×5,95 vs BS**, **×17,49 vs NN CPU**
  - **NN GPU (+ copie `.cpu().numpy()`)** : **`1.28 ms`** (`78,2 M ops/s`) — **×5,58 vs BS**
  - **Black-Scholes (SciPy vectorisé, CPU `float64`)** : `7.14 ms` (`14,0 M ops/s`)
  - **NN CPU (`float32`)** : `20.97 ms` (`4,8 M ops/s`) — *à matériel égal (CPU), un MLP reste plus lent qu'une formule fermée vectorisée en C*
- ✅ **Passage à l'échelle (GPU pur vs SciPy CPU, médiane sur 10 runs)** :
  - `100 000` options : **×5,85** (`6.97 ms` → `1.19 ms`)
  - `1 000 000` options : **×10,68** (`91.04 ms` → `8.52 ms`)
  - `10 000 000` options : **×11,52** (`874.06 ms` → `75.88 ms`)
- ✅ **Greeks via PyTorch `autograd`** (sans ré-entraînement) :
  - **Delta ($\partial C/\partial S$)** : **`R² = 0.997480`**, `MAE = 0.01268`
  - **Vega ($\partial C/\partial \sigma$)** : **`R² = 0.987434`**, `MAE = 1.43818`
  - **Gamma ($\partial^2 C/\partial S^2$)** : **`0.000000`** *(comportement attendu avec ReLU, linéaire par morceaux)*
- ✅ **Non-arbitrage** : `C ≤ S` respecté à **100 %** ; `5.49%`–`5.72%` de violations > `0.01€` sur les bornes inférieures (pire écart `-0.2294€`), typique d'un MLP entraîné par MSE seule sans contrainte.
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

- **Deep Learning** : PyTorch 2.x (`nn.Module`, `autograd`, accélération CUDA)
- **Data Science** : NumPy, Pandas, Scikit-Learn
- **Visualisation** : Matplotlib, Seaborn
- **Finance** : SciPy (distributions normales)

## 📂 Structure du Projet

```
deep-pricing-black-scholes/
├── Deep_Pricing_Black_Scholes_NN.ipynb  # Notebook principal (complet, avec résultats GPU)
├── Deep_Pricing_Black_Scholes.py        # Script Python autonome (génère le dataset si absent)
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

Exécutez les cellules dans l'ordre : la première cellule de code génère automatiquement `option_prices_dataset.csv`.

### Option 2 : Script Python autonome (Exécution directe)

```bash
python Deep_Pricing_Black_Scholes.py
```

Le script génère automatiquement `option_prices_dataset.csv` s'il n'existe pas, entraîne le modèle, évalue les métriques, exécute les contrôles de non-arbitrage, calcule les Greeks via `autograd`, lance le benchmark et sauvegarde les graphiques.

## 📊 Pipeline Complet

1. **Génération des données** : 60 000 échantillons via formule Black-Scholes analytique
2. **Preprocessing** : Split 80/20 + `StandardScaler` (normalisation z-score)
3. **Architecture** : FFNN (`5 → 64 → 64 → 1`) avec activations ReLU
4. **Entraînement** : MSE Loss + Adam Optimizer (150 epochs)
5. **Évaluation** : Métriques (R², RMSE, MAE, MAPE par seuil de prix) + analyse des résidus
6. **Benchmark** : Comparaison vitesse GPU pur / GPU + copie / SciPy CPU / NN CPU + scaling (100k → 10M)
7. **Contrôles de non-arbitrage** : Positivité, borne inférieure intrinsèque actualisée et borne supérieure
8. **Greeks par `autograd`** : Dérivées exactes du réseau (Delta, Vega, Gamma) comparées aux Greeks analytiques

## 📈 Résultats Visuels

### Prix Prédits vs Prix Réels

![Predictions](predictions_vs_real.png)

Les points se concentrent sur la diagonale `y = x`, démontrant l'excellente approximation du modèle (`R² = 0.999987`).

### Convergence de l'Entraînement

![Convergence](convergence.png)

Convergence rapide sans overfitting (médiane sur les 10 dernières époques : Train `0.000010`, Test `0.000007`, min Test `0.000004` à l'époque 149).

### Greeks par Autodifférentiation PyTorch (`autograd`)

![Greeks Autograd](greeks_autograd.png)

Delta (`R² = 0.99748`) et Vega (`R² = 0.98743`) sont fidèlement retrouvés sans ré-entraînement ; le profil de Delta en escalier illustre directement la nature linéaire par morceaux de l'activation ReLU (d'où Gamma = 0).

## 🎓 Concepts Démontrés

### Finance Quantitative
- Formule de Black-Scholes (pricing d'options européennes)
- Paramètres de marché (volatilité, taux sans risque, maturité, moneyness)
- Sensibilités (**Greeks** : Delta, Vega, Gamma) et calcul par autodifférentiation
- Invariants et **bornes de non-arbitrage** d'un Call européen

### Deep Learning
- Universal Approximation Theorem (Cybenko, 1989 ; Hornik et al., 1989)
- Backpropagation, Adam Optimizer et normalisation des features/target
- Impact du choix d'activation (ReLU linéaire par morceaux vs régularité $C^\infty$ pour les dérivées secondes)
- Différentiation automatique (`torch.autograd.grad`) dans le graphe PyTorch

### Data Science & Performance
- Train/Test Split (80/20) et analyse critique des métriques (deep OTM vs options liquides)
- Analyse des résidus (biais, Q-Q plot, dispersion)
- Benchmarking GPU rigoureux (warm-up, `torch.cuda.synchronize()`, médianes, transfert PCIe, passage à l'échelle)

## 🚀 Applications Pratiques

1. **Pricing de Dérivés Exotiques** : Approximation ultra-rapide d'options sans formule fermée (asiatiques, barrières, bermudiennes) entraînée sur simulations Monte Carlo / EDP
2. **Calibration de Modèles** : Évaluation massive de surfaces de volatilité (Heston, SABR, Rough Volatility)
3. **Gestion des Risques & XVA** : Recalcul de portefeuilles et de sensibilités (Greeks) sur des millions de scénarios
4. **Calcul Temps Réel** : Inférence GPU par lot pour moteurs de pricing à faible latence

## 📚 Améliorations Futures

- [ ] **Activations lisses ($C^\infty$)** (`GELU`, `SiLU`, `Softplus`) pour obtenir un **Gamma** non nul et supprimer l'effet escalier sur Delta
- [ ] **Contraintes de non-arbitrage** : pénalité dans la loss (PINN / differential ML) ou sortie structurée garantissant `C ≥ max(0, S - Ke^-rT)`
- [ ] **Benchmark Black-Scholes sur GPU** (`torch.erf`) pour comparer GPU vs GPU à matériel égal
- [ ] **Learning Rate Scheduling** (`ReduceLROnPlateau` / `CosineAnnealingLR`), checkpointing du meilleur modèle et feature engineering (`moneyness = S/K`)
- [ ] **Extension aux options Puts et exotiques** (asiatiques, barrières, Monte Carlo)
- [ ] **Déploiement & inférence optimisée** (ONNX Runtime, quantization)

## 📖 Références

- **Black & Scholes (1973)** : *The Pricing of Options and Corporate Liabilities*
- **Cybenko (1989)** : *Approximation by superpositions of a sigmoidal function*
- **Hornik et al. (1989)** : *Multilayer feedforward networks are universal approximators*
- **Nair & Hinton (2010)** : *Rectified Linear Units Improve Restricted Boltzmann Machines* (ReLU)
- **Kingma & Ba (2014)** : *Adam: A Method for Stochastic Optimization*

## 👨‍💻 Auteur

**Danielou Frank** — Portfolio Quant / Data Science ([GitHub @Fabichon](https://github.com/Fabichon))  
Projet développé pour candidatures en finance quantitative (Quant Analyst, Quant Developer, Data Scientist en finance de marché).

## 📄 License

MIT License — Voir [LICENSE](LICENSE) pour plus de détails.

---

⭐ **Si ce projet vous a intéressé, n'hésitez pas à lui donner une étoile !**
