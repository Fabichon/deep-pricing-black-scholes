"""
Deep Pricing : Approximation de Black-Scholes par Réseaux de Neurones
======================================================================
Portfolio Quant / Data Science - Janvier 2026
"""

# %% [markdown]
# # Deep Pricing : Approximation de Black-Scholes par Réseaux de Neurones
# 
# ## 🎯 Objectif du Projet
# 
# Ce script démontre comment utiliser le **Deep Learning** pour approximer 
# la formule de Black-Scholes et pricer des options financières de manière quasi-instantanée.

# %% Import des bibliothèques
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

# Configuration graphiques
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 11

print("✅ Bibliothèques chargées avec succès")
print(f"PyTorch version: {torch.__version__}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
print(f"Device disponible: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

# %% Chargement des données
df = pd.read_csv('option_prices_dataset.csv')

print("📊 Dimensions du dataset:", df.shape)
print("\n🔍 Aperçu des données:")
print(df.head(10))
print("\n📈 Statistiques descriptives:")
print(df.describe())

# %% Séparation Features et Target
feature_columns = ['Spot_Price', 'Strike_Price', 'Maturity_Time', 'Risk_Free_Rate', 'Volatility']
X = df[feature_columns].values
y = df['Call_Price'].values.reshape(-1, 1)

print(f"✅ Features (X): {X.shape}")
print(f"✅ Target (y): {y.shape}")

# Split Train/Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n📂 Train set: {X_train.shape[0]} échantillons")
print(f"📂 Test set: {X_test.shape[0]} échantillons")

# %% Normalisation
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

print("✅ Normalisation effectuée")

# %% Création des DataLoaders PyTorch
X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
y_train_tensor = torch.FloatTensor(y_train_scaled).to(device)
X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
y_test_tensor = torch.FloatTensor(y_test_scaled).to(device)

BATCH_SIZE = 64
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"✅ DataLoaders créés (Batch size: {BATCH_SIZE})")

# %% Définition du Modèle
class BlackScholesNet(nn.Module):
    """Réseau de neurones pour approximer Black-Scholes"""
    
    def __init__(self, input_size=5, hidden_size=64, output_size=1):
        super(BlackScholesNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

model = BlackScholesNet().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"✅ Modèle créé avec {total_params:,} paramètres")

# %% Configuration de l'entraînement
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
NUM_EPOCHS = 150
PRINT_EVERY = 10

print("✅ Configuration : MSE Loss + Adam Optimizer")

# %% Boucle d'entraînement
print("\n🚀 Début de l'entraînement...\n")

train_losses = []
test_losses = []

for epoch in range(NUM_EPOCHS):
    # Mode entraînement
    model.train()
    epoch_train_loss = 0.0
    
    for X_batch, y_batch in train_loader:
        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()
    
    avg_train_loss = epoch_train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Mode évaluation
    model.eval()
    epoch_test_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            epoch_test_loss += loss.item()
    
    avg_test_loss = epoch_test_loss / len(test_loader)
    test_losses.append(avg_test_loss)
    
    if (epoch + 1) % PRINT_EVERY == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:3d}/{NUM_EPOCHS}] | "
              f"Train Loss: {avg_train_loss:.6f} | "
              f"Test Loss: {avg_test_loss:.6f}")

print("\n✅ Entraînement terminé !")

# %% Visualisation de la convergence
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', linewidth=2)
plt.plot(test_losses, label='Test Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Convergence de l\'Entraînement')
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_losses, label='Train Loss', linewidth=2)
plt.plot(test_losses, label='Test Loss', linewidth=2)
plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss (log)')
plt.title('Convergence (Échelle Log)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('convergence.png', dpi=300, bbox_inches='tight')
plt.show()

# %% Évaluation
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_tensor).cpu().numpy()

y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_test_real = y_test

mse = mean_squared_error(y_test_real, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_real, y_pred)
r2 = r2_score(y_test_real, y_pred)

relative_errors = np.abs((y_test_real - y_pred) / np.maximum(y_test_real, 1e-12)) * 100
mask_1 = y_test_real >= 1.0
mask_5 = y_test_real >= 5.0
mape_1 = np.mean(relative_errors[mask_1])
mape_5 = np.mean(relative_errors[mask_5])

print("=" * 60)
print("📈 MÉTRIQUES D'ÉVALUATION")
print("=" * 60)
print(f"R² Score                 : {r2:.6f}")
print(f"MSE                      : {mse:.6f}")
print(f"RMSE                     : {rmse:.6f}")
print(f"MAE                      : {mae:.6f}")
print(f"Err. rel. médiane (tout) : {np.median(relative_errors):.3f}%")
print(f"MAPE (Call_Price >= 1€)  : {mape_1:.3f}%")
print(f"MAPE (Call_Price >= 5€)  : {mape_5:.3f}%")
print("=" * 60)

# %% Visualisation Prix Prédits vs Réels
plt.figure(figsize=(10, 8))
plt.scatter(y_test_real, y_pred, alpha=0.5, s=30)
min_val = min(y_test_real.min(), y_pred.min())
max_val = max(y_test_real.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2.5, label='Prédiction Parfaite')
plt.xlabel('Prix Réel (Black-Scholes)')
plt.ylabel('Prix Prédit (Neural Network)')
plt.title(f'Validation du Modèle (R² = {r2:.6f})')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('predictions_vs_real.png', dpi=300, bbox_inches='tight')
plt.show()

# %% Benchmark de Performance
import copy

def black_scholes_call(S, K, T, r, sigma):
    """Formule Black-Scholes analytique"""
    denom = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / denom
    d2 = d1 - denom
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

N_SAMPLES = 100_000
N_RUNS = 20
np.random.seed(42)
test_data = np.empty((N_SAMPLES, 5), dtype=np.float64)
test_data[:, 0] = np.random.uniform(50, 150, N_SAMPLES)
test_data[:, 1] = np.random.uniform(50, 150, N_SAMPLES)
test_data[:, 2] = np.random.uniform(0.1, 2.0, N_SAMPLES)
test_data[:, 3] = np.random.uniform(0.01, 0.05, N_SAMPLES)
test_data[:, 4] = np.random.uniform(0.1, 0.5, N_SAMPLES)

test_data_scaled = scaler_X.transform(test_data)
test_tensor_gpu = torch.FloatTensor(test_data_scaled).to(device)
test_tensor_cpu = torch.FloatTensor(test_data_scaled)
model_cpu = copy.deepcopy(model).cpu().eval()

# Warm-up complet sur GPU
with torch.no_grad():
    for _ in range(5):
        _ = model(test_tensor_gpu)
if device.type == 'cuda':
    torch.cuda.synchronize()

# Benchmark NN GPU (pur)
times_nn_pure = []
with torch.no_grad():
    for _ in range(N_RUNS):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(test_tensor_gpu)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times_nn_pure.append(time.perf_counter() - t0)
time_nn = float(np.median(times_nn_pure))

# Benchmark NN GPU (+ copie CPU)
times_nn_copy = []
with torch.no_grad():
    for _ in range(N_RUNS):
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        predictions_nn = model(test_tensor_gpu).cpu().numpy()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        times_nn_copy.append(time.perf_counter() - t0)
time_nn_copy = float(np.median(times_nn_copy))

# Benchmark NN CPU
with torch.no_grad():
    _ = model_cpu(test_tensor_cpu)
times_nn_cpu = []
with torch.no_grad():
    for _ in range(5):
        t0 = time.perf_counter()
        _ = model_cpu(test_tensor_cpu)
        times_nn_cpu.append(time.perf_counter() - t0)
time_nn_cpu = float(np.median(times_nn_cpu))

# Benchmark Black-Scholes
times_bs = []
for _ in range(N_RUNS):
    t0 = time.perf_counter()
    predictions_bs = black_scholes_call(
        test_data[:, 0], test_data[:, 1], test_data[:, 2],
        test_data[:, 3], test_data[:, 4]
    )
    times_bs.append(time.perf_counter() - t0)
time_bs = float(np.median(times_bs))

speedup_pure = time_bs / time_nn
speedup_copy = time_bs / time_nn_copy
speedup_gpu_vs_cpu = time_nn_cpu / time_nn

print("\n" + "="*70)
print(f"🏆 BENCHMARK DE PERFORMANCE ({N_SAMPLES:,} options, médiane sur {N_RUNS} runs)")
print("="*70)
print(f"NN GPU (pur, float32)   : {time_nn*1000:6.2f} ms ({N_SAMPLES/time_nn:>14,.0f} ops/s)")
print(f"NN GPU (+ copie CPU)    : {time_nn_copy*1000:6.2f} ms ({N_SAMPLES/time_nn_copy:>14,.0f} ops/s)")
print(f"Black-Scholes (float64) : {time_bs*1000:6.2f} ms ({N_SAMPLES/time_bs:>14,.0f} ops/s)")
print(f"NN CPU (float32)        : {time_nn_cpu*1000:6.2f} ms ({N_SAMPLES/time_nn_cpu:>14,.0f} ops/s)")
print(f"\n⚡ SPEEDUP NN GPU (pur) vs BS    : x{speedup_pure:.2f}")
print(f"⚡ SPEEDUP NN GPU (+copie) vs BS : x{speedup_copy:.2f}")
print(f"⚡ SPEEDUP NN GPU vs NN CPU      : x{speedup_gpu_vs_cpu:.2f}")
print("="*70)

print("\n✅ Analyse terminée ! Graphiques sauvegardés.")
