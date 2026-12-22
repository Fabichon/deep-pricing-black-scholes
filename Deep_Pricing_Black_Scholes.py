"""
Deep Pricing : Approximation de Black-Scholes par Réseaux de Neurones
======================================================================
Auteur : Danielou Frank — Portfolio Quant / Data Science
Date   : Janvier 2026 (mis à jour en Décembre 2026)

Script autonome complet :
  1. Génération automatique du dataset (si absent) via Black-Scholes analytique
  2. Normalisation et entraînement du MLP PyTorch (5 -> 64 -> 64 -> 1, ReLU)
  3. Évaluation (R², RMSE, MAE, MAPE, analyse des résidus)
  4. Contrôles de non-arbitrage (positivité, bornes inférieure et supérieure)
  5. Calcul des Greeks (Delta, Vega, Gamma) par autodifférentiation PyTorch
  6. Benchmark de performance (GPU pur, GPU + copie CPU, SciPy, NN CPU, scaling)
"""

import copy
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")  # Évite tout blocage en exécution CLI / headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# Configuration graphiques
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11

CSV_PATH = "option_prices_dataset.csv"


def black_scholes_call(S, K, T, r, sigma):
    """Prix analytique d'une option Call européenne (formule de Black-Scholes)."""
    denom = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / denom
    d2 = d1 - denom
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_greeks(S, K, T, r, sigma):
    """Greeks analytiques exacts (Delta, Vega, Gamma) pour un Call européen."""
    denom = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / denom
    delta = norm.cdf(d1)
    pdf_d1 = norm.pdf(d1)
    vega = S * np.sqrt(T) * pdf_d1
    gamma = pdf_d1 / (S * denom)
    return delta, vega, gamma


def generate_dataset(csv_path=CSV_PATH, num_samples=60_000, seed=42):
    """Génère le dataset synthétique Black-Scholes et le sauvegarde en CSV."""
    print(f"⚙️ Génération de '{csv_path}' ({num_samples:,} échantillons)...")
    np.random.seed(seed)
    S = np.random.uniform(50, 150, num_samples)
    K = np.random.uniform(50, 150, num_samples)
    T = np.random.uniform(0.1, 2.0, num_samples)
    r = np.random.uniform(0.01, 0.05, num_samples)
    sigma = np.random.uniform(0.1, 0.5, num_samples)
    prices = black_scholes_call(S, K, T, r, sigma)

    df_gen = pd.DataFrame(
        {
            "Spot_Price": S,
            "Strike_Price": K,
            "Maturity_Time": T,
            "Risk_Free_Rate": r,
            "Volatility": sigma,
            "Call_Price": prices,
        }
    )
    df_gen.to_csv(csv_path, index=False)
    print(f"✅ Fichier '{csv_path}' généré avec succès ({len(df_gen):,} lignes).")
    return df_gen


class BlackScholesNet(nn.Module):
    """Réseau de neurones feed-forward (5 -> 64 -> 64 -> 1) pour approximer Black-Scholes."""

    def __init__(self, input_size=5, hidden_size=64, output_size=1):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


def main():
    print("✅ Bibliothèques chargées avec succès")
    print(f"PyTorch version : {torch.__version__}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    has_cuda = device.type == "cuda"
    np.random.seed(42)
    torch.manual_seed(42)
    if has_cuda:
        torch.cuda.manual_seed_all(42)
    print(
        f"Device disponible : {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if has_cuda else "")
    )

    # 1. Chargement ou génération du dataset
    if not os.path.exists(CSV_PATH):
        df = generate_dataset(CSV_PATH)
    else:
        df = pd.read_csv(CSV_PATH)
        print(f"📂 Dataset existant chargé : '{CSV_PATH}' ({len(df):,} lignes)")

    # Réinitialisation des seeds après génération éventuelle (alignement strict avec le notebook)
    np.random.seed(42)
    torch.manual_seed(42)
    if has_cuda:
        torch.cuda.manual_seed_all(42)

    feature_columns = [
        "Spot_Price",
        "Strike_Price",
        "Maturity_Time",
        "Risk_Free_Rate",
        "Volatility",
    ]
    X = df[feature_columns].values
    y = df["Call_Price"].values.reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"📂 Split Train/Test : {X_train.shape[0]:,} / {X_test.shape[0]:,} échantillons")

    # 2. Normalisation
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
    y_train_tensor = torch.FloatTensor(y_train_scaled).to(device)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    y_test_tensor = torch.FloatTensor(y_test_scaled).to(device)

    batch_size = 64
    train_loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor), batch_size=batch_size, shuffle=False
    )

    # 3. Modèle et entraînement
    model = BlackScholesNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Modèle BlackScholesNet créé ({total_params:,} paramètres)")

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 150
    print_every = 10

    print("\n🚀 Début de l'entraînement...\n")
    train_losses, test_losses = [], []

    for epoch in range(num_epochs):
        model.train()
        epoch_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        train_losses.append(epoch_train_loss / len(train_loader))

        model.eval()
        epoch_test_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                epoch_test_loss += loss.item()
        test_losses.append(epoch_test_loss / len(test_loader))

        if (epoch + 1) % print_every == 0 or epoch == 0:
            print(
                f"Epoch [{epoch+1:3d}/{num_epochs}] | "
                f"Train Loss: {train_losses[-1]:.6f} | "
                f"Test Loss: {test_losses[-1]:.6f}"
            )

    best_test_epoch = int(np.argmin(test_losses)) + 1
    med_train = float(np.median(train_losses[-10:]))
    med_test = float(np.median(test_losses[-10:]))
    print(
        f"\n✅ Entraînement terminé | Min Test Loss : {min(test_losses):.6f} "
        f"(époque {best_test_epoch}) | Médiane 10 dern. époques : "
        f"Train={med_train:.6f}, Test={med_test:.6f} (ratio {med_test/med_train:.2f})"
    )

    # Graphique 1 : Convergence
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", linewidth=2, color="#3498db")
    plt.plot(test_losses, label="Test Loss", linewidth=2, color="#e74c3c")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss (normalized)", fontsize=12)
    plt.title("Convergence de l'Entraînement", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss", linewidth=2, color="#3498db")
    plt.plot(test_losses, label="Test Loss", linewidth=2, color="#e74c3c")
    plt.yscale("log")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("MSE Loss (normalized)", fontsize=12)
    plt.title("Convergence (Échelle Log)", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergence.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Évaluation sur le test set
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_tensor).cpu().numpy()

    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_test_real = y_test

    mse = mean_squared_error(y_test_real, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_test_real, y_pred)
    r2 = r2_score(y_test_real, y_pred)

    relative_errors = np.abs((y_test_real - y_pred) / np.maximum(y_test_real, 1e-12)) * 100
    mask_1 = y_test_real >= 1.0
    mask_5 = y_test_real >= 5.0
    mape_1 = float(np.mean(relative_errors[mask_1]))
    mape_5 = float(np.mean(relative_errors[mask_5]))
    residuals = (y_pred - y_test_real).flatten()

    print("\n" + "=" * 65)
    print("📈 MÉTRIQUES D'ÉVALUATION (Test Set — 12 000 options)")
    print("=" * 65)
    print(f"R² Score                 : {r2:.6f}")
    print(f"MSE                      : {mse:.6f}")
    print(f"RMSE                     : {rmse:.6f} €")
    print(f"MAE                      : {mae:.6f} €")
    print(f"Err. rel. médiane (tout) : {np.median(relative_errors):.3f}%")
    print(f"MAPE (Call_Price >= 1€)  : {mape_1:.3f}%")
    print(f"MAPE (Call_Price >= 5€)  : {mape_5:.3f}%")
    print(
        f"Err. rel. < 1%           : global {(relative_errors < 1).mean()*100:.2f}% | "
        f">=1€ {(relative_errors[mask_1] < 1).mean()*100:.2f}% | "
        f">=5€ {(relative_errors[mask_5] < 1).mean()*100:.2f}%"
    )
    print(
        f"Résidus (Prédit - Réel)  : moy {residuals.mean():+.4f}€ | "
        f"std {residuals.std():.4f}€ | [{residuals.min():+.4f}€, {residuals.max():+.4f}€]"
    )
    print("=" * 65)

    # Graphique 2 : Prédictions vs Réels (boîte métriques en bas à droite, sans chevauchement)
    plt.figure(figsize=(10, 8))
    plt.scatter(
        y_test_real, y_pred, alpha=0.5, s=30, c="#3498db", edgecolors="white", linewidth=0.5
    )
    min_val = min(y_test_real.min(), y_pred.min())
    max_val = max(y_test_real.max(), y_pred.max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2.5,
        label="Prédiction Parfaite (y=x)",
        alpha=0.8,
    )
    plt.xlabel("Prix Réel (Black-Scholes)", fontsize=13, fontweight="bold")
    plt.ylabel("Prix Prédit (Neural Network)", fontsize=13, fontweight="bold")
    plt.title(
        f"Validation du Modèle : Prix Prédits vs Prix Réels\n(R² = {r2:.6f})",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    plt.legend(fontsize=11, loc="upper left")
    plt.grid(alpha=0.3, linestyle="--")
    textstr = f"MSE = {mse:.6f}\nMAE = {mae:.6f}\nRMSE = {rmse:.6f}"
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.7)
    plt.text(
        0.96,
        0.05,
        textstr,
        transform=plt.gca().transAxes,
        fontsize=10,
        horizontalalignment="right",
        verticalalignment="bottom",
        bbox=props,
    )
    plt.tight_layout()
    plt.savefig("predictions_vs_real.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Contrôles de non-arbitrage
    S_t, K_t, T_t, r_t = X_test[:, 0], X_test[:, 1], X_test[:, 2], X_test[:, 3]
    pred_t = y_pred.flatten()
    lower_bound = np.maximum(0.0, S_t - K_t * np.exp(-r_t * T_t))
    tol = 0.01

    print("\n" + "=" * 65)
    print("🛡️ CONTRÔLES DE NON-ARBITRAGE (Test Set — 12 000 options)")
    print("=" * 65)
    print(
        f"1. C >= 0                : {(pred_t < 0).mean()*100:5.2f}% strict | "
        f"{(pred_t < -tol).mean()*100:5.2f}% > 0.01€ | pire écart: {min(0.0, pred_t.min()):.4f}€"
    )
    print(
        f"2. C >= max(0, S-Ke^-rT) : {(pred_t < lower_bound).mean()*100:5.2f}% strict | "
        f"{(pred_t < lower_bound - tol).mean()*100:5.2f}% > 0.01€ | pire écart: {min(0.0, (pred_t - lower_bound).min()):.4f}€"
    )
    print(
        f"3. C <= S                : {(pred_t > S_t).mean()*100:5.2f}% strict | "
        f"{(pred_t > S_t + tol).mean()*100:5.2f}% > 0.01€ | pire écart: {max(0.0, (pred_t - S_t).max()):+.4f}€"
    )
    print("=" * 65)

    # 6. Calcul des Greeks par autodifférentiation PyTorch (autograd)
    mean_X = torch.tensor(scaler_X.mean_, dtype=torch.float32, device=device)
    scale_X = torch.tensor(scaler_X.scale_, dtype=torch.float32, device=device)
    mean_y = torch.tensor(scaler_y.mean_[0], dtype=torch.float32, device=device)
    scale_y = torch.tensor(scaler_y.scale_[0], dtype=torch.float32, device=device)

    def price_from_raw(x_raw_t):
        x_norm = (x_raw_t - mean_X) / scale_X
        return mean_y + scale_y * model(x_norm)

    x_raw = torch.tensor(X_test, dtype=torch.float32, device=device, requires_grad=True)
    prices_ag = price_from_raw(x_raw)
    grads_1 = torch.autograd.grad(prices_ag.sum(), x_raw, create_graph=True)[0]
    delta_nn = grads_1[:, 0]
    vega_nn = grads_1[:, 4]
    gamma_nn = torch.autograd.grad(delta_nn.sum(), x_raw)[0][:, 0]

    delta_nn_np = delta_nn.detach().cpu().numpy()
    vega_nn_np = vega_nn.detach().cpu().numpy()
    gamma_nn_np = gamma_nn.detach().cpu().numpy()

    delta_bs, vega_bs, _ = bs_greeks(
        X_test[:, 0], X_test[:, 1], X_test[:, 2], X_test[:, 3], X_test[:, 4]
    )
    viol_delta = ((delta_nn_np < 0) | (delta_nn_np > 1)).mean() * 100

    print("\n" + "=" * 68)
    print("📐 GREEKS : AUTOGRAD (PyTorch) vs BLACK-SCHOLES ANALYTIQUE (12k test)")
    print("=" * 68)
    print(
        f"Delta (∂C/∂S)   | R² = {r2_score(delta_bs, delta_nn_np):.6f} | "
        f"MAE = {mean_absolute_error(delta_bs, delta_nn_np):.5f} | "
        f"RMSE = {np.sqrt(mean_squared_error(delta_bs, delta_nn_np)):.5f}"
    )
    print(
        f"Vega  (∂C/∂σ)   | R² = {r2_score(vega_bs, vega_nn_np):.6f} | "
        f"MAE = {mean_absolute_error(vega_bs, vega_nn_np):.5f} | "
        f"RMSE = {np.sqrt(mean_squared_error(vega_bs, vega_nn_np)):.5f}"
    )
    print(
        f"Gamma (∂²C/∂S²) | max(|Γ_NN|) = {np.abs(gamma_nn_np).max():.6f} "
        "(attendu : 0 avec activation ReLU)"
    )
    print(f"Borne Δ ∈ [0,1] | {viol_delta:.2f}% de violations (hors [0, 1])")
    print("=" * 68)

    # Graphique 3 : Greeks autograd
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].scatter(delta_bs, delta_nn_np, alpha=0.3, s=12, c="#3498db")
    axes[0].plot([0, 1], [0, 1], "r--", lw=2, label="y = x")
    axes[0].set_xlabel("Delta Analytique (BS)", fontweight="bold")
    axes[0].set_ylabel("Delta Autograd (NN)", fontweight="bold")
    axes[0].set_title(
        f"Delta (∂C/∂S)\nR² = {r2_score(delta_bs, delta_nn_np):.5f}", fontweight="bold"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(vega_bs, vega_nn_np, alpha=0.3, s=12, c="#9b59b6")
    vmax = max(vega_bs.max(), vega_nn_np.max())
    axes[1].plot([0, vmax], [0, vmax], "r--", lw=2, label="y = x")
    axes[1].set_xlabel("Vega Analytique (BS)", fontweight="bold")
    axes[1].set_ylabel("Vega Autograd (NN)", fontweight="bold")
    axes[1].set_title(
        f"Vega (∂C/∂σ)\nR² = {r2_score(vega_bs, vega_nn_np):.5f}", fontweight="bold"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    S_grid = np.linspace(50, 150, 200)
    X_curve = np.column_stack(
        [
            S_grid,
            np.full_like(S_grid, 100.0),
            np.full_like(S_grid, 1.0),
            np.full_like(S_grid, 0.03),
            np.full_like(S_grid, 0.25),
        ]
    )
    x_curve_t = torch.tensor(X_curve, dtype=torch.float32, device=device, requires_grad=True)
    d_curve_nn = (
        torch.autograd.grad(price_from_raw(x_curve_t).sum(), x_curve_t)[0][:, 0]
        .detach()
        .cpu()
        .numpy()
    )
    d_curve_bs, _, _ = bs_greeks(S_grid, 100.0, 1.0, 0.03, 0.25)

    axes[2].plot(S_grid, d_curve_bs, "r-", lw=2.5, label="Delta BS (analytique)")
    axes[2].plot(S_grid, d_curve_nn, "b--", lw=2, label="Delta NN (autograd)")
    axes[2].axvline(100, color="gray", linestyle=":", label="ATM (S = K = 100)")
    axes[2].set_xlabel("Spot Price S (€)", fontweight="bold")
    axes[2].set_ylabel("Delta (∂C/∂S)", fontweight="bold")
    axes[2].set_title("Profil de Delta (K=100, T=1, r=3%, σ=25%)", fontweight="bold")
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("greeks_autograd.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 7. Benchmark de performance (device-aware)
    n_samples = 100_000
    n_runs = 20
    np.random.seed(42)
    test_data = np.empty((n_samples, 5), dtype=np.float64)
    test_data[:, 0] = np.random.uniform(50, 150, n_samples)
    test_data[:, 1] = np.random.uniform(50, 150, n_samples)
    test_data[:, 2] = np.random.uniform(0.1, 2.0, n_samples)
    test_data[:, 3] = np.random.uniform(0.01, 0.05, n_samples)
    test_data[:, 4] = np.random.uniform(0.1, 0.5, n_samples)

    test_data_scaled = scaler_X.transform(test_data)
    test_tensor_cpu = torch.FloatTensor(test_data_scaled)
    model_cpu = copy.deepcopy(model).cpu().eval()

    # NN CPU
    with torch.no_grad():
        _ = model_cpu(test_tensor_cpu)
    times_nn_cpu = []
    with torch.no_grad():
        for _ in range(5):
            t0 = time.perf_counter()
            out_cpu = model_cpu(test_tensor_cpu)
            times_nn_cpu.append(time.perf_counter() - t0)
    time_nn_cpu = float(np.median(times_nn_cpu))

    # Black-Scholes (SciPy vectorisé)
    times_bs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predictions_bs = black_scholes_call(
            test_data[:, 0], test_data[:, 1], test_data[:, 2], test_data[:, 3], test_data[:, 4]
        )
        times_bs.append(time.perf_counter() - t0)
    time_bs = float(np.median(times_bs))

    print("\n" + "=" * 70)
    print(f"🏆 BENCHMARK DE PERFORMANCE ({n_samples:,} options, médiane sur {n_runs} runs)")
    print("=" * 70)

    if has_cuda:
        test_tensor_gpu = torch.FloatTensor(test_data_scaled).to(device)
        with torch.no_grad():
            for _ in range(5):
                _ = model(test_tensor_gpu)
        torch.cuda.synchronize()

        times_nn_pure = []
        with torch.no_grad():
            for _ in range(n_runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(test_tensor_gpu)
                torch.cuda.synchronize()
                times_nn_pure.append(time.perf_counter() - t0)
        time_nn = float(np.median(times_nn_pure))

        times_nn_copy = []
        with torch.no_grad():
            for _ in range(n_runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                predictions_nn_scaled = model(test_tensor_gpu).cpu().numpy()
                torch.cuda.synchronize()
                times_nn_copy.append(time.perf_counter() - t0)
        time_nn_copy = float(np.median(times_nn_copy))
        predictions_nn = scaler_y.inverse_transform(predictions_nn_scaled)

        print(f"NN GPU (pur, float32)    : {time_nn*1000:6.2f} ms ({n_samples/time_nn:>14,.0f} ops/s)")
        print(
            f"NN GPU (+ copie CPU)     : {time_nn_copy*1000:6.2f} ms ({n_samples/time_nn_copy:>14,.0f} ops/s)"
        )
        print(f"Black-Scholes (float64)  : {time_bs*1000:6.2f} ms ({n_samples/time_bs:>14,.0f} ops/s)")
        print(
            f"NN CPU (float32)         : {time_nn_cpu*1000:6.2f} ms ({n_samples/time_nn_cpu:>14,.0f} ops/s)"
        )
        print("=" * 70)
        print(f"⚡ SPEEDUP NN GPU (pur) vs Black-Scholes : x{time_bs / time_nn:.2f}")
        print(f"⚡ SPEEDUP NN GPU (+copie) vs BS         : x{time_bs / time_nn_copy:.2f}")
        print(f"⚡ SPEEDUP NN GPU (pur) vs NN CPU        : x{time_nn_cpu / time_nn:.2f}")
    else:
        predictions_nn = scaler_y.inverse_transform(out_cpu.numpy())
        print(f"Black-Scholes (float64)  : {time_bs*1000:6.2f} ms ({n_samples/time_bs:>14,.0f} ops/s)")
        print(
            f"NN CPU (float32)         : {time_nn_cpu*1000:6.2f} ms ({n_samples/time_nn_cpu:>14,.0f} ops/s)"
        )
        print("=" * 70)
        print(f"⚡ RATIO BS vs NN CPU                    : x{time_bs / time_nn_cpu:.2f} (mode CPU)")

    bench_mae = float(np.mean(np.abs(predictions_nn.flatten() - predictions_bs)))
    print(f"🎯 MAE NN vs Black-Scholes (benchmark)   : {bench_mae:.4f}€")

    # Passage à l'échelle
    n_scale_runs = 10
    nn_label = "NN GPU pur" if has_cuda else "NN CPU"
    scale_sizes = [100_000, 1_000_000, 10_000_000] if has_cuda else [100_000, 1_000_000]
    print(f"\n📈 Passage à l'échelle (médiane sur {n_scale_runs} runs) :")
    for n in scale_sizes:
        rng = np.random.default_rng(42)
        arr = np.empty((n, 5), dtype=np.float64)
        arr[:, 0] = rng.uniform(50, 150, n)
        arr[:, 1] = rng.uniform(50, 150, n)
        arr[:, 2] = rng.uniform(0.1, 2.0, n)
        arr[:, 3] = rng.uniform(0.01, 0.05, n)
        arr[:, 4] = rng.uniform(0.1, 0.5, n)

        t_dev = torch.from_numpy(scaler_X.transform(arr).astype(np.float32)).to(device)
        with torch.no_grad():
            for _ in range(3):
                _ = model(t_dev)
        if has_cuda:
            torch.cuda.synchronize()
        dts_nn = []
        with torch.no_grad():
            for _ in range(n_scale_runs):
                if has_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(t_dev)
                if has_cuda:
                    torch.cuda.synchronize()
                dts_nn.append(time.perf_counter() - t0)
        dt_nn = float(np.median(dts_nn))

        dts_bs = []
        for _ in range(5 if n <= 1_000_000 else 3):
            t0 = time.perf_counter()
            _ = black_scholes_call(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4])
            dts_bs.append(time.perf_counter() - t0)
        dt_bs = float(np.median(dts_bs))
        print(
            f"  N={n:>10,} | BS={dt_bs*1000:7.2f} ms | "
            f"{nn_label}={dt_nn*1000:6.2f} ms | Speedup: x{dt_bs/dt_nn:.2f}"
        )

    print("\n✅ Analyse terminée ! Graphiques sauvegardés (convergence.png, predictions_vs_real.png, greeks_autograd.png).")


if __name__ == "__main__":
    main()
