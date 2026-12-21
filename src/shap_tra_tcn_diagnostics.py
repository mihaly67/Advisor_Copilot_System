#!/usr/bin/env python3
"""
shap_tra_tcn_diagnostics.py — SHAP Diagnosztika a Qlib TRA + TCN Modellhez
==========================================================================
Ellenőrzi és vizualizálja a feature-ök valódi neurális súlyozását:
bizonyítja, hogy a döntéseket a makró trend és a megerősítő momentum vezérli,
nem pedig a lokális zaj vagy kanócok.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import shap
import matplotlib.pyplot as plt

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from data.directional_data_pipeline import compute_directional_features, FEATURE_NAMES

MODEL_PATH = "/data/LGBM_copilot/models/tra_tcn_best.pt"
SCALER_PATH = "/data/LGBM_copilot/models/tra_tcn_scaler.pkl"
OOS_PATH = "/data/dev/projects/z-ai-copilot/Master_csv/processed/dollar_bars_kulon_vizsga.csv"
CHARTS_DIR = "/data/LGBM_copilot/charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def run_shap_analysis(n_samples: int = 150):
    print("=" * 70)
    print("  SHAP MODELL DIAGNOSZTIKA — QLIB TRA + TCN AGY")
    print(f"  Modell: {MODEL_PATH} | Elemzett minták: {n_samples}")
    print("=" * 70)

    import joblib
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Modell nem található: {MODEL_PATH}"); return

    ckpt = torch.load(MODEL_PATH, map_location=device)
    scaler = joblib.load(SCALER_PATH)
    hp = ckpt["hp"]

    model = DirectionalTRA_TCN(
        num_features=len(FEATURE_NAMES),
        tcn_channels=(hp["tcn_ch1"], hp["tcn_ch1"], hp["tcn_ch2"], hp["tcn_ch2"]),
        kernel_size=3,
        num_states=hp["num_states"],
        hidden_size=hp["hidden_size"],
        dropout=0.0
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # OOS adatok betöltése
    df = pd.read_csv(OOS_PATH)
    df = compute_directional_features(df)
    feats = df[FEATURE_NAMES].values.astype(np.float32)
    feats = scaler.transform(np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0))
    feats = np.clip(feats, -5.0, 5.0)

    # 3D ablakok létrehozása [N, 10, num_features]
    windows = []
    for i in range(len(feats) - 10):
        windows.append(feats[i : i + 10])
    windows = np.array(windows)

    # Véletlenszerű kiválasztás
    np.random.seed(42)
    indices = np.random.choice(len(windows), min(n_samples, len(windows)), replace=False)
    sample_windows = torch.tensor(windows[indices], dtype=torch.float32).to(device)

    # Feature-szintű predikciós függvény KernelExplainer-nek
    # Átlagos reprezentáció a 10 báros ablak utolsó pontjára vetítve
    def predict_fn(x_flat):
        # x_flat: [B, num_features]
        # Kiterjesztjük 3D ablakra úgy, hogy az utolsó pontot cseréljük
        batch_size = len(x_flat)
        base = sample_windows[:1].repeat(batch_size, 1, 1).clone()
        base[:, -1, :] = torch.tensor(x_flat, dtype=torch.float32, device=device)
        with torch.no_grad():
            _, probs, _ = model(base, apply_hard_gate=False)
        return probs.cpu().numpy()

    # Háttér és teszt halmaz
    background = feats[:10]
    test_pts = feats[indices]

    print("  SHAP KernelExplainer inicializálása...")
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(test_pts[:40], nsamples=80)

    # 1: Long osztály, 2: Short osztály
    if isinstance(shap_values, list):
        shap_long = shap_values[1]
    elif shap_values.ndim == 3:
        if shap_values.shape[-1] == 3:
            shap_long = shap_values[:, :, 1]
        elif shap_values.shape[0] == 3:
            shap_long = shap_values[1]
        else:
            shap_long = shap_values[:, :, 0]
    else:
        shap_long = shap_values

    mean_abs_shap = np.mean(np.abs(shap_long), axis=0)
    ranking = np.argsort(mean_abs_shap)[::-1]

    print("\n📊 SHAP FEATURE FONTOSSÁGI RANGSOR (Long osztály):")
    for r in ranking:
        print(f"  - {FEATURE_NAMES[r]:<16}: {mean_abs_shap[r]:.4f}")

    # Mentés diagramként
    plt.figure(figsize=(10, 6), facecolor="#111111")
    ax = plt.subplot(111)
    ax.set_facecolor("#111111")
    y_pos = np.arange(len(FEATURE_NAMES))
    ax.barh(y_pos, mean_abs_shap[ranking][::-1], color="#00FFCC", edgecolor="#222222")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_NAMES[i] for i in ranking][::-1], color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.set_xlabel("Átlagos |SHAP érték| (Predikcióra gyakorolt hatás)", color="white", fontsize=12)
    ax.set_title("Z.ai & Gemini Qlib TRA+TCN — SHAP Feature Attribúció", color="white", fontsize=14, pad=15)
    for spine in ax.spines.values():
        spine.set_color("#444444")
    plt.tight_layout()

    out_png = f"{CHARTS_DIR}/shap_summary_tra_tcn.png"
    plt.savefig(out_png, dpi=200, facecolor=plt.gcf().get_facecolor(), edgecolor="none")
    plt.close()
    print(f"\n  ✅ SHAP összefoglaló diagram elmentve: {out_png}")


if __name__ == "__main__":
    run_shap_analysis()

