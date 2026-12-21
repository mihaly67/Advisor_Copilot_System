#!/usr/bin/env python3
"""
BTCUSD 5-Minute Base GaussianHMM Training
========================================
Tanítja a 6-állapotú HMM rezsim- és anomália-modellt 5 perces gyertyákon.
Zajmentes, stabil 2.5-4 órás makró piaci állapotkövetés.
"""
import sys, time, pickle, warnings
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings('ignore')

HMM_FEATURES = ['ret_1', 'atr_pct', 'rv_10', 'rsi_14', 'boll_width', 'vol_imbalance']
N_STATES = 6
HMM_WINDOW = 30  # 30 * 5m = 150 perc (2.5 órás rolling kontextus)
LL_THRESHOLD_SIGMA = 2.0

DATA_PATH = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed/bars_5m_full_BTCUSD.csv")
MODEL_DIR = Path("/data/LGBM_copilot/models")
HMM_DIR = Path("/data/LGBM_copilot/models/hmm")
HMM_DIR.mkdir(parents=True, exist_ok=True)


def compute_5m_features(df: pd.DataFrame) -> pd.DataFrame:
    print(f"Építjük a 6 HMM feature-t {len(df):,} db 5 perces gyertyából...")
    c = df['Close']
    o = df['Open']
    h = df['High']
    l = df['Low']
    vol = df.get('Num_Ticks', df.get('Volume', pd.Series(10, index=df.index)))

    # 1. ret_1
    ret_1 = c.pct_change(1)

    # 2. atr_pct
    high_low = h - l
    atr = high_low.rolling(14, min_periods=1).mean().replace(0, np.nan)
    atr_pct = (atr / c).fillna(0.005)

    # 3. rv_10
    rv_10 = ret_1.rolling(10, min_periods=1).std().fillna(0.002)

    # 4. rsi_14
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # 5. boll_width
    std20 = c.rolling(20, min_periods=1).std().fillna(1.0)
    boll_width = ((2.0 * std20) / atr).fillna(2.0)

    # 6. vol_imbalance
    up_vol = (vol * (c > o).astype(float)).rolling(14, min_periods=1).sum()
    dn_vol = (vol * (c <= o).astype(float)).rolling(14, min_periods=1).sum()
    vol_imbalance = ((up_vol - dn_vol) / (up_vol + dn_vol).replace(0, np.nan)).fillna(0.0)

    feat_df = pd.DataFrame({
        'ret_1': ret_1,
        'atr_pct': atr_pct,
        'rv_10': rv_10,
        'rsi_14': rsi_14,
        'boll_width': boll_width,
        'vol_imbalance': vol_imbalance
    }).dropna()

    return feat_df


def compute_ll_stats(model, X, window=HMM_WINDOW):
    n = len(X)
    step = max(1, n // 2000) # Mintavételezés a sebességért
    lls = []
    for i in range(window, n, step):
        chunk = X[i-window:i]
        try:
            lls.append(model.score(chunk))
        except Exception:
            pass
    lls_valid = np.array(lls)
    mean = float(np.mean(lls_valid))
    std = float(np.std(lls_valid))
    threshold = mean - LL_THRESHOLD_SIGMA * std
    return {
        'mean': mean,
        'std': std,
        'threshold': threshold,
        'min': float(np.min(lls_valid)),
        'max': float(np.max(lls_valid)),
        'p5': float(np.percentile(lls_valid, 5))
    }


def main():
    print("=" * 80)
    print("🚀 BTCUSD 5-PERCES ALAPÚ GAUSSIAN-HMM BETANÍTÁSA")
    print("=" * 80)

    df = pd.read_csv(DATA_PATH)
    feat_df = compute_5m_features(df)
    
    # Utolsó 50,000 db 5 perces gyertya (~170 napnyi folyamatos piac)
    MAX_SAMPLES = 50000
    if len(feat_df) > MAX_SAMPLES:
        X_raw = feat_df[HMM_FEATURES].tail(MAX_SAMPLES).values
    else:
        X_raw = feat_df[HMM_FEATURES].values

    print(f"📖 Tanító minták: {len(X_raw):,} db 5 perces bár.")

    # QuantileTransformer + StandardScaler
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(5000, len(X_raw)//10), random_state=42)
    X_norm = qt.fit_transform(X_raw)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_norm)

    # Multi-start EM fitting
    print("\n⏳ Multi-start EM tréning (6 állapot)...")
    best_model = None
    best_ll = -np.inf

    for trial in range(5):
        m = GaussianHMM(
            n_components=N_STATES,
            covariance_type='diag',
            n_iter=100,
            tol=1e-4,
            random_state=trial * 17 + 42,
            implementation='log'
        )
        try:
            m.fit(X_scaled)
            ll = m.score(X_scaled)
            if ll > best_ll:
                best_ll = ll
                best_model = m
            print(f"  [Trial {trial+1}/5] Log-Likelihood: {ll:.2f}")
        except Exception as e:
            print(f"  [Trial {trial+1}/5] Hiba: {e}")

    print(f"\n★ Legjobb HMM modell: Log-Likelihood={best_ll:.2f}")

    # Állapotok rendezése a ret_1 hozam szerint (Bear -> Bull)
    ret_idx = HMM_FEATURES.index('ret_1')
    means = best_model.means_
    state_order = np.argsort(means[:, ret_idx]).tolist()
    state_names = ['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull']

    print("\n📊 Állapotok hozam alapú rangsora:")
    for rank, s in enumerate(state_order):
        ret_val = means[s, ret_idx]
        vol_val = means[s, HMM_FEATURES.index('atr_pct')]
        print(f"  Rank {rank} ({state_names[rank]}): State #{s} -> Return={ret_val:+.3f} σ, Volatility={vol_val:+.3f} σ")

    # LL statisztika
    print(f"\n📏 Log-Likelihood anomália küszöbök számítása (ablak={HMM_WINDOW} bár = 2.5 óra)...")
    ll_stats = compute_ll_stats(best_model, X_scaled, HMM_WINDOW)
    print(f"  Átlag: {ll_stats['mean']:.2f}, Std: {ll_stats['std']:.2f}")
    print(f"  Anomália küszöb (μ - 2σ): {ll_stats['threshold']:.2f}")

    payload = {
        'model': best_model,
        'qt': qt,
        'scaler': scaler,
        'feature_cols': HMM_FEATURES,
        'n_states': N_STATES,
        'bic': -2 * best_ll + (N_STATES * (N_STATES - 1) + N_STATES * len(HMM_FEATURES) * 2) * np.log(len(X_scaled)),
        'll_stats': ll_stats,
        'state_names': state_names,
        'state_order': state_order,
        'window': HMM_WINDOW,
        'll_threshold_sigma': LL_THRESHOLD_SIGMA,
        'instrument': 'BTCUSD',
        'timeframe': '5m',
        'n_samples': len(X_raw),
        'trained_at': datetime.now().isoformat()
    }

    # Mentés mindkét helyre
    p1 = HMM_DIR / "BTCUSD_hmm_v1.pkl"
    p2 = MODEL_DIR / "BTCUSD_hmm_v1.pkl"
    with open(p1, 'wb') as f:
        pickle.dump(payload, f)
    with open(p2, 'wb') as f:
        pickle.dump(payload, f)

    print(f"\n💾 HMM modell sikeresen elmentve:\n  -> {p1}\n  -> {p2}")
    print("=" * 80)


if __name__ == '__main__':
    main()
