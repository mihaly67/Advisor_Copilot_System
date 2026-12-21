#!/usr/bin/env python3
"""
eval_chart_vs_tratcn.py
=======================
Kempírikus Out-Of-Sample korreláció és manuális kereskedési szinergia-mérés
a TRA-TCN MTF és az új Csartelemző MTF Prediktor között.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from advisor.tra_tcn_mtf import MultiTimeframeTRATCN
from chart_predictor_mtf import MultiTimeframeChartPredictor
from train_chart_predictor import SYMBOL_FILES


def eval_symbol(symbol: str, n_samples: int = 180):
    sym = symbol.upper()
    cfg = SYMBOL_FILES[sym]
    df = pd.read_csv(cfg["exam"]).reset_index(drop=True)
    if "Volume" not in df.columns:
        df["Volume"] = df.get("TickVolume", 10)

    tcn = MultiTimeframeTRATCN(symbol=sym)
    cp = MultiTimeframeChartPredictor(symbol=sym)

    # Sűrű, egyenletes mintavétel az OOS vizsgán (min. 600 bár előzménnyel)
    start_idx = 600
    end_idx = len(df) - 15
    indices = np.linspace(start_idx, end_idx, min(n_samples, (end_idx - start_idx) // 5), dtype=int)

    tcn_bias = []
    cp_bias = []
    tcn_dirs = []
    cp_dirs = []
    fwd_3m_bps = []
    fwd_5m_bps = []

    for idx in indices:
        win = df.iloc[idx - 600 : idx + 1].copy()
        res_tcn = tcn.evaluate_all(win)
        res_cp = cp.evaluate(win)

        c_tcn = res_tcn.get("confluence", {})
        c_cp = res_cp.get("confluence", {})

        b_tcn = float(c_tcn.get("p_long_weighted", 0.33)) - float(c_tcn.get("p_short_weighted", 0.33))
        b_cp = float(c_cp.get("p_long_weighted", 0.33)) - float(c_cp.get("p_short_weighted", 0.33))

        d_tcn = 1 if "LONG" in c_tcn.get("direction", "HOLD") else (-1 if "SHORT" in c_tcn.get("direction", "HOLD") else 0)
        d_cp = 1 if "LONG" in c_cp.get("direction", "HOLD") else (-1 if "SHORT" in c_cp.get("direction", "HOLD") else 0)

        p0 = float(df["Close"].iloc[idx])
        p3 = float(df["Close"].iloc[idx + 3])
        p5 = float(df["Close"].iloc[idx + 5])

        tcn_bias.append(b_tcn)
        cp_bias.append(b_cp)
        tcn_dirs.append(d_tcn)
        cp_dirs.append(d_cp)
        fwd_3m_bps.append((p3 - p0) / p0 * 10000.0)
        fwd_5m_bps.append((p5 - p0) / p0 * 10000.0)

    tcn_bias = np.array(tcn_bias)
    cp_bias = np.array(cp_bias)
    tcn_dirs = np.array(tcn_dirs)
    cp_dirs = np.array(cp_dirs)
    fwd_3m = np.array(fwd_3m_bps)
    fwd_5m = np.array(fwd_5m_bps)

    r_p, p_p = pearsonr(tcn_bias, cp_bias) if np.std(tcn_bias) > 1e-8 and np.std(cp_bias) > 1e-8 else (0.0, 1.0)
    r_s, _ = spearmanr(tcn_bias, cp_bias) if np.std(tcn_bias) > 1e-8 and np.std(cp_bias) > 1e-8 else (0.0, 1.0)

    both_active = (tcn_dirs != 0) & (cp_dirs != 0)
    agree_mask = both_active & (tcn_dirs == cp_dirs)
    conflict_mask = both_active & (tcn_dirs != cp_dirs)

    def _winrate(mask, dirs, fwd):
        if not mask.any():
            return 0, 0.0, 0.0
        pnl = dirs[mask] * fwd[mask] - cfg["spread_bps"]
        return int(mask.sum()), round(float((pnl > 0).mean() * 100.0), 1), round(float(pnl.mean()), 2)

    tcn_only = _winrate(tcn_dirs != 0, tcn_dirs, fwd_5m)
    cp_only = _winrate(cp_dirs != 0, cp_dirs, fwd_5m)
    agree_st = _winrate(agree_mask, tcn_dirs, fwd_5m)

    print(
        f"[{sym:<6s}] Pearson r={r_p:+.3f} (p={p_p:.3g}) | Spearman={r_s:+.3f} | "
        f"Egyezés={int(agree_mask.sum())}, Konfliktus={int(conflict_mask.sum())} | "
        f"5m Nettó bps: TRA-TCN={tcn_only} | ChartPred={cp_only} | EGYÜTT={agree_st}"
    )
    return {
        "symbol": sym,
        "n_samples": len(indices),
        "pearson_r": round(float(r_p), 4),
        "pearson_p": round(float(p_p), 4),
        "spearman_r": round(float(r_s), 4),
        "agree_count": int(agree_mask.sum()),
        "conflict_count": int(conflict_mask.sum()),
        "tcn_only_5m": tcn_only,
        "cp_only_5m": cp_only,
        "agree_5m": agree_st,
    }


if __name__ == "__main__":
    out = {}
    for s in ["BTCUSD", "XAUUSD", "US500", "EURUSD"]:
        out[s] = eval_symbol(s)
    with open("/data/LGBM_copilot/models/chart_predictor/tratcn_correlation_report.json", "w") as f:
        json.dump(out, f, indent=2)
