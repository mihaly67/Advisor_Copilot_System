#!/usr/bin/env python3
"""
Z.ai Hierarchikus Multi-Horizon (5m, 10m, 15m) Rezsim és Likviditási Becslő
==========================================================================
A Z.ai kvantitatív architektúra szerint a 3 idősík NEM redundáns másolat,
hanem Likviditási Stratifikáció:
- 15m Horizont: Makró rezsim (Intézményi likviditás, napi struktúra, ragadós Dwell-Time)
- 10m Horizont: Mezo rezsim (Session flow, belső likviditási szintek és korrekciók)
- 5m Horizont:  Mikro rezsim (Taktikai belépés, order-flow momentum)

Hierarchikus maszkolás:
A 15m diktálja a makró irányt, a 10m ellenőrzi a struktúrát, az 5m az időzítést adja.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from advisor.config import AdvisorConfig


class MultiHorizonEstimator:
    """Z.ai Hierarchikus Több-Horizontú (5m, 10m, 15m) HMM és Rezsim Becslő."""

    def __init__(self, config: AdvisorConfig):
        self.config = config
        self.transmat: Optional[np.ndarray] = None
        self.state_names = ['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull']
        self.state_order = [5, 1, 4, 0, 3, 2]
        self._load_hmm_transmat()

    def _load_hmm_transmat(self):
        """Betölti a betanított HMM átmeneti mátrixot és állapot sorrendet."""
        try:
            path = self.config.hmm_model_path
            if Path(path).exists():
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                if 'model' in data and hasattr(data['model'], 'transmat_'):
                    self.transmat = np.array(data['model'].transmat_, dtype=float)
                self.state_names = data.get('state_names', self.state_names)
                self.state_order = data.get('state_order', self.state_order)
        except Exception:
            self.transmat = None

    def estimate_horizons(
        self,
        bars_df: pd.DataFrame,
        sr_data: Dict[str, Any],
        hmm_data: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Z.ai Hierarchikus likviditási szintek és aszinkron rezsim becslés (5m, 10m, 15m).
        """
        n = len(bars_df)
        if n < 20:
            return self._empty_horizons()

        c = bars_df['close'].values
        
        # Kauzális S/R fali büntetés
        dist_res = sr_data.get('dist_to_res_atr', 1.0)
        dist_sup = sr_data.get('dist_to_sup_atr', 1.0)
        res_wall_penalty = max(0.0, (0.40 - dist_res) * 0.35) if dist_res < 0.40 else 0.0
        sup_wall_penalty = max(0.0, (0.40 - dist_sup) * 0.35) if dist_sup < 0.40 else 0.0

        # Hatékonysági arány (Kaufman Efficiency Ratio az utolsó 15 bárra)
        if n >= 16:
            net_change = abs(c[-1] - c[-16])
            gross_change = np.sum(np.abs(np.diff(c[-16:])))
            efficiency = (net_change / gross_change) if gross_change > 0 else 0.5
        else:
            efficiency = 0.5

        # HMM kiinduló eloszlás
        posteriors_window = hmm_data.get('posteriors_window', [])
        posterior = hmm_data.get('posterior', [])
        if isinstance(posterior, (list, np.ndarray)) and len(posterior) == 6 and sum(posterior) > 0.01:
            gamma_t = np.array(posterior, dtype=float)
            gamma_t = gamma_t / np.sum(gamma_t)
        else:
            gamma_t = np.ones(6) / 6.0

        so = self.state_order if len(getattr(self, 'state_order', [])) == 6 else [0, 1, 2, 3, 4, 5]

        # Rugalmas oszlop aggregáció
        agg_map = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}
        for v in ['volume', 'TickVolume', 'tickvolume']:
            if v in bars_df.columns:
                agg_map[v] = 'sum'
                break

        # ── KAUZÁLIS MARKOV PROPAGÁCIÓ ÉS LIKVIDITÁSI HORIZONTOK (5m, 10m, 15m) ──
        # A Rabiner Causal HMM átmeneti mátrix (Chapman-Kolmogorov egyenlet: gamma_{t+k} = gamma_t @ P^k)
        # és az ATR-normalizált árfolyam-impulzus szintézise minden idősíkra dinamikusan.
        
        # ATR számítás az árfolyamváltozások normalizálásához
        h_arr = bars_df['high'].values if 'high' in bars_df.columns else c
        l_arr = bars_df['low'].values if 'low' in bars_df.columns else c
        tr = np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - np.roll(c, 1)), np.abs(l_arr - np.roll(c, 1))))
        tr[0] = h_arr[0] - l_arr[0]
        atr_val = float(pd.Series(tr).rolling(14, min_periods=1).mean().iloc[-1])
        atr_safe = max(atr_val, float(c[-1]) * 0.0003)

        def compute_single_horizon(k_bars: int, tf_name: str, wall_pen_long: float, wall_pen_short: float):
            # 1. Kauzális Chapman-Kolmogorov Markov szorzás
            if self.transmat is not None and self.transmat.shape == (6, 6):
                Ah_k = np.linalg.matrix_power(self.transmat, k_bars)
                gamma_k = gamma_t @ Ah_k
                # so rendezett: so[0] legmedvébb, so[1] medve, so[2] lapos le, so[3] lapos fel, so[4] bika, so[5] legbikább
                hmm_s_k = float(gamma_k[so[0]] + gamma_k[so[1]] + 0.65 * gamma_k[so[2]])
                hmm_l_k = float(gamma_k[so[5]] + gamma_k[so[4]] + 0.65 * gamma_k[so[3]])
                hmm_c_k = max(0.05, 0.35 * (gamma_k[so[2]] + gamma_k[so[3]]))
            else:
                hmm_s_k, hmm_l_k, hmm_c_k = 0.33, 0.33, 0.34

            # 2. ATR-normalizált empirikus hozam a k_bars időszakra
            lookback = min(n - 1, k_bars)
            delta_pts = float(c[-1] - c[-1 - lookback]) if lookback >= 1 else 0.0
            delta_atr = delta_pts / atr_safe

            # Reszponzív impulzus momentum hozzájárulás (dinamikus ATR-rel)
            mom_l_k = float(np.clip(0.33 + delta_atr * 0.22, 0.04, 0.85))
            mom_s_k = float(np.clip(0.33 - delta_atr * 0.22, 0.04, 0.85))
            mom_c_k = max(0.08, 1.0 - (mom_l_k + mom_s_k))

            # 3. Bayes-i fúzió: 45% Markov elméleti eloszlás + 55% aktuális árfolyam-flow
            raw_l = 0.45 * hmm_l_k + 0.55 * mom_l_k - wall_pen_long
            raw_s = 0.45 * hmm_s_k + 0.55 * mom_s_k - wall_pen_short
            raw_c = 0.45 * hmm_c_k + 0.55 * mom_c_k

            raw_l = max(0.04, raw_l)
            raw_s = max(0.04, raw_s)
            raw_c = max(0.05, raw_c)

            tot = raw_l + raw_s + raw_c
            p_l = round(float(raw_l / tot), 2)
            p_s = round(float(raw_s / tot), 2)
            p_c = round(max(0.0, 1.0 - (p_l + p_s)), 2)

            # Reszponzív címkézés a dominancia elve alapján:
            delta_sig = p_l - p_s
            if delta_sig >= 0.03 and p_l >= 0.33:
                rec = f"LONG ({tf_name.upper()})"
                top_state = "Bull_Regime"
            elif delta_sig <= -0.03 and p_s >= 0.33:
                rec = f"SHORT ({tf_name.upper()})"
                top_state = "Bear_Regime"
            else:
                rec = "CHOP / RANGE"
                top_state = "Chop_Range"

            return {
                'p_long': p_l,
                'p_short': p_s,
                'p_chop': p_c,
                'recommendation': rec,
                'confidence': round(max(p_l, p_s, p_c), 2),
                'top_state': top_state,
                'delta': round(p_l - p_s, 2)
            }

        horiz_5m = compute_single_horizon(5, "5m", res_wall_penalty * 0.5, sup_wall_penalty * 0.5)
        horiz_10m = compute_single_horizon(10, "10m", res_wall_penalty * 0.8, sup_wall_penalty * 0.8)
        horiz_15m = compute_single_horizon(15, "macro", res_wall_penalty, sup_wall_penalty)
        horiz_15m['macro_bias'] = 'BULL' if horiz_15m['p_long'] > horiz_15m['p_short'] + 0.05 else ('BEAR' if horiz_15m['p_short'] > horiz_15m['p_long'] + 0.05 else 'RANGE')

        return {
            '5m': horiz_5m,
            '10m': horiz_10m,
            '15m': horiz_15m
        }

    def _empty_horizons(self) -> Dict[str, Dict[str, Any]]:
        return {
            tf: {
                'p_long': 0.33,
                'p_short': 0.33,
                'p_chop': 0.34,
                'recommendation': 'INSUFFICIENT_DATA',
                'confidence': 0.34,
                'top_state': 'none',
                'delta': 0.0
            }
            for tf in ['5m', '10m', '15m']
        }
