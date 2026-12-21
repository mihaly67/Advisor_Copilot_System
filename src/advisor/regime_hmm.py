#!/usr/bin/env python3
"""
L1.5 HMM Piaci Rezsim és Anomália Követő
=======================================
Kauzális Rabiner / GaussianHMM állapotbecslés és anomália-detektálás.
Támogatja a 6-állapotú modellt mind BTCUSD mind XAUUSD instrumentumokon.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from advisor.config import AdvisorConfig

try:
    from hmm_anomaly_detector import HMMAnomalyDetector
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from hmm_anomaly_detector import HMMAnomalyDetector

warnings.filterwarnings('ignore', category=UserWarning)


def compute_hmm_features_robust(bars_df: pd.DataFrame) -> pd.DataFrame:
    """Kiszámítja a 6 HMM feature-t szigorúan kauzális gördülő ablakokkal bármilyen oszlopelnevezés mellett."""
    cols = {c.lower(): c for c in bars_df.columns}
    c_col = cols.get('close', 'Close')
    h_col = cols.get('high', 'High')
    l_col = cols.get('low', 'Low')
    o_col = cols.get('open', 'Open')
    v_col = cols.get('volume', cols.get('num_ticks', cols.get('tickvolume', cols.get('vol', 'vol'))))

    c = bars_df[c_col].astype(float)
    h = bars_df[h_col].astype(float)
    l = bars_df[l_col].astype(float)
    o = bars_df[o_col].astype(float) if o_col in bars_df.columns else c
    v = bars_df[v_col].astype(float) if v_col in bars_df.columns else pd.Series(10.0, index=bars_df.index)

    # 1. ret_1: 1-báros hozam
    ret_1 = c.pct_change(1).fillna(0.0)

    # 2. atr_pct: normalizált ATR
    hl = h - l
    hc = (h - c.shift(1)).abs()
    lc = (l - c.shift(1)).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=1).mean().replace(0, np.nan)
    atr_pct = (atr / c).fillna(0.005)
    atr_safe = atr.fillna(c * 0.005).replace(0, 1.0)

    # 3. rv_10: 10-báros realizált volatilitás
    rv_10 = ret_1.rolling(10, min_periods=1).std().fillna(0.002)

    # 4. rsi_14: Relative Strength Index
    delta = c.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14, min_periods=1).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14, min_periods=1).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # 5. boll_width: Bollinger sáv szélesség / ATR
    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=1).std().fillna(0.0)
    boll_width = ((2.0 * std20) / atr_safe).fillna(1.0)

    # 6. vol_imbalance: Forgalmi egyensúlytalanság (up vs dn bars)
    up_vol = (v * (c > o).astype(float)).rolling(20, min_periods=1).sum()
    dn_vol = (v * (c <= o).astype(float)).rolling(20, min_periods=1).sum()
    vol_tot = up_vol + dn_vol
    vol_imbalance = np.where(vol_tot > 0, (up_vol - dn_vol) / vol_tot, 0.0)

    # 7. mom_persist_15: 15-báros iránytartási arány (% pozitív hozam)
    mom_persist_15 = (ret_1 > 0).astype(float).rolling(15, min_periods=1).mean().fillna(0.5)

    # 8. poc_dist: távolság a 20-báros forgalmi VWAP-tól ATR egységben
    vol_sum = v.rolling(20, min_periods=1).sum()
    cv_sum = (c * v).rolling(20, min_periods=1).sum()
    vwap = np.where(vol_sum > 0, cv_sum / vol_sum, c)
    poc_dist = ((c - vwap) / atr_safe).clip(-5.0, 5.0).fillna(0.0)

    return pd.DataFrame({
        'ret_1': ret_1,
        'atr_pct': atr_pct,
        'rv_10': rv_10,
        'rsi_14': rsi_14,
        'boll_width': boll_width,
        'vol_imbalance': vol_imbalance,
        'mom_persist_15': mom_persist_15,
        'poc_dist': poc_dist
    }, index=bars_df.index).dropna()


class HMMRegimeTracker:
    """OOS-validált HMM állapotbecslő és valós idejű anomália motor."""

    def __init__(self, config: AdvisorConfig):
        self.config = config
        self.detector: Optional[HMMAnomalyDetector] = None
        self.state_names = ['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull']
        self.state_order = [5, 1, 4, 0, 3, 2]
        self.ll_threshold = config.hmm_ll_threshold
        self.is_loaded = False
        self._load_model()

    def _load_model(self):
        """HMM detektor inicializálása."""
        path = self.config.hmm_model_path
        try:
            self.detector = HMMAnomalyDetector(
                model_path=path if Path(path).exists() else None,
                instrument=self.config.symbol
            )
            self.state_names = getattr(self.detector, 'state_names', self.state_names)
            self.state_order = getattr(self.detector, 'state_order', self.state_order)
            self.ll_threshold = getattr(self.detector, 'll_stats', {}).get('threshold', self.ll_threshold)
            self.is_loaded = True
        except Exception as e:
            self.is_loaded = False

    def evaluate_regime(self, bars_df: pd.DataFrame) -> Dict[str, Any]:
        """Rolling ablak log-likelihood, posterior és anomália becslése."""
        if not self.is_loaded or self.detector is None or len(bars_df) < 15:
            return self._fallback_result('insufficient_data')

        try:
            feat_df = compute_hmm_features_robust(bars_df)
            if len(feat_df) < 15:
                return self._fallback_result('short_feature_df')

            det_res = self.detector.detect(feat_df)
            curr_state = int(det_res.get('hmm_state', 2))
            regime_name = str(det_res.get('hmm_state_name', 'neutral'))
            post = list(det_res.get('posterior_gamma', []))
            if not post or len(post) != 6:
                post = [1/6] * 6
                post[curr_state] = 0.50
                rem = 0.50 / 5.0
                for i in range(6):
                    if i != curr_state:
                        post[i] = rem

            ll = float(det_res.get('log_likelihood', -300.0))
            is_anomaly = bool(det_res.get('anomaly_level') == 'critical' or ll < self.ll_threshold)

            return {
                'regime': regime_name,
                'anomaly': is_anomaly,
                'logl': round(ll, 2),
                'state_id': curr_state,
                'confidence': float(det_res.get('state_confidence', 0.5)),
                'score': float(det_res.get('anomaly_score', 0.0)),
                'level': str(det_res.get('anomaly_level', 'normal')),
                'type': str(det_res.get('anomaly_type', 'none')),
                'entropy_norm': float(det_res.get('entropy_norm', 0.0)),
                'kl': float(det_res.get('kl_stationary', 0.0)),
                'surprise': float(det_res.get('bayesian_surprise', 0.0)),
                'score_ll': float(det_res.get('score_ll', 0.0)),
                'score_trans': float(det_res.get('score_trans', 0.0)),
                'score_osc': float(det_res.get('score_osc', 0.0)),
                'w_ll': float(det_res.get('w_ll', 0.35)),
                'w_trans': float(det_res.get('w_trans', 0.30)),
                'w_osc': float(det_res.get('w_osc', 0.35)),
                'r1': float(det_res.get('expected_return_1', 0.0)),
                'r5': float(det_res.get('expected_return_5', 0.0)),
                'duration': float(det_res.get('expected_duration', 0.0)),
                'rare_trans': bool(det_res.get('rare_transition', False)),
                'rare': bool(det_res.get('rare_transition', False)),
                'vol': float(det_res.get('state_volatility', 0.0)),
                'trend_str': float(det_res.get('trend_strength', 0.0)),
                'alt_name': str(det_res.get('alt_state_name', '---')),
                'alt_prob': float(det_res.get('alt_state_prob', 0.0)),
                'dq_speed': float(det_res.get('dq_speed', 0.0)),
                'is_building': bool(det_res.get('is_building', False)),
                'is_dissolving': bool(det_res.get('is_dissolving', False)),
                'is_interrupted': bool(det_res.get('is_interrupted', False)),
                'posterior': post,
                'posteriors_window': det_res.get('posteriors_window', []),
                'state_order': getattr(self.detector, 'state_order', self.state_order),
                'state_names': getattr(self.detector, 'state_names', self.state_names),
                's_warning': float(det_res.get('s_warning', 0.54)),
                's_critical': float(det_res.get('s_critical', 1.08)),
                'kl_warning': float(det_res.get('kl_warning', 1.78)),
                'kl_critical': float(det_res.get('kl_critical', 2.67)),
                'h_warning': float(det_res.get('h_warning', 0.70)),
                'anomaly_warning': float(det_res.get('anomaly_warning', 0.30)),
                'anomaly_critical': float(det_res.get('anomaly_critical', 0.60)),
            }
        except Exception:
            return self._fallback_result('exception')

    def _fallback_result(self, reason: str = 'unknown') -> Dict[str, Any]:
        return {
            'regime': 'neutral',
            'anomaly': False,
            'logl': -300.0,
            'state_id': 2,
            'confidence': 0.50,
            'score': 0.0,
            'level': 'normal',
            'type': 'none',
            'entropy_norm': 0.20,
            'kl': 0.50,
            'surprise': 0.0,
            'score_ll': 0.0,
            'score_trans': 0.0,
            'score_osc': 0.0,
            'w_ll': 0.35,
            'w_trans': 0.30,
            'w_osc': 0.35,
            'r1': 0.0,
            'r5': 0.0,
            'duration': 10.0,
            'rare_trans': False,
            'rare': False,
            'vol': 1.0,
            'trend_str': 0.50,
            'alt_name': 'flat_up',
            'alt_prob': 0.20,
            'dq_speed': 0.0,
            'is_building': False,
            'is_dissolving': False,
            'is_interrupted': False,
            'posterior': [0.05, 0.15, 0.30, 0.30, 0.15, 0.05],
            'state_order': getattr(self, 'state_order', [5, 1, 4, 0, 3, 2]),
            'state_names': getattr(self, 'state_names', ['bear', 'mild_bear', 'flat_down', 'flat_up', 'mild_bull', 'bull']),
            's_warning': 0.54,
            's_critical': 1.08,
            'kl_warning': 1.78,
            'kl_critical': 2.67,
            'h_warning': 0.70,
            'anomaly_warning': 0.30,
            'anomaly_critical': 0.60,
        }


