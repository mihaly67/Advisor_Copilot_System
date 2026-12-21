#!/usr/bin/env python3
"""
RL Döntési Agy (Machine Learning / RL Decision Brain)
===================================================
A FinRL (StockTradingEnv/BitcoinEnv) és az Aurum (GoldTradingEnv)
döntési logikájának dedikált, moduláris adaptációja.

Felelőssége:
1. Virtuális RL állapotvektor előállítása kauzális M1 jellemzőkből (mikro-momentum, volatilitás).
2. Szándék és cselekvési eloszlás: P(BUY), P(HOLD), P(SELL), P(CLOSE) és Folyamatos Forecast [-1.0 .. +1.0].
3. Critic Advantage: A(s, a) (várható haszon a spread levonása után).
4. Dinamikus kiszállási szignál (Edge Decay / Momentum elhalás észlelése).
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from advisor.config import AdvisorConfig


class RLDecisionBrain:
    """A robot gondolkodását és döntési logikáját megtestesítő tanácsadó réteg."""

    def __init__(self, config: Optional[AdvisorConfig] = None):
        self.config = config or AdvisorConfig()

    def evaluate_decision(
        self,
        bars_df: pd.DataFrame,
        sr_data: Dict[str, Any],
        hmm_data: Dict[str, Any],
        current_spread_pts: float = 0.20
    ) -> Dict[str, Any]:
        """Kiszámolja a virtuális robot cselekvési szándékát, magabiztosságát és várható előnyét."""
        n_bars = len(bars_df)
        if n_bars < 10:
            return {
                'forecast': 0.0,
                'action': 'HOLD',
                'p_buy': 0.33,
                'p_hold': 0.34,
                'p_sell': 0.33,
                'edge_advantage_pts': 0.0,
                'confidence_pct': 0,
                'dynamic_exit_signal': False,
                'rationale': 'Elégtelen M1 adat a robot döntéshez.'
            }

        closes = bars_df['close'].values
        highs = bars_df['high'].values
        lows = bars_df['low'].values
        curr_price = float(closes[-1])

        # 1. Mikro-momentum jellemzők (1, 2, 3, 5 bar)
        ret_1 = float((closes[-1] - closes[-2]) / max(closes[-2], 1e-6))
        ret_2 = float((closes[-1] - closes[-3]) / max(closes[-3], 1e-6)) if n_bars >= 3 else ret_1
        ret_5 = float((closes[-1] - closes[-6]) / max(closes[-6], 1e-6)) if n_bars >= 6 else ret_2

        # 2. Kauzális mikro-ATR (10 periódus)
        tr = np.maximum(
            highs[-10:] - lows[-10:],
            np.maximum(
                np.abs(highs[-10:] - np.roll(closes[-11:-1], 1)),
                np.abs(lows[-10:] - np.roll(closes[-11:-1], 1))
            )
        )
        atr = float(np.mean(tr)) if len(tr) > 0 and np.mean(tr) > 0 else 1.0

        # 3. Bollinger-pozíció (-1.0 alsó szalag, +1.0 felső szalag)
        lookback_bb = min(20, n_bars)
        bb_mean = float(np.mean(closes[-lookback_bb:]))
        bb_std = float(np.std(closes[-lookback_bb:])) + 1e-6
        bb_z = float((curr_price - bb_mean) / (2.0 * bb_std))  # [-1, +1] tartomány

        # 4. HMM állapot és S/R távolság hatása
        hmm_regime = hmm_data.get('regime', 'neutral')
        regime_bias = 0.0
        if 'bull' in hmm_regime:
            regime_bias = 0.25 if 'mild' in hmm_regime else 0.50
        elif 'bear' in hmm_regime:
            regime_bias = -0.25 if 'mild' in hmm_regime else -0.50

        near_res = sr_data.get('near_resistance', False)
        near_sup = sr_data.get('near_support', False)

        # 5. Szintetizált robot forecast F in [-1.0, +1.0]
        # Súlyozás: mikro-momentum (40%), HMM bias (30%), Bollinger helyzet (20%), S/R korlát (10%)
        raw_momentum = (ret_1 * 0.4 + ret_2 * 0.3 + ret_5 * 0.3) / (atr / curr_price + 1e-6)
        clamped_mom = np.clip(raw_momentum * 0.5, -0.6, 0.6)

        forecast = float(clamped_mom + regime_bias * 0.4 - bb_z * 0.1)

        # S/R büntetés: ha közvetlenül ellenállás alatt vagyunk, a vétel tiltva
        if near_res and forecast > 0:
            forecast *= 0.2  # Erős levágás
        elif near_sup and forecast < 0:
            forecast *= 0.2

        forecast = float(np.clip(forecast, -1.0, 1.0))

        # 6. Policy valószínűségek (Softmax a forecast körül)
        # buy logits = exp(2 * forecast), sell logits = exp(-2 * forecast), hold logits = 1.0
        logits = np.array([max(0.0, forecast * 2.5), 0.5, max(0.0, -forecast * 2.5)])
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        p_buy, p_hold, p_sell = float(probs[0]), float(probs[1]), float(probs[2])

        # 7. Critic Advantage A(s, a): Várható elmozdulás a spread felett
        expected_move_pts = abs(forecast) * (atr * 1.5)
        edge_pts = float(expected_move_pts - current_spread_pts)

        # 8. Cselekvési döntés
        confidence_pct = int(min(100, max(0, abs(forecast) * 100 * (1.0 - p_hold))))
        if forecast >= 0.35 and edge_pts > 0:
            action = 'STRONG_BUY' if forecast >= 0.65 else 'BUY'
        elif forecast <= -0.35 and edge_pts > 0:
            action = 'STRONG_SELL' if forecast <= -0.65 else 'SELL'
        else:
            action = 'HOLD'

        # 9. Dinamikus elhalás szignál (Dynamic Edge Decay)
        # Ha a korábbi momentum hirtelen elhal vagy ellene fordul a mikro-gyertya
        dynamic_exit = False
        if abs(forecast) < 0.20 or (raw_momentum * forecast < -0.15):
            dynamic_exit = True

        rationale_parts = []
        if action in ('STRONG_BUY', 'BUY'):
            rationale_parts.append(f"Gép VÉTELI szándék: Forecast {forecast:+.2f}, várható él: +{edge_pts:.2f} pt")
        elif action in ('STRONG_SELL', 'SELL'):
            rationale_parts.append(f"Gép ELADÁSI szándék: Forecast {forecast:+.2f}, várható él: +{edge_pts:.2f} pt")
        else:
            rationale_parts.append(f"Gép TARTÓZKODÁS (HOLD): Piaci zaj, nincs spread feletti tiszta él (Advantage={edge_pts:.2f} pt)")

        if near_res:
            rationale_parts.append("Figyelem: M15 Ellenállás fal a közelben!")
        if near_sup:
            rationale_parts.append("Figyelem: M15 Támasz zóna a közelben!")

        return {
            'forecast': forecast,
            'action': action,
            'p_buy': p_buy,
            'p_hold': p_hold,
            'p_sell': p_sell,
            'atr_pts': atr,
            'edge_advantage_pts': max(0.0, edge_pts),
            'confidence_pct': confidence_pct,
            'dynamic_exit_signal': dynamic_exit,
            'rationale': ' | '.join(rationale_parts)
        }

