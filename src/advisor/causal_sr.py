#!/usr/bin/env python3
"""
L1 Kauzális Támasz, Ellenállás és Zigzag Elemző
==============================================
Szigorúan szivárgásmentes, csak múltbeli zárt adatokból dolgozó szintkalkulátor.
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from advisor.config import AdvisorConfig


class CausalSR:
    """Szivárgásmentes S/R és Zigzag elemző."""

    def __init__(self, config: AdvisorConfig):
        self.config = config

    def calculate_levels(self, bars_df: pd.DataFrame) -> Dict[str, Any]:
        """Kauzális S/R szintek, távolságok és kanóc-elnyelés kiszámítása."""
        n = len(bars_df)
        if n < 20:
            return {
                'micro_r': 0.0, 'micro_s': 0.0,
                'dist_to_res_atr': 1.0, 'dist_to_sup_atr': 1.0,
                'bars_since_pivot': 10, 'last_pivot_type': 'NONE',
                'atr': 1.0, 'near_res_warning': False, 'near_sup_warning': False
            }

        c = bars_df['close'].values
        h = bars_df['high'].values
        l = bars_df['low'].values
        curr_price = c[-1]

        # ── 1. ATR Számítás ──
        high_low = bars_df['high'] - bars_df['low']
        atr = high_low.rolling(14).mean().iloc[-1]
        if pd.isna(atr) or atr <= 0:
            atr = curr_price * 0.0001 if curr_price < 20.0 else (curr_price * 0.001)

        # ── 2. Visszatekintő gördülő szintek (Lookback) ──
        # Csak a korábbi [idx-lookback : idx] gyertyák max/min értékei (nincs jövőbe látás)
        lb_m1 = min(n, self.config.sr_lookback_m1)
        micro_r = np.max(h[-lb_m1:])
        micro_s = np.min(l[-lb_m1:])

        # ── 3. Kauzális Zigzag Pivotok (Csak discover_idx <= current) ──
        thr = self.config.zigzag_threshold_pct
        pivots: List[Dict[str, Any]] = []
        direction = 0
        last_piv_price = c[0]
        
        for i in range(1, n):
            diff = (c[i] - last_piv_price) / last_piv_price
            if direction == 0:
                if diff >= thr:
                    direction = 1
                    pivots.append({'disc_idx': i, 'type': 'LOW', 'price': last_piv_price})
                    last_piv_price = c[i]
                elif diff <= -thr:
                    direction = -1
                    pivots.append({'disc_idx': i, 'type': 'HIGH', 'price': last_piv_price})
                    last_piv_price = c[i]
            elif direction == 1:
                if c[i] > last_piv_price:
                    last_piv_price = c[i]
                elif diff <= -thr:
                    direction = -1
                    pivots.append({'disc_idx': i, 'type': 'HIGH', 'price': last_piv_price})
                    last_piv_price = c[i]
            elif direction == -1:
                if c[i] < last_piv_price:
                    last_piv_price = c[i]
                elif diff >= thr:
                    direction = 1
                    pivots.append({'disc_idx': i, 'type': 'LOW', 'price': last_piv_price})
                    last_piv_price = c[i]

        high_pivots = [p['price'] for p in pivots if p['type'] == 'HIGH']
        low_pivots = [p['price'] for p in pivots if p['type'] == 'LOW']
        
        nearest_res = min([p for p in high_pivots if p >= curr_price], default=micro_r)
        nearest_sup = max([p for p in low_pivots if p <= curr_price], default=micro_s)

        dist_res_atr = max(0.0, (nearest_res - curr_price) / atr)
        dist_sup_atr = max(0.0, (curr_price - nearest_sup) / atr)

        last_piv = pivots[-1] if pivots else {'disc_idx': 0, 'type': 'NONE'}
        bars_since = n - 1 - last_piv.get('disc_idx', 0)

        # ── 4. Távolság-alapú figyelmeztetések ──
        # Ha 0.30 ATR-en belül van az ellenállás, LONG tiltás (nem veszünk a falba)
        near_res = dist_res_atr < self.config.sr_proximity_buffer_atr
        near_sup = dist_sup_atr < self.config.sr_proximity_buffer_atr

        dec = 5 if curr_price < 20.0 else (3 if curr_price < 300.0 else 2)
        return {
            'micro_r': round(float(nearest_res), dec),
            'micro_s': round(float(nearest_sup), dec),
            'dist_to_res_atr': round(float(dist_res_atr), 2),
            'dist_to_sup_atr': round(float(dist_sup_atr), 2),
            'bars_since_pivot': int(bars_since),
            'last_pivot_type': str(last_piv.get('type', 'NONE')),
            'atr': round(float(atr), dec),
            'near_res_warning': bool(near_res),
            'near_sup_warning': bool(near_sup)
        }
