#!/usr/bin/env python3
"""
Retrospektív Hibaelemző Réteg (Error Attribution & Post-Mortem Evaluator)
========================================================================
"Megmutatja miben tévedett a gép vagy a kereskedés."

Felelőssége:
1. Ha egy virtuális előrejelzés vagy lezárt MT5 trade veszteségbe futott,
   visszatekintő elemzéssel kategorizálja a hiba okát.
2. 5 főkategóriát különít el:
   - S/R Rejection: Belépés közvetlenül kulcsszint előtt, ami megfogta az árat.
   - Shakeout Spike: Hirtelen egygyertyás kanóc vágta le a szintet (volatilitási tüske).
   - False Breakout: Mikro-kitörés, ami mögött nem volt volumen és visszahullott a range-be.
   - Regime Shift: A HMM rezsim váratlanul átváltott ellenkező irányba.
   - Time Decay / Stall: A piac elaludt, az M1 momentum kifulladt és elolvadt a spreaden.
3. Érthető magyar nyelvű összegzést készít a GUI és a tanulási ciklus számára.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from advisor.config import AdvisorConfig


class ErrorAttributor:
    """A gép döntéseinek utólagos felülvizsgálata és a hibák kategorizálása."""

    def __init__(self, config: Optional[AdvisorConfig] = None):
        self.config = config or AdvisorConfig()
        # Utolsó elemzett események memóriája (max 10)
        self.recent_errors: List[Dict[str, Any]] = []

    def analyze_trade_error(
        self,
        entry_price: float,
        exit_price: float,
        direction: str,
        bars_df: pd.DataFrame,
        sr_data: Dict[str, Any],
        hmm_data: Dict[str, Any],
        duration_minutes: float
    ) -> Dict[str, Any]:
        """Kiszámítja, hogy mi okozta a veszteséget vagy a téves jelzést."""
        pnl = (exit_price - entry_price) if direction == 'BUY' else (entry_price - exit_price)

        if pnl >= 0:
            return {
                'outcome': 'PROFITABLE',
                'category': 'SUCCESS',
                'explanation': f"Sikeres trade (+{pnl:.2f} pont). A modell éle érvényesült."
            }

        # Veszteség elemzése
        highs = bars_df['high'].values
        lows = bars_df['low'].values
        closes = bars_df['close'].values

        # 1. Vizsgálat: S/R Falba ütközés?
        micro_r = sr_data.get('micro_r', float('inf'))
        micro_s = sr_data.get('micro_s', 0.0)

        hit_resistance = False
        hit_support = False
        if direction == 'BUY' and (np.max(highs[-5:]) >= micro_r - 0.20):
            hit_resistance = True
        elif direction == 'SELL' and (np.min(lows[-5:]) <= micro_s + 0.20):
            hit_support = True

        if hit_resistance or hit_support:
            cat = 'SR_REJECTION'
            expl = (
                f"S/R Fal Elutasítás: A {direction} pozíció pontosan az ellenkező kulcsszintbe "
                f"({micro_r:.2f} ellenállás / {micro_s:.2f} támasz) ütközött, ami azonnal visszalökte az árat."
            )
            lesson = "Tanulság: Ne lépj be, ha a célár kevesebb mint 1.5 ATR-re van a következő S/R faltól!"

        # 2. Vizsgálat: Shakeout / Volatilitási Kanóc?
        elif np.max(highs[-5:] - lows[-5:]) > np.mean(highs - lows) * 2.2:
            cat = 'SHAKEOUT_SPIKE'
            expl = (
                "Kiszórási Tüske (Shakeout): Egy hirtelen, átlagosnál 2x nagyobb volatilitású "
                "kanóc szedte ki a pozíciót, miközben a záróár nem mozdult el tartósan."
            )
            lesson = "Tanulság: Volatilis időszakban a Stop távolságot ATR szorzóval tágítani kell!"

        # 3. Vizsgálat: Időbeli kifulladás (Time Decay)?
        elif duration_minutes >= 12.0:
            cat = 'TIME_DECAY'
            expl = (
                f"Időbeli Kifulladás: A pozíció {duration_minutes:.1f} percig húzódott döntő impulzus nélkül. "
                "A scalper időablak bezárult, a piac beleragadt a range-be."
            )
            lesson = "Tanulság: Ha az M1 kitörés 5-7 percen belül nem igazolódik vissza, zárd a trade-et nullában!"

        # 4. Vizsgálat: Rezsimváltás (Regime Shift)?
        elif hmm_data.get('anomaly', False) or (direction == 'BUY' and 'bear' in hmm_data.get('regime', '')):
            cat = 'REGIME_SHIFT'
            expl = (
                f"Rezsimváltás: A piac állapota a belépés után váratlanul átbillent ({hmm_data.get('regime', '')}), "
                "így a belépési feltételek érvényüket vesztették."
            )
            lesson = "Tanulság: Figyeld a HMM rezsim stabilitását és a Log-Likelihood anomália szintet!"

        # 5. Álkitörés (False Breakout)
        else:
            cat = 'FALSE_BREAKOUT'
            expl = (
                "Álkitörés (Liquidity Trap): A mikro-momentum megindult, de hiányzott a piaci volumen támogatása, "
                "így a szint azonnal visszahullott a range-be."
            )
            lesson = "Tanulság: Kitörés előtt várd meg a megerősítő 1 perces zárást vagy a volumen meglétét!"

        record = {
            'timestamp': str(bars_df.index[-1] if hasattr(bars_df, 'index') else ''),
            'direction': direction,
            'pnl_pts': pnl,
            'category': cat,
            'explanation': expl,
            'lesson': lesson
        }
        self.recent_errors.append(record)
        if len(self.recent_errors) > 10:
            self.recent_errors.pop(0)

        return record

    def get_last_error_summary(self) -> str:
        """Visszaadja a legutolsó tévedés rövid összefoglalóját."""
        if not self.recent_errors:
            return "Nincs rögzített veszteség / tévedés az aktuális munkamenetben."
        last = self.recent_errors[-1]
        return f"[{last['category']}] {last['explanation']} ({last['lesson']})"

