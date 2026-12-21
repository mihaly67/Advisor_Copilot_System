#!/usr/bin/env python3
"""
L0 Vétó Réteg (Determinisztikus Védelem)
=======================================
Azonnali kilépési / nem-kereskedési szűrő, mielőtt bármilyen modell elindulna.
"""

from typing import List, Tuple
import pandas as pd
from datetime import datetime
from advisor.config import AdvisorConfig


class VetoLayer:
    """L0 szintű determinisztikus szűrő."""

    def __init__(self, config: AdvisorConfig):
        self.config = config

    def check_spread(self, spread_pts: float) -> Tuple[bool, str]:
        """Túlzott brókeri spread ellenőrzése."""
        if spread_pts > self.config.max_spread_pts:
            return True, f"TÚL MAGAS SPREAD: {spread_pts:.2f} pts > {self.config.max_spread_pts:.2f} pts küszöb"
        return False, ""

    def check_news(self, in_news_blackout: bool) -> Tuple[bool, str]:
        """Kiemelt gazdasági hírblackout (FOMC, CPI, NFP) ellenőrzése."""
        if in_news_blackout:
            return True, "HÍRBLACKOUT: Deadly gazdasági bejelentés ablaka aktív"
        return False, ""

    def check_session_boundary(self, dt: datetime) -> Tuple[bool, str]:
        """Pénteki zárás vagy éjféli spread-ugrás előtti/utáni percek."""
        # Péntek 23:45 után nem nyitunk scalpot
        if dt.weekday() == 4 and (dt.hour == 23 and dt.minute >= 45):
            return True, "HÉTVÉGI ZÁRÁS KÖZELSÉGE (Péntek 23:45+)"
        # Éjféli rollover (23:58 - 00:05)
        if (dt.hour == 23 and dt.minute >= 58) or (dt.hour == 0 and dt.minute <= 5):
            return True, "ÉJFÉLI ROLLOVER / SPREAD TÁGULÁS ABLAK (23:58 - 00:05)"
        return False, ""

    def evaluate_all(self, dt: datetime, spread_pts: float, in_news_blackout: bool = False) -> Tuple[bool, List[str]]:
        """Minden vétó feltétel együttes vizsgálata."""
        reasons = []
        
        v_sp, r_sp = self.check_spread(spread_pts)
        if v_sp: reasons.append(r_sp)
        
        v_nw, r_nw = self.check_news(in_news_blackout)
        if v_nw: reasons.append(r_nw)
        
        v_sb, r_sb = self.check_session_boundary(dt)
        if v_sb: reasons.append(r_sb)
        
        is_vetoed = len(reasons) > 0
        return is_vetoed, reasons

