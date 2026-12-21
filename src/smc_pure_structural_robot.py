#!/usr/bin/env python3
"""
smc_pure_structural_robot.py
============================
Autonóm Multi-Timeframe SMC Intézményi Kereskedési Robot (XAUUSD-Z).
Kizárólag a Csartelemző (SMC Engine) strukturális geometriáiból dolgozik (HMM és TCN nélkül).

Főbb Funkciók:
  1. Multi-Timeframe Hierarchia:
     - 1H: Makro likviditási célok (Draw on Liquidity - DOL: Mennyezetek és Padlók)
     - 15M: Intraday struktúra és trend megerősítés
     - 1M: Végrehajtás (Execution), szűk belépési zónák és időzítés
  2. Zóna-alapú Dinamikus SL és TP (NEM fix dollár!):
     - SL: Az érvénytelenítő Order Block / FVG határa +/- 0.2*ATR
     - TP: A következő ellenkező oldali H1/15M célzóna határa (min R:R >= 1.8)
  3. Háromlépcsős Védelmi Rendszer a Visszaesések ellen:
     - 1. Szint: Dinamikus Nullszaldó (Breakeven - BE) +1.0R nyereségnél vagy 50% EQ elérésekor
     - 2. Szint: Korai Strukturális Menekülés (Emergency CHoCH Exit) ellentétes fordulat esetén
     - 3. Szint: Célzóna Érintéses Kilépés (Exit on Arrival) a cél határán
  4. Részletgazdagság: SZŰRT (Intézményi) fokozat a zaj kiszűrésére.
"""

import os
import sys
import time
import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd
import numpy as np

sys.path.insert(0, '/data/LGBM_copilot/src')
sys.path.insert(0, '/data/LGBM_copilot/src/htf_advisor')

from smc_engine import SMCEngine

logger = logging.getLogger("SMCStructuralRobot")


class StructuralTrade:
    def __init__(
        self,
        trade_id: int,
        direction: str,
        setup_type: str,
        entry_price: float,
        entry_time: Any,
        sl_price: float,
        tp_price: float,
        initial_risk: float,
        target_zone_desc: str = ""
    ):
        self.trade_id = trade_id
        self.direction = direction  # "BUY" | "SELL"
        self.setup_type = setup_type  # "UNICORN_A++" | "TURTLE_SOUP" | "OB_RETEST"
        self.entry_price = float(entry_price)
        self.entry_time = entry_time
        self.sl_price = float(sl_price)
        self.tp_price = float(tp_price)
        self.initial_risk = float(initial_risk)
        self.target_zone_desc = target_zone_desc

        self.is_breakeven = False
        self.bars_held = 0
        self.max_favorable_excursion = 0.0
        self.max_adverse_excursion = 0.0
        self.exit_price = 0.0
        self.exit_time = None
        self.exit_reason = None  # "TP_ZONE" | "SL_ZONE" | "BREAKEVEN" | "EARLY_CHOCH" | "TIMEOUT"
        self.pnl_usd = 0.0
        self.pnl_pts = 0.0
        self.is_closed = False


class PureStructuralSMCRobot:
    """Csartelemzőre épülő autonóm multi-timeframe kereskedési motor."""

    def __init__(
        self,
        lot_size: float = 0.02,
        spread: float = 0.25,
        min_rr: float = 1.8,
        be_trigger_r: float = 1.0,
        detail_level: str = "filtered",
        max_hold_bars: int = 180,
        usd_per_dollar_move: float = 2.0  # 0.02 lot XAUUSD esetén
    ):
        self.lot_size = lot_size
        self.spread = spread
        self.min_rr = min_rr
        self.be_trigger_r = be_trigger_r
        self.detail_level = detail_level
        self.max_hold_bars = max_hold_bars
        self.usd_per_dollar_move = usd_per_dollar_move

        self.active_trade: Optional[StructuralTrade] = None
        self.closed_trades: List[StructuralTrade] = []
        self.trade_counter = 0

    def evaluate_m1_signal(
        self,
        df_1m_window: pd.DataFrame,
        macro_anchors: Dict[str, Any],
        curr_price: float,
        timestamp: Any
    ) -> Optional[StructuralTrade]:
        """
        1M végrehajtási jelzés keresése a szűrt intézményi zónákban,
        összevetve a makro célzónákkal (Draw on Liquidity).
        """
        if self.active_trade is not None or len(df_1m_window) < 30:
            return None

        # 1. Helyi ATR meghatározása a szúrási pufferhez
        high_low = df_1m_window["high"] - df_1m_window["low"]
        local_atr = float(high_low.rolling(14).mean().iloc[-1]) if len(high_low) >= 14 else 1.0
        if local_atr <= 0 or np.isnan(local_atr):
            local_atr = 1.0
        buffer_pts = round(0.20 * local_atr, 2)  # 0.2 ATR dinamikus védelmi sáv

        # 2. Mikroszintű elemzés SZŰRT fokozaton
        smc_res = SMCEngine.analyze_micro(
            df_1m_window,
            window_bars=min(len(df_1m_window), 140),
            swing_len=3,
            detail_level=self.detail_level
        )

        unicorns = smc_res.get("unicorns", [])
        sweeps = smc_res.get("sweeps", [])
        obs = smc_res.get("order_blocks", [])
        ceilings = macro_anchors.get("ceilings", [])
        floors = macro_anchors.get("floors", [])

        nearest_ceiling = ceilings[0]["level"] if ceilings else 0.0
        nearest_floor = floors[0]["level"] if floors else 0.0

        signal = None
        setup_type = None
        sl_price = None
        tp_price = None
        target_desc = ""

        # ── A++ MODEL: UNICORN SETUP (Breaker Block + Nested FVG) ──
        if unicorns:
            latest_u = unicorns[-1]
            u_type = latest_u.get("type", "")
            u_top = float(latest_u.get("top", 0.0))
            u_bot = float(latest_u.get("bottom", 0.0))

            if "BULLISH" in u_type and curr_price >= u_bot and curr_price <= (u_top + buffer_pts):
                # Vételi Unicorn: Stop a doboz alja alá pufferrel
                sl_cand = u_bot - buffer_pts
                risk = curr_price - sl_cand
                # Cél: a legközelebbi H1 Mennyezet vagy min R:R
                target_cand = nearest_ceiling if nearest_ceiling > (curr_price + risk * self.min_rr) else (curr_price + risk * self.min_rr)
                if risk > 0 and (target_cand - curr_price) / risk >= self.min_rr:
                    signal = "BUY"
                    setup_type = "UNICORN_BULL_A++"
                    sl_price = sl_cand
                    tp_price = target_cand
                    target_desc = f"H1 Mennyezet ({target_cand:.2f})"

            elif "BEARISH" in u_type and curr_price <= u_top and curr_price >= (u_bot - buffer_pts):
                # Eladási Unicorn: Stop a doboz teteje fölé pufferrel
                sl_cand = u_top + buffer_pts
                risk = sl_cand - curr_price
                target_cand = nearest_floor if (nearest_floor > 0 and nearest_floor < (curr_price - risk * self.min_rr)) else (curr_price - risk * self.min_rr)
                if risk > 0 and (curr_price - target_cand) / risk >= self.min_rr:
                    signal = "SELL"
                    setup_type = "UNICORN_BEAR_A++"
                    sl_price = sl_cand
                    tp_price = target_cand
                    target_desc = f"H1 Padló ({target_cand:.2f})"

        # ── A+ MODEL: TURTLE SOUP LIQUIDITY SWEEP + CHOCH ──
        if signal is None and sweeps:
            latest_sw = sweeps[-1]
            sw_type = latest_sw.get("type", "")
            sw_lvl = float(latest_sw.get("level", 0.0))
            sw_price = float(latest_sw.get("swept_price", sw_lvl))

            if "SSL_SWEEP" in sw_type and curr_price > sw_lvl:
                # Alulról söprés és visszatérés
                sl_cand = min(sw_price, sw_lvl) - buffer_pts
                risk = curr_price - sl_cand
                target_cand = nearest_ceiling if nearest_ceiling > (curr_price + risk * self.min_rr) else (curr_price + risk * self.min_rr)
                if risk > 0 and (target_cand - curr_price) / risk >= self.min_rr:
                    signal = "BUY"
                    setup_type = "TURTLE_SOUP_SSL"
                    sl_price = sl_cand
                    tp_price = target_cand
                    target_desc = f"H1 Mennyezet ({target_cand:.2f})"

            elif "BSL_SWEEP" in sw_type and curr_price < sw_lvl:
                # Felülről söprés és letörés
                sl_cand = max(sw_price, sw_lvl) + buffer_pts
                risk = sl_cand - curr_price
                target_cand = nearest_floor if (nearest_floor > 0 and nearest_floor < (curr_price - risk * self.min_rr)) else (curr_price - risk * self.min_rr)
                if risk > 0 and (curr_price - target_cand) / risk >= self.min_rr:
                    signal = "SELL"
                    setup_type = "TURTLE_SOUP_BSL"
                    sl_price = sl_cand
                    tp_price = target_cand
                    target_desc = f"H1 Padló ({target_cand:.2f})"

        # ── INTÉZMÉNYI ORDER BLOCK RETEST (STRENGTH >= 55%) ──
        if signal is None and obs:
            strong_obs = [o for o in obs if o.get("strength", 50.0) >= 55.0 and o.get("is_active", True)]
            if strong_obs:
                top_ob = strong_obs[0]
                ob_type = top_ob.get("type", "")
                ob_top = float(top_ob.get("top", 0.0))
                ob_bot = float(top_ob.get("bottom", 0.0))

                if ob_type == "BULLISH_OB" and curr_price >= ob_bot and curr_price <= (ob_top + buffer_pts):
                    sl_cand = ob_bot - buffer_pts
                    risk = curr_price - sl_cand
                    target_cand = nearest_ceiling if nearest_ceiling > (curr_price + risk * self.min_rr) else (curr_price + risk * self.min_rr)
                    if risk > 0 and (target_cand - curr_price) / risk >= self.min_rr:
                        signal = "BUY"
                        setup_type = "INST_OB_BULL"
                        sl_price = sl_cand
                        tp_price = target_cand
                        target_desc = f"H1 Cél ({target_cand:.2f})"

                elif ob_type == "BEARISH_OB" and curr_price <= ob_top and curr_price >= (ob_bot - buffer_pts):
                    sl_cand = ob_top + buffer_pts
                    risk = sl_cand - curr_price
                    target_cand = nearest_floor if (nearest_floor > 0 and nearest_floor < (curr_price - risk * self.min_rr)) else (curr_price - risk * self.min_rr)
                    if risk > 0 and (curr_price - target_cand) / risk >= self.min_rr:
                        signal = "SELL"
                        setup_type = "INST_OB_BEAR"
                        sl_price = sl_cand
                        tp_price = target_cand
                        target_desc = f"H1 Cél ({target_cand:.2f})"

        if signal and sl_price and tp_price:
            self.trade_counter += 1
            risk_dist = abs(curr_price - sl_price)
            trade = StructuralTrade(
                trade_id=self.trade_counter,
                direction=signal,
                setup_type=setup_type,
                entry_price=curr_price,
                entry_time=timestamp,
                sl_price=sl_price,
                tp_price=tp_price,
                initial_risk=risk_dist,
                target_zone_desc=target_desc
            )
            self.active_trade = trade
            return trade

        return None

    def manage_active_trade(
        self,
        bar: pd.Series,
        df_recent_window: pd.DataFrame
    ) -> Optional[StructuralTrade]:
        """
        Nyitott trade aktív dinamikus menedzselése:
          1. Zóna TP elérése (Target Hit)
          2. Zóna SL kiütése (Invalidation Hit)
          3. Nullszaldó (Breakeven) áthúzás +1.0R nyereségnél
          4. Korai Strukturális Menekülés (Emergency CHoCH Exit)
          5. Timeout kilépés (ha túl sokáig lebeg egy helyben)
        """
        trade = self.active_trade
        if trade is None:
            return None

        trade.bars_held += 1
        curr_high = float(bar["high"])
        curr_low = float(bar["low"])
        curr_close = float(bar["close"])
        t_now = bar.get("time", bar.get("Start_Timestamp", ""))

        dir_ = trade.direction
        entry = trade.entry_price
        sl = trade.sl_price
        tp = trade.tp_price
        risk = trade.initial_risk

        # ── 1. MFE & MAE Nyomonkövetése ──
        if dir_ == "BUY":
            gain = curr_high - entry
            drop = entry - curr_low
            trade.max_favorable_excursion = max(trade.max_favorable_excursion, gain)
            trade.max_adverse_excursion = max(trade.max_adverse_excursion, drop)

            # ── 2. CÉLZÓNA ELÉRÉSE (TP) ──
            if curr_high >= tp:
                return self._close_trade(trade, tp, t_now, "TP_ZONE")

            # ── 3. INVALIDÁCIÓS STOP ELÉRÉSE (SL) ──
            if curr_low <= sl:
                return self._close_trade(trade, sl, t_now, "SL_ZONE" if not trade.is_breakeven else "BREAKEVEN")

            # ── 4. DINAMIKUS NULLSZALDÓ (BREAKEVEN) +1.0R NYERESÉGNÉL ──
            if not trade.is_breakeven and gain >= (self.be_trigger_r * risk):
                trade.is_breakeven = True
                trade.sl_price = entry + self.spread + 0.30  # Zsebre rakott minimál-profit
                trade.target_zone_desc += " [BE Védve]"

        else:  # SELL
            gain = entry - curr_low
            drop = curr_high - entry
            trade.max_favorable_excursion = max(trade.max_favorable_excursion, gain)
            trade.max_adverse_excursion = max(trade.max_adverse_excursion, drop)

            if curr_low <= tp:
                return self._close_trade(trade, tp, t_now, "TP_ZONE")

            if curr_high >= sl:
                return self._close_trade(trade, sl, t_now, "SL_ZONE" if not trade.is_breakeven else "BREAKEVEN")

            if not trade.is_breakeven and gain >= (self.be_trigger_r * risk):
                trade.is_breakeven = True
                trade.sl_price = entry - self.spread - 0.30
                trade.target_zone_desc += " [BE Védve]"

        # ── 5. KORAI STRUKTURÁLIS MENEKÜLÉS (CHoCH EXIT) ──
        # Ha legalább 5 bár eltelt és ellentétes 1M CHoCH jelenik meg
        if trade.bars_held >= 5 and len(df_recent_window) >= 20:
            high_low = df_recent_window["high"] - df_recent_window["low"]
            recent_atr = float(high_low.mean()) if not high_low.empty else 1.0

            # Gyors ellentétes elmozdulás vizsgálata (Displacement ellenünk)
            if dir_ == "BUY":
                if (curr_high - curr_close) >= 2.0 * recent_atr and curr_close < entry:
                    return self._close_trade(trade, curr_close, t_now, "EARLY_CHOCH")
            else:
                if (curr_close - curr_low) >= 2.0 * recent_atr and curr_close > entry:
                    return self._close_trade(trade, curr_close, t_now, "EARLY_CHOCH")

        # ── 6. TIMEOUT KILÉPÉS (Max tartási idő után) ──
        if trade.bars_held >= self.max_hold_bars:
            return self._close_trade(trade, curr_close, t_now, "TIMEOUT")

        return None

    def _close_trade(
        self,
        trade: StructuralTrade,
        exit_price: float,
        exit_time: Any,
        reason: str
    ) -> StructuralTrade:
        """Pozíció lezárása és PnL könyvelése."""
        trade.exit_price = float(round(exit_price, 2))
        trade.exit_time = exit_time
        trade.exit_reason = reason
        trade.is_closed = True

        if trade.direction == "BUY":
            pts = (trade.exit_price - trade.entry_price) - self.spread
        else:
            pts = (trade.entry_price - trade.exit_price) - self.spread

        trade.pnl_pts = float(round(pts, 2))
        trade.pnl_usd = float(round(pts * self.usd_per_dollar_move, 2))

        self.closed_trades.append(trade)
        self.active_trade = None
        return trade
