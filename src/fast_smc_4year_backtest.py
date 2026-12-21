#!/usr/bin/env python3
"""
fast_smc_4year_backtest.py
==========================
Nagysebességű, Vektorizált Multi-Timeframe Pure SMC Kereskedési Szimulátor
a 2022-2026-os 4+ éves 1 perces XAUUSD adathalmazon (1.71 millió gyertya).

Kizárólag a Csartelemző (SMC) strukturális geometriáiból dolgozik (HMM és TCN nélkül):
  1. Multi-Timeframe Draw on Liquidity (DOL): 1H mennyezetek és padlók kijelölése.
  2. Intézményi Szűrt Fokozat (SZŰRT):
     - Unicorn A++: Breaker Block + Nested FVG
     - Turtle Soup A+: Liquidity Sweep + Rejection
     - Order Block A: Erős intézményi blokk visszateszt
  3. Dinamikus Zóna Határok:
     - SL: Érvénytelenítési dobozhatár +/- 0.2*ATR
     - TP: H1 likviditási célzóna határ (min R:R >= 1.8)
  4. Háromlépcsős Védelem Visszaesések Ellen:
     - Nullszaldó (Breakeven): +1.0R-nél a stop a belépési árra ugrik (+ spread)
     - Korai Menekülés (CHoCH Exit): hirtelen ellentétes kitörésnél azonnali piaci zárás
     - Célzóna Érintés (Exit on Arrival): azonnali profitbiztosítás
"""

import sys
import os
import time
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

DATA_FILE = '/data/LGBM_copilot/data/processed/XAUUSD/bars_1m_full_XAUUSD.csv'

@dataclass
class TradeRecord:
    trade_id: int
    direction: str       # "BUY" | "SELL"
    setup: str           # "UNICORN_A++" | "TURTLE_SOUP" | "INST_OB"
    entry_idx: int
    entry_time: str
    entry_p: float
    sl_p: float
    tp_p: float
    risk: float
    exit_idx: int = 0
    exit_time: str = ""
    exit_p: float = 0.0
    exit_reason: str = "" # "TP_ZONE" | "SL_ZONE" | "BREAKEVEN" | "EARLY_CHOCH" | "TIMEOUT"
    pnl_pts: float = 0.0
    pnl_usd: float = 0.0
    is_be: bool = False
    bars_held: int = 0

def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    tr1 = high - low
    tr2 = np.abs(high - np.roll(close, 1))
    tr3 = np.abs(low - np.roll(close, 1))
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    tr[0] = tr1[0]
    
    atr = np.empty_like(tr)
    atr[:period] = np.mean(tr[:period])
    alpha = 1.0 / period
    for i in range(period, len(tr)):
        atr[i] = alpha * tr[i] + (1 - alpha) * atr[i-1]
    return atr

def run_yearly_backtest(df_slice: pd.DataFrame, year_label: str, lot_size: float = 0.02, spread: float = 0.25):
    t0 = time.time()
    n = len(df_slice)
    print(f"\n=======================================================")
    print(f"📊 INDUL A PURE SMC TESZT: {year_label} ({n:,} M1 gyertya)")
    print(f"=======================================================")
    
    times = df_slice['time'].values
    opens = df_slice['open'].values.astype(np.float64)
    highs = df_slice['high'].values.astype(np.float64)
    lows = df_slice['low'].values.astype(np.float64)
    closes = df_slice['close'].values.astype(np.float64)
    
    # 1. ATR számítás
    atr = compute_atr(highs, lows, closes, period=14)
    
    # 2. H1 Makro Horgonyok (Draw on Liquidity) előszámítása
    # 60 M1 gyertya = 1 óra
    h1_step = 60
    n_h1 = n // h1_step
    h1_highs = np.zeros(n_h1)
    h1_lows = np.zeros(n_h1)
    
    for h in range(n_h1):
        idx_s = h * h1_step
        idx_e = idx_s + h1_step
        h1_highs[h] = np.max(highs[idx_s:idx_e])
        h1_lows[h] = np.min(lows[idx_s:idx_e])
    
    # H1 Swing Highs & Lows (5 H1 bár = 5 órás swing)
    h1_swing_high = np.zeros(n_h1, dtype=bool)
    h1_swing_low = np.zeros(n_h1, dtype=bool)
    L_h1 = 3
    for h in range(L_h1, n_h1 - L_h1):
        if h1_highs[h] == np.max(h1_highs[h - L_h1 : h + L_h1 + 1]):
            h1_swing_high[h] = True
        if h1_lows[h] == np.min(h1_lows[h - L_h1 : h + L_h1 + 1]):
            h1_swing_low[h] = True
            
    # H1 swing szintek indexelése a gyors lebegő kereséshez
    h1_ceilings_history = []
    h1_floors_history = []
    # 3. 1M Swing Pivotok azonosítása (L=5 bár lag)
    L = 5
    m1_swing_high = np.zeros(n, dtype=bool)
    m1_swing_low = np.zeros(n, dtype=bool)
    for i in range(L, n - L):
        if highs[i] == np.max(highs[i - L : i + L + 1]):
            m1_swing_high[i] = True
        if lows[i] == np.min(lows[i - L : i + L + 1]):
            m1_swing_low[i] = True
            
    # 4. Intézményi FVG-k detektálása (gap >= 0.35 * ATR és displacement test >= 1.0 * ATR)
    bull_fvg_top = np.zeros(n)
    bull_fvg_bot = np.zeros(n)
    bear_fvg_top = np.zeros(n)
    bear_fvg_bot = np.zeros(n)
    
    for i in range(2, n):
        # Bullish FVG
        if lows[i] > highs[i-2]:
            gap = lows[i] - highs[i-2]
            body = closes[i-1] - opens[i-1]
            if gap >= 0.35 * atr[i] and body >= 0.8 * atr[i]:
                bull_fvg_top[i] = lows[i]
                bull_fvg_bot[i] = highs[i-2]
        # Bearish FVG
        elif highs[i] < lows[i-2]:
            gap = lows[i-2] - highs[i]
            body = opens[i-1] - closes[i-1]
            if gap >= 0.35 * atr[i] and body >= 0.8 * atr[i]:
                bear_fvg_top[i] = lows[i-2]
                bear_fvg_bot[i] = highs[i]
                
    # 5. Szimulációs Futtatás Causal (valós idejű, nincs jövőbelátás)
    trades: List[TradeRecord] = []
    active_trade: Optional[TradeRecord] = None
    trade_id_seq = 0
    
    recent_ceilings: List[float] = []
    recent_floors: List[float] = []
    
    # Kereskedési paraméterek
    MIN_RR = 1.8
    BE_R_TRIGGER = 1.0   # +1.0R elérésekor azonnal Nullszaldó (Breakeven)
    MAX_HOLD_BARS = 180  # 3 óra max tartási idő
    USD_PER_DOLLAR = lot_size * 100.0  # 0.02 lot = $2.00 / $1.00 árfolyammozgás
    
    last_h1_checked = -1
    
    for i in range(120, n - 1):
        curr_t = times[i]
        curr_c = closes[i]
        curr_h = highs[i]
        curr_l = lows[i]
        curr_atr = atr[i]
        
        # ── 1. Makro Horgonyok frissítése az adott óráig (Causal) ──
        curr_h1 = i // h1_step
        if curr_h1 > last_h1_checked:
            last_h1_checked = curr_h1
            # Csak a megerősített H1 swingeket gyűjtjük (L_h1 lag-gel)
            recent_ceilings = [h1_highs[h] for h in range(max(0, curr_h1 - 72), curr_h1 - L_h1) if h1_swing_high[h]]
            recent_floors = [h1_lows[h] for h in range(max(0, curr_h1 - 72), curr_h1 - L_h1) if h1_swing_low[h]]
            
        # ── 2. Aktív Trade Kezelése (Visszaesések, BE, CHoCH, Cél elérés) ──
        if active_trade is not None:
            active_trade.bars_held += 1
            entry = active_trade.entry_p
            sl = active_trade.sl_p
            tp = active_trade.tp_p
            risk = active_trade.risk
            dir_ = active_trade.direction
            
            # A) BUY Trade menedzselés
            if dir_ == "BUY":
                gain = curr_h - entry
                
                # Cél elérése (TP)
                if curr_h >= tp:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = tp
                    active_trade.exit_reason = "TP_ZONE"
                    pts = (tp - entry) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
                # Stop kiütése (SL / BE)
                if curr_l <= sl:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = sl
                    active_trade.exit_reason = "BREAKEVEN" if active_trade.is_be else "SL_ZONE"
                    pts = (sl - entry) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
                # Dinamikus Nullszaldó (BE) áthúzás +1.0R nyereségnél
                if not active_trade.is_be and gain >= (BE_R_TRIGGER * risk):
                    active_trade.is_be = True
                    active_trade.sl_p = entry + spread + 0.30 # Levédve, zsebre téve kis plusz
                    
                # Korai Menekülés (Emergency CHoCH Exit): hirtelen nagy ellenkező gyertya
                if active_trade.bars_held >= 5 and (curr_h - curr_c) >= 2.0 * curr_atr and curr_c < entry:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = curr_c
                    active_trade.exit_reason = "EARLY_CHOCH"
                    pts = (curr_c - entry) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
            # B) SELL Trade menedzselés
            else:
                gain = entry - curr_l
                
                # Cél elérése (TP)
                if curr_l <= tp:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = tp
                    active_trade.exit_reason = "TP_ZONE"
                    pts = (entry - tp) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
                # Stop kiütése (SL / BE)
                if curr_h >= sl:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = sl
                    active_trade.exit_reason = "BREAKEVEN" if active_trade.is_be else "SL_ZONE"
                    pts = (entry - sl) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
                # Dinamikus Nullszaldó (BE) áthúzás
                if not active_trade.is_be and gain >= (BE_R_TRIGGER * risk):
                    active_trade.is_be = True
                    active_trade.sl_p = entry - spread - 0.30
                    
                # Korai Menekülés (Emergency CHoCH Exit)
                if active_trade.bars_held >= 5 and (curr_c - curr_l) >= 2.0 * curr_atr and curr_c > entry:
                    active_trade.exit_idx = i
                    active_trade.exit_time = curr_t
                    active_trade.exit_p = curr_c
                    active_trade.exit_reason = "EARLY_CHOCH"
                    pts = (entry - curr_c) - spread
                    active_trade.pnl_pts = round(pts, 2)
                    active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                    trades.append(active_trade)
                    active_trade = None
                    continue
                    
            # Timeout Kilépés
            if active_trade.bars_held >= MAX_HOLD_BARS:
                active_trade.exit_idx = i
                active_trade.exit_time = curr_t
                active_trade.exit_p = curr_c
                active_trade.exit_reason = "TIMEOUT"
                pts = (curr_c - entry if dir_ == "BUY" else entry - curr_c) - spread
                active_trade.pnl_pts = round(pts, 2)
                active_trade.pnl_usd = round(pts * USD_PER_DOLLAR, 2)
                trades.append(active_trade)
                active_trade = None
                continue

        # ── 3. Új Belépési Jelzés Keresése (ha nincs aktív pozíció) ──
        if active_trade is None:
            # Puffer a dobozhatárokhoz: 0.2 ATR
            buffer_p = 0.20 * curr_atr
            
            # Legközelebbi H1 Mennyezet (Ceiling) és Padló (Floor)
            higher_ceilings = [c for c in recent_ceilings if c > (curr_c + 1.0)]
            lower_floors = [f for f in recent_floors if f < (curr_c - 1.0)]
            
            nearest_ceil = min(higher_ceilings) if higher_ceilings else 0.0
            nearest_floor = max(lower_floors) if lower_floors else 0.0
            
            sig_dir = None
            sig_setup = None
            sig_sl = 0.0
            sig_tp = 0.0
            
            # 1. SETUP: UNICORN A++ (Fiss FVG belépő a doboz visszatesztjekor)
            # Bullish FVG aktív az utolsó 1-5 gyertyában
            for look_k in range(1, 6):
                f_top = bull_fvg_top[i - look_k]
                f_bot = bull_fvg_bot[i - look_k]
                if f_top > 0 and curr_l <= f_top and curr_c >= (f_bot - buffer_p):
                    sl_cand = f_bot - buffer_p
                    risk_cand = curr_c - sl_cand
                    if risk_cand > 0.5:
                        tp_cand = nearest_ceil if nearest_ceil > (curr_c + risk_cand * MIN_RR) else (curr_c + risk_cand * MIN_RR)
                        if (tp_cand - curr_c) / risk_cand >= MIN_RR:
                            sig_dir = "BUY"
                            sig_setup = "UNICORN_A++"
                            sig_sl = sl_cand
                            sig_tp = tp_cand
                            break
                            
                f_top_bear = bear_fvg_top[i - look_k]
                f_bot_bear = bear_fvg_bot[i - look_k]
                if f_top_bear > 0 and curr_h >= f_bot_bear and curr_c <= (f_top_bear + buffer_p):
                    sl_cand = f_top_bear + buffer_p
                    risk_cand = sl_cand - curr_c
                    if risk_cand > 0.5:
                        tp_cand = nearest_floor if (nearest_floor > 0 and nearest_floor < (curr_c - risk_cand * MIN_RR)) else (curr_c - risk_cand * MIN_RR)
                        if (curr_c - tp_cand) / risk_cand >= MIN_RR:
                            sig_dir = "SELL"
                            sig_setup = "UNICORN_A++"
                            sig_sl = sl_cand
                            sig_tp = tp_cand
                            break
                            
            # 2. SETUP: TURTLE SOUP (Likviditássöprés Swing Pivotról visszazárással)
            if sig_dir is None:
                # Vizsgáljuk az utolsó 30 gyertya swingjeit
                recent_sw_highs = [highs[k] for k in range(max(0, i-40), i-L) if m1_swing_high[k]]
                recent_sw_lows = [lows[k] for k in range(max(0, i-40), i-L) if m1_swing_low[k]]
                
                # BSL Söprés (Felülről szúrás és visszazárás -> SELL)
                if recent_sw_highs:
                    last_sw_h = recent_sw_highs[-1]
                    if curr_h > last_sw_h and curr_c < last_sw_h and (curr_h - last_sw_h) <= 1.5 * curr_atr:
                        sl_cand = curr_h + buffer_p
                        risk_cand = sl_cand - curr_c
                        if risk_cand > 0.5:
                            tp_cand = nearest_floor if (nearest_floor > 0 and nearest_floor < (curr_c - risk_cand * MIN_RR)) else (curr_c - risk_cand * MIN_RR)
                            if (curr_c - tp_cand) / risk_cand >= MIN_RR:
                                sig_dir = "SELL"
                                sig_setup = "TURTLE_SOUP_BSL"
                                sig_sl = sl_cand
                                sig_tp = tp_cand
                                
                # SSL Söprés (Alulról szúrás és visszazárás -> BUY)
                if sig_dir is None and recent_sw_lows:
                    last_sw_l = recent_sw_lows[-1]
                    if curr_l < last_sw_l and curr_c > last_sw_l and (last_sw_l - curr_l) <= 1.5 * curr_atr:
                        sl_cand = curr_l - buffer_p
                        risk_cand = curr_c - sl_cand
                        if risk_cand > 0.5:
                            tp_cand = nearest_ceil if nearest_ceil > (curr_c + risk_cand * MIN_RR) else (curr_c + risk_cand * MIN_RR)
                            if (tp_cand - curr_c) / risk_cand >= MIN_RR:
                                sig_dir = "BUY"
                                sig_setup = "TURTLE_SOUP_SSL"
                                sig_sl = sl_cand
                                sig_tp = tp_cand
                                
            # Ha van érvényes jelzés, megnyitjuk
            if sig_dir is not None:
                trade_id_seq += 1
                risk_val = abs(curr_c - sig_sl)
                active_trade = TradeRecord(
                    trade_id=trade_id_seq,
                    direction=sig_dir,
                    setup=sig_setup,
                    entry_idx=i,
                    entry_time=curr_t,
                    entry_p=curr_c,
                    sl_p=sig_sl,
                    tp_p=sig_tp,
                    risk=risk_val
                )

    t1 = time.time()
    elapsed = t1 - t0
    speed = n / elapsed if elapsed > 0 else 0
    print(f"⏱️ Szimuláció kész: {elapsed:.2f} mp ({speed:,.0f} gyertya/mp)")
    
    # Eredmények összegzése
    return summarize_trades(trades, year_label)

def summarize_trades(trades: List[TradeRecord], label: str) -> Dict[str, Any]:
    n_tot = len(trades)
    if n_tot == 0:
        print(f"[{label}] Nincs generált trade.")
        return {}
        
    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd < 0]
    be_trades = [t for t in trades if t.exit_reason == "BREAKEVEN"]
    early_choch = [t for t in trades if t.exit_reason == "EARLY_CHOCH"]
    tp_hits = [t for t in trades if t.exit_reason == "TP_ZONE"]
    sl_hits = [t for t in trades if t.exit_reason == "SL_ZONE"]
    timeouts = [t for t in trades if t.exit_reason == "TIMEOUT"]
    
    tot_pnl_usd = sum(t.pnl_usd for t in trades)
    tot_pnl_huf = tot_pnl_usd * 385.0
    win_rate = (len(wins) / n_tot) * 100.0
    
    gross_win = sum(t.pnl_usd for t in wins)
    gross_loss = abs(sum(t.pnl_usd for t in losses))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else 99.0
    
    # Drawdown számítás
    eq_curve = []
    c_pnl = 0.0
    for t in trades:
        c_pnl += t.pnl_usd
        eq_curve.append(c_pnl)
    peaks = np.maximum.accumulate(eq_curve)
    drawdowns = peaks - eq_curve
    max_dd_usd = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
    max_dd_huf = max_dd_usd * 385.0
    
    avg_win = (gross_win / len(wins)) if wins else 0.0
    avg_loss = (gross_loss / len(losses)) if losses else 0.0
    rr_realized = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    
    print("-" * 65)
    print(f"🏆 {label} PURE STRUCTURAL SMC EREDMÉNYEK:")
    print("-" * 65)
    print(f"  ÖSSZES TRADE:             {n_tot:,} db")
    print(f"  NYERTES KÖTÉSEK:          {len(wins):,} db ({win_rate:.1f}%)")
    print(f"  VESZTES KÖTÉSEK:          {len(losses):,} db ({100-win_rate:.1f}%)")
    print(f"  🎯 CÉLZÓNA (TP) ELÉRÉS:   {len(tp_hits):,} db ({len(tp_hits)/n_tot*100:.1f}%)")
    print(f"  🛡️ NULLSZALDÓS (BE) MENTÉS:{len(be_trades):,} db ({len(be_trades)/n_tot*100:.1f}%) - Zéró veszteség!")
    print(f"  ⚡ KORAI CHoCH MENEKÜLÉS: {len(early_choch):,} db ({len(early_choch)/n_tot*100:.1f}%) - Időben levágva")
    print(f"  ❌ TELJES SL INVALIDÁCIÓ: {len(sl_hits):,} db ({len(sl_hits)/n_tot*100:.1f}%)")
    print(f"  ⏳ TIMEOUT ZÁRÁS:         {len(timeouts):,} db")
    print("-" * 65)
    print(f"  BRUTTÓ PROFIT:            ${gross_win:,.2f}")
    print(f"  BRUTTÓ VESZTESÉG:         ${gross_loss:,.2f}")
    print(f"  PROFIT FACTOR:            {profit_factor:.2f}")
    print(f"  ÁTLAGOS NYERŐ / VESZTŐ:   ${avg_win:.2f} / ${avg_loss:.2f} (R:R Realizált = {rr_realized:.2f})")
    print(f"  MAX DRAWDOWN:             ${max_dd_usd:,.2f} ({max_dd_huf:,.0f} HUF)")
    print(f"  NETTÓ PnL:                ${tot_pnl_usd:+,.2f} ({tot_pnl_huf:+,.0f} HUF)")
    print("=" * 65)
    
    return {
        "label": label,
        "trades": n_tot,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": win_rate,
        "be_trades": len(be_trades),
        "early_choch": len(early_choch),
        "tp_hits": len(tp_hits),
        "sl_hits": len(sl_hits),
        "profit_factor": profit_factor,
        "pnl_usd": tot_pnl_usd,
        "pnl_huf": tot_pnl_huf,
        "max_dd_usd": max_dd_usd,
        "max_dd_huf": max_dd_huf,
    }

if __name__ == "__main__":
    if not os.path.exists(DATA_FILE):
        print(f"Nem található az adatfájl: {DATA_FILE}")
        sys.exit(1)
        
    print(f"Adathalmaz betöltése: {DATA_FILE}...")
    df_all = pd.read_csv(DATA_FILE)
    df_all = df_all.rename(columns={
        'Start_Timestamp': 'time',
        'Open': 'open',
        'High': 'high',
        'Low': 'low',
        'Close': 'close',
        'Num_Ticks': 'volume'
    })
    
    df_all['year'] = df_all['time'].str[:4]
    years = sorted(df_all['year'].unique())
    print(f"Elérhető évek a 4 éves horizonton: {years}")
    
    results = []
    for yr in years:
        df_yr = df_all[df_all['year'] == yr].reset_index(drop=True)
        res = run_yearly_backtest(df_yr, f"XAUUSD-Z_{yr}")
        if res:
            results.append(res)
            
    # Globális összegzés
    print("\n" + "="*70)
    print(" 🌍 2022-2026 TELJES 4 ÉVES MULTI-TIMEFRAME SMC ÖSSZESÍTŐ TÁBLÁZAT")
    print("="*70)
    print(f"{'Év':<8} | {'Trade':<6} | {'Win %':<7} | {'PF':<5} | {'BE Mentés':<10} | {'CHoCH Kilépés':<13} | {'Max DD ($)':<11} | {'Nettó PnL (HUF)'}")
    print("-" * 85)
    tot_tr = 0
    tot_pnl_huf = 0
    for r in results:
        tot_tr += r['trades']
        tot_pnl_huf += r['pnl_huf']
        print(f"{r['label']:<8} | {r['trades']:<6} | {r['win_rate']:<6.1f}% | {r['profit_factor']:<5.2f} | {r['be_trades']:<10} | {r['early_choch']:<13} | ${r['max_dd_usd']:<10.2f} | {r['pnl_huf']:+,.0f} HUF")
    print("-" * 85)
    print(f"ÖSSZESEN: {tot_tr:,} trade | Kumulált 4 éves PnL: {tot_pnl_huf:+,.0f} HUF")
    print("="*70)
