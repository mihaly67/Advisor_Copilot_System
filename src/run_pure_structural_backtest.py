#!/usr/bin/env python3
"""
run_pure_structural_backtest.py
===============================
A Pure Structural SMC Robot vizsgáztatása a 2022-2026-os 1 perces arany (XAUUSD) adaton.
"""

import os
import sys
import time
import pandas as pd
import numpy as np

sys.path.insert(0, '/data/LGBM_copilot/src')
sys.path.insert(0, '/data/LGBM_copilot/src/htf_advisor')

from smc_pure_structural_robot import PureStructuralSMCRobot
from smc_engine import SMCEngine

DATA_FILE = '/data/LGBM_copilot/data/processed/XAUUSD/bars_1m_full_XAUUSD.csv'

def run_simulation(start_idx: int = 0, num_bars: int = 15000):
    if not os.path.exists(DATA_FILE):
        print(f"Data file not found: {DATA_FILE}")
        return

    print(f"Loading {num_bars} bars starting at index {start_idx} from {DATA_FILE}...")
    df = pd.read_csv(DATA_FILE, skiprows=range(1, start_idx), nrows=num_bars)
    df = df.rename(columns={
        'Start_Timestamp': 'time',
        'Open': 'open',
        'High': 'high',
        'Low': 'low',
        'Close': 'close',
        'Num_Ticks': 'volume'
    })

    print(f"Dataset slice loaded: {df.iloc[0]['time']} -> {df.iloc[-1]['time']} (Price: {df.iloc[0]['close']} -> {df.iloc[-1]['close']})")

    robot = PureStructuralSMCRobot(
        lot_size=0.02,
        spread=0.25,
        min_rr=1.8,
        be_trigger_r=1.0,
        detail_level="filtered",
        max_hold_bars=120,
        usd_per_dollar_move=2.0
    )

    t0 = time.time()
    WINDOW_SIZE = 120
    STEP = 1  # Bar-by-bar szimuláció

    # Makro horgonyok periodikus frissítése (pl. 60 percenként)
    macro_anchors = {}
    last_macro_bar = -999

    for i in range(WINDOW_SIZE, len(df)):
        curr_bar = df.iloc[i]
        curr_p = float(curr_bar["close"])
        t_now = curr_bar["time"]

        # 1. Makro horgonyok frissítése 60 percenként
        if (i - last_macro_bar) >= 60 or not macro_anchors:
            macro_anchors = SMCEngine.scan_macro_anchors(df.iloc[:i+1], curr_p=curr_p, lookback_mode="auto")
            last_macro_bar = i

        # 2. Ha van nyitott trade, menedzseljük
        if robot.active_trade is not None:
            df_recent = df.iloc[max(0, i-20) : i+1]
            closed = robot.manage_active_trade(curr_bar, df_recent)
            if closed:
                # Pozíció lezárult
                pass

        # 3. Ha nincs nyitott trade, új jelzést keresünk
        if robot.active_trade is None:
            df_window = df.iloc[i - WINDOW_SIZE : i+1]
            robot.evaluate_m1_signal(df_window, macro_anchors, curr_p, t_now)

    t1 = time.time()
    print(f"\nSimulation finished in {t1-t0:.2f}s ({len(df)/(t1-t0):.0f} bars/sec)")

    # Eredmények összegzése
    trades = robot.closed_trades
    print(f"Total closed trades: {len(trades)}")

    if not trades:
        print("No trades generated in this window.")
        return

    wins = [t for t in trades if t.pnl_usd > 0]
    losses = [t for t in trades if t.pnl_usd < 0]
    be_trades = [t for t in trades if t.exit_reason == "BREAKEVEN"]
    early_choch = [t for t in trades if t.exit_reason == "EARLY_CHOCH"]
    tp_hits = [t for t in trades if t.exit_reason == "TP_ZONE"]
    sl_hits = [t for t in trades if t.exit_reason == "SL_ZONE"]

    tot_pnl_usd = sum(t.pnl_usd for t in trades)
    tot_pnl_huf = tot_pnl_usd * 385.0
    win_rate = (len(wins) / len(trades)) * 100.0 if trades else 0.0

    gross_profit = sum(t.pnl_usd for t in wins)
    gross_loss = abs(sum(t.pnl_usd for t in losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 99.0

    print("=" * 60)
    print(f"  ÖSSZES TRADE:           {len(trades)}")
    print(f"  NYERTES TRADEEK:        {len(wins)} ({win_rate:.1f}%)")
    print(f"  VESZTES TRADEEK:        {len(losses)} ({100-win_rate:.1f}%)")
    print(f"  NULLSZALDÓS (BE) ZÁRÁS: {len(be_trades)} trade (Kockázatmentesen megmentve)")
    print(f"  KORAI CHoCH MENEKÜLÉS:  {len(early_choch)} trade (Időben lecsapva)")
    print(f"  CÉLZÓNA (TP) ELÉRÉS:    {len(tp_hits)} trade")
    print(f"  INVALIDÁCIÓS (SL) KIÜTÉS:{len(sl_hits)} trade")
    print("-" * 60)
    print(f"  BRUTTÓ PROFIT:          ${gross_profit:,.2f}")
    print(f"  BRUTTÓ VESZTESÉG:       ${gross_loss:,.2f}")
    print(f"  PROFIT FACTOR:          {profit_factor:.2f}")
    print(f"  NETTÓ PnL:              ${tot_pnl_usd:+,.2f} ({tot_pnl_huf:+,.0f} HUF)")
    print("=" * 60)

if __name__ == "__main__":
    # Teszt: 15,000 M1 bár (~1 hónap tiszta adat 2022-ből)
    run_simulation(start_idx=0, num_bars=15000)
