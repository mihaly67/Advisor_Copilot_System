#!/usr/bin/env python3
"""
smc_backtest_exam.py
====================
SMC & Unicorn Intézményi Kereskedési Stratégia Történeti Vizsgáztatása (Backtest).
Adathalmaz: 10,000 M1 gyertya (history_init.csv - XAUUSD-Z).
Szimuláció: Élethű execution (0.02 lot, spread levonás, fix SL/TP, max 1 egyidejű pozíció).
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime

sys.path.insert(0, '/data/LGBM_copilot/src')
sys.path.insert(0, '/data/LGBM_copilot/src/htf_advisor')

from smc_engine import SMCEngine

DATA_PATH = '/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/history_init.csv'

def run_backtest():
    if not os.path.exists(DATA_PATH):
        print(f"Data file not found: {DATA_PATH}")
        return

    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    if "time" in df.columns:
        if pd.api.types.is_numeric_dtype(df["time"]):
            df["datetime"] = pd.to_datetime(df["time"], unit="s")
        else:
            df["datetime"] = pd.to_datetime(df["time"])
    
    n_bars = len(df)
    print(f"Total M1 bars loaded: {n_bars}")
    
    # Kereskedési paraméterek
    LOT_SIZE = 0.02
    POINT_VALUE = 1.0  # 1 pont elmozdulás 1 loton = $1.00 (XAUUSD: $1 elmozdulás 1 loton = $100 -> 0.02 lot = $2.00 per $1)
    # XAUUSD-nél 1 teljes dollár (pl. 3550 -> 3551) 0.02 loton = 0.02 * 100 oz = 2 USD.
    USD_PER_DOLLAR_MOVE = 2.0  # 0.02 lot esetén
    SPREAD = 0.25  # Átlagos spread XAUUSD-Z ($0.20-$0.30)
    MAX_HOLD_BARS = 180  # Max 3 óra tartás (scalp)
    MIN_RR = 1.8  # Cél Risk/Reward arány
    
    trades = []
    active_trade = None
    
    WINDOW_SIZE = 120
    # Vizsgálat: az utolsó 3,500 M1 bár (kb. 3-4 kereskedési nap tiszta M1 adata)
    start_idx = max(WINDOW_SIZE, n_bars - 3500)
    print(f"Running simulation from bar {start_idx} to {n_bars} (total {n_bars - start_idx} bars)...")
    
    last_signal_bar = -999
    
    for i in range(start_idx, n_bars - 1):
        if (i - start_idx) % 500 == 0:
            print(f"Progress: {i - start_idx}/{n_bars - start_idx} bars processed (Trades so far: {len(trades)})...", flush=True)
        curr_bar = df.iloc[i]
        curr_time = curr_bar["datetime"]
        curr_close = curr_bar["close"]
        curr_high = curr_bar["high"]
        curr_low = curr_bar["low"]
        
        # 1. Aktív pozíció kezelése
        if active_trade is not None:
            active_trade["bars_held"] += 1
            direction = active_trade["direction"]
            sl = active_trade["sl"]
            tp = active_trade["tp"]
            entry_price = active_trade["entry_price"]
            
            exit_price = None
            exit_reason = None
            
            if direction == "BUY":
                if curr_low <= sl:
                    exit_price = sl
                    exit_reason = "SL"
                elif curr_high >= tp:
                    exit_price = tp
                    exit_reason = "TP"
                elif active_trade["bars_held"] >= MAX_HOLD_BARS:
                    exit_price = curr_close
                    exit_reason = "TIMEOUT"
            else: # SELL
                if curr_high >= sl:
                    exit_price = sl
                    exit_reason = "SL"
                elif curr_low <= tp:
                    exit_price = tp
                    exit_reason = "TP"
                elif active_trade["bars_held"] >= MAX_HOLD_BARS:
                    exit_price = curr_close
                    exit_reason = "TIMEOUT"
            
            if exit_price is not None:
                # PnL számítás
                if direction == "BUY":
                    pts = (exit_price - entry_price) - SPREAD
                else:
                    pts = (entry_price - exit_price) - SPREAD
                
                pnl_usd = pts * USD_PER_DOLLAR_MOVE
                active_trade["exit_price"] = exit_price
                active_trade["exit_time"] = curr_time
                active_trade["exit_reason"] = exit_reason
                active_trade["pnl_usd"] = round(pnl_usd, 2)
                active_trade["pnl_pts"] = round(pts, 2)
                trades.append(active_trade)
                active_trade = None
                continue  # Pozíció zárásakor nem nyitunk azonnal újat
        
        # Ha nincs pozíció, keresünk jelet (legalább 5 bár teljen el előző jel óta)
        if active_trade is None and (i - last_signal_bar) >= 5:
            # Csak minden 2. bárban vagy ha volatilis
            if i % 2 != 0:
                continue
                
            window = df.iloc[i - WINDOW_SIZE : i + 1]
            try:
                smc_res = SMCEngine.analyze_micro(window, window_bars=WINDOW_SIZE, swing_len=3)
            except Exception as e:
                continue
                
            unicorns = smc_res.get("unicorns", [])
            sweeps = smc_res.get("sweeps", [])
            structs = smc_res.get("structure_signals", [])
            
            signal = None
            setup_name = None
            sl_price = None
            tp_price = None
            
            # 1. Prioritás: UNICORN SETUP (A++)
            if unicorns:
                latest_u = unicorns[-1]
                u_type = latest_u.get("type", "")
                u_ce = latest_u.get("ce", 0.0)
                u_top = latest_u.get("top", 0.0)
                u_bot = latest_u.get("bottom", 0.0)
                
                # Ha az ár épp a Unicorn zónába ér vagy retesteli
                if "BULLISH" in u_type and curr_close >= u_bot and curr_close <= (u_top + 1.0):
                    risk = max(1.5, curr_close - (u_bot - 0.5))
                    if risk <= 5.0:  # Reális scalp kockázat ($1.5 - $5.0)
                        signal = "BUY"
                        setup_name = "UNICORN_A++"
                        sl_price = curr_close - risk
                        tp_price = curr_close + (risk * MIN_RR)
                elif "BEARISH" in u_type and curr_close <= u_top and curr_close >= (u_bot - 1.0):
                    risk = max(1.5, (u_top + 0.5) - curr_close)
                    if risk <= 5.0:
                        signal = "SELL"
                        setup_name = "UNICORN_A++"
                        sl_price = curr_close + risk
                        tp_price = curr_close - (risk * MIN_RR)
            
            # 2. Prioritás: TURTLE SOUP SWEEP + CHOCH (A+)
            if signal is None and sweeps:
                latest_sw = sweeps[-1]
                sw_type = latest_sw.get("type", "")
                sw_price = latest_sw.get("swept_price", 0.0)
                sw_lvl = latest_sw.get("level", 0.0)
                
                # Ellenőrizzük, volt-e megerősítő CHoCH a sweep irányában
                recent_choch = [s for s in structs if "CHOCH" in s.get("type", "")]
                
                if "SSL_SWEEP" in sw_type and curr_close > sw_lvl:
                    # Likviditássöprés alulról + visszazárás
                    has_bull_confirm = any("BULL" in s.get("type", "") for s in recent_choch[-2:]) if recent_choch else True
                    if has_bull_confirm:
                        risk = max(1.2, curr_close - (sw_price - 0.3))
                        if risk <= 4.5:
                            signal = "BUY"
                            setup_name = "TURTLE_SOUP_SSL"
                            sl_price = curr_close - risk
                            tp_price = curr_close + (risk * MIN_RR)
                elif "BSL_SWEEP" in sw_type and curr_close < sw_lvl:
                    # Likviditássöprés felülről + visszazárás
                    has_bear_confirm = any("BEAR" in s.get("type", "") for s in recent_choch[-2:]) if recent_choch else True
                    if has_bear_confirm:
                        risk = max(1.2, (sw_price + 0.3) - curr_close)
                        if risk <= 4.5:
                            signal = "SELL"
                            setup_name = "TURTLE_SOUP_BSL"
                            sl_price = curr_close + risk
                            tp_price = curr_close - (risk * MIN_RR)
            
            # Belépés rögzítése
            if signal is not None and sl_price is not None and tp_price is not None:
                entry_p = curr_close + (SPREAD if signal == "BUY" else -SPREAD)
                active_trade = {
                    "entry_bar": i,
                    "entry_time": curr_time,
                    "direction": signal,
                    "setup": setup_name,
                    "entry_price": round(entry_p, 2),
                    "sl": round(sl_price, 2),
                    "tp": round(tp_price, 2),
                    "risk_pts": round(abs(entry_p - sl_price), 2),
                    "reward_pts": round(abs(tp_price - entry_p), 2),
                    "bars_held": 0
                }
                last_signal_bar = i

    # Eredmények összegzése
    if not trades:
        print("No trades generated.")
        return
        
    df_trades = pd.DataFrame(trades)
    total_trades = len(df_trades)
    wins = df_trades[df_trades["pnl_usd"] > 0]
    losses = df_trades[df_trades["pnl_usd"] <= 0]
    win_rate = (len(wins) / total_trades) * 100.0
    
    gross_profit = wins["pnl_usd"].sum()
    gross_loss = abs(losses["pnl_usd"].sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 999.0
    net_pnl_usd = df_trades["pnl_usd"].sum()
    net_pnl_huf = net_pnl_usd * 385.0  # HUF árfolyam
    
    # Drawdown számítás
    df_trades["cum_pnl"] = df_trades["pnl_usd"].cumsum()
    df_trades["peak"] = df_trades["cum_pnl"].cummax()
    df_trades["dd"] = df_trades["cum_pnl"] - df_trades["peak"]
    max_dd_usd = abs(df_trades["dd"].min())
    max_dd_huf = max_dd_usd * 385.0
    
    avg_win = wins["pnl_usd"].mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses["pnl_usd"].mean()) if len(losses) > 0 else 0.0
    expected_payoff = net_pnl_usd / total_trades
    
    print("\n" + "="*50)
    print("      SMC / UNICORN STRATÉGIA VIZSGA EREDMÉNYEK")
    print("="*50)
    print(f"Vizsgált M1 gyertyák száma : {n_bars}")
    print(f"Összes megkötött trade     : {total_trades}")
    print(f"Nyertes kötések száma      : {len(wins)} ({win_rate:.1f}%)")
    print(f"Vesztes kötések száma      : {len(losses)} ({100.0 - win_rate:.1f}%)")
    print(f"Bruttó Profit (Gross Win)  : ${gross_profit:.2f}")
    print(f"Bruttó Veszteség (Loss)    : ${gross_loss:.2f}")
    print(f"Profit Factor (PF)         : {profit_factor:.2f}")
    print(f"Átlagos Nyereség (Avg Win) : ${avg_win:.2f}")
    print(f"Átlagos Veszteség (Avg Loss: ${avg_loss:.2f}")
    print(f"Realizált Payoff / trade   : ${expected_payoff:.2f}")
    print(f"Max Drawdown (Visszaesés)  : ${max_dd_usd:.2f} ({max_dd_huf:,.0f} HUF)")
    print(f"NET PROFIT (USD)           : ${net_pnl_usd:+.2f}")
    print(f"NET PROFIT (HUF egyenleg)  : {net_pnl_huf:+,.0f} HUF")
    print("="*50)
    
    # Setup szerinti bontás
    print("\n--- Setup szerinti statisztika ---")
    for s_name, group in df_trades.groupby("setup"):
        s_wins = group[group["pnl_usd"] > 0]
        s_wr = (len(s_wins) / len(group)) * 100.0
        s_pnl = group["pnl_usd"].sum()
        print(f"[{s_name}] Kötések: {len(group)}, WR: {s_wr:.1f}%, PnL: ${s_pnl:+.2f}")
        
    # Mentés CSV-be a /data/tmp könyvtárba
    res_path = "/data/tmp/smc_backtest_results.csv"
    df_trades.to_csv(res_path, index=False)
    print(f"\nRészletes trade napló mentve ide: {res_path}")

if __name__ == "__main__":
    run_backtest()
