#!/usr/bin/env python3
"""
generate_btcusd_1m_csvs.py
Generates bars_1m_full_BTCUSD.csv and bars_1m_kulon_vizsga_BTCUSD.csv
matching the exact schema and quality of bars_2m..bars_10m.
"""

import sys
import time
import pandas as pd
import numpy as np
from pathlib import Path

DEST_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
RAW_DIR = Path("/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD")

def generate_1m_full():
    in_file = RAW_DIR / "M1_History_BTCUSD.csv"
    out_file = DEST_DIR / "bars_1m_full_BTCUSD.csv"
    print(f"🔄 Generálás: {in_file} -> {out_file}...")
    t0 = time.time()
    
    df = pd.read_csv(in_file)
    df["Start_Timestamp"] = df["Timestamp"].str.replace(".", "-", regex=False)
    df["Num_Ticks"] = df["TickVolume"].astype(int)
    df["Total_Dollar_Value"] = (df["Close"] * df["Num_Ticks"]).round(2)
    
    out_df = df[["Start_Timestamp", "Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]]
    out_df.to_csv(out_file, index=False)
    print(f"✅ bars_1m_full_BTCUSD.csv kész: {len(out_df):,} sor ({time.time()-t0:.1f}s)")

def generate_1m_oos():
    in_file = RAW_DIR / "BTCUSD_külön_vizsga.csv"
    out_file = DEST_DIR / "bars_1m_kulon_vizsga_BTCUSD.csv"
    print(f"🔄 Generálás: {in_file} -> {out_file}...")
    t0 = time.time()

    # Betöltjük csak a szükséges oszlopokat
    cols = ["Timestamp", "Bid", "Ask", "Bid_Volume", "Ask_Volume"]
    df = pd.read_csv(in_file, usecols=cols)
    
    df["dt"] = pd.to_datetime(df["Timestamp"].str.replace(".", "-", regex=False))
    df["mid"] = (df["Bid"] + df["Ask"]) * 0.5
    df["vol"] = (df["Bid_Volume"] + df["Ask_Volume"]) * 0.5
    df["dollar"] = df["mid"] * df["vol"]

    df.set_index("dt", inplace=True)
    
    resampled = df.resample("1min").agg({
        "mid": ["first", "max", "min", "last", "count"],
        "dollar": "sum"
    }).dropna()

    resampled.columns = ["Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]
    resampled["Start_Timestamp"] = resampled.index.strftime("%Y-%m-%d %H:%M:%S")
    resampled["Num_Ticks"] = resampled["Num_Ticks"].astype(int)
    resampled["Total_Dollar_Value"] = resampled["Total_Dollar_Value"].round(2)

    out_df = resampled[["Start_Timestamp", "Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]]
    out_df.to_csv(out_file, index=False)
    print(f"✅ bars_1m_kulon_vizsga_BTCUSD.csv kész: {len(out_df):,} sor ({time.time()-t0:.1f}s)")

if __name__ == "__main__":
    generate_1m_full()
    generate_1m_oos()
