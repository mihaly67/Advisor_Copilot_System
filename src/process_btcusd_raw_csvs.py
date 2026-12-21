#!/usr/bin/env python3
"""
process_btcusd_raw_csvs.py — BTCUSD Nyers M1 CSV feldolgozó és MTF resample pipeline
===================================================================================
Feldolgozza az új nyers M1 CSV-ket:
  - Full (Train/Val): /data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv
  - OOS (Külön vizsga): /data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_kulon_vizsga_20261102_20261113.csv

Generálja a szabványos Master CSV formátumú bárokat mindkét adathalmazra:
  - Idősíkok: 1m, 2m, 3m, 5m, 10m, 15m, 20m, 25m, 30m, 1h
  - Oszlopok: Start_Timestamp, Open, High, Low, Close, Num_Ticks, Total_Dollar_Value
  - Célkönyvtár: /data/dev/projects/z-ai-copilot/Master_csv/processed/
"""

import os
import sys
import shutil
import time
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD")
OUT_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
BACKUP_DIR = OUT_DIR / "backup_legacy_btcusd"

TIMEFRAMES = {
    "1m": "1min",
    "2m": "2min",
    "3m": "3min",
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "20m": "20min",
    "25m": "25min",
    "30m": "30min",
    "1h": "60min"
}

AGG_RULES = {
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Num_Ticks": "sum",
    "Total_Dollar_Value": "sum"
}

COLS_FINAL = ["Start_Timestamp", "Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]


def backup_existing():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    existing_files = list(OUT_DIR.glob("*BTCUSD*.csv"))
    if existing_files:
        print(f"📦 {len(existing_files)} meglévő BTCUSD fájl archiválása: {BACKUP_DIR}")
        for f in existing_files:
            dst = BACKUP_DIR / f.name
            shutil.copy2(f, dst)
        print("✅ Biztonsági mentés kész.")


def process_dataset(raw_path: Path, tag: str):
    print(f"\n📂 [{tag.upper()}] Beolvasás: {raw_path.name}...")
    t0 = time.time()
    
    df = pd.read_csv(raw_path)
    print(f"  Beolvasva {len(df):,} sor ({time.time() - t0:.2f}s)")
    
    # Dátum normalizálás
    df["Start_Timestamp"] = pd.to_datetime(df["Timestamp"].str.replace(".", "-", regex=False))
    df["Num_Ticks"] = df["TickVolume"].astype(int)
    df["Total_Dollar_Value"] = (df["Close"] * df["Num_Ticks"]).round(2)
    
    # 1m mentése
    df_1m = df.copy()
    df_1m["Start_Timestamp"] = df_1m["Start_Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out_1m = OUT_DIR / f"bars_1m_{tag}_BTCUSD.csv"
    df_1m[COLS_FINAL].to_csv(out_1m, index=False)
    print(f"  💾 Mentve: {out_1m.name} ({len(df_1m):,} bár)")

    # Resample magasabb idősíkokra
    df.set_index("Start_Timestamp", inplace=True)
    
    for tf, rule in TIMEFRAMES.items():
        if tf == "1m":
            continue
        t_res0 = time.time()
        res = df.resample(rule, label="left", closed="left").agg(AGG_RULES).dropna()
        res.reset_index(inplace=True)
        res["Start_Timestamp"] = res["Start_Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        res["Num_Ticks"] = res["Num_Ticks"].astype(int)
        res["Total_Dollar_Value"] = res["Total_Dollar_Value"].round(2)
        
        out_path = OUT_DIR / f"bars_{tf}_{tag}_BTCUSD.csv"
        res[COLS_FINAL].to_csv(out_path, index=False)
        print(f"  💾 Mentve: {out_path.name} ({len(res):,} bár, {time.time() - t_res0:.2f}s)")


def main():
    print("=" * 80)
    print("🚀 BTCUSD NYERS M1 CSV FELDOLGOZÓ ÉS MULTI-TIMEFRAME GENERÁLÁS")
    print("=" * 80)

    backup_existing()

    train_raw = RAW_DIR / "M1_BTCUSD_20220103_20261030.csv"
    oos_raw = RAW_DIR / "M1_BTCUSD_kulon_vizsga_20261102_20261113.csv"

    if not train_raw.exists():
        raise FileNotFoundError(f"Nem található: {train_raw}")
    if not oos_raw.exists():
        raise FileNotFoundError(f"Nem található: {oos_raw}")

    # 1. Full adathalmaz (2022-01-03 -> 2026-10-30)
    process_dataset(train_raw, "full")

    # 2. Külön vizsga izolált OOS (2026-11-02 -> 2026-11-13)
    process_dataset(oos_raw, "kulon_vizsga")

    print("\n" + "=" * 80)
    print("✨ BTCUSD ADATFELDOLGOZÁS SIKERESEN BEFEJEZŐDÖTT!")
    print("=" * 80)


if __name__ == "__main__":
    main()
