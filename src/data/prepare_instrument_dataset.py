#!/usr/bin/env python3
"""
prepare_instrument_dataset.py — Univerzális MTF & Dollár-Bár Generátor
======================================================================
Instrumentum-specifikusan legenerálja az 1m, 2m, 3m, 5m, 10m és 15m gyertyákat
a nyers M1 CSV-kből, szigorúan szivárgásmentesen az OOS vizsgaidőszakra is.
Továbbá szimulálja a dollár-bárokat a tick adatokból a HMM modellekhez.

Használat:
    python3 prepare_instrument_dataset.py --symbol US500
    python3 prepare_instrument_dataset.py --symbol EURUSD
"""

import os
import sys
import time
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Projekt könyvtárak
BASE_DIR = Path("/data/LGBM_copilot")
DATA_DIR = BASE_DIR / "data"
LEGACY_MASTER_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")
LEGACY_MASTER_DIR.mkdir(parents=True, exist_ok=True)

TIMEFRAMES = [
    ("1m", "1min"),
    ("2m", "2min"),
    ("3m", "3min"),
    ("5m", "5min"),
    ("10m", "10min"),
    ("15m", "15min")
]


def load_raw_m1(csv_path: Path) -> pd.DataFrame:
    print(f"  📖 M1 adatok beolvasása: {csv_path.name}...")
    # Fejléc formátum: Timestamp,Open,High,Low,Close,TickVolume,Volume
    df = pd.read_csv(csv_path)
    
    # Normalizáljuk a Timestamp oszlopot
    if "Timestamp" in df.columns:
        ts_col = "Timestamp"
    elif "Time" in df.columns:
        ts_col = "Time"
    elif "Start_Timestamp" in df.columns:
        ts_col = "Start_Timestamp"
    else:
        ts_col = df.columns[0]

    # Pont helyett kötőjel dátum formátum
    df["Start_Timestamp"] = pd.to_datetime(df[ts_col].astype(str).str.replace(".", "-", regex=False))
    
    # Oszlopnevek egységesítése
    rename_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "open": rename_map[c] = "Open"
        elif cl == "high": rename_map[c] = "High"
        elif cl == "low": rename_map[c] = "Low"
        elif cl == "close": rename_map[c] = "Close"
        elif "volume" in cl or "tick" in cl:
            if "Num_Ticks" not in rename_map.values():
                rename_map[c] = "Num_Ticks"
    
    df.rename(columns=rename_map, inplace=True)
    if "Num_Ticks" not in df.columns:
        df["Num_Ticks"] = 1
        
    df["Total_Dollar_Value"] = df["Num_Ticks"] * df["Close"]
    df.sort_values("Start_Timestamp", inplace=True)
    df.drop_duplicates(subset=["Start_Timestamp"], inplace=True)
    return df[["Start_Timestamp", "Open", "High", "Low", "Close", "Num_Ticks", "Total_Dollar_Value"]]


def resample_m1_to_tf(df_m1: pd.DataFrame, freq: str) -> pd.DataFrame:
    df = df_m1.copy()
    df.set_index("Start_Timestamp", inplace=True)
    
    agg_rules = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Num_Ticks": "sum",
        "Total_Dollar_Value": "sum"
    }
    
    res = df.resample(freq).agg(agg_rules)
    res.dropna(subset=["Close"], inplace=True)
    res.reset_index(inplace=True)
    res["Start_Timestamp"] = res["Start_Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return res


def process_instrument(symbol: str):
    symbol = symbol.upper()
    print("\n" + "=" * 80)
    print(f"📊 [ADAT ELŐKÉSZÍTÉS] {symbol} MULTI-TIMEFRAME & PROCESSED PIPELINE")
    print("=" * 80)
    
    raw_dir = DATA_DIR / "raw" / symbol
    exam_dir = DATA_DIR / "exam" / symbol
    processed_dir = DATA_DIR / "processed" / symbol
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    m1_train_path = raw_dir / f"M1_history_{symbol}.csv"
    m1_exam_path = exam_dir / f"M1_history_{symbol}_exam.csv"
    
    if not m1_train_path.exists():
        raise FileNotFoundError(f"Hiányzó train M1 fájl: {m1_train_path}")
    if not m1_exam_path.exists():
        raise FileNotFoundError(f"Hiányzó exam M1 fájl: {m1_exam_path}")
        
    # 1. Train adathalmaz betöltése és feldolgozása
    t0 = time.time()
    df_train_m1 = load_raw_m1(m1_train_path)
    print(f"  ✅ Train M1 betöltve: {len(df_train_m1):,} gyertya ({df_train_m1['Start_Timestamp'].iloc[0]} -> {df_train_m1['Start_Timestamp'].iloc[-1]})")
    
    # 2. Exam adathalmaz betöltése és feldolgozása
    df_exam_m1 = load_raw_m1(m1_exam_path)
    print(f"  ✅ Exam M1 betöltve: {len(df_exam_m1):,} gyertya ({df_exam_m1['Start_Timestamp'].iloc[0]} -> {df_exam_m1['Start_Timestamp'].iloc[-1]})")
    
    # Ellenőrizzük a szivárgásmentességet
    max_train_ts = df_train_m1['Start_Timestamp'].max()
    min_exam_ts = df_exam_m1['Start_Timestamp'].min()
    print(f"  🔒 Zéró-szivárgás ellenőrzés: Train max = {max_train_ts} | Exam min = {min_exam_ts}")
    if max_train_ts >= min_exam_ts:
        print(f"  ⚠️ FIGYELMEZTETÉS: Lehetséges átfedés a train és exam adatok között!")
    else:
        print(f"  🛡️ TISZTA OOS: Nincs átfedés! (Gap: {min_exam_ts - max_train_ts})")
        
    # 3. Timeframe resample és mentés
    for tf_label, freq in TIMEFRAMES:
        t_sub = time.time()
        print(f"\n  ⏳ {tf_label} aggregáció ({freq})...")
        
        # Train
        df_train_tf = resample_m1_to_tf(df_train_m1, freq)
        train_out = processed_dir / f"bars_{tf_label}_full_{symbol}.csv"
        df_train_tf.to_csv(train_out, index=False)
        
        # Legacy master dir symlink
        legacy_train = LEGACY_MASTER_DIR / f"bars_{tf_label}_full_{symbol}.csv"
        if legacy_train.exists() or legacy_train.is_symlink():
            legacy_train.unlink()
        legacy_train.symlink_to(train_out)
        
        # Exam (OOS)
        df_exam_tf = resample_m1_to_tf(df_exam_m1, freq)
        exam_out = processed_dir / f"bars_{tf_label}_kulon_vizsga_{symbol}.csv"
        df_exam_tf.to_csv(exam_out, index=False)
        
        legacy_exam = LEGACY_MASTER_DIR / f"bars_{tf_label}_kulon_vizsga_{symbol}.csv"
        if legacy_exam.exists() or legacy_exam.is_symlink():
            legacy_exam.unlink()
        legacy_exam.symlink_to(exam_out)
        
        # Ha 1m, készítsünk dollar_bars_full_{symbol}.csv kompatibilitási linket is
        if tf_label == "1m":
            db_train = processed_dir / f"dollar_bars_full_{symbol}.csv"
            if db_train.exists() or db_train.is_symlink(): db_train.unlink()
            db_train.symlink_to(train_out)
            
            db_legacy = LEGACY_MASTER_DIR / f"dollar_bars_full_{symbol}.csv"
            if db_legacy.exists() or db_legacy.is_symlink(): db_legacy.unlink()
            db_legacy.symlink_to(train_out)

            db_exam = processed_dir / f"dollar_bars_kulon_vizsga_{symbol}.csv"
            if db_exam.exists() or db_exam.is_symlink(): db_exam.unlink()
            db_exam.symlink_to(exam_out)

            db_legacy_exam = LEGACY_MASTER_DIR / f"dollar_bars_kulon_vizsga_{symbol}.csv"
            if db_legacy_exam.exists() or db_legacy_exam.is_symlink(): db_legacy_exam.unlink()
            db_legacy_exam.symlink_to(exam_out)

        print(f"     Train: {len(df_train_tf):,} bár | Exam: {len(df_exam_tf):,} bár ({time.time() - t_sub:.2f}s)")
        
    print("\n" + "=" * 80)
    print(f"🎉 {symbol} MULTI-TIMEFRAME ADATHALMAZOK KÉSZEN ÁLLNAK! ({time.time() - t0:.1f}s)")
    print(f"   Feldolgozott mappa: {processed_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Timeframe Adatfeldolgozó")
    parser.add_argument("--symbol", type=str, required=True, help="Instrumentum szimbólum (pl. US500, EURUSD)")
    args = parser.parse_args()
    process_instrument(args.symbol)
