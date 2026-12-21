#!/usr/bin/env python3
"""
resample_mtf_data.py — 5 Perces és 15 Perces Idősíki Bár Generátor
===================================================================
A meglévő nagyfelbontású adatokból (dollar_bars_full.csv és dollar_bars_kulon_vizsga.csv)
szigorúan szivárgásmentesen és időrendben legenerálja az 5 és 15 perces OHLCV gyertyákat,
mintha alapból letöltött natív 5m és 15m adatok lennének.
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np

DATA_DIR = "/data/dev/projects/z-ai-copilot/Master_csv/processed"


def resample_timeframe(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Aggregálja a bárokat adott frekvenciára (2min, 3min, 5min, 15min)."""
    df = df.copy()
    df["Start_Timestamp"] = pd.to_datetime(df["Start_Timestamp"])
    df.sort_values("Start_Timestamp", inplace=True)
    df.set_index("Start_Timestamp", inplace=True)

    agg_dict = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Num_Ticks" in df.columns:
        agg_dict["Num_Ticks"] = "sum"
    if "Total_Dollar_Value" in df.columns:
        agg_dict["Total_Dollar_Value"] = "sum"

    resampled = df.resample(freq).agg(agg_dict)
    resampled.dropna(subset=["Close"], inplace=True)
    resampled.reset_index(inplace=True)
    resampled["Start_Timestamp"] = resampled["Start_Timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    return resampled


def main():
    parser = argparse.ArgumentParser(description="Multi-Timeframe Bár Generátor")
    parser.add_argument("--instrument", type=str, default="XAUUSD", choices=["XAUUSD", "BTCUSD"])
    args = parser.parse_args()

    inst = args.instrument.upper()
    print("=" * 70)
    print(f"  2, 3, 5 ÉS 15 PERCES GYERTYÁK GENERÁLÁSA — {inst} MTF CSŐVEZETÉK")
    print("=" * 70)

    if inst == "BTCUSD":
        full_1m_path = f"{DATA_DIR}/dollar_bars_full_BTCUSD.csv"
        oos_1m_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga_BTCUSD.csv"
        suffix = "_BTCUSD"
    else:
        full_1m_path = f"{DATA_DIR}/dollar_bars_full.csv"
        oos_1m_path = f"{DATA_DIR}/dollar_bars_kulon_vizsga.csv"
        suffix = ""

    t_frames = [
        ("2m", "2min"),
        ("3m", "3min"),
        ("5m", "5min"),
        ("15m", "15min")
    ]

    # 1. Teljes Tanító Adathalmaz
    t0 = time.time()
    print(f"\n📖 Tanító adatok betöltése: {full_1m_path}...")
    df_full = pd.read_csv(full_1m_path)
    print(f"  Beolvasva {len(df_full):,} 1m bár ({time.time() - t0:.2f} mp)")

    for tf_str, freq in t_frames:
        print(f"  ⏳ {tf_str} gyertyák aggregálása...")
        df_tf = resample_timeframe(df_full, freq)
        out_path = f"{DATA_DIR}/bars_{tf_str}_full{suffix}.csv"
        df_tf.to_csv(out_path, index=False)
        print(f"  ✅ {tf_str} Tanító adathalmaz elmentve: {out_path} ({len(df_tf):,} bár)")

    # 2. OOS Záróvizsga Adathalmaz
    print(f"\n📖 OOS vizsga adatok betöltése: {oos_1m_path}...")
    df_oos = pd.read_csv(oos_1m_path)
    print(f"  Beolvasva {len(df_oos):,} 1m bár")

    for tf_str, freq in t_frames:
        print(f"  ⏳ {tf_str} OOS gyertyák aggregálása...")
        df_tf_oos = resample_timeframe(df_oos, freq)
        out_path = f"{DATA_DIR}/bars_{tf_str}_kulon_vizsga{suffix}.csv"
        df_tf_oos.to_csv(out_path, index=False)
        print(f"  ✅ {tf_str} OOS vizsga elmentve: {out_path} ({len(df_tf_oos):,} bár)")

    print("\n" + "=" * 70)
    print(f"  🎉 {inst} MTF ADATHALMAZOK SIKERESEN ELŐÁLLÍTVA! ({time.time() - t0:.1f} mp)")
    print("=" * 70)


if __name__ == "__main__":
    main()

