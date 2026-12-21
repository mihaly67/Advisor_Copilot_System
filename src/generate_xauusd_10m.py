#!/usr/bin/env python3
"""
Generate 10m bars for XAUUSD from 5m bars (Zero-Leakage Resampling)
Both Train/Val (full) and Isolated OOS (kulon_vizsga)
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path("/data/dev/projects/z-ai-copilot/Master_csv/processed")

def resample_bars(input_csv: Path, output_csv: Path, rule: str):
    print(f"Resampling {input_csv.name} -> {output_csv.name} with rule {rule}...")
    df = pd.read_csv(input_csv)
    df['dt'] = pd.to_datetime(df['Start_Timestamp'])
    df.set_index('dt', inplace=True)
    
    agg_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Num_Ticks': 'sum',
        'Total_Dollar_Value': 'sum'
    }
    resampled = df.resample(rule, label='left', closed='left').agg(agg_dict).dropna().reset_index()
    resampled.rename(columns={'dt': 'Start_Timestamp'}, inplace=True)
    resampled.to_csv(output_csv, index=False)
    print(f"  ✅ Saved {output_csv.name}: {len(resampled):,} bars")

def main():
    train_5m = DATA_DIR / "bars_5m_full.csv"
    oos_5m = DATA_DIR / "bars_5m_kulon_vizsga.csv"
    
    out_train_10m = DATA_DIR / "bars_10m_full.csv"
    out_oos_10m = DATA_DIR / "bars_10m_kulon_vizsga.csv"
    
    resample_bars(train_5m, out_train_10m, "10min")
    resample_bars(oos_5m, out_oos_10m, "10min")
    print("\n🎉 XAUUSD 10m adathalmazok sikeresen legenerálva!")

if __name__ == '__main__':
    main()
