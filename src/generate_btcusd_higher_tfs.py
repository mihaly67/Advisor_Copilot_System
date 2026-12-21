#!/usr/bin/env python3
"""
Generate 10m, 30m, 1h bars for BTCUSD from 5m bars (Zero-Leakage Resampling)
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
    tasks = [
        ("10min", "bars_10m_full_BTCUSD.csv", "bars_10m_kulon_vizsga_BTCUSD.csv"),
        ("20min", "bars_20m_full_BTCUSD.csv", "bars_20m_kulon_vizsga_BTCUSD.csv"),
        ("25min", "bars_25m_full_BTCUSD.csv", "bars_25m_kulon_vizsga_BTCUSD.csv"),
        ("30min", "bars_30m_full_BTCUSD.csv", "bars_30m_kulon_vizsga_BTCUSD.csv"),
        ("1h",    "bars_1h_full_BTCUSD.csv",  "bars_1h_kulon_vizsga_BTCUSD.csv"),
    ]
    
    train_5m = DATA_DIR / "bars_5m_full_BTCUSD.csv"
    oos_5m = DATA_DIR / "bars_5m_kulon_vizsga_BTCUSD.csv"
    
    for rule, out_train_name, out_oos_name in tasks:
        resample_bars(train_5m, DATA_DIR / out_train_name, rule)
        resample_bars(oos_5m, DATA_DIR / out_oos_name, rule)
        
    print("\n🎉 Mind a 3 új idősík (10m, 30m, 1h) sikeresen legyártva!")

if __name__ == '__main__':
    main()
