#!/usr/bin/env python3
"""
register_instrument_model_system.py — Univerzális Kvantitatív Modell Rendszer Regisztrátor
=========================================================================================
Bármelyik instrumentumra (BTCUSD, XAUUSD, US500, EURUSD) elvégzi a 4 szintű nyilvántartást:
1. Fizikai Archívum: /data/LGBM_copilot/backup_models/{SYMBOL}_optuna_verified/
2. CortexDB: doc_verified_models_{symbol}_optuna_tra_tcn_ensemble
3. MegaMemory Tudásgráf (knowledge_graph.db): {symbol}-optuna-verified-model-ensemble
4. YantrikDB Cross-Domain Kognitív Adatbázis: memories & cognitive_nodes
"""

import os
import sys
import shutil
import sqlite3
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

BASE_DIR = Path("/data/LGBM_copilot")
MODELS_DIR = BASE_DIR / "models"
STATE_DIR = BASE_DIR / "state"
BACKUP_BASE = BASE_DIR / "backup_models"
BACKUP_BASE.mkdir(parents=True, exist_ok=True)


def register_instrument(symbol: str):
    sym = symbol.upper()
    print("\n" + "=" * 80)
    print(f"🏛️ [UNIVERZÁLIS REGISZTRÁCIÓ] {sym} MODELLRENDSZER RÖGZÍTÉSE MINDEN TÁRBAN")
    print("=" * 80)

    # 1. Statisztikák betöltése
    summary_path = STATE_DIR / f"optuna_hmm_tra_{sym.lower()}_mtf_summary.json"
    if not summary_path.exists():
        summary_path = STATE_DIR / f"{sym.lower()}_hmm_tra_mtf_summary.json"

    if summary_path.exists():
        with open(summary_path, "r") as f:
            stats = json.load(f)
    else:
        stats = {}
        for tf in ["1m", "2m", "3m", "5m", "10m"]:
            json_file = STATE_DIR / f"best_optuna_hmm_tra_{sym}_{tf}.json"
            if json_file.exists():
                with open(json_file, "r") as f:
                    stats[tf] = json.load(f)

    # 2. Fizikai biztonsági archívum
    backup_dir = BACKUP_BASE / f"{sym}_optuna_verified"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Modellek másolása
    sym_models_dir = MODELS_DIR / sym
    if sym_models_dir.exists():
        for f in sym_models_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, backup_dir / f.name)

    # Gyökérben lévő modellek másolása ha szimbólum specifikus
    suffix = f"_{sym}" if sym != "XAUUSD" else ""
    for tf in ["1m", "2m", "3m", "5m", "10m"]:
        p_pt = MODELS_DIR / f"tra_tcn_rag_{tf}{suffix}.pt"
        p_pkl = MODELS_DIR / f"tra_tcn_scaler_rag_{tf}{suffix}.pkl"
        if p_pt.exists(): shutil.copy2(p_pt, backup_dir / p_pt.name)
        if p_pkl.exists(): shutil.copy2(p_pkl, backup_dir / p_pkl.name)

    hmm_path = MODELS_DIR / "hmm" / f"{sym}_hmm_v1.pkl"
    if hmm_path.exists():
        shutil.copy2(hmm_path, backup_dir / hmm_path.name)

    # State fájlok másolása
    for f in STATE_DIR.iterdir():
        if sym in f.name or sym.lower() in f.name:
            if f.is_file():
                shutil.copy2(f, backup_dir / f.name)

    # Registry JSON létrehozása
    registry = {
        "instrument": sym,
        "registered_at": datetime.now().isoformat(),
        "status": "VERIFIED_PRODUCTION_READY",
        "hmm_model": str(hmm_path),
        "timeframes": {}
    }
    for tf in ["1m", "2m", "3m", "5m", "10m"]:
        tf_stat = stats.get(tf, {})
        pt_file = sym_models_dir / f"tra_tcn_rag_{tf}_{sym}.pt" if sym != "XAUUSD" else sym_models_dir / f"tra_tcn_rag_{tf}.pt"
        if not pt_file.exists():
            pt_file = MODELS_DIR / f"tra_tcn_rag_{tf}{suffix}.pt"

        registry["timeframes"][tf] = {
            "model_path": str(pt_file),
            "profit_factor": tf_stat.get("profit_factor", 0.0),
            "winrate": tf_stat.get("winrate", 0.0),
            "trades": tf_stat.get("trades", 0),
            "net_pnl_atr": tf_stat.get("net_pnl_atr", 0.0)
        }

    with open(backup_dir / "MODEL_REGISTRY.json", "w") as f:
        json.dump(registry, f, indent=2)

    print(f"✅ 1. Fizikai biztonsági archívum: {backup_dir}")

    # 3. CortexDB Rögzítés
    con_cortex = sqlite3.connect("/data/LGBM_copilot/data/cortexdb_shared.db")
    cur_cortex = con_cortex.cursor()
    cortex_doc_id = f"doc_verified_models_{sym.lower()}_optuna_tra_tcn_ensemble"
    cortex_title = f"{sym} Optuna HMM-TRA-TCN 5-Idősíkos Éles Modellrendszer Specifikáció"

    rows_md = ""
    for tf in ["1m", "2m", "3m", "5m", "10m"]:
        st = registry["timeframes"][tf]
        rows_md += f"| **{tf.upper()}** | **{st['profit_factor']:.2f}x** | **{st['winrate']:.2f}%** | {st['trades']:,} | {st['net_pnl_atr']:+.1f} ATR |\n"

    cortex_content = f"""# {sym} HMM-TRA-TCN Éles Modellrendszer (Optuna Validált)

Hitelesített, szigorú és szivárgásmentes **{sym}** 5-idősíkos mélyneurális modellrendszer műszaki adatlapja.

## 1. Elérési Útvonalak (Fájlrendszer)
- **HMM Modell:** `{hmm_path}`
- **Fizikai Biztonsági Archívum:** `{backup_dir}`
- **Éles Könyvtár:** `/data/LGBM_copilot/models/{sym}/`

## 2. Hitelesített OOS Záróvizsga Metrikák
| Idősík | Profit Factor | Winrate | Kötésszám (OOS) | Net PnL (ATR) |
| :--- | :--- | :--- | :--- | :--- |
{rows_md}

## 3. Architektúra és Rétegek
- **Tight Causal TCN (RF=15):** 3 rétegű dilatált Conv1D (d=[1,2,4], ch=[64,64,128]), GELU, Residual Skip.
- **HMM-Gated Fusion:** Zero-lag Linear skip + 15-d Rabiner HMM Sigmoid kapuzás.
- **Sinkhorn Router MoE:** 4 specializált fej (Fast Trend, Mean Reversion, Liquidity Sweep, Vol Shock), 3-iterációs Sinkhorn OT.
"""
    cur_cortex.execute(
        "INSERT OR REPLACE INTO documents (id, title, content, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
        (cortex_doc_id, cortex_title, cortex_content)
    )
    con_cortex.commit()
    print(f"✅ 2. CortexDB dokumentum mentve: {cortex_doc_id}")

    # 4. MegaMemory Tudásgráf Rögzítés
    con_kg = sqlite3.connect("/data/LGBM_copilot/data/knowledge_graph.db")
    cur_kg = con_kg.cursor()
    now_ts = time.time()
    concept_id = f"{sym.lower()}-optuna-verified-model-ensemble"
    concept_name = f"{sym} Optuna Verified HMM-TRA-TCN 5-Timeframe Ensemble"
    summary = f"Optuna által mélyoptimalizált 5-idősíkos (1m, 2m, 3m, 5m, 10m) HMM-vezérelt TRA-TCN ensemble {sym}-re."
    why = f"Biztosítja a {sym} kereskedésének valódi piaci aszimmetriáját és automatikus kockázatvédelmét."
    file_refs = json.dumps([str(backup_dir), str(sym_models_dir), str(hmm_path)])

    cur_kg.execute("""
    INSERT OR REPLACE INTO concepts (id, name, kind, summary, why, file_refs, parent_id, importance, domain, created_at, updated_at)
    VALUES (?, ?, 'model_ensemble', ?, ?, ?, ?, 0.95, 'quantitative_trading', ?, ?)
    """, (concept_id, concept_name, summary, why, file_refs, f"instrument-profile-{sym.lower()}", now_ts, now_ts))

    edges_to_insert = [
        (concept_id, f"instrument-profile-{sym.lower()}", "deploys_on", f"A(z) {sym} instrumentum profil éles modellkészlete", 1.0),
        (concept_id, "methodology-adaptation-sp500-eurusd", "implements", f"Megvalósítja a kvantitatív módszertant {sym}-re", 1.0),
        ("methodology-adaptation-sp500-eurusd", concept_id, "produces", f"Létrehozza a hitelesített {sym} modelltárat", 1.0)
    ]
    for from_id, to_id, rel, desc, weight in edges_to_insert:
        cur_kg.execute("""
        INSERT OR REPLACE INTO edges (from_id, to_id, relation, description, strength, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (from_id, to_id, rel, desc, weight, now_ts))

    con_kg.commit()
    print(f"✅ 3. MegaMemory Tudásgráf (knowledge_graph.db) csomópont és élek: {concept_id}")

    # 5. YantrikDB Rögzítés
    con_yantrik = sqlite3.connect("/data/LGBM_copilot/data/yantrikdb_cognitive")
    cur_yantrik = con_yantrik.cursor()

    mem_rid = f"mem_{sym.lower()}_optuna_{int(now_ts)}"
    mem_text = f"{sym} HMM-TRA-TCN 5-idősíkos Optuna modellrendszer sikeresen elmentve: 1m, 2m, 3m, 5m, 10m modellek hitelesítve a {backup_dir} mappában."
    cur_yantrik.execute("""
    INSERT OR REPLACE INTO memories (rid, type, text, created_at, updated_at, importance, last_access, domain, source, namespace)
    VALUES (?, 'semantic', ?, ?, ?, 0.95, ?, 'finance_trading', 'system', 'trading_brain')
    """, (mem_rid, mem_text, now_ts, now_ts, now_ts))

    node_label = f"{sym}_Optuna_TRA_TCN_Ensemble"
    node_payload = json.dumps(registry)
    cur_yantrik.execute("""
    INSERT INTO cognitive_nodes (kind, label, confidence, salience, persistence, provenance, last_updated_ms, payload, created_at)
    VALUES ('model_ensemble', ?, 0.99, 0.95, 0.95, 'optuna_verified', ?, ?, ?)
    """, (node_label, int(now_ts * 1000), node_payload, now_ts))

    con_yantrik.commit()
    print(f"✅ 4. YantrikDB (yantrikdb_cognitive) kognitív csomópont és memória: {node_label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Univerzális Modell Rendszer Regisztráció")
    parser.add_argument("--symbol", type=str, required=True, help="Instrumentum (BTCUSD, XAUUSD, US500, EURUSD)")
    args = parser.parse_args()
    register_instrument(args.symbol)
