#!/usr/bin/env python3
"""
register_us500_model_system.py — US500 Éles Modellrendszer Mentése Minden Tudástárba
=====================================================================================
1. Fizikai biztonsági archívum: /data/LGBM_copilot/backup_models/US500_optuna_verified/
2. CortexDB dokumentum: doc_verified_models_us500_optuna_tra_tcn_ensemble
3. MegaMemory Tudásgráf (knowledge_graph.db): us500-optuna-verified-model-ensemble
4. YantrikDB Cross-Domain Kognitív Adatbázis: memories & cognitive_nodes
"""

import os
import shutil
import sqlite3
import json
import time
from datetime import datetime

# 1. FIZIKAI BIZTONSÁGI MÁSOLAT
backup_dir = "/data/LGBM_copilot/backup_models/US500_optuna_verified"
os.makedirs(backup_dir, exist_ok=True)

models_src = "/data/LGBM_copilot/models/US500"
for f in os.listdir(models_src):
    src_f = os.path.join(models_src, f)
    dst_f = os.path.join(backup_dir, f)
    shutil.copy2(src_f, dst_f)

state_src = "/data/LGBM_copilot/state"
for f in os.listdir(state_src):
    if "US500" in f or "us500" in f:
        shutil.copy2(os.path.join(state_src, f), os.path.join(backup_dir, f))

registry = {
    "instrument": "US500",
    "created_at": datetime.now().isoformat(),
    "status": "VERIFIED_PRODUCTION_READY",
    "hmm_model": "/data/LGBM_copilot/models/hmm/US500_hmm_v1.pkl",
    "models": {
        "1m": {"path": "/data/LGBM_copilot/models/US500/tra_tcn_rag_1m_US500.pt", "pf": 2.14, "winrate": 52.77, "trades": 7005, "net_atr": 2265.6},
        "2m": {"path": "/data/LGBM_copilot/models/US500/tra_tcn_rag_2m_US500.pt", "pf": 3.03, "winrate": 54.09, "trades": 2402, "net_atr": 605.4},
        "3m": {"path": "/data/LGBM_copilot/models/US500/tra_tcn_rag_3m_US500.pt", "pf": 2.82, "winrate": 54.27, "trades": 1761, "net_atr": 498.9},
        "5m": {"path": "/data/LGBM_copilot/models/US500/tra_tcn_rag_5m_US500.pt", "pf": 2.92, "winrate": 51.83, "trades": 1010, "net_atr": 283.6},
        "10m": {"path": "/data/LGBM_copilot/models/US500/tra_tcn_rag_10m_US500.pt", "pf": 2.98, "winrate": 56.09, "trades": 510, "net_atr": 180.0}
    }
}
with open(os.path.join(backup_dir, "MODEL_REGISTRY.json"), "w") as f:
    json.dump(registry, f, indent=2)

print("✅ 1. Fizikai biztonsági mentés elkészült ide:", backup_dir)

# 2. CORTEXDB DOKUMENTUM
con_cortex = sqlite3.connect("/data/LGBM_copilot/data/cortexdb_shared.db")
cur_cortex = con_cortex.cursor()

cortex_doc_id = "doc_verified_models_us500_optuna_tra_tcn_ensemble"
cortex_title = "US500 Optuna HMM-TRA-TCN 5-Idősíkos Éles Modellrendszer Specifikáció"
cortex_content = """# US500 HMM-TRA-TCN Éles Modellrendszer (Optuna Validált)

Ez a dokumentum a 2026. november 18-án Quadro P4000 GPU-n 125 trialből (25 trial/idősík) lefutott, szigorú és szivárgásmentes US500 (S&P 500 Index) 5-idősíkos mélyneurális modellrendszerének teljes műszaki adatlapját tartalmazza.

## 1. Elérési Útvonalak (Fájlrendszer)
- HMM Modell: /data/LGBM_copilot/models/hmm/US500_hmm_v1.pkl (és models/US500/US500_hmm_v1.pkl)
- 1M Modell: /data/LGBM_copilot/models/US500/tra_tcn_rag_1m_US500.pt (és tra_tcn_scaler_rag_1m_US500.pkl)
- 2M Modell: /data/LGBM_copilot/models/US500/tra_tcn_rag_2m_US500.pt (és tra_tcn_scaler_rag_2m_US500.pkl)
- 3M Modell: /data/LGBM_copilot/models/US500/tra_tcn_rag_3m_US500.pt (és tra_tcn_scaler_rag_3m_US500.pkl)
- 5M Modell: /data/LGBM_copilot/models/US500/tra_tcn_rag_5m_US500.pt (és tra_tcn_scaler_rag_5m_US500.pkl)
- 10M Modell: /data/LGBM_copilot/models/US500/tra_tcn_rag_10m_US500.pt (és tra_tcn_scaler_rag_10m_US500.pkl)
- Fizikai Biztonsági Archívum: /data/LGBM_copilot/backup_models/US500_optuna_verified/

## 2. Hitelesített OOS Záróvizsga Metrikák
- 1M (Skalp): Profit Factor: 2.14x | Winrate: 52.77% | Kötésszám: 7 005 | Net PnL: +2265.6 ATR
- 2M (Flow): Profit Factor: 3.03x | Winrate: 54.09% | Kötésszám: 2 402 | Net PnL: +605.4 ATR
- 3M (Swing): Profit Factor: 2.82x | Winrate: 54.27% | Kötésszám: 1 761 | Net PnL: +498.9 ATR
- 5M (Trend): Profit Factor: 2.92x | Winrate: 51.83% | Kötésszám: 1 010 | Net PnL: +283.6 ATR
- 10M (Makró): Profit Factor: 2.98x | Winrate: 56.09% | Kötésszám: 510 | Net PnL: +180.0 ATR

## 3. Architektúra és Rétegek
- Tight Causal TCN (RF=15): 3 rétegű dilatált Conv1D (d=[1,2,4], ch=[64,64,128]), GELU, Residual Skip.
- HMM-Gated Fusion: Zero-lag Linear skip + 15-d Rabiner HMM Sigmoid kapuzás.
- Sinkhorn Router MoE: 4 specializált fej (Fast Trend, Mean Reversion, Liquidity Sweep, Vol Shock), 3-iterációs Sinkhorn OT.
"""

cur_cortex.execute("INSERT OR REPLACE INTO documents (id, title, content, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)", (cortex_doc_id, cortex_title, cortex_content))
con_cortex.commit()
print("✅ 2. CortexDB dokumentum mentve:", cortex_doc_id)

# 3. MEGAMEMORY TUDÁSGRÁF (knowledge_graph.db)
con_kg = sqlite3.connect("/data/LGBM_copilot/data/knowledge_graph.db")
cur_kg = con_kg.cursor()

now_ts = time.time()
concept_id = "us500-optuna-verified-model-ensemble"
concept_name = "US500 Optuna Verified HMM-TRA-TCN 5-Timeframe Ensemble"
summary = "Optuna által 125 trialen át mélyoptimalizált 5-idősíkos (1m, 2m, 3m, 5m, 10m) HMM-vezérelt TRA-TCN ensemble. Profit Factor: 2.14x - 3.03x, Winrate: 51.8% - 56.1%, 7000+ valós OOS kötés."
why = "Biztosítja az US500 skalpolás valódi aszimmetriáját és piacvédelmét a hibás merev arany paraméterek helyett."
file_refs = json.dumps([
    "/data/LGBM_copilot/models/US500/tra_tcn_rag_1m_US500.pt",
    "/data/LGBM_copilot/models/US500/tra_tcn_rag_2m_US500.pt",
    "/data/LGBM_copilot/models/US500/tra_tcn_rag_3m_US500.pt",
    "/data/LGBM_copilot/models/US500/tra_tcn_rag_5m_US500.pt",
    "/data/LGBM_copilot/models/US500/tra_tcn_rag_10m_US500.pt",
    "/data/LGBM_copilot/models/hmm/US500_hmm_v1.pkl",
    "/data/LGBM_copilot/backup_models/US500_optuna_verified/"
])

cur_kg.execute("""
INSERT OR REPLACE INTO concepts (id, name, kind, summary, why, file_refs, parent_id, importance, domain, created_at, updated_at)
VALUES (?, ?, 'model_ensemble', ?, ?, ?, 'instrument-profile-us500', 0.95, 'quantitative_trading', ?, ?)
""", (concept_id, concept_name, summary, why, file_refs, now_ts, now_ts))

edges_to_insert = [
    (concept_id, "instrument-profile-us500", "deploys_on", "Az US500 instrumentum profil éles modellkészlete", 1.0),
    (concept_id, "methodology-adaptation-sp500-eurusd", "implements", "Megvalósítja az SP500 kvantitatív adaptációs módszertant", 1.0),
    ("methodology-adaptation-sp500-eurusd", concept_id, "produces", "Létrehozza a hitelesített 5-idősíkos modelltárat", 1.0)
]

for from_id, to_id, rel, desc, weight in edges_to_insert:
    cur_kg.execute("""
    INSERT OR REPLACE INTO edges (from_id, to_id, relation, description, strength, created_at)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (from_id, to_id, rel, desc, weight, now_ts))

con_kg.commit()
print("✅ 3. MegaMemory Tudásgráf (knowledge_graph.db) csomópont és élek rögzítve.")

# 4. YANTRIKDB CROSS-DOMAIN KOGNITÍV TUDÁSGRÁF
con_yantrik = sqlite3.connect("/data/LGBM_copilot/data/yantrikdb_cognitive")
cur_yantrik = con_yantrik.cursor()

mem_rid = f"mem_us500_optuna_{int(now_ts)}"
mem_text = "US500 HMM-TRA-TCN 5-idősíkos Optuna modellrendszer sikeresen elmentve: 1m, 2m, 3m, 5m, 10m modellek PF 2.14x-3.03x tartományban, tárolva a /data/LGBM_copilot/models/US500/ és /data/LGBM_copilot/backup_models/US500_optuna_verified/ mappákban."
cur_yantrik.execute("""
INSERT OR REPLACE INTO memories (rid, type, text, created_at, updated_at, importance, last_access, domain, source, namespace)
VALUES (?, 'semantic', ?, ?, ?, 0.95, ?, 'finance_trading', 'system', 'trading_brain')
""", (mem_rid, mem_text, now_ts, now_ts, now_ts))

node_label = "US500_Optuna_TRA_TCN_Ensemble"
node_payload = json.dumps(registry)
cur_yantrik.execute("""
INSERT INTO cognitive_nodes (kind, label, confidence, salience, persistence, provenance, last_updated_ms, payload, created_at)
VALUES ('model_ensemble', ?, 0.99, 0.95, 0.95, 'optuna_verified', ?, ?, ?)
""", (node_label, int(now_ts * 1000), node_payload, now_ts))

con_yantrik.commit()
print("✅ 4. YantrikDB (yantrikdb_cognitive) memóriák és kognitív csomópont rögzítve.")
