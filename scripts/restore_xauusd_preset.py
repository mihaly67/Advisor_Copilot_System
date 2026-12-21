#!/usr/bin/env python3
"""
Restore & Verify XAUUSD Reproducible Preset V3.
Használat:
    python3 /data/LGBM_copilot/scripts/restore_xauusd_preset.py [--apply]
"""

import os
import sys
import json
import sqlite3
import time

PRESET_PATH = "/data/LGBM_copilot/config/presets/XAUUSD_PRESET_V3_REPRODUCIBLE.json"
KG_PATHS = [
    "/data/mcp_server/data/knowledge_graph.db",
    "/data/LGBM_copilot/data/knowledge_graph.db"
]
CORTEX_PATHS = [
    "/data/mcp_server/data/cortexdb_shared.db",
    "/data/LGBM_copilot/data/cortexdb_shared.db"
]
YANTRIK_PATHS = [
    "/data/mcp_server/data/yantrikdb_cognitive",
    "/data/LGBM_copilot/data/yantrikdb_cognitive"
]

def load_preset():
    with open(PRESET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def verify_files():
    preset = load_preset()
    ea_file = preset["ea_code_implementation"]["ea_file"]
    ea_ex5 = preset["ea_code_implementation"]["compiled_binary"]
    fc_file = preset["ea_code_implementation"]["include_fire_control"]
    
    assert os.path.exists(ea_file), f"Hiányzik: {ea_file}"
    assert os.path.exists(ea_ex5), f"Hiányzik: {ea_ex5}"
    assert os.path.exists(fc_file), f"Hiányzik: {fc_file}"
    print("✅ MQL5 és EA fájlok megléte ellenőrizve.")

def sync_knowledge_graph(preset):
    now = time.time()
    nodes = [
        ("xauusd-reproducible-state-v3", "XAUUSD Reproducible State V3", "concept",
         json.dumps({
             "symbol": "XAUUSD",
             "status": "VALIDATED_PRODUCTION",
             "grid_span_usd": 5.00,
             "layers": 5,
             "min_dist_pts": 100,
             "bracket_step": 0.01,
             "stops_level": 0,
             "contract_size": 100.0,
             "timestamp": preset["metadata"]["timestamp_iso"]
         }),
         "XAUUSD reprodukálható alapállapotának összefoglaló csomópontja.",
         json.dumps([PRESET_PATH, preset["ea_code_implementation"]["ea_file"]]),
         "instrument-xauusd", 1.0, "trading"),
        
        ("xauusd-bracket-config-001", "XAUUSD Bracket Configuration (0.01$ Micro)", "rule",
         "Kétoldali OCO mikroskalp bracket: BuyStop/BuyLimit, SellStop/SellLimit. Alapérték AUTO (1 pont = 0.01$ az ár orrán, stops_level=0 miatt lehetséges), manuálisan 0.01$-tól centenként állítható.",
         "Golyóálló belépési mechanizmus minimális csúszással közvetlenül a spread szélein.",
         preset["ea_code_implementation"]["ea_file"],
         "xauusd-reproducible-state-v3", 0.98, "trading"),

        ("xauusd-grid-config-5usd", "XAUUSD Grid Configuration (5.00$ Range)", "rule",
         "5 rétegű, pontosan 5.00$ lefedettségű grid: Min Dist = 100 pont (1.00$), Mult Start = 1.0x, Mult Step = 1.0x. L1:+1$, L2:+2$, L3:+3$, L4:+4$, L5:+5$. Lot méret = 0.01.",
         "Matematikailag egyenletes $5.00 tartományú védelem és likviditás-gyűjtés.",
         preset["ea_code_implementation"]["include_fire_control"],
         "xauusd-reproducible-state-v3", 0.98, "trading")
    ]
    
    edges = [
        ("xauusd-reproducible-state-v3", "instrument-xauusd", "implements", "Teljes reprodukálható konfiguráció", 1.0),
        ("xauusd-reproducible-state-v3", "xauusd-bracket-config-001", "has_component", "Mikro-bracket alrendszer", 0.95),
        ("xauusd-reproducible-state-v3", "xauusd-grid-config-5usd", "has_component", "5 dolláros grid alrendszer", 0.95),
        ("xauusd-grid-config-5usd", "scalp-params-xauusd", "supersedes", "Korábbi becsült paraméterek helyébe lép", 1.0)
    ]
    
    for kg_path in KG_PATHS:
        if not os.path.exists(kg_path):
            continue
        conn = sqlite3.connect(kg_path)
        cur = conn.cursor()
        for nid, name, kind, summary, why, file_refs, pid, imp, dom in nodes:
            cur.execute("""
                INSERT OR REPLACE INTO concepts (id, name, kind, summary, why, file_refs, parent_id, importance, domain, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (nid, name, kind, summary, why, file_refs, pid, imp, dom, now, now))
        
        for fid, tid, rel, desc, strg in edges:
            cur.execute("SELECT id FROM edges WHERE from_id=? AND to_id=? AND relation=?", (fid, tid, rel))
            row = cur.fetchone()
            if row:
                cur.execute("UPDATE edges SET description=?, strength=?, created_at=? WHERE id=?", (desc, strg, now, row[0]))
            else:
                cur.execute("INSERT INTO edges (from_id, to_id, relation, description, strength, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                            (fid, tid, rel, desc, strg, now))
        conn.commit()
        conn.close()
        print(f"✅ Knowledge Graph szinkronizálva: {kg_path}")

def sync_cortex_db(preset):
    doc_json = json.dumps(preset, indent=2, ensure_ascii=False)
    now = time.time()
    for cpath in CORTEX_PATHS:
        if not os.path.exists(cpath):
            continue
        conn = sqlite3.connect(cpath)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS cortex_documents (
                id TEXT PRIMARY KEY,
                collection TEXT,
                data TEXT,
                created_at REAL,
                updated_at REAL
            )
        """)
        cur.execute("""
            INSERT OR REPLACE INTO cortex_documents (id, collection, data, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
        """, ("preset:xauusd:v3:reproducible", "xauusd_presets", doc_json, now, now))
        cur.execute("""
            INSERT OR REPLACE INTO cortex_documents (id, collection, data, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
        """, ("spec:xauusd:icmarkets", "broker_specs", doc_json, now, now))
        conn.commit()
        conn.close()
        print(f"✅ CortexDB szinkronizálva: {cpath}")

def sync_yantrik_db(preset):
    content = (
        "XAUUSD Reproducible Scalper State V3 [IC Markets EU]:\n"
        "- Spec: Digits=2, _Point=0.01$, Tick=0.01$, Stops_Level=0, Contract=100 oz, Min_Lot=0.01.\n"
        "- Bracket: Dual-sided OCO. AUTO mode=1 point (0.01$) directly on price nose. Manual override step=0.01$.\n"
        "- Grid ($5.00 total span): 5 layers. Min Dist = 100 pt ($1.00), Mult Start = 1.0x, Mult Step = 1.0x.\n"
        "  Offsets: L1:+$1.00, L2:+$2.00, L3:+$3.00, L4:+$4.00, L5:+$5.00. Total coverage=$5.00.\n"
        "- EA Code: FireControl_v2_25.mqh (min_safety = stops_level > 0 ? stops_level*m_point : m_point = 0.01$).\n"
        "- Verification status: Production validated, Déva vára compliant."
    )
    now = time.time()
    now_micros = int(now * 1000000)
    for ypath in YANTRIK_PATHS:
        if not os.path.exists(ypath):
            continue
        conn = sqlite3.connect(ypath)
        cur = conn.cursor()
        rid = "mem_xauusd_reproducible_state_v3"
        cur.execute("""
            INSERT OR REPLACE INTO memories (
                rid, type, text, created_at, updated_at, importance, half_life,
                last_access, access_count, valence, storage_tier, metadata,
                namespace, certainty, domain, source, created_at_unix_micros
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            rid, "episodic", content, now, now, 0.99, 86400 * 365,
            now, 1, 0.5, "hot", json.dumps({"symbol": "XAUUSD", "version": "v3"}),
            "xauusd_state", 1.0, "trading", "restore_preset_v3", now_micros
        ))
        conn.commit()
        conn.close()
        print(f"✅ YantrikDB szinkronizálva: {ypath}")

def main():
    preset = load_preset()
    verify_files()
    sync_knowledge_graph(preset)
    sync_cortex_db(preset)
    sync_yantrik_db(preset)
    print("🎯 XAUUSD állapot sikeresen rögzítve minden tartós memóriába és a tudásgráfba!")

if __name__ == "__main__":
    main()
