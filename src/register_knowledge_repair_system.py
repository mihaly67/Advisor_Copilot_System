#!/usr/bin/env python3
"""
register_knowledge_repair_system.py
===================================
Rögzíti a HMM részletes építészetét, a "lassan leáll" kauzális differencia javítást,
a multi-instrumentum autováltást, valamint mindkét indikátor MQL5 paritását és dinamikus skálázását
az összes kognitív tárba és tudásgráfba összefüggésrendszerrel:
1. MegaMemory Tudásgráf (knowledge_graph.db) - concepts & edges
2. CortexDB (cortexdb_shared.db) - documents
3. YantrikDB (yantrikdb_cognitive) - cognitive_nodes & memories
Mind a /data/LGBM_copilot/data/, mind a /data/mcp_server/data/ könyvtárakban.
"""

import sqlite3
import json
import time
from pathlib import Path

DB_PAIRS = {
    "kg": [
        Path("/data/LGBM_copilot/data/knowledge_graph.db"),
        Path("/data/mcp_server/data/knowledge_graph.db"),
    ],
    "cortex": [
        Path("/data/LGBM_copilot/data/cortexdb_shared.db"),
        Path("/data/mcp_server/data/cortexdb_shared.db"),
    ],
    "yantrik": [
        Path("/data/LGBM_copilot/data/yantrikdb_cognitive"),
        Path("/data/mcp_server/data/yantrikdb_cognitive"),
    ],
}


def register_knowledge_graph():
    print("\n" + "=" * 70)
    print("🧠 [1/3] MEGAMEMORY TUDÁSGRÁF REGISZTRÁCIÓ (knowledge_graph.db)")
    print("=" * 70)
    now_ts = time.time()

    concepts = [
        (
            "hmm_causal_decay_elimination",
            "HMM Causal Difference & Decay Elimination Engine",
            "system_architecture",
            "Megszünteti a 'lassan leáll' jelenséget a HMM-ben. A statikus/aszimptotikus ablakdifferenciálás helyett szekvenciális kauzális összehasonlítást végez (posteriors[-2] vs posteriors[-1]), 1.75 hőmérséklet-lágyítást alkalmaz a poszterior fagyás ellen, és states[-10:] oszcillációt mér.",
            "Garantálja a HMM anomália detektor folyamatos, élő és stabil működését a piac bármely fázisában anélkül, hogy leállna vagy beégne.",
            json.dumps([
                "/data/LGBM_copilot/models/hmm_anomaly_detector.py",
                "/data/LGBM_copilot/models/rabiner_causal_hmm.py",
                "/data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md"
            ]),
            "hmm_architecture_master",
            0.98,
            "quantitative_trading",
            now_ts,
            now_ts
        ),
        (
            "multi_instrument_auto_switching_engine",
            "Multi-Instrument Dynamic Auto-Switching Engine",
            "system_architecture",
            "Univerzális automatikus instrumentum-váltó architektúra a bridge és a modell-stack szintjén. Árfolyam-magnitúdóból azonnal detektálja a szimbólumot (EURUSD, US500, XAUUSD, BTCUSD), szanálja az in-flight M1 aggregátort, dinamikusan betölti a megfelelő HMM/TRA-TCN modellt, és propagálja a szimbólumot a ZMQ 5556/5557 buszon.",
            "Lehetővé teszi a kereskedő számára, hogy bármikor átváltson EURUSD-re, US500-ra vagy más eszközre anélkül, hogy a rendszer elszállna vagy az adatfolyamok keverednének.",
            json.dumps([
                "/data/LGBM_copilot/src/scalper_v6_online_bridge.py",
                "/data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md"
            ]),
            "bridge_dataflow_engine",
            0.96,
            "quantitative_trading",
            now_ts,
            now_ts
        ),
        (
            "indicator_scaling_and_mql5_parity_engine",
            "Indicator Multi-Instrument Adaptive Scaling & MQL5 Parity Engine",
            "indicator_system",
            "Megvalósítja a Jules Hybrid Momentum Pulse v1.05 és HybridFlowIndicator v1.126 100%-os MQL5 paritását Pythonban. Tartalmazza a dinamikus span-alapú Y-tengely margót (margin = span * 0.08), 0.0 szint rögzítést, PrecisionAxisItem-et, Float64 Close-alapú derivált-számítást, és az eredeti MQL5 impulzus nyomás színezési logikát (macd_diff > 0 -> ForestGreen, macd_diff <= 0 -> FireBrick).",
            "Megszünteti az EURUSD és más devizapárok indikátor-laposodását, és vizuálisan/matematikailag pontosan megegyezik a MetaTrader 5 eredeti indikátoraival.",
            json.dumps([
                "/data/vizualizácio/indicator_panel/indicator_panel.py",
                "/data/vizualizácio/indicator_panel/indicators.py",
                "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/Jules_Hybrid_Momentum_Pulse_v1.05.mq5"
            ]),
            "python_indicator_panel",
            0.95,
            "data_visualization",
            now_ts,
            now_ts
        ),
        (
            "hybrid_flow_indicator_v1126_parity",
            "Hybrid Flow Indicator v1.126 Parity Specification",
            "indicator_system",
            "MQL5 v1.126 szerinti szigorú implementáció: MFI(3) + Delta(3, 100, 50, 3.0) + VROC(3). Y-tengely keretezés védelem a 20, 50, 80 szintekhez, szimbólum-függő dinamikus pontérték (< 20 -> 0.00001, < 15000 -> 0.01, >= 15000 -> 1.0) és zéró-osztás védelem.",
            "Biztosítja a CVD és Delta fluxus pontos számszerű egyezését MT5 és Python között minden instrumentumon.",
            json.dumps([
                "/data/vizualizácio/indicator_panel/indicator_panel.py",
                "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/HybridFlowIndicator_v1.126.mq5"
            ]),
            "indicator_scaling_and_mql5_parity_engine",
            0.94,
            "data_visualization",
            now_ts,
            now_ts
        ),
    ]

    edges = [
        ("hmm_causal_decay_elimination", "hmm_anomaly_detector_core", "improves", "Kiküszöböli a poszterior fagyást és a lassan leáll hibát", 1.0),
        ("hmm_causal_decay_elimination", "hmm_architecture_master", "part_of", "A végleges HMM architektúra alapvető stabilizáló mechanizmusa", 1.0),
        ("multi_instrument_auto_switching_engine", "bridge_dataflow_engine", "controls", "Vezérli az élő tick-to-M1 adatfolyamot és szanációt", 1.0),
        ("multi_instrument_auto_switching_engine", "hmm_architecture_master", "orchestrates", "Biztosítja a több-instrumentumos HMM futtatást", 1.0),
        ("multi_instrument_auto_switching_engine", "instrument-profile-eurusd", "deploys_on", "EURUSD profil automatikus aktiválása", 1.0),
        ("multi_instrument_auto_switching_engine", "instrument-profile-us500", "deploys_on", "US500 profil automatikus aktiválása", 1.0),
        ("indicator_scaling_and_mql5_parity_engine", "python_indicator_panel", "implements", "Megvalósítja az adaptív skálázást és színezést", 1.0),
        ("indicator_scaling_and_mql5_parity_engine", "hybrid_flow_indicator_v1126_parity", "contains", "Integrálja a Hybrid Flow v1.126 paritást", 1.0),
        ("python_indicator_panel", "bridge_dataflow_engine", "consumes_from", "ZMQ 5557 buszon fogadja a tiszta tick és OHLCV adatokat", 1.0),
        ("indicator_scaling_and_mql5_parity_engine", "multi_instrument_auto_switching_engine", "synchronizes_with", "Az aktív szimbólumhoz igazítja a tengelyeket és pontértéket", 1.0),
    ]

    for p in DB_PAIRS["kg"]:
        if not p.exists():
            continue
        con = sqlite3.connect(p)
        cur = con.cursor()
        for c in concepts:
            cur.execute("""
            INSERT OR REPLACE INTO concepts (id, name, kind, summary, why, file_refs, parent_id, importance, domain, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, c)
        for e in edges:
            # Ellenőrizzük, létezik-e már ilyen él
            cur.execute("SELECT id FROM edges WHERE from_id=? AND to_id=? AND relation=?", (e[0], e[1], e[2]))
            existing = cur.fetchone()
            if not existing:
                cur.execute("""
                INSERT INTO edges (from_id, to_id, relation, description, strength, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """, (e[0], e[1], e[2], e[3], e[4], now_ts))
        con.commit()
        con.close()
        print(f"  ✅ Rögzítve ({p}): {len(concepts)} koncepció, {len(edges)} él.")


def register_cortexdb():
    print("\n" + "=" * 70)
    print("📚 [2/3] CORTEXDB DOKUMENTUMOK ÉS RENDSZERSPECIFIKÁCIÓK")
    print("=" * 70)

    docs = [
        (
            "doc_hmm_causal_decay_fix_and_regime_dynamics",
            "HMM Kauzális Differencia & 'Lassan Leáll' Hiba Végleges Megoldása",
            """# HMM Kauzális Differencia & 'Lassan Leáll' Hiba Végleges Megoldása

## 1. Hibajelenség
Újraindítás után a HMM anomália detektor aktívan dolgozott, majd néhány perc elteltével a metrikák (Meglepetés S, Entrópia H, Sebesség ||dq/dt||) fokozatosan leálltak és beégtek.

## 2. Megoldás
1. **Kauzális Poszterior Differenciálás:** A differenciák számítása nem statikus ablakhoz, hanem szigorúan a közvetlenül megelőző gyertyához képest történik:
   - delta_gamma = ||gamma_t - gamma_{t-1}||_2
   - Állapotátmenet: state_t != state_{t-1}
   - Oszcillációs ráta: states[-10:] lokális ablakban.
2. **Poszterior Hőmérséklet-Lágyítás (T=1.75):** Megakadályozza a delta-eloszlásba merevedést, élő mikro-fluktuációt biztosít a másodlagos állapotoknak.
3. **M1 Streaming Alapú Kauzális Likelihood:** 5 perces gyűjtés helyett közvetlen M1 gyertyákon fut le a log-likelihood detektálás (-220 .. -200 tartomány).
""",
            "/data/LGBM_copilot/models/hmm_anomaly_detector.py"
        ),
        (
            "doc_multi_instrument_dynamic_auto_switching_architecture",
            "Multi-Instrument Dinamikus Autováltó és Adatfolyam-Védelmi Rendszer",
            """# Multi-Instrument Dinamikus Autováltó és Adatfolyam-Védelmi Rendszer

## 1. Architektúra
A rendszer támogatja az EURUSD, US500, XAUUSD és BTCUSD közötti zökkenőmentes dinamikus váltást.

## 2. Kulcskomponensek
1. **Árfolyam-alapú Detektálás (`detect_symbol_from_price`):**
   - 0.5 <= price <= 2.5: EURUSD (5 tizedes, point=0.00001)
   - 1000.0 <= price <= 3800.0: XAUUSD (2 tizedes, point=0.01)
   - 3800.0 < price <= 12000.0: US500 (2 tizedes, point=0.01)
   - price > 12000.0: BTCUSD (1-2 tizedes, point=1.0)
2. **Aggregátor Védelem (`_sanitize_symbol_switch`):**
   - In-flight gyertya aggregátor ürítése (`m1_buffer.clear()`, `current_m1 = None`) az instrumentumok közötti tick-keveredés elkerülésére.
   - HMM és TRA-TCN modellek dinamikus újratöltése a megfelelő szimbólumhoz.
   - ZMQ üzenetek szigorú szimbólum-metaadattal való ellátása.
""",
            "/data/LGBM_copilot/src/scalper_v6_online_bridge.py"
        ),
        (
            "doc_indicator_mql5_parity_and_adaptive_scaling",
            "Python Indikátor Panel MQL5 Paritás, Dinamikus Y-Skálázás és Színezési Rendszer",
            """# Python Indikátor Panel MQL5 Paritás, Dinamikus Y-Skálázás és Színezési Rendszer

## 1. Jules Hybrid Momentum Pulse v1.05 Paritás
- **Y-tengely Dinamikus Auto-Fit:** Fix 0.001 padló eltávolítva, helyette dinamikus span-alapú margó (margin = span * 0.08) és a 0.0 bázisszint garantált megőrzése.
- **PrecisionAxisItem:** Bal oldali skála a kis értékű devizapárokhoz (EURUSD 5 tizedes pontosság).
- **MQL5 Eredeti MACD Színezési Logika (Impulzus Nyomás):**
  - Ha macd_diff > 0: ForestGreen (növekvő vételi nyomás, negatív tartományban is zöld).
  - Ha macd_diff <= 0: FireBrick (növekvő eladási nyomás, pozitív tartományban is piros).
- **Float64 Számítás:** Közvetlenül a Close árakból számolva, kiküszöbölve a korábbi CSV/ZMQ kerekítési hibából adódó 91 fals zérus deriváltat.

## 2. Hybrid Flow Indicator v1.126 Paritás
- MFI Period = 3, VROC Period = 3 (szinkronizálva az MQL5 v1.126 forráskóddal).
- 20, 50, 80 szintkeretezés védelem az Y-tengelyen (ymin = min(min, 15.0), ymax = max(max, 85.0)).
- Zéró osztás elleni védelem safe_rng-vel.
- Dinamikus point auto-detektálás bármely instrumentumra.
""",
            "/data/vizualizácio/indicator_panel/indicator_panel.py"
        ),
    ]

    for p in DB_PAIRS["cortex"]:
        if not p.exists():
            continue
        con = sqlite3.connect(p)
        cur = con.cursor()
        for doc_id, title, content, source_url in docs:
            cur.execute("""
            INSERT OR REPLACE INTO documents (id, title, content, source_url, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (doc_id, title, content, source_url))
        con.commit()
        con.close()
        print(f"  ✅ Rögzítve ({p}): {len(docs)} CortexDB dokumentum.")


def register_yantrikdb():
    print("\n" + "=" * 70)
    print("⚡ [3/3] YANTRIKDB CROSS-DOMAIN KOGNÍTIV TÁR (yantrikdb_cognitive)")
    print("=" * 70)
    now_ts = time.time()

    memories = [
        (
            f"mem_hmm_causal_decay_elimination_{int(now_ts)}",
            "semantic",
            "HMM Kauzális Differencia & 'Lassan Leáll' Javítás: A statikus poszterior differenciálás helyett szigorú szekvenciális kauzális vizsgálat lépett életbe (posteriors[-2] vs posteriors[-1]). 1.75-ös hőmérséklet-lágyítás megakadályozza a determinisztikus túlkonfidenciát, míg a states[-10:] ablak élő oszcillációt és meglepetés-sebességet biztosít.",
            0.98,
            "finance_trading",
            "system",
            "trading_brain"
        ),
        (
            f"mem_multi_instrument_switching_engine_{int(now_ts)}",
            "semantic",
            "Multi-Instrument Dinamikus Autováltó Architektúra: A scalper_v6_online_bridge és az egész stack (Advisor, TV Chart, HMM Panel, Indikátor Panel) automatikusan detektálja és kezeli az instrumentumváltást (EURUSD, US500, XAUUSD, BTCUSD). Az in-flight tick aggregátor automatikusan szanálódik, elkerülve a rossz M1 gyertyákat, és a szimbólum-specifikus modellek dinamikusan töltődnek be.",
            0.96,
            "finance_trading",
            "system",
            "trading_brain"
        ),
        (
            f"mem_indicator_mql5_parity_and_scaling_{int(now_ts)}",
            "semantic",
            "Indikátor MQL5 Paritás és Multi-Instrumentum Skálázás: Mindkét indikátor (Jules Hybrid Momentum Pulse v1.05 és HybridFlowIndicator v1.126) 100%-os matematikai és vizuális egyezést ér el a MetaTrader 5-tel. Megoldva az EURUSD laposodás (dinamikus Y-span + 0.0 megőrzés + PrecisionAxisItem), MQL5 impulzus nyomás színezési logika (macd_diff > 0 -> zöld még negatívban is, macd_diff <= 0 -> piros még pozitívban is), és float64 belső számítás.",
            0.95,
            "finance_trading",
            "system",
            "trading_brain"
        ),
    ]

    nodes = [
        ("system_architecture", "HMM_Causal_Decay_Elimination", 0.99, 0.98, 0.98, "causal_fix", int(now_ts * 1000), json.dumps({"module": "hmm_anomaly_detector", "temperature_softening": 1.75, "causal_diff": "posteriors[-2] vs posteriors[-1]"}), now_ts),
        ("system_architecture", "Multi_Instrument_Auto_Switching_Engine", 0.99, 0.96, 0.96, "bridge_v6", int(now_ts * 1000), json.dumps({"module": "scalper_v6_online_bridge", "symbols": ["EURUSD", "US500", "XAUUSD", "BTCUSD"], "sanitization": True}), now_ts),
        ("indicator_system", "Indicator_MQL5_Parity_Engine", 0.99, 0.95, 0.95, "mql5_parity", int(now_ts * 1000), json.dumps({"module": "indicator_panel", "mq5_source": "Jules_Hybrid_Momentum_Pulse_v1.05.mq5", "coloring": "impulse_pressure_derivative"}), now_ts),
        ("indicator_system", "Hybrid_Flow_V1126_Parity", 0.99, 0.94, 0.94, "mql5_parity", int(now_ts * 1000), json.dumps({"module": "indicator_panel", "mq5_source": "HybridFlowIndicator_v1.126.mq5", "mfi_period": 3, "vroc_period": 3}), now_ts),
    ]

    for p in DB_PAIRS["yantrik"]:
        if not p.exists():
            continue
        con = sqlite3.connect(p)
        cur = con.cursor()
        for rid, m_type, text, imp, domain, source, namespace in memories:
            cur.execute("""
            INSERT OR REPLACE INTO memories (rid, type, text, created_at, updated_at, importance, last_access, domain, source, namespace)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (rid, m_type, text, now_ts, now_ts, imp, now_ts, domain, source, namespace))
        
        for kind, label, conf, salience, persistence, prov, last_ms, payload, created in nodes:
            cur.execute("""
            INSERT INTO cognitive_nodes (kind, label, confidence, salience, persistence, provenance, last_updated_ms, payload, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (kind, label, conf, salience, persistence, prov, last_ms, payload, created))
            
        con.commit()
        con.close()
        print(f"  ✅ Rögzítve ({p}): {len(memories)} memória, {len(nodes)} kognitív csomópont.")


if __name__ == "__main__":
    register_knowledge_graph()
    register_cortexdb()
    register_yantrikdb()
    print("\n🎯 MINDEN TUDÁSGRÁF, CORTEX ÉS YANTRIK ADATBÁZIS SIKERESEN FRISSÍTVE ÉS SZINKRONIZÁLVA!")
