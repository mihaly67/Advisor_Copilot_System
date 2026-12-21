#!/usr/bin/env python3
"""
Register HMM & Scalper Architecture Blueprint in Knowledge Graph (Yantrik / MegaMemory)
Frissíti a tudásgráf adatbázisokat a teljes ökoszisztéma bekötési és architektúra szabványával:
HMM, Bridge, Advisor, HMM Viz Panel, EURUSD Audit, TRA-TCN, Indikátor Panel, TV Chart, Scalper Station Pro.
"""

import os
import sys

# Add tools to sys.path
sys.path.append("/data/LGBM_copilot/tools")
from knowledge_graph_tools import ConceptNode, KnowledgeGraphDB, NodeKind, RelationType

DB_PATHS = [
    "/data/LGBM_copilot/data/knowledge_graph.db",
    "/data/mcp_server/data/knowledge_graph.db",
]


def register_in_db(db_path: str):
    if not os.path.exists(os.path.dirname(db_path)):
        print(f"Skipping {db_path} (directory does not exist)")
        return

    print(f"\n[KG] Registering in: {db_path}...")
    kg = KnowledgeGraphDB(db_path=db_path)

    # 1. Koncepciók definiálása
    concepts = [
        ConceptNode(
            id="hmm_architecture_master",
            name="HMM Causal Architecture Master",
            kind=NodeKind.MODULE,
            summary="A HMM kauzális rezsim- és anomália-detektáló rendszer végleges gyártásérett architektúrája. Összeköti a Bridge-et, az Advisort és a HMM Rich Viz Panelt a ZMQ 5557 buszon keresztül.",
            why="Garantálja a piaci rezsimek, manipulációs csapdák és Bayesian surprise ugrások stabil, zökkenőmentes detektálását.",
            file_refs=[
                "/data/LGBM_copilot/state/HMM_ADVISOR_VIZ_INTEGRATION_ARCHITECTURE_BLUEPRINT.md",
                "/data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md",
            ],
            importance=1.0,
            domain="architecture/hmm",
        ),
        ConceptNode(
            id="bridge_dataflow_engine",
            name="Bridge Online Dataflow & Aggregator Engine",
            kind=NodeKind.MODULE,
            summary="TCP 5556 (MT5) bemenetet fogadó, M1BarAggregator és DollarBarAggregator kettős aggregációt végző Bridge motor. Függetlenített HMM hívással és másodpercenkénti 1s szívveréssel (heartbeat).",
            why="Kiküszöböli a dollár-bár fojtást és a piaci csendek miatti lecsatlakozást.",
            file_refs=["/data/LGBM_copilot/src/scalper_v6_online_bridge.py"],
            importance=0.95,
            domain="architecture/bridge",
        ),
        ConceptNode(
            id="hmm_anomaly_detector_core",
            name="Rabiner Causal HMM Anomaly Detector",
            kind=NodeKind.MODULE,
            summary="6-állapotú GaussianHMM anomália detektor. Számolja a Bayesian surprise (S), KL divergencia, Shannon entrópia, dq/dt folyamat-sebesség és manipulációs csapda metrikákat.",
            why="Tiszta, kauzális statisztikai szűrő az intézményi stop-vadászatok és rezsimváltások ellen.",
            file_refs=["/data/LGBM_copilot/src/hmm_anomaly_detector.py"],
            importance=0.95,
            domain="architecture/hmm",
        ),
        ConceptNode(
            id="advisor_hmm_wiring",
            name="Scalper Advisor HMM Wiring & Veto Integration",
            kind=NodeKind.FEATURE,
            summary="A Scalper Advisor bal oldali HMM oszlopa. Tickenkénti gyors HMM frissítés (0ms) és 1Hz aszinkron kiértékelés. Manipulációs csapda (AltProb>=30%), Megtört rezsim és Bayesian Surprise vétók.",
            why="Közvetlenül védi a tőkét az anomáliás, csapdázott piaci fázisokban a vétó rétegen és hangriasztáson keresztül.",
            file_refs=[
                "/data/LGBM_copilot/src/advisor_window.py",
                "/data/LGBM_copilot/src/advisor/engine.py",
            ],
            importance=0.90,
            domain="architecture/advisor",
        ),
        ConceptNode(
            id="hmm_viz_panel_wiring",
            name="HMM Rich Viz Panel 5-Tab Wiring",
            kind=NodeKind.FEATURE,
            summary="Önálló 5-füles HMM diagnosztikai ablak (Posterior Kör, Timeline, Ent/KL/S, Sankey, Paraméterek). Szigorú should_append és coalescing vezérléssel a rolling puffer laposodás ellen.",
            why="Mély vizuális betekintést nyújt a piac rejtett állapotába és a valószínűségi trajektóriákba mikrolag és memóriafelfúvódás nélkül.",
            file_refs=[
                "/data/LGBM_copilot/src/hmm_viz_panel.py",
                "/data/LGBM_copilot/src/hmm_viz_widgets.py",
            ],
            importance=0.90,
            domain="architecture/viz_panel",
        ),
        ConceptNode(
            id="zmq_pubsub_protocol_v6",
            name="ZMQ PUB/SUB 5557 HUD Protocol",
            kind=NodeKind.CONFIG,
            summary="35 HMM metrikát és tick/számla adatokat tartalmazó szálbiztos JSON állapotcsomag a TCP 5557 porton. Tartalmazza a hmm_seq monoton növekvő azonosítót és az is_heartbeat jelzőt.",
            why="Garantálja a modulok közötti aszinkron, laza csatolású, villámgyors kommunikációt.",
            file_refs=[
                "/data/LGBM_copilot/state/HMM_ADVISOR_VIZ_INTEGRATION_ARCHITECTURE_BLUEPRINT.md"
            ],
            importance=0.90,
            domain="architecture/protocol",
        ),
        ConceptNode(
            id="eurusd_training_adaptation",
            name="EURUSD Multi-Timeframe Training & Adaptation",
            kind=NodeKind.PATTERN,
            summary="EURUSD audit: 60k minta, 6-állapotú HMM v1 (ret_1, atr_pct, rv_10, rsi_14, mom_persist_15, poc_dist). Optuna validált TRA-TCN Profit Factorok: 1m (2.44x), 2m (3.70x), 3m (3.09x), 5m (3.39x), 10m (3.64x). Árlépték: 5 tizedes, dollar_thr=7.0.",
            why="A portfólió legmagasabb Profit Factorú instrumentuma; kiemelkedő stabilitás és likviditási előnyök.",
            file_refs=[
                "/data/LGBM_copilot/models/hmm/EURUSD_hmm_v1.pkl",
                "/data/LGBM_copilot/src/instrument_config.py",
                "/data/LGBM_copilot/state/HMM_ADVISOR_VIZ_INTEGRATION_ARCHITECTURE_BLUEPRINT.md",
            ],
            importance=0.95,
            domain="instrument/eurusd",
        ),
        ConceptNode(
            id="tra_tcn_mtf_ensemble",
            name="Hierarchical MTF TRA-TCN Neural Ensemble",
            kind=NodeKind.MODULE,
            summary="5 idősíkos (1m, 2m, 3m, 5m, 10m) TRA-TCN mélytanulási modell. Bemenetek: FVG, Garman-Klass, Multi-Lag Momentum, Orderflow Delta. 4-Head Router Softmax dinamikus súlyozással és 5M+3M Arany Szinergiával.",
            why="Megbízható, kauzális irányultsági valószínűségeket ad minden idősíkon és fuzionálja a mikro-makro struktúrát.",
            file_refs=[
                "/data/LGBM_copilot/src/advisor/tra_tcn_mtf.py",
                "/data/LGBM_copilot/state/HMM_ADVISOR_VIZ_INTEGRATION_ARCHITECTURE_BLUEPRINT.md",
            ],
            importance=0.95,
            domain="architecture/tra_tcn",
        ),
        ConceptNode(
            id="python_indicator_panel",
            name="Python Indicator Panel Standalone",
            kind=NodeKind.MODULE,
            summary="Önálló PyQt5/PyQtGraph indikátor ablak. Pulse (spread és mikro-volatilitás), Flow (CVD és Delta fluxus), Momentum (adaptív RSI/ROC) és Dinamikus S/R szintek.",
            why="Valós idejű technikai támaszt nyújt a scalper számára 25 FPS zökkenőmentes rendereléssel.",
            file_refs=["/data/LGBM_copilot/src/indicator_panel.py"],
            importance=0.85,
            domain="architecture/indicator",
        ),
        ConceptNode(
            id="tv_chart_standalone",
            name="TradingView Standalone Lightweight Chart",
            kind=NodeKind.MODULE,
            summary="TradingView Lightweight Charts v4.1 QWebEngine-ben beágyazva. 0.25s throttling védelem a processzorfagyás ellen, valós idejű M1 gyertya tick-szinkronizáció.",
            why="Tiszta, professzionális chart-vizualizáció azonnali interaktivitással.",
            file_refs=["/data/LGBM_copilot/src/tv_chart_standalone.py"],
            importance=0.85,
            domain="architecture/tv_chart",
        ),
        ConceptNode(
            id="scalper_station_pro",
            name="Scalper Station Pro Master Control Center",
            kind=NodeKind.MODULE,
            summary="A teljes kereskedőállomás vezérlőközpontja. Asztali parancsikon (/home/Jules/Asztal/Scalper_Station.desktop), scalper_station.sh wrapper, scalper_station_launcher.py GUI. 9 szerviz felügyelete, Nuke tisztítás, instrumentum választó, naptár és hibanaplók.",
            why="Egyetlen kattintással indítja, monitorozza és regenerálja a teljes kereskedési ökoszisztémát.",
            file_refs=[
                "/home/Jules/Asztal/Scalper_Station.desktop",
                "/data/LGBM_copilot/scalper_station.sh",
                "/data/LGBM_copilot/src/scalper_station_launcher.py",
            ],
            importance=0.95,
            domain="architecture/control_center",
        ),
        ConceptNode(
            id="python_trading_panel",
            name="Merkava Control Panel & Execution Engine",
            kind=NodeKind.MODULE,
            summary="KDE Plasma 6 Breeze Dark stílusú Merkava kontroll és végrehajtó panel (control_panel.py, positions_window.py, live_data.py). 4-szintű Auto-Instrumentum érzékelés (ENV, ZMQ HUD, MT5 history_init.csv close_p vizsgálat). Automatikus instrumentum-igazítású Bracket és Grid skálázás (US500 0.10 lot/100pts, EURUSD 5 dec pipetta/20pts, BTCUSD 4000pts, XAUUSD 100pts). Kétoldali aszinkron OCO (One-Cancels-the-Other) Bracket belépés (BUY/SELL STOP+LIMIT pár) azonnali ellenoldali törléssel az MQL5 Merkava EA-ban. ZMQ SUB 5557 adatfogadás és ZMQ PUSH 5558 parancsküldés (FIRE BUY/SELL/BOTH, CEASE FIRE, CLOSE LOSSES/PROFIT, SET_PARAMS, SET_VSLTP virtuális SL/TP).",
            why="Közvetlen megbízásvégrehajtó, auto-adaptív bracket menedzser és kockázatkezelő felület zéró MT5 GUI késleltetéssel és bróker-szintű OCO védelemmel.",
            file_refs=[
                "/data/LGBM_copilot/src/trading_panel/main.py",
                "/data/LGBM_copilot/src/trading_panel/control_panel.py",
                "/data/LGBM_copilot/src/trading_panel/positions_window.py",
                "/data/LGBM_copilot/src/trading_panel/live_data.py",
                "/data/LGBM_copilot/src/trading_panel/dummy_data.py",
                "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/Merkava_Behavioral_Profiler_v3.0_Online.mq5",
            ],
            importance=0.98,
            domain="architecture/trading_panel",
        ),
        ConceptNode(
            id="python_trading_panel",
            name="Merkava Control Panel & Execution Engine",
            kind=NodeKind.MODULE,
            summary="KDE Plasma 6 Breeze Dark stílusú Merkava kontroll és végrehajtó panel (control_panel.py, positions_window.py, live_data.py). 4-szintű Auto-Instrumentum érzékelés (ENV, ZMQ HUD, MT5 history_init.csv close_p vizsgálat). Automatikus instrumentum-igazítású Bracket és Grid skálázás (US500 0.10 lot/100pts, EURUSD 5 dec pipetta/20pts, BTCUSD 4000pts, XAUUSD 100pts). Kétoldali aszinkron OCO (One-Cancels-the-Other) Bracket belépés (BUY/SELL STOP+LIMIT pár) azonnali ellenoldali törléssel az MQL5 Merkava EA-ban. ZMQ SUB 5557 adatfogadás és ZMQ PUSH 5558 parancsküldés (FIRE BUY/SELL/BOTH, CEASE FIRE, CLOSE LOSSES/PROFIT, SET_PARAMS, SET_VSLTP virtuális SL/TP).",
            why="Közvetlen megbízásvégrehajtó, auto-adaptív bracket menedzser és kockázatkezelő felület zéró MT5 GUI késleltetéssel és bróker-szintű OCO védelemmel.",
            file_refs=[
                "/data/LGBM_copilot/src/trading_panel/main.py",
                "/data/LGBM_copilot/src/trading_panel/control_panel.py",
                "/data/LGBM_copilot/src/trading_panel/positions_window.py",
                "/data/LGBM_copilot/src/trading_panel/live_data.py",
                "/data/LGBM_copilot/src/trading_panel/dummy_data.py",
                "/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/Merkava_Behavioral_Profiler_v3.0_Online.mq5",
            ],
            importance=0.98,
            domain="architecture/trading_panel",
        ),
        ConceptNode(
            id="anti_pattern_dollar_bar_hmm_coupling",
            name="Anti-Pattern: Dollar Bar HMM Coupling (REMOVED)",
            kind=NodeKind.PATTERN,
            summary="HIBÁS MINTA (KIDOBVA): A HMM predikció függővé tétele a dollár bár feature motortól. Ha nincs betöltve LGBM v6 modell vagy kevés a dollár bár, a HMM leállt.",
            why="Szigorúan tiltott mintázat — a HMM-nek mindig függetlenül, valós M1 gyertyákon kell futnia.",
            file_refs=["/data/LGBM_copilot/src/scalper_v6_online_bridge.py"],
            importance=0.10,
            domain="anti_pattern",
        ),
        ConceptNode(
            id="anti_pattern_unbounded_tick_append",
            name="Anti-Pattern: Unbounded Tick Append (REMOVED)",
            kind=NodeKind.PATTERN,
            summary="HIBÁS MINTA (KIDOBVA): Minden egyes MT5 ticknél új pont hozzáadása a rolling pufferhez append_history=True-val. 20 mp alatt kinyírta a puffert és vízszintes vonallá laposította a görbéket.",
            why="Szigorúan tiltott mintázat — kizárólag should_append (új HMM állapot vagy 1s időzítő) esetén szabad appendálni.",
            file_refs=["/data/LGBM_copilot/src/hmm_viz_panel.py"],
            importance=0.10,
            domain="anti_pattern",
        ),
    ]

    for c in concepts:
        cid = kg.create_concept(c)
        print(f"  + Concept registered: {cid}")

    # 2. Kapcsolati élek (Edges)
    edges = [
        (
            "hmm_architecture_master",
            "bridge_dataflow_engine",
            RelationType.REQUIRES,
            "A Bridge hajtja a HMM adatfolyamot",
        ),
        (
            "hmm_architecture_master",
            "hmm_anomaly_detector_core",
            RelationType.REQUIRES,
            "A HMM motor végzi a számításokat",
        ),
        (
            "hmm_architecture_master",
            "advisor_hmm_wiring",
            RelationType.INFLUENCES,
            "A HMM közvetlenül hajtja az Advisor döntéseit",
        ),
        (
            "hmm_architecture_master",
            "hmm_viz_panel_wiring",
            RelationType.INFLUENCES,
            "A HMM adatok vezérlik a vizualizációt",
        ),
        (
            "bridge_dataflow_engine",
            "hmm_anomaly_detector_core",
            RelationType.DEPENDS_ON,
            "A Bridge hívja a HMM detektort 180 M1 gyertyán",
        ),
        (
            "bridge_dataflow_engine",
            "zmq_pubsub_protocol_v6",
            RelationType.PRODUCES,
            "A Bridge publikálja a ZMQ HUD csomagot",
        ),
        (
            "advisor_hmm_wiring",
            "zmq_pubsub_protocol_v6",
            RelationType.DEPENDS_ON,
            "Az Advisor a ZMQ 5557-ről táplálkozik",
        ),
        (
            "hmm_viz_panel_wiring",
            "zmq_pubsub_protocol_v6",
            RelationType.DEPENDS_ON,
            "A HMM Panel a ZMQ 5557-ről táplálkozik",
        ),
        (
            "bridge_dataflow_engine",
            "anti_pattern_dollar_bar_hmm_coupling",
            RelationType.NEVER_WITH,
            "A Bridge-ben tilos a dollár bárba ágyazott HMM",
        ),
        (
            "hmm_viz_panel_wiring",
            "anti_pattern_unbounded_tick_append",
            RelationType.NEVER_WITH,
            "A Panelben tilos a tick-szintű puffer-felülírás",
        ),
        # Új élek a kibővített architektúrához:
        (
            "scalper_station_pro",
            "bridge_dataflow_engine",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli a Bridge-et",
        ),
        (
            "scalper_station_pro",
            "advisor_hmm_wiring",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli a Scalper Advisort",
        ),
        (
            "scalper_station_pro",
            "hmm_viz_panel_wiring",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli a HMM Rich Viz Panelt",
        ),
        (
            "scalper_station_pro",
            "tv_chart_standalone",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli a TV Chartot",
        ),
        (
            "scalper_station_pro",
            "python_indicator_panel",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli az Indikátor Panelt",
        ),
        (
            "scalper_station_pro",
            "python_trading_panel",
            RelationType.REQUIRES,
            "A Scalper Station indítja és felügyeli a Kereskedelmi Panelt",
        ),
        (
            "python_trading_panel",
            "zmq_pubsub_protocol_v6",
            RelationType.DEPENDS_ON,
            "A Kereskedelmi Panel a ZMQ 5557-ről kapja a valós idejű adatokat",
        ),
        (
            "python_trading_panel",
            "bridge_dataflow_engine",
            RelationType.INFLUENCES,
            "A Kereskedelmi Panel megbízásokat küld a Bridge-nek (PUSH 5558)",
        ),
        (
            "advisor_hmm_wiring",
            "python_trading_panel",
            RelationType.INFLUENCES,
            "Az Advisor vétói és szignáljai vezérlik a kereskedési engedélyezést",
        ),
        (
            "tra_tcn_mtf_ensemble",
            "advisor_hmm_wiring",
            RelationType.USED_BY,
            "Az Advisor jobb oszlopát a TRA-TCN MTF ensemble hajtja",
        ),
        (
            "eurusd_training_adaptation",
            "tra_tcn_mtf_ensemble",
            RelationType.INFLUENCES,
            "Az EURUSD tanítás optimalizálja az 5 idősíkos TCN modelleket",
        ),
        (
            "eurusd_training_adaptation",
            "bridge_dataflow_engine",
            RelationType.INFLUENCES,
            "Az EURUSD konfiguráció (dollar_thr=7.0, last_close<20) beállítja a Bridge-et",
        ),
        (
            "python_indicator_panel",
            "zmq_pubsub_protocol_v6",
            RelationType.DEPENDS_ON,
            "Az Indikátor Panel a ZMQ 5557-ről kapja az élő adatokat",
        ),
        (
            "tv_chart_standalone",
            "zmq_pubsub_protocol_v6",
            RelationType.DEPENDS_ON,
            "A TV Chart a ZMQ 5557-ről kapja az élő M1 gyertyákat",
        ),
    ]

    for from_id, to_id, rel, desc in edges:
        kg.link(from_id, to_id, rel, description=desc, strength=1.0)
        print(f"  -> Edge linked: {from_id} --[{rel.value}]--> {to_id}")

    print(f"✅ Successfully updated Knowledge Graph at {db_path}!")


def main():
    for p in DB_PATHS:
        try:
            register_in_db(p)
        except Exception as e:
            print(f"⚠️ Error updating {p}: {e}")


if __name__ == "__main__":
    main()
