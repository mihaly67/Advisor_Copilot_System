# Session Handoff — 2026-11-29 17:37 (`Csartelemző ICT Bővítés`, `tech_chart RAG`, `CausalConv1d+Attention + LightGBM` 5-TF Prediktor, `Scalper Advisor` 3. oszlop)

## 1. TV Chart Csartelemző Bővítés (`ict-knowledge-library` alapján)
- **[smc_engine.py](file:///data/LGBM_copilot/src/htf_advisor/smc_engine.py) & [chart_overlay_layer.py](file:///data/LGBM_copilot/src/htf_advisor/chart_overlay_layer.py):**
  - **OB Mean Threshold (`MT`):** `(open + close) / 2` kizárólag gyertyatestre, pontozott vonal az OB dobozon belül.
  - **Rejection Block (`RB`):** swing-csúcs/völgy hosszú kanócnál a **test szélére** húzott `RB (Test)` vonal.
  - **Volume Imbalance (`VI`):** két szomszédos gyertya közti aktív test-test rés.
  - **Balanced Price Range (`BPR`):** egymást átfedő bika + medve FVG zóna (`⚖️ BPR`).
  - **ICT Időciklusok & 2022 Model:** 5 kanonikus NY Macro ablak (`00:50–01:10`, `02:50–03:10`, `09:50–10:10`, `13:50–14:10`, `14:50–15:10` NY), 3 Silver Bullet ablak, True Day Open (`00:00 NY`), valamint `🎯 2022 MODEL` (Sweep + MSS + FVG) jelvény a chart Legend HUD-on.

## 2. `tech_chart` RAG Tudástár Bővítés (`/data/tech_chart_elemzo`)
- **4 új GitHub repó klónozva & indexelve:** `xaubot-ai`, `NexusTradingForexBot`, `CNN-for-Stock-Market-Prediction-PyTorch`, `sp500-prediction-sentiment-xgboost`.
- **[tech_chart_rag.db](file:///data/tech_chart_elemzo/tech_chart_rag.db):** `33,574` GPU-vektorizált chunk (`152 MB`, `12` repó), bekötve a `/data/mcp_server/server.py` (`db='tech_chart'`) alá.

## 3. Scalper Advisor Panel 3. Oszlop (`advisor_window.py`)
- **[advisor_window.py](file:///data/LGBM_copilot/src/advisor_window.py) & [engine.py](file:///data/LGBM_copilot/src/advisor/engine.py):** 3 egyenlő oszlopos elrendezés (`HMM | TRA-TCN | Csartelemző Prediktor`), `1m, 2m, 3m, 5m, 10m` vízszintes `DualBarRow` bárok, `setWordWrap(True)` stabilizálás.

## 4. Csartelemző MTF Prediktor v2 (`CausalConv1d+Attention` + `LightGBM` + `Temperature Scaling`)
- **[chart_predictor_features.py](file:///data/LGBM_copilot/src/chart_predictor_features.py):** `66` 100%-osan kauzális, skálafüggetlen (ATR/bps) feature (`H1` MTF SMC/trend kontextussal `shift(1)`-gyel) + Skalp Triple Barrier (`TP = 1.1 ATR`, `SL = 1.0 ATR`, `H = 12` bár).
- **[train_chart_predictor.py](file:///data/LGBM_copilot/src/train_chart_predictor.py) & [train_mtf_chart_predictor.py](file:///data/LGBM_copilot/src/train_mtf_chart_predictor.py):**
  - `CausalChartSeqNet`: `CausalConv1d (d=1, d=2)` + `SinusoidalPositionalEncoding` + `MultiheadAttention` (`32` báros szekvencia-ablak GPU-n).
  - `fit_temperature` / `apply_temperature`: validációs NLL-alapú valószínűség-kalibráció mindkét modellre.
- **[chart_predictor_mtf.py](file:///data/LGBM_copilot/src/chart_predictor_mtf.py):** `CausalChartSeqNet` + `LightGBM` szekvencia-inferencia + **univerzális eszközosztály-fallback** bármely major Forex párra (`→ EURUSD`), Indexre (`→ US500`), Fémre (`→ XAUUSD`), Kriptóra (`→ BTCUSD`).

## 5. Következő Lépés
- A `train_mtf_chart_predictor.py --symbol ALL` (`task-507`) lefutása után ellenőrizni az új `CausalConv1d+Attention + LightGBM` OOS eredményeket ([mtf_all_symbols_summary.json](file:///data/LGBM_copilot/models/chart_predictor/mtf_all_symbols_summary.json)), újraindítani az `advisor_window.py`-t, majd manuális validáció után bekötni a Copilotba (`AvellanedaBaitEngine` / `train_nn_rl_gpu.py`).
