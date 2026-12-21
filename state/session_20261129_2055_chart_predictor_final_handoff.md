# Session Handoff — 2026-11-29 20:55 (`Csartelemző ICT + RAG + CausalConv1d+Attention + 30m BTC` Lezárás)

## 1. TV Chart Csartelemző & ICT Bővítés (`/data/LGBM_copilot/src/htf_advisor/`)
- **[smc_engine.py](file:///data/LGBM_copilot/src/htf_advisor/smc_engine.py) & [chart_overlay_layer.py](file:///data/LGBM_copilot/src/htf_advisor/chart_overlay_layer.py):**
  - Beépítve az `/data/tech_chart_elemzo/ict-knowledge-library`-ból: **OB Mean Threshold (`MT`, gyertyatest 50%)**, **Rejection Block (`RB`, gyertyatest széle)**, **Volume Imbalance (`VI`)**, **Balanced Price Range (`BPR`)**, **5 ICT Macro időablak**, **3 Silver Bullet ablak**, **True Day Open (`00:00 NY`)**, **ICT `2022 MODEL`**.
  - Alapértelmezett `lookback_mode = "30m"` beállítva a `chart_overlay_layer.py`-ban.

## 2. `tech_chart` RAG Tudástár (`/data/tech_chart_elemzo/`)
- Új repók klónozva: `xaubot-ai`, `NexusTradingForexBot`, `CNN-for-Stock-Market-Prediction-PyTorch`, `sp500-prediction-sentiment-xgboost`.
- **[tech_chart_rag.db](file:///data/tech_chart_elemzo/tech_chart_rag.db):** `33,574` GPU-vektorizált chunk (`152 MB`, `12` repó), élőben bekötve a `/data/mcp_server/server.py` (`db='tech_chart'`) alá.

## 3. Scalper Advisor Panel (`advisor_window.py`, PID `3855545`)
- **3 oszlopos elrendezés (`HMM | TRA-TCN | Csartelemző Prediktor`):** Azonos `1m, 2m, 3m, 5m, 10m` vízszintes `DualBarRow` bárok + `TRA-TCN` összhang kártya + `setWordWrap(True)` stabilizálás.

## 4. Csartelemző Prediktor (`BTCUSD`, `XAUUSD`, `US500`, `EURUSD` + Univerzális Fallback)
- **[chart_predictor_features.py](file:///data/LGBM_copilot/src/chart_predictor_features.py):** `66` kauzális, skálafüggetlen (ATR/bps) feature (`H1` MTF `shift(1)`-gyel) + Triple Barrier (`TP=1.1 ATR`, `SL=1.0 ATR`, `H=12`).
- **[train_chart_predictor.py](file:///data/LGBM_copilot/src/train_chart_predictor.py) & [chart_predictor_mtf.py](file:///data/LGBM_copilot/src/chart_predictor_mtf.py):** `CausalChartSeqNet` (`CausalConv1d + PosEnc + MultiHeadAttention`, `32` bár) + `LightGBM` + `Temperature Scaling` + univerzális Forex/Index/Fém/Kriptó fallback.
- **Mért OOS (`66` feature, `H=12`):** `BTCUSD 3m` **`PF=1.55`** (`WR=63.6%`, `Veto=80%`, `w_NN=0.50`), `XAUUSD 10m` **`PF=2.48`** (`WR=72.7%`, `w_NN=0.50`).
- **Külön `BTCUSD 30m`-es mikro modell (`48` feature, `60m/240m/TDO/H1` nélkül):** Előállítva és élőben elindítva (`advisor_window.py --symbol BTCUSD`); az előző `66` feature-ös `BTCUSD` modellek elmentve a [backup_btc_66feat](file:///data/LGBM_copilot/models/chart_predictor/backup_btc_66feat/) mappában.

## 5. Következő Session (Hétfő) Teendői
1. **`XAUUSD`, `EURUSD`, `US500` élő tesztelése** a hétfői aktív piacon (Killzone-ban), beleértve a `30m`-es vs `66` feature-ös módszer összevetését (különös tekintettel az `EURUSD` `SHAP+Optuna` `PF=4.82–6.14` visszaállítására/összehasonlítására).
2. **További kutatás a `tech_chart` RAG-ban:** `NexusTradingForexBot` (`candle_intelligence`, `wave_gate`, `sample_weights`), `xaubot-ai` (`smc_polars`, `dynamic_confidence`) és `CNN-for-Stock-Market-Prediction-PyTorch` (`cnn4matrix`) mélyebb átemelése, majd ha manuálisan beválik, bekötés a **Copilotba** (`AvellanedaBaitEngine` / `train_nn_rl_gpu.py`).
