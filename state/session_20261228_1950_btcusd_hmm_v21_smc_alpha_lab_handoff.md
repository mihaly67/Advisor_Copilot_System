# Session Handoff — `2026-12-28` (`HMM v2.1` Radar + `SMC`/`TRA-TCN` Fix + `alpha_lab` Stages 1–3)

## 1. Hol tartunk? (Egy mondatban)
A félrevezető régi `HMM v1`, a hibás `SMC` és a dupla-szavazásos `TRA-TCN` mind tisztázva/javítva lettek, majd egy **4,8 éves (`2022–2026`), csalásmentes kutatás (`alpha_lab`)** megtalálta az első **mind a `4` vak évben nyereséges `15–20` perces gerilla skalp receptet** (`5m × Donchian_Fade + HMM v2.1 + L2_LogReg + max. 1 védett rásegítés`).

**Következő indítandó lépés új sessionben:**  
Olvasd el a ticketeket: [btc_v9_guerrilla_5m_tickets.md](file:///data/LGBM_copilot/state/btc_v9_guerrilla_5m_tickets.md), és kezdd a **`TICKET-01`**-gyel (`v9_guerrilla_5m_bundle` + valós `LIVE_L2` spread/csúszás paritás + `T6` költség- és `USD` MaxDD stresszteszt).

---

## 2. Mai sessionben elvégzett módosítások (élő DB / régi modellek ÉRINTETLENEK)

### A) Élő / UI kód (minimális, kapcsolható, tesztelt javítások)
- `/data/LGBM_copilot/src/hmm_anomaly_detector.py` — `BTCUSD`-re alapból `HMM v2.1` (`V21_60s_K3`, `calm/active/shock`), azonnali rollback: `HMM_V21_ENABLED=0`.
- `/data/LGBM_copilot/src/hmm_viz_widgets.py` — `K`-független widgetek (`configure_states()` + `sync_state_config()`, működik `K=3` és `K=6` alatt).
- `/data/LGBM_copilot/src/hmm_viz_panel.py` — dinamikus `K` szinkron indításkor és ZMQ üzeneteknél.
- `/data/LGBM_copilot/src/htf_advisor/smc_engine.py` — `7` Unix epoch `pd.to_datetime` fix (`_to_datetime_series`/`_to_datetime_scalar`), `swept_index` mind a `3` `sweeps.append` ágban + `sweep_dir`, `local_bias` szétválasztva a `chart_direction`-től, `width_atr` metaadat OB/FVG-n.
- `/data/LGBM_copilot/src/htf_advisor/state_predictor.py` — `> 6·ATR` mega-dobozok kizárása, biztonságos `swept_index >= 0` ellenőrzés.
- `/data/LGBM_copilot/src/advisor/tra_tcn_mtf.py` — dupla-szavazás bug megszüntetve (`bull+bear+hold==5`), `TRA_STREAK_GUARD` alapból `0` (OFF), új `TRA_TCN_DISABLED=1` kill-switch.

### B) Új kutatási és diagnosztikai modulok (`/data/LGBM_copilot/src/btc_v8_rl/`)
- `hmm_v2.py`, `audit_hmm_v2.py`, `diagnose_v2_feasibility.py`
- `benchmark_234d_m1.py` (`234` napos M1: `SMC` direkt + vektorizált audit, `Legacy TRA-TCN`, `CleanCausalTCN`, `LGBM`, `LogReg`)
- `alpha_lab/__init__.py`
- `alpha_lab/stage1_timeframe_physics.py` (`2022–2026` összes idősík fizika + `7` alapstratégia)
- `alpha_lab/stage2_metalabel_models.py` (`AFML` FFD + `HMM v2.1` + `3d` purge/embargo + `LightGBM / CatBoost / L2_LogReg / GRU / PatchTST-Lite`)
- `alpha_lab/stage3_guerrilla_scalp_audit.py` (`2.5M` `1m` belső gyertyás gerilla skalp, szigorú `ask/bid` `LIMIT` crossing, `SL` mindig `TP` előtt, `Loot-Lock`, `CappedSupport`, `$7/$10/$15/$20` stressz)

### C) Új automatizált tesztek (`100% PASS`)
- `tests/test_hmm_v2.py` (`8/8 PASS`)
- `tests/test_v2_feasibility.py` (`4/4 PASS`)
- `tests/test_radar_hmm_v21_integration.py` (`3/3 PASS`, `QT_QPA_PLATFORM=offscreen`)
- `tests/test_smc_and_tra_fixes.py` (`3/3 PASS`)
- `tests/test_alpha_lab.py` (`5/5 PASS`)
- `tests/test_stage3_guerrilla.py` (`4/4 PASS`)
- Régi `CARD-02..05` regresszió (`24/24 PASS`)

### D) Mentett JSON riportok & modellek
- `/data/LGBM_copilot/models/v8_rl/hmm_v2/hmm_v21_V21_60s_K3.pkl`
- `/data/LGBM_copilot/models/v8_rl/hmm_v2/audit_report_v21.json`
- `/data/LGBM_copilot/models/v8_rl/hmm_v2/v2_feasibility_report.json`
- `/data/LGBM_copilot/models/v8_rl/hmm_v2/legacy_tratcn_1000_cache.json`
- `/data/LGBM_copilot/models/v8_rl/hmm_v2/benchmark_234d_report.json`
- `/data/LGBM_copilot/models/v8_rl/alpha_lab/stage1_timeframe_report.json`
- `/data/LGBM_copilot/models/v8_rl/alpha_lab/stage2_metalabel_report.json`
- `/data/LGBM_copilot/models/v8_rl/alpha_lab/stage3_guerrilla_report.json`

### E) Érintetlenül hagyott örökölt fájlok
- `/data/LGBM_copilot/lab/commander_lab.db` (`2026-12-28 15:29`) — `V7B_GUERRILLA_ZERO_OB`: `+$72.68` kombinált (`DEV +$46.67`, `HO +$26.01`).
- `/data/LGBM_copilot/models/BTCUSD_hmm_v1.pkl` (`nov 22`) és symlinkje `/data/LGBM_copilot/models/hmm/BTCUSD_hmm_v1.pkl`.
- `/data/LGBM_copilot/models/tra_tcn_rag_*_BTCUSD.pt` (`nov 22`).

---

## 3. Főbb mért számok (gyors puskának)
- **`HMM v2.1` (`V21_60s_K3`):** `4/5 PASS` (G1–G4 PASS, `max_abs_diff=0.0`, `0.096 ms/step`, `234d↔Dec` `p_shock r=0.9451`).
- **Stage 1 (`2022–2026`):** `1m` (`SNR 2.99×`), `3m` (`5.32×`), `DollarBars` (`4.49×`) → **0/7 nyertes**; `5m` (`6.91×`, `AC1=-0.0241`) → `Donchian_Fade`; `4h` (`47.25×`) → `CUSUM_Momentum` *(nem skalp, félretéve)*.
- **Stage 2 (`5m × Donchian_Fade`, 4 vak év):** `TakeAll -$95.69` → `HMMGate +$268.42` → **`L2_LogReg +$320.25 (4/4 év, DD 15.91%, Sh +0.81)`** (megverte a `LightGBM`, `CatBoost`, `GRU`, `PatchTST-Lite` modelleket!).
- **Stage 3 (`1m` belső gyertyás gerilla skalp, 4 vak év):**
  - `T2_Market_20m_HMM_LR`: `9,208` tr, `16.4m` hold, `PF=1.057`, `+$424.21` (`DD=21.62%`, `3/4` év)
  - `T3_Crecy_Lim025_20m`: `-$111.20` (`PF=0.958`) | `T4_Crecy_Lim050_20m`: `-$212.93` (`PF=0.919`) — **kontraszelekció!**
  - `T5_LootLock_15m`: `9,585` tr, `12.2m` hold, `PF=1.055`, `WR=56.5%`, `+$312.81` (`DD=16.12%`, `3/4` év)
  - **`T6_CappedSupport_20m`**: `9,208` tr, `16.4m` hold, `PF=1.086`, `WR=55.5%`, **`+$674.14` (`DD=17.68%`, `4/4` év!)**
  - **Költség-stressz (`2024–2026`, `5m` `MARKET`):** `$7: +$493.61` · `$10: +$308.69` · `$15: +$0.49` · `$20: -$307.71`.

---

## 4. Kommunikációs preferencia a userhez
- **Röviden, konyhanyelven, szakzsargon és számtenger nélkül**, különösen ha fáradt — a részletes számokat csak akkor, ha kifejezetten kéri.
- Minden Python futtatás kötelező előtagja:
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 /home/Jules/jules_venv/bin/python3`
