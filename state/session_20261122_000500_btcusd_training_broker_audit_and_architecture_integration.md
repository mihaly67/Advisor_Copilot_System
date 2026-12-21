# BTCUSD 3. Generációs Teljes Optuna Modellrendszer Integráció

**Dátum:** 2026-11-22 05:40 CET  
**Instrumentum:** BTCUSD (Bitcoin USD)  
**Rendszer Státusz:** ✅ KÉSZ — MIND A HMM, MIND A TRA-TCN ENSEMBLE OPTUNA ÁLTAL OPTIMALIZÁLVA ÉS REGISZTRÁLVA

---

## 1. Bróker Specifikáció & Végrehajtási Mód ([BrokerInfo_BTCUSD.txt](file:///data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BrokerInfo_BTCUSD.txt))

- **Végrehajtás módja:** `MARKET (Piaci / ECN)` $\rightarrow$ Az IC Markets ECN szerverein piaci megbízásnál a nyitáskor azonnal csatolt SL/TP tiltott (`10014 INVALID_STOPS`).
- **Spread:** `600 pont = $6.00 USD` $\rightarrow$ A jelentős árfolyam-spread miatt a piaci árhoz közeli függő Stop/Limit bracket megbízások nem helyezhetők el megbízhatóan.
- **Rendszermódosítás:**
  - A [control_panel.py](file:///data/LGBM_copilot/src/trading_panel/control_panel.py) és [live_data.py](file:///data/LGBM_copilot/src/trading_panel/live_data.py) fájlokban a BTCUSD bekerült a `DIRECT MARKET` kategóriába (az EURUSD-vel azonos módon).
  - A felület gombjai automatikusan **`BUY (DIRECT)`** és **`SELL (DIRECT)`** feliratra váltanak, a Bracket távolságállítók és az OCO Trap inaktiválódnak, így közvetlen piaci pozíciófoglalás történik (`MARKET_BUY` / `MARKET_SELL`).

---

## 2. Nyers CSV Feldolgozás & MTF Resample ([process_btcusd_raw_csvs.py](file:///data/LGBM_copilot/src/process_btcusd_raw_csvs.py))

- **Nyers forrás:** `/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/`
  - Tanító/Validációs halmaz: `M1_BTCUSD_20220103_20261030.csv` (**2,499,631 bár**, ~5 év)
  - Szigorú OOS záróvizsga halmaz: `M1_BTCUSD_kulon_vizsga_20261102_20261113.csv` (**15,749 bár**)
- **Előállított Master CSV fájlok:**
  - `bars_1m`, `bars_2m`, `bars_3m`, `bars_5m`, `bars_10m`, `bars_15m`, `bars_20m`, `bars_25m`, `bars_30m`, `bars_1h`
  - Korábbi fájlok biztonsági mentése: `/data/dev/projects/z-ai-copilot/Master_csv/processed/backup_legacy_btcusd/`

---

## 3. Optuna Rabiner Causal HMM Eredmények ([optuna_rabiner_hmm.py](file:///data/LGBM_copilot/src/optuna_rabiner_hmm.py))

Magára a 6-állapotú Gaussi HMM modellre lefutott a dedikált 20 próbás Optuna tanulmány az OOS log-likelihood, az ANOVA F-teszt állapot-szeparabilitás és az inercia-fékezés maximalizálására:

- **Győztes Trial:** #5
- **Feature készlet:** `standard_6` (`['ret_1', 'ret_3', 'atr_pct', 'rv_5', 'rsi_7', 'poc_dist']`)
- **Skalp-reszponzív inercia-fékezés:** $\max(\text{diag}) = \mathbf{0.76}$
- **Várható tartózkodási idő minden állapotban:** pontosan **$4.17$ bár (~21 perc)** (korábbi 30.2 bár helyett)
- **OOS Rezsim-Szeparabilitás:** **ANOVA F-szint = 82.75**
- **Bear-Bull Spread:** **$1.005\,\sigma$**
  - Rank 0 (bear): State #2 $\rightarrow$ Return = $-0.669\,\sigma$
  - Rank 1 (mild_bear): State #1 $\rightarrow$ Return = $-0.185\,\sigma$
  - Rank 2 (flat_down): State #5 $\rightarrow$ Return = $-0.025\,\sigma$
  - Rank 3 (flat_up): State #4 $\rightarrow$ Return = $+0.016\,\sigma$
  - Rank 4 (mild_bull): State #3 $\rightarrow$ Return = $+0.331\,\sigma$
  - Rank 5 (bull): State #0 $\rightarrow$ Return = $+0.336\,\sigma$
- **Mentett modell:** [BTCUSD_hmm_v1.pkl](file:///data/LGBM_copilot/models/hmm/BTCUSD_hmm_v1.pkl)
- **Összegző JSON:** [best_optuna_hmm_BTCUSD.json](file:///data/LGBM_copilot/state/best_optuna_hmm_BTCUSD.json)

---

## 4. Dedikált Optuna MTF TRA-TCN Kereső Eredmények ([optuna_production_btcusd.py](file:///data/LGBM_copilot/src/optuna_production_btcusd.py))

A Quadro P4000 GPU-n lefutott 60 trial (12 trial / idősík) TPESampler + MedianPruner optimalizáció és valós piaci időstop elszámolás eredményei a szigorú izolált OOS halmazon (2026.11.02 – 2026.11.13):

| Idősík | Legjobb Trial | PT / SL Szorzó | MaxBars | $\tau$ / LR | OOS Kötések | OOS Win Rate | OOS PF | Net Nyereség (ATR) | Val AUC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1M** | #2 | $1.2\times / 1.4\times$ | 4 | $0.25$ / $0.00142$ | **3,855** | **53.67%** | **1.10** | **+184.9 ATR** | 0.5745 |
| **2M** | #2 | $1.2\times / 1.4\times$ | 4 | $0.25$ / $0.00142$ | **1,636** | **53.24%** | **1.04** | **+32.5 ATR** | 0.5752 |
| **3M** | #8 | $1.5\times / 1.5\times$ | 3 | $0.35$ / $0.00068$ | **143** | **51.75%** | **1.17** | **+10.6 ATR** | 0.5768 |
| **5M** | #7 | $1.2\times / 1.4\times$ | 4 | $0.25$ / $0.00140$ | **967** | **54.60%** | **1.18** | **+76.2 ATR** | 0.5770 |
| **10M** | #10 | $1.4\times / 1.3\times$ | 4 | $0.30$ / $0.00118$ | **554** | **50.90%** | **1.13** | **+31.7 ATR** | 0.5739 |
| **Összesen** | — | — | — | — | **7,155** | **> 50.9% mind** | **> 1.04 mind** | **+335.9 ATR** | **> 0.573 mind** |

Összegző JSON: [btcusd_optuna_production_summary.json](file:///data/LGBM_copilot/state/btcusd_optuna_production_summary.json)

---

## 5. 4-Szintű Rendszer-Regisztráció & Online GPU Verifikáció

1. **Fizikai Biztonsági Archívum:** `/data/LGBM_copilot/backup_models/BTCUSD_optuna_verified/`
2. **CortexDB:** `doc_verified_models_btcusd_optuna_tra_tcn_ensemble`
3. **MegaMemory Tudásgráf (`knowledge_graph.db`):** `btcusd-optuna-verified-model-ensemble`
4. **YantrikDB (`yantrikdb_cognitive`):** `BTCUSD_Optuna_TRA_TCN_Ensemble`
5. **Online GPU Motor Teszt:**
   ```
   [TRA-TCN MTF] ✅ Rabiner Causal HMM betöltve: BTCUSD (/data/LGBM_copilot/models/hmm/BTCUSD_hmm_v1.pkl)
   [TRA-TCN MTF] ✅ Mind az 5 TRA-TCN RAG modell betöltve (cuda:0) [Symbol: BTCUSD]
   Ready: True | Device: cuda:0 | Active Timeframes: ['1m', '2m', '3m', '5m', '10m'] | Scalers: 5/5
   ```

---

## 6. Rendszerarchitektúra Dokumentáció Frissítve

A [SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md](file:///data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md) mesterdokumentumba beépítésre került:
- **„3. Generációs Univerzális Optuna & HMM + TRA-TCN Architektúra (US500, EURUSD, XAUUSD, BTCUSD)”**
- A **HMM Optuna optimalizáció** metrikái (ANOVA $F = 82.75$, $\max(\text{diag}) = 0.76$, $4.17$ bár inercia, Bear-Bull divergencia).
- Az **MTF TRA-TCN Optuna** részletes, validált OOS záróvizsga eredményei és szimmetrikus határai.
