# Session 2026-11-20: XAUUSD Módszertani Audit, HMM/TRA-TCN Paritás és Újratanítási Feltételek

**Dátum:** 2026. november 20.  
**Cél:** Meghatározni, hogy az XAUUSD (arany) korábbi tanítása eltért-e a friss US500 és EURUSD modellépítéstől, és indokolt-e az új XAUUSD CSV adatbázissal való újratanítás.

---

## 1. Architektúra & Matematikai Összehasonlítás

A forráskódok (`train_rabiner_hmm.py`, `optuna_hmm_tra_optimizer.py`, `models/tra_tcn_rag_*.pt`) és a futó súlyok közvetlen vizsgálata alapján:

### A. Rabiner Causal HMM (6 Állapot) — 100% Identikus
- **Feature vektor:** Pontosan ugyanaz a 6 kauzális mikrostruktúra:  
  `['ret_1', 'atr_pct', 'rv_10', 'rsi_14', 'mom_persist_15', 'poc_dist']`.
- **Normalizáció & Illesztés:** QuantileTransformer (normális eloszlásra) + StandardScaler, 5-trial multi-start EM illesztés, szigorú hozam alapú állapotrendezés (`ret_1` szerint Bear $\to$ Bull).
- **Log-Likelihood statisztikák:**
  - XAUUSD: Átlag: -195.25, Küszöb: -293.39
  - US500: Átlag: -194.60, Küszöb: -293.27
  - EURUSD: Átlag: -196.19, Küszöb: -289.78
- **Matematikai eltérés: NINCS.**

### B. TRA-TCN Neurális Architektúra — 100% Identikus
- **Modell osztály:** `HMMGuidedTRATCN` (Tight Causal TCN + 15-d Rabiner HMM Early Fusion).
- **Fejek:** 4 specializált fej Microsoft Qlib **Sinkhorn Optimal Transport Router MoE** segítségével (Fast Trend, Mean Reversion, Liquidity Sweep, Vol Shock).
- **Rétegek:** 3 rétegű dilatált Conv1D `(64, 64, 128)`, kernel méret = 3, szekvenciahossz = 10.
- **Loss funkció:** `SinkhornTRALoss` (CrossEntropy + Sinkhorn OT távolság regularizáció módus-összeomlás ellen).
- **Matematikai eltérés: NINCS.**

---

## 2. Az Azonosított Kritikus Eltérés (Miért KELL Újratanítani?)

Bár az algoritmus azonos, a **bemenő adatfolyam tisztaságában és forrásában alapvető különbség volt**:

1. **1 perces adathalmaz forrása (Dollar Bar vs Tiszta MT5 M1):**
   - **US500 & EURUSD:** A legfrissebb tanítás során tiszta MT5 M1 gyertyákból (`bars_1m_full_*.csv`, ~100M-120M bárból) épült fel az MTF hierarchia, teljesen kiiktatva a régi dollar bar kötéseket (`anti_pattern_dollar_bar_hmm_coupling`).
   - **XAUUSD (korábbi állapot):** Az 1m idősík az `optuna_hmm_tra_optimizer.py`-ban még a régi tick-aggregált Dollar Bar adatbázisra (`dollar_bars_full.csv`, $25k küszöb) volt drótozva, mert akkor még nem állt rendelkezésre tiszta M1 export.
2. **Processed könyvtár hiánya:**
   - A `/data/LGBM_copilot/data/processed/EURUSD/` és `US500/` mappákban ott vannak a szabványosított idősíkok és az izolált `_kulon_vizsga` OOS fájlok.
   - A `/data/LGBM_copilot/data/processed/XAUUSD/` mappa **jelenleg üres**.
3. **Piaci aszimmetria és feature szelekció:**
   - Az Optuna az XAUUSD 1m-en 11 feature-t talált optimálisnak (flow_delta, order block signal, poc_dist), szemben az US500 (16 feature) és EURUSD (15 feature) konfigurációval.

---

## 3. Konklúzió és Döntés
- **Eltérő módszertan szükséges-e?** NEM. Ugyanaz a bevált 4-fejes Sinkhorn HMM-TRA-TCN és 6-állapotú Rabiner HMM kell.
- **Újratanítás indokolt-e?** **IGEN, 100%-ban indokolt**, mert a most beérkező új XAUUSD CSV-vel szüntethető meg a régi Dollar Bar anomália, és így kerülhet az XAUUSD is az US500/EURUSD-vel teljesen egyenértékű, tiszta MT5 M1 alapra.
