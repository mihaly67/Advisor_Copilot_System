# Wingman Katonai Akadémia — `5m` Ticket Backlog (`+1m..+10m` + Opcionális Gyertyán Belüli Belépés)

**Létrehozva:** `2026-12-29`  
**Alapszabály:** [pilota_seged_alapszabaly.md](file:///home/Jules/.gemini/config/rules/pilota_seged_alapszabaly.md)  
*(Ez **NEM autonóm 0–24 robot**, hanem emberi felügyeletű **Pilótasegéd / Wingman**. Az önálló tesztek = **Katonai Akadémia vizsgák**.)*

---

## 0. Kötelező futtatási környezet & érintetlen fájlok
- **Minden Python futtatás kötelező előtagja (Quadro P4000 `8 GB` VRAM, Xeon OpenBLAS-védelem):**
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 /home/Jules/jules_venv/bin/python3 ...
  ```
- **Új mappa (kizárólag ide dolgozunk):**
  - Kód: `/data/LGBM_copilot/src/wingman_academy/`
  - Modellek, riportok, OOS cache: `/data/LGBM_copilot/models/wingman_academy/`
  - Élő kutatási napló (miért ment valami kukába / miért kezdjük újra): `/data/LGBM_copilot/models/wingman_academy/research_log.md`
- **100% ÉRINTETLEN fájlok (SOHA NE módosítsd őket az Akadémia alatt!):**
  - `/data/LGBM_copilot/lab/commander_lab.db`
  - `/data/LGBM_copilot/models/BTCUSD_hmm_v1.pkl`
  - `/data/LGBM_copilot/models/tra_tcn_rag_*_BTCUSD.pt`
  - `/data/LGBM_copilot/models/v8_rl/hmm_v2/hmm_v21_V21_60s_K3.pkl`
  - `/data/LGBM_copilot/src/smc_live_trader.py`
  - `/data/LGBM_copilot/src/btc_v9_guerrilla/*` és a futó `v9 DEMO` (`live_runner.py`), `/data/LGBM_copilot/src/copilot_panel.py`, `/data/LGBM_copilot/src/scalper_watchdog.py`
- **Hitelesített adatok:**
  - `5m` gyertya (`500,729` bar, `2022-01-03 .. 2026-10-30`): `/data/dev/projects/z-ai-copilot/Master_csv/processed/bars_5m_full_BTCUSD.csv`
  - `1m` gyertya (`2,499,631` bar, `2022-01-03 .. 2026-10-30`): `/data/dev/projects/z-ai-copilot/Master_csv/processed/bars_1m_full_BTCUSD.csv`
  - Nyers IC Markets tick (`7.3 GB`, `149.7M` tick, `2026-04-01 .. 2026-10-29`): `/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_training_tick_20260105_20261030.csv`
  - Nyers IC Markets vak vizsga tick (`870 MB`, `17.5M` tick, `2026-11-02 .. 2026-11-12`): `/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/BTCUSD_exam_tick_20261102_20261113.csv`
  - Valós decemberi IC Markets `LIVE_L2`: `btc_fa_lgbm_mcts_chain.btc_eval_deep_l2_commander_ab.load_merged_1s_stream_rows()`
  - Meglévő újrafelhasználható modulok: `btc_v9_guerrilla.features`, `btc_v9_guerrilla.replay_raw_ticks`, `btc_v8_rl.hmm_v2`, `models.hmm_tra_router_brain.TightTemporalConvNet`, `htf_advisor.smc_engine`.
- **Kötelező szivárgásvédelem minden ticketre:**
  - `4` vak év expanding walk-forward (`2023, 2024, 2025, 2026`), minden split-falnál **`3` napos purge + embargo** (`259,200s`).
  - Minden `HMM`, `StandardScaler`, küszöb és early stopping **kizárólag a múltbeli `TRAIN` / belső `VAL` adaton**.
  - Minden új feature/modell kötelezően átmegy egy **`±50%` jövő-rontásos kauzalitás-teszten (`max_abs_diff == 0.0`)**.

---

## 1. Önálló éjszakai kutatási szabályok (ha `/goal` módban futsz)
1. **Haladj sorrendben:** `ACADEMY-00` → `ACADEMY-01` → `ACADEMY-02` → `ACADEMY-02B` → `ACADEMY-03` → `ACADEMY-04`. **ÁLLJ MEG `ACADEMY-05` előtt** (ne nyúlj élő/demo UI fájlokhoz felhasználói jóváhagyás nélkül!).
2. **Újrakezdés / kuka protokoll:** Ha egy ticket nem éri el a `GO` kaput, írd le **röviden, konyhanyelven** a `research_log.md`-be, **miért nem volt jó és miért kezdted újra** (max. `3` logikus, jól indokolt kísérlet ticketenként — pl. más feature/architektúra/ablak/label/regularizáció). Ami bizonyítottan nem működik, az **KUKA** (ne szépítsd!).
3. **Nincs végtelen tuning vagy csalás:** Tilos `2026`-os vak évre paramétert válogatni! Minden paraméter/architektúra-választás `2022–2025`-ön történik, **`2026` vak marad**.
4. **Reggeli összefoglaló:** A végén írj egy rövid, konyhanyelvi jelentést (`/data/LGBM_copilot/models/wingman_academy/MORNING_REPORT.md`), ami ticketenként tartalmazza: **MIT TESZTELTÜNK · MI MENT KUKÁBA & MIÉRT · MÉRT SZÁMOK · TOVÁBB / KUKA ÍTÉLET**.

---

## 2. Ticketek

### `ACADEMY-00` — Gyors `1s` Valós Tick Cache (`~5 mp`-es vizsgákhoz)
- **Állapot:** `TODO`
- **Cél:** Egyszer streameljük át a `167,2M` valós IC Markets tick CSV-t (`7.3 GB` + `870 MB`) tömörített bináris `.npz` cache-be (`ts, bid_last, ask_last, bid_min, bid_max, ask_min, ask_max, n_ticks`), hogy utána minden `ACADEMY-04` teszt **`~5` másodperc** alatt lefusson.
- **Kimenet:**
  - `/data/LGBM_copilot/src/wingman_academy/build_tick_cache.py`
  - `/data/LGBM_copilot/data/v9_cache/ic_raw_1s_2026_apr_oct.npz`
  - `/data/LGBM_copilot/data/v9_cache/ic_raw_1s_2026_nov_exam.npz`
- **DoD:** Mindkét `.npz` létezik, időbélyegek szigorúan növekvők, `ask_last >= bid_last`, tick-darabszám megegyezik a `raw_tick_replay_report.json` értékeivel (`149,729,548` és `17,525,241`).

---

### `ACADEMY-01` — `5m` Multi-Horizont `TCN` (`+1m, +2m, +3m, +5m, +7m, +10m`) + `HMM v2.1` Rezsim-térkép
- **Állapot:** `TODO`
- **Cél:** Kimérni, meddig lát előre a zajmentes **`5m` gyertyákon tanított kauzális `TCN`**, eléri-e a **`60%+` találatot** a legbiztosabb `10–20%` jelzésen `1–5` percre, és melyik `HMM v2.1` rezsimben legerősebb.
- **Fájlok:**
  - `src/wingman_academy/data_5m_1m.py` (100% hordozható `5m` OHLC + idő + `5m HMM v2.1` feature-ök + pontos `1m` bázisú `+1m, +2m, +3m, +5m, +7m, +10m` irány- és `MFE/MAE` címkék).
  - `src/wingman_academy/tcn_multi_horizon.py` (PyTorch GPU multi-head `TightTemporalConvNet`: `6` irány-fej + `2` `MFE` lendület-fej, `seq_len=32` db `5m` bar = `160` perc kontextus).
  - **Kötelező kontrollok ugyanazon a spliten:** ① `5m` Multi-Horizont `TCN` vs ② `5m` `LightGBM` vs ③ sima `1m` `TCN`.
  - **Gyertyán belüli gördülő teszt:** a `5m`-re tanított súlyokat csúsztatott (`1m`-enként gördülő `5m`) ablakon is kiértékeljük, és összemérjük a tiszta `5m` zárással.
  - `src/wingman_academy/tests/test_academy01.py`
  - Kimenet: `models/wingman_academy/academy01_tcn_report.json` + `academy01_oos_preds.parquet`.
- **GO / KUKA kapu:**
  - `test_academy01.py` `100% PASS` (`max_abs_diff == 0.0`, nulla signal-bar átfedés).
  - Legalább egy `+1m..+5m` horizonton a Top `10–20%` legbiztosabb jelzés **vak OOS `>= 57–60%`** (`>= 3/4` évben) és pozitív bruttó pontmozgás.

---

### `ACADEMY-02` — `SMC` Logikai Visszatekintés & Rövidtávú (`+1m..+5m`) Prediktor
- **Állapot:** `TODO`
- **Cél:** Megtalálni a legerősebb `SMC` visszatekintési ablakot, és **zóna + piaci reakció** logikából tiszta, szivárgásmentes `+1m..+5m` `SMC` prediktort építeni.
- **Fájlok:**
  - `src/wingman_academy/smc_short_horizon.py`
  - `src/wingman_academy/tests/test_academy02.py`
  - Kimenet: `models/wingman_academy/academy02_smc_report.json` + `academy02_oos_preds.parquet`.
- **Kötelező elemek (szigorúan kauzális — egy swing csak a megerősítése UTÁN létezik!):**
  - `3` visszatekintési szint összemérése: **rövid (`5m`, `k=3..5`)**, **közepes (`15m`)**, **hosszú (`1h` + `PDH/PDL` + `Ázsia`)**.
  - **Logikai predikciós jellemzők:** `Zone Touch + Rejection` (kanóc-visszautasítás aktív `OB/FVG/PDH-PDL/Ázsia` zónánál, `>6·ATR` mega-dobozok kizárva), `Sweep + Reclaim` (`1–2` `5m` baros visszazárás), zóna frissessége / érintés-száma.
  - Külön kauzális `SMC` prediktor (`L2_LogReg` + `LightGBM`) `+1m, +2m, +3m, +5m`-re (`4` vak év WF, `3d` embargo).
- **GO / KUKA kapu:**
  - Kauzalitás `0.0` (későbbi swing SOHA nem szivárog vissza korábbi bar-ra!).
  - Csak azok az `SMC` ablakok/jellemzők maradnak bent, amelyek `>= 3/4` vak évben valódi pozitív `IC` / előnyt mutatnak.

---

### `ACADEMY-02B` — 2D Gyertya+Kanóc `CNN` („Gépi látás” Ablation-vizsga)
- **Állapot:** `TODO`
- **Cél:** Vakon eldönteni, hogy egy tiszta, saját PyTorch **2D `CNN`** (Jiang–Kelly–Xiu stílusú gyertya+kanóc pixel-mátrix) ad-e **valódi, nem-redundáns pluszt** a `TCN + SMC` mellé, vagy felesleges túltanulás (KUKA).
- **Fájlok:**
  - `src/wingman_academy/cnn_chart_vision.py`
  - `src/wingman_academy/tests/test_academy02b.py`
  - Kimenet: `models/wingman_academy/academy02b_cnn_report.json` + `academy02b_oos_preds.parquet`.
- **Kötelező elemek:**
  - Két ablakméret: `24` db `5m` bar (`2` óra → `32×24`) és `36` db `5m` bar (`3` óra → `32×36`).
  - `4` skálafüggetlen csatorna: gyertyatest · kanócok · `EMA20` · aktív `SMC` zónasáv.
  - Kompakt `3` rétegű 2D `CNN` (`BatchNorm + LeakyReLU + Dropout(0.4) + GlobalAvgPool`, GPU `<1ms`).
- **GO / KUKA kapu:**
  - Kauzalitás `0.0` + csak akkor kerül be az `ACADEMY-03`-ba, ha **mérhetően javítja** a `TCN + SMC` vak OOS eredményét (`>= 3/4` évben) és nincs túl magas korrelációja a `TCN`-nel. Különben **tiszta KUKA**.

---

### `ACADEMY-03` — `TCN ↔ SMC (↔ CNN)` Egyetértés-mátrix + Lendület-mérő & Kapzsiság Elleni Kilépés
- **Állapot:** `TODO`
- **Cél:** Összehangolni a nyertes komponenseket és megépíteni a **kapzsiság elleni „Tedd el `~$1` vs Futtasd `$5–$10`”** kilépési motort.
- **Fájlok:**
  - `src/wingman_academy/consensus_and_exit.py`
  - `src/wingman_academy/tests/test_academy03.py`
  - Kimenet: `models/wingman_academy/academy03_consensus_exit_report.json`.
- **Kötelező elemek:**
  1. **Egyetértés-mátrix (`4` vak év):** *Csak TCN* · *Csak SMC* · ***TCN + SMC Egyetért*** · *Ellentmondás (`ABSTAIN / VETO` — nincs belépési kényszer!)*.
  2. **Lendület-mérő (`MFE` fej + `HMM v2.1`):** `CSENDES SKALP` (gyors profit-eltevés `~$0.80–$1.50`) vs `FUTÓ LENDÜLET` (`$3–$10` csúszó profitvédelem).
  3. **`5` kilépési taktika versenye (`1m` belső gyertyán, `SL` mindig `TP` előtt, paraméterválasztás CSAK `2023–2025`-ön, `2026` vak!):**
     - `E1` Fix skalp TP/SL · `E2` Gyors `MFE` aratás · `E3` Rezsim-függő „Tedd el vs Futtasd” · `E4` `E3` + korai rossz-irány vágás · mindenkinél pontos **`Giveback %`** (mennyit adott vissza az elért csúcsprofitból).
- **GO / KUKA kapu:** `2026` vak éven is nettó plusz, valódi skalp aktivitás (`~10–35` kötés/nap), és mérhetően kisebb `Giveback %`!

---

### `ACADEMY-04` — Katonai Akadémia Záróvizsga a `167` millió valós IC Markets ticken (`8,2 GB`)
- **Állapot:** `TODO`
- **Cél:** Végső, megvesztegethetetlen vizsga valós IC Markets `Bid/Ask` nyers tickeken (`2026` ápr–okt + vak `870 MB` Nov + vak Dec `LIVE_L2`).
- **Fájlok:**
  - `src/wingman_academy/academy_final_exam_ticks.py`
  - `src/wingman_academy/tests/test_academy04.py`
  - Kimenet: `models/wingman_academy/academy04_final_exam_report.json` + (CSAK `GO` esetén) `wingman_academy_bundle.pkl`.
- **3 kötelező vizsgarész:**
  1. **`5m` záró vs `5m` gyertyán belüli opcionális belépés (A/B teszt valós `Bid/Ask`-on!):** belépési kényszer nélkül (`0–3` perces mikro-időzítés: spread `<= $12` + visszahúzás/impulzus, különben elengedi!).
  2. **Önálló Akadémia-vizsga (`GuerrillaHardGuard`: `$12` spread-kapu, `-$35` napi limit, `HMM` sokk):** történeti spreaden, mai `$5.00` spreaden, és `+$1/oldal` extra csúszással + `USD MaxDD`, legrosszabb nap/hét, kötés/nap, elrakott `MFE %`.
  3. **Wingman szimuláció:** szimulált pilóta belépések mellé optimális támogatás/pending + hátvéd-pajzs + kapzsiság-elleni kilépési javaslat, **kézi pozíció szigorú megóvásával**.
- **GO / KUKA kapu:** nettó pozitív **`PF >= 1.10`** a vak novemberi (`870 MB`) és a mai `$5`-os `7,5` hónapos tick-vizsgán, vállalható `USD MaxDD`, `>= 10` kötés/nap.

---

### `ACADEMY-05` — Demo Wingman Integráció *(STOP — csak felhasználói jóváhagyás után!)*
- Bekötés a Parancsnok Panelbe (`copilot_panel.py`) és Advisor/Radarba: **`⚪ KI` | `👁️ Papír` | `🧪 Demo Vizsga` | `🛡️ Demo Wingman`** (kézi pozíció szent, nulla ütközés).
