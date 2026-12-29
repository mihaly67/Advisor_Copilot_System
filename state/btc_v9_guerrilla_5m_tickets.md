# BTCUSD v9 — 5m Gerilla Skalp Ticket Backlog

**Létrehozva:** `2026-12-28`  
**Állapot:** Alapfelfedezés és 4 éves (`2023–2026`) valós `1m` belső gyertyás bizonyítás **KÉSZ** — indulhat a produkciós előkészítés és shadow/élő validáció.  
**Örökölt / élő fájlok állapota:** `commander_lab.db`, `BTCUSD_hmm_v1.pkl`, `tra_tcn_rag_*_BTCUSD.pt` érintetlenek.

---

## Bizonyított alapok — amit TARTUNK és amit ELENGEDÜNK

### ✅ Amit TARTUNK (bizonyítottan működik `2023–2026` vak teszteken)
- **Idősík és tartási idő:** **`5m` jeladás + `15–20` perces kemény gerilla kiszállás** (átlag `16.4` perc tartás `20m`-es korláttal, `12.2` perc `15m`-es Loot-Lockkal).
- **Alapbelépő:** **`Donchian_Fade`** (a `20` baros `5m` csúcs/mélypont hamis kitörése elleni belépés, **`MARKET`** azonnali belépéssel a következő `1m` nyitón).
- **Vihar-pajzs (`AZINCOURT_HOLD`):** **`HMM v2.1` (`V21_60s_K3`, `calm / active / shock`, `diag`)** — `TRAIN p90` sokk alatt nincs új belépés és nincs rásegítés. Fél éves paritás: `r = 0.9451`.
- **Egyszerű szűrő:** **`L2_LogReg`** meta-labeler (szigorú kauzális feature-ök, `3` napos purge+embargo, `inner_val` küszöb).
- **Védett támogatás:** **Max. `1` rásegítő kötés** (`+0.01 BTC`, `-0.75·ATR`), közös eredeti `SL`-lel, **`HMM` sokk alatt tiltva**.
- **Ellenőrzött referenciaeredmények (`1m` belső gyertyák, `SL` mindig `TP` előtt, `0.01 BTC/láb`, `2023–2026` vak OOS):**
  - `T1_Market_20m_Raw` (szűretlen): `23,871` tr · `PF=0.977` · `-55.02%` (`-$287.41`) · `DD=68.79%` · `1/4` év
  - `T1b_Market_20m_HMM` (csak pajzs): `15,858` tr · `PF=1.009` · `+12.77%` (`+$122.03`) · `DD=23.32%` · `2/4` év
  - `T2_Market_20m_HMM_LR` (`MARKET` + pajzs + `LogReg`): `9,208` tr · `PF=1.057` · **`+48.77%` (`+$424.21`)** · `DD=21.62%` · `3/4` év
  - `T5_LootLock_15m` (`15m` + `+1.0→+0.35·ATR` zár): `9,585` tr · `PF=1.055` · **`+41.44%` (`+$312.81`)** · `DD=16.12%` · `3/4` év
  - **`T6_CappedSupport_20m`** (`MARKET` + pajzs + `LogReg` + max. `1` védett rásegítés): **`9,208` tr · `PF=1.086` · `WR=55.5%` · `+89.82%` (`+$674.14`) · `DD=17.68%` · `4/4` év pozitív** (`2023: +2.35%`, `2024: +49.29%`, `2025: +14.82%`, `2026: +23.35%`)!
  - **Költség-stresszteszt (`2024–2026`, `5m` `MARKET` + pajzs + `LogReg`):** `RT=$7`: `+$493.61 (PF 1.094)` · `RT=$10`: `+$308.69 (PF 1.051)` · `RT=$15`: `+$0.49 (PF 0.984)` · `RT=$20`: `-$307.71 (PF 0.921)`.

### ⛔ Amit NEM ismétlünk meg (lezárt zsákutcák)
- **`1m`, `3m`, `DollarBars` tanítás:** `0/7` nyereséges alapstratégia (`1m`: `-$696..-$5,611`, `3m`: `-$476..-$2,746`, `DollarBars`: `-$459..-$4,185`).
- **`TCN`, `GRU`, `PatchTST-Lite` irány-előrejelzés:** mindet megverte az egyszerű `L2_LogReg + HMM v2.1`. A régi `BTCUSD` `TRA-TCN` `Streak Guard` rontott (`AUC 0.4675`), nyersen is nulla közeli (`0.5163`).
- **`CRECY` pending `LIMIT` a `5m` hamis-kitörés skalpon:** súlyos kontraszelekció! (`LIMIT -0.25·ATR`: `-$111.20`, `LIMIT -0.50·ATR`: `-$212.93`, szemben a `MARKET +$424.21`-gyel.)
- **Szűk, korai `BE` húzás (`+0.75·ATR`):** lerontja az R:R-t és megöli a nyerőket.
- **Túl rövid (`<1` perc) kapkodás:** `commander_lab.db` élő `trades` (`2,334` kötés, átlag `49.4s`): `-$2,146.33`.
- **Önálló `SMC` belépő:** `Alt_C_Pure_SMC_Sweep` veszteséges (`DEV -$171.57`, `HO -$226.66`); csak kiegészítő kontextusnak használható (`asia_fade_sig` `IC=+0.0296`).

---

## Ticket Lista

### `TICKET-00` — Alapkutatás, Audit & 4 Éves Bizonyítás
- **Állapot:** `DONE` (`2026-12-28`)
- **Elkészült komponensek:**
  - `HMM v2.1` (`V21_60s_K3`) Radar Panel integráció (visszaállítható `HMM_V21_ENABLED=0` kapcsolóval).
  - `SMC` 4 szoftveres hiba javítva (`unit="s/ms"`, `swept_index`, `local_bias` szétválasztva, `width_atr` + `>6·ATR` doboz-tiltás).
  - `TRA-TCN` dupla-szavazás bug javítva, `TRA_STREAK_GUARD` alapból OFF (`0`), `TRA_TCN_DISABLED` kill-switch hozzáadva.
  - `alpha_lab` Stage 1 (`2022–2026` idősík fizika), Stage 2 (`5` modell walk-forward), Stage 3 (`1m` belső gyertyás gerilla skalp audit + költség-stressz).
- **Bizonyíték:** [audit_report_v21.json](file:///data/LGBM_copilot/models/v8_rl/hmm_v2/audit_report_v21.json) · [benchmark_234d_report.json](file:///data/LGBM_copilot/models/v8_rl/hmm_v2/benchmark_234d_report.json) · [stage1_timeframe_report.json](file:///data/LGBM_copilot/models/v8_rl/alpha_lab/stage1_timeframe_report.json) · [stage2_metalabel_report.json](file:///data/LGBM_copilot/models/v8_rl/alpha_lab/stage2_metalabel_report.json) · [stage3_guerrilla_report.json](file:///data/LGBM_copilot/models/v8_rl/alpha_lab/stage3_guerrilla_report.json)

---

### `TICKET-01` — Tiszta, Fagyasztott `5m` Gerilla Modellcsomag (`v9_guerrilla_5m_bundle`)
- **Állapot:** `TODO` (következő indítandó ticket!)
- **Prioritás:** `P0`
- **Cél:** A `T6_CappedSupport_20m` (`5m × Donchian_Fade + HMM v2.1 + L2_LogReg`) **egyetlen, verziózott, reprodukálható csomagban** való mentése és tesztelése — élő rendszer módosítása nélkül.
- **Feladatok:**
  1. Külön könyvtár: `/data/LGBM_copilot/src/btc_v9_guerrilla/` és modellmentés: `/data/LGBM_copilot/models/v9_guerrilla/`.
  2. `2022–2026` teljes `TRAIN` (vagy gördülő refit-script) alapú **`HMM v2.1` + `StandardScaler` + `L2_LogReg` + `inner_val` küszöb + `hmm_p90`** atomikus `.pkl` mentése.
  3. **Szigorú paritás-ellenőrzés:** `T6_CappedSupport_20m` plusz egy új **valódi `1s` / `LIVE_L2` visszamérés** (decemberi `109.55h` `LIVE_L2_HIST` + `7.37h` `LIVE_L2_FRESH` + `14` Binance `1s` nap, ahol tényleges `bid/ask` és valós IC spread van!).
  4. Külön stresszteszt **`T6_CappedSupport_20m` + `Loot-Lock`** kombinációra (`15m` és `20m` tartás), **csak `2023–2025`**-ön választva paramétert (`2026` vak marad!).
  5. **Extra biztonság:** `T6_CappedSupport_20m` költség-stressz (`$7 / $10 / $15 / $20` RT) és legrosszabb nap / hét / egymás utáni vesztes sorozat mérése (mivel a `2. láb` duplázza a kockázatot, meg kell mérni a pontos `USD` MaxDD-t is!).
- **Definition of Done (Go/No-Go):**
  - `py_compile OK`, `unit` tesztek `100% PASS` (kauzalitás `0.0`, `bid/ask` paritás, `pickle` round-trip `0.0` diff).
  - Valós IC spreades `LIVE_L2` visszamérésen nem esik szét (`PF >= 1.00`, nincs rejtett csúszáshiba).
  - Ha `T6` átmegy a `$10` RT stresszteszten is és a `USD` MaxDD elfogadható → **GO `TICKET-02`**.

---

### `TICKET-02` — Live / Replay `Shadow` (Papír) Futó Motor (`guerrilla_5m_shadow.py`)
- **Állapot:** `TODO`
- **Prioritás:** `P1` *(függ: `TICKET-01` GO)*
- **Cél:** Élő MT5 / `BTCUSD` `5m` gyertyákon **valódi pénz kockáztatása nélkül** (csak naplózás) mérni a csúszást, valós spreadet, kitöltést és PnL-t.
- **Feladatok:**
  1. Könnyű, önálló folyamat (`<0.5%` CPU), ami az élő `5m` zárásokon kiértékeli a `v9_guerrilla_5m_bundle`-t (nincs MT5 megbízásküldés!).
  2. Minden jelöltnél logolja: `ts`, `side`, `p_logreg`, `thr`, `hmm_p_shock`, `spread_usd`, `atr`, `skipped_reason`, szimulált `fill_px` (`bid`/`ask`!), esetleges `support_fill`, `exit_reason`, `net_usd`.
  3. Külön összehasonlítás a párhuzamos **`T2` (rásegítés nélküli)** és **`T6` (max. 1 védett rásegítés)** árnyék-számlák között.
  4. **Napi / heti automatikus riport** (átlagos valós spread, átlag tartási idő, eltérés a backtest-től).
- **Definition of Done:**
  - Legalább **`7–14` nap** vagy **`>= 50` lezárt shadow kötés** stabil, hiba- és összeomlásmentes futással.
  - Valós mért RT költség `<= $10` és `shadow` PnL / `WR` konzisztens a `TICKET-01` elvárásaival.

---

### `TICKET-03` — Kockázati Korlátok & Kemény Vészfék (`GuerrillaHardGuard`)
- **Állapot:** `TODO`
- **Prioritás:** `P1` *(függ: `TICKET-02` párhuzamosan)*
- **Cél:** Egyetlen rossz nap vagy brókerhiba se vihesse el a számlát.
- **Feladatok:**
  1. Kemény szabályok (egymástól független fizikai fékek):
     - Max. `1` alap pozíció + max. `1` védett rásegítés (`0.01 + 0.01 BTC` plafon, nincs martingál!).
     - Max. **`20` perces** kemény időstop (lehetőségszerint szerver-oldali vagy `watchdog` zárás).
     - **Napi veszteségplafon** (pl. `-3×` átlagos napi kockázat → aznapi leállás).
     - **Spread-kapu:** ha az élő `spread > $12`, nincs új belépés.
     - **`HMM v2.1` sokk-kapu:** `p_shock > hmm_p90` esetén tilos új belépés ÉS tilos rásegítés.
     - **Feed/latency fék:** ha `> 15s` nincs friss tick vagy `5m` bar lemarad, nincs belépés.
  2. `TRA_TCN_DISABLED=1` alapbeállítás az élő/shadow konfigban, hogy a régi hibás `TRA-TCN` ne szennyezze a logokat/döntéseket (a `V7B` fájlok érintése nélkül, env kapcsolóval).
- **Definition of Done:**
  - Unit teszt minden vészfékre (`100% PASS`), szimulált `spread=$25`, `feed gap`, `sokk` és `napi limit` eseteken.

---

### `TICKET-04` — Külön Kapcsolható UI / Radar Státusz & Kontrollált Kis-Lotos Próba
- **Állapot:** `TODO`
- **Prioritás:** `P2` *(függ: `TICKET-02` + `TICKET-03` GO)*
- **Cél:** Minimális `0.01 BTC` élő/demo próba átlátható státusz-kijelzéssel és 1-kattintásos visszavonással.
- **Feladatok:**
  1. Radar Panelen már működő **`HMM v2.1` (`calm / active / shock`)** mellé 1 soros státusz: `v9 5m | active/blocked | pos 0/1/2 | spread | hold timer`.
  2. Demo/élő minimál lot (`0.01 BTC`), `kill-switch` fájl/env (`V9_GUERRILLA_DISABLED=1`).
  3. **Mért `backtest ↔ shadow ↔ live` csúszás-összehasonlítás** az első `30–50` élő/demo kötés után.
- **Definition of Done:**
  - `>= 30` kötés, mért átlagos csúszás elfogadható (`<= $2–3` a backtesthez képest), pozitív nettó egyenleg és zero váratlan pozíció-beragadás.

---

### `TICKET-05` — *(Opcionális, KÉSŐBBI)* Kereszt-instrumentum & Kiegészítő Alpha Kutatás
- **Állapot:** `BACKLOG` *(csak `TICKET-02` után!)*
- **Ötletek:**
  1. **Ugyanezen `5m Donchian_Fade + HMM v2.1 + L2_LogReg + T6` recept** vak tesztje **`XAUUSD`**-n (`/data/LGBM_copilot/data/xau_m1_halfyear_cache.parquet` már a lemezen van!).
  2. **`SMC` `asia_fade_sig`** (`IC=+0.0296`) beemelése **kiegészítő** feature-ként a `L2_LogReg` meta-szűrőbe (ablation: javít-e a `PF`-en és `DD`-n `2023–2026`-ban?).
  3. **`Loot-Lock` / időzített kiszállás finomítása** (`12m` vs `16m` vs `20m`) `L2` order-flow jelzéssel.

---

## Kötelező futtatási parancs (minden Python híváshoz)
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 /home/Jules/jules_venv/bin/python3 ...
```
*(Megakadályozza a `2087%` CPU OpenBLAS torlódást a Xeon E5-2640 v4-en.)*
