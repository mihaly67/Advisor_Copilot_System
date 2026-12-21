# Univerzális Instrumentum Adaptációs és Modellépítési Módszertan
**Scalper Copilot & Merkava Profiler V3.0 — Hivatalos Rendszermérnöki Kézikönyv**
*Verzió: 2026.11.18 | Minden Instrumentumra (US500, EURUSD, BTCUSD, XAUUSD)*

---

## 1. Célkitűzés és Alapelvek („Déva vára” elv)
Amikor a rendszert egy új instrumentumra (pl. **US500, EURUSD, XAUUSD, BTCUSD**) építjük vagy adaptáljuk, az alábbi alapelvek kötelezőek:
1. **Meglévő modulok és instrumentumok védelme:** A korábban auditált instrumentumok modelljei és beállításai szigorúan érintetlenek maradnak (`INSTRUMENT_CONFIG`, szimbólum-specifikus fájlnevek: `_US500`, `_EURUSD`, `_XAUUSD`, `_BTCUSD`).
2. **Különböző piaci mikroszerkezetek és pontosság tiszteletben tartása:**
   - **Index CFD (pl. US500):** RTH (15:30–22:00 CET) extrém tick-denzitás, makró hírek (FOMC, CPI, NFP) dominanciája, 2 tizedes jegy (`_Point = 0.01`).
   - **Devizapárok (pl. EURUSD):** 5 tizedes jegy (`_Point = 0.00001`, pip = 0.0001), alacsony volatilitás, szűk spread (0.2–0.8 pip), mikro-momentum.
   - **Nemesfémek (pl. XAUUSD):** 2 tizedes jegy (`_Point = 0.01`), hirtelen likviditási kitörések és söprések.
   - **Kriptovaluták (pl. BTCUSD):** 2 tizedes jegy, tág spread, 0–24h folyamatos üzem, magas volatilitás.
3. **Becsületes OOS Záróvizsga és Szivárgásmentesség:** Nincs adatszivárgás. A tanító és az OOS tesztadat szigorúan szétválasztott (péntek zárásig Train, hétfőtől OOS).

---

## 2. Adatexport MT5-ből és Formátum Követelmények

Az adaptációhoz 2 alapvető adathalmaz szükséges:

### A) Tick Adatfolyam a HMM Tanításhoz (`training_tick_{SYMBOL}.csv`)
- **Script:** `MQL5/Scripts/Tick_Exporter_v4.mq5`
- **Jellemzők:** Memory-mapped fájlírás a Wine alatti I/O torlódás ellen.
- **Fejléc:** `Timestamp,Bid,Ask,Volume,Flags`
- **Cél mappa:** `~/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/` ➔ átmozgatva: `/data/dev/LGB_copilot_system/RAW_CSV/{SYMBOL}/`

### B) M1 / Multi-Timeframe Gyertya Előzmények (`bars_{TF}_full_{SYMBOL}.csv`)
- **Script:** `MQL5/Scripts/Collect_M1_History.mq5`
- **Fejléc:** `Timestamp,Open,High,Low,Close,TickVolume,Volume`
- **Generálandó idősíkok:** 1m, 2m, 3m, 5m, 10m, 15m (külön Train és `_kulon_vizsga_` OOS fájlok).

---

## 3. Rabiner Causal HMM Rezsim Detektor: Gyökérokok és Helyes Implementáció

> [!WARNING]
> **Miért bukott el a HMM korábban és miért volt mindig FLAT az 5m és 10m horizont?**
> 1. **Feature eltérés (KeyError):** A régebbi v6 feature generátor nem tartalmazta a Rabiner HMM 6 állapotú modelljéhez szükséges `mom_persist_15` és `poc_dist` oszlopokat, emiatt a futásidejű detektor elszállt.
> 2. **Bridge feltételes kilépés:** A `scalper_v6_online_bridge.py` korábban az LGBM modellek meglétéhez kötötte a predikciót. Ha MTF TRA-TCN futott, a bridge kilépett, és üres `hmm_posterior: []` vektorokat sugárzott.
> 3. **Hiányzó Markov-propagáció a horizontokban:** A `horizon_models.py` **egyáltalán nem számolt Markov mátrixhatványt 5m-re és 10m-re**, hanem egy fix százalékos makró küszöböt (`diff_15 <= -0.0020`, `ret_15 <= -0.0035`) használt. Mivel az US500/EURUSD napközben ritkán mozdul 0.20–0.35%-ot 15 perc alatt, a `macro_bias` mereven `RANGE`-be ragadt, ami hardcoded módon CHOP/FLAT állapotra kényszerítette mind az 5m-et, mind a 10m-et, függetlenül a valós piactól!

### A Helyes HMM Módszertan Bármely Instrumentumra:

1. **Dedikált HMM Feature Vektor (6 Causal mikrostruktúra):**
   $$O_t = [\text{ret\_1}, \text{atr\_pct}, \text{rv\_10}, \text{rsi\_14}, \text{mom\_persist\_15}, \text{poc\_dist}]$$
   - Minden felületen (`hmm_anomaly_detector.py`, `hmm_viz_panel.py`, `regime_hmm.py`) a `compute_hmm_features(df)` által előállított feature-készletet kell használni.
2. **Függetlenített Bridge Számítás:**
   - A bridge hidegindításakor (`init_aggregators_from_history()`) és minden beérkező ticknél/bárnál a HMM unconditionally lefut, és kiküldi a ZMQ 5557-re a teljes 6 elemű `hmm_posterior` gamma vektort és az anomália metrikákat.
3. **Valódi Chapman-Kolmogorov Multi-Horizon Markov Propagáció:**
   $$\gamma_{t+k} = \gamma_t \cdot P^k \quad \text{ahol } k \in \{5, 10, 15\} \text{ és } P \text{ a HMM átmeneti mátrix}$$
   - A HMM állapot valószínűségekből:
     $$p_{\text{short}, k} = \gamma_k[\text{bear}] + \gamma_k[\text{mild\_bear}] + 0.35 \cdot \gamma_k[\text{flat\_down}]$$
     $$p_{\text{long}, k} = \gamma_k[\text{bull}] + \gamma_k[\text{mild\_bull}] + 0.35 \cdot \gamma_k[\text{flat\_up}]$$
     $$p_{\text{chop}, k} = \max(0.05, 1.0 - (p_{\text{short}, k} + p_{\text{long}, k}))$$
   - **ATR-normalizált impulzus fúzió:**
     A hozamokat kötelező ATR egységben normalizálni ($\Delta_{\text{pts}} / \text{ATR}_{\text{safe}}$), tilos fix százalékot használni!
     $$raw\_l_k = 0.60 \cdot p_{\text{long}, k} + 0.40 \cdot mom\_l_k - \text{wall\_penalty}$$
     $$raw\_s_k = 0.60 \cdot p_{\text{short}, k} + 0.40 \cdot mom\_s_k - \text{wall\_penalty}$$
   - Ezzel az 5m és 10m horizont skálafüggetlen, azonnal leköveti az esést/emelkedést, és megszűnik az indokolatlan FLAT/CHOP beragadás.

---

## 4. TRA-TCN Multi-Timeframe (MTF) Architektúra: Reszponzivitás és Zero-Lag

> [!WARNING]
> **Miért maradt korábban LONG-ban az 1m TRA-TCN 3 short gyertya után is?**
> 1. **Rejtett fáziskésés (`shift(1)`):** A régi feature generátorban egy `feat.shift(1)` sor volt. Emiatt az élő inferencia során a legfrissebb lezárult gyertya adatai meg sem jelentek a hálózat bemenetén (mindig 1 perccel régebbi adatot látott).
> 2. **Lassú, tompító 10–20 perces mozgóátlagok:** A `ret_10`, `ret_20`, `cmo_14`, `delta_force_14` és $\gamma=0.80$ Laguerre szűrők miatt 8 korábbi zöld gyertya után a 2 piros gyertya elenyészett az átlagokban, így a hálózat továbbra is `p_long > p_short`-ot adott.
> 3. **Hiányzó Price Action Streak Guard:** A döntési réteg nem tartalmazott felülbíráló szabályt egyértelmű 3-gyertyás fordulat esetére.

### A Helyes TRA-TCN Módszertan Bármely Instrumentumra:

1. **Zero-Lag Fast Micro Feature szett (10 mikro-indikátor):**
   Alkalmazandó a gyors idősíkokon (1m, 2m, 3m):
   - `ret_1, ret_2, ret_3`: 1, 2 és 3 gyertyás tiszta hozamok.
   - `body_ratio`: Gyertyatest aránya a sávhoz képest $[-1.0, +1.0]$.
   - `close_pos`: Zárás relatív helyzete a gyertya terjedelmén belül $[-1.0, +1.0]$.
   - `candle_streak_3`: Utolsó 3 gyertya színeinek összege $[-3, +3]$ (3 piros = -3.0).
   - `instant_accel`: Második derivált (árgyorsulás).
   - `flow_delta`: Volumen-súlyozott azonnali vételi/eladási nyomás.
   - `laguerre_fast`: Ultra-reszponzív $\gamma=0.50$ szűrő (~1 bár késés).
   - `atr_pct`: Lokális gyertyaméret az 5-báros ATR-hez képest.
   - **NINCS `shift(1)`:** A záróár azonnal a legutolsó időbélyegben kerül az input tenzorba.
2. **Szűkített Időablak és Horizont:**
   - **`seq_len = 4`** (10 helyett) ➔ 3 új gyertya a teljes ablak 75%-át adja!
   - **`max_bars = 3`** (10 helyett) ➔ Valódi 3-báros skalp célárak és időstop.
3. **Zero-Lag Price Action Streak Guard a döntési rétegben (`tra_tcn_mtf.py`):**
   ```python
   if tf in ("1m", "2m", "3m") and len(sub_df) >= 3:
       is_streak_3_red = (c_0 < o_0) and (c_1 < o_1) and (c_2 < o_2) and (c_0 <= c_1 <= c_2)
       is_streak_3_green = (c_0 > o_0) and (c_1 > o_1) and (c_2 > o_2) and (c_0 >= c_1 >= c_2)

       if is_streak_3_red:
           if sig == 'LONG':
               bull_votes = max(0, bull_votes - 1)
               sig = 'HOLD'
           if p_short >= p_long - 0.02 or (c_0 - c_2) <= -0.35 * atr_val:
               sig = 'SHORT'
               bear_votes += 1
       elif is_streak_3_green:
           if sig == 'SHORT':
               bear_votes = max(0, bear_votes - 1)
               sig = 'HOLD'
           if p_long >= p_short - 0.02 or (c_0 - c_2) >= 0.35 * atr_val:
               sig = 'LONG'
               bull_votes += 1
   ```
4. **Relatív Dominancia Döntési Küszöb:**
   $$\Delta_{\text{dir}} = P_{\text{long}} - P_{\text{short}}$$
   - LONG ha $\Delta_{\text{dir}} \ge +0.015$ és $P_{\text{long}} > P_{\text{short}}$ és ($P_{\text{long}} \ge 0.31$ vagy $\Delta_{\text{dir}} \ge 0.035$).
   - SHORT ha $\Delta_{\text{dir}} \le -0.015$ és $P_{\text{short}} > P_{\text{long}}$ és ($P_{\text{short}} \ge 0.31$ vagy $\Delta_{\text{dir}} \le -0.035$).

---

## 5. Lépésről-Lépésre: Új Instrumentum Építése (Pl. EURUSD, US500, BTCUSD)

Amikor új instrumentumot készítünk:

### 1. Lépés: Adat-előkészítés
```bash
# Nyers gyertyák és tickek elhelyezése
/data/dev/LGB_copilot_system/RAW_CSV/{SYMBOL}/
```

### 2. Lépés: Rabiner Causal HMM Tréning és Kalibráció
```bash
python3 /data/LGBM_copilot/src/train_rabiner_hmm.py --symbol {SYMBOL}
# Kimenet: /data/LGBM_copilot/models/hmm/{SYMBOL}_hmm_v1.pkl
```

### 3. Lépés: Zero-Lag Fast Micro MTF TRA-TCN Tréning (1m, 2m, 3m, 5m, 10m)
```bash
python3 /data/LGBM_copilot/src/train_fast_micro_tra_mtf.py --symbol {SYMBOL} --tf all --trials 8 --epochs 6
# Kimenet: /data/LGBM_copilot/models/tra_tcn_rag_{TF}_{SYMBOL}.pt
#          /data/LGBM_copilot/models/tra_tcn_scaler_rag_{TF}_{SYMBOL}.pkl
```

### 4. Lépés: Konfiguráció és Bróker Pontértékek (`instrument_config.py`)
Állítsd be a szimbólum specifikus pontosságot (`_Digits`), minimális spreadet, bracket és grid távolságokat:
- **US500:** `point=0.01, digits=2, bracket_pts=100 (1.0 pt), grid_min_dist=100 (1.0 pt), max_spread=1.00`
- **EURUSD:** `point=0.00001, digits=5, bracket_pts=15 (1.5 pip), grid_min_dist=20 (2.0 pip), max_spread=0.00015`
- **XAUUSD:** `point=0.01, digits=2, bracket_pts=100 ($1.00), grid_min_dist=100 ($1.00), max_spread=0.45`
- **BTCUSD:** `point=0.01, digits=2, bracket_pts=1000 ($10.00), grid_min_dist=1000 ($10.00), max_spread=15.0`

### 5. Lépés: 4-Szintű Tudástári és Archívum Regisztráció
Minden sikeresen betanított instrumentumot kötelező azonnal rögzíteni a központi regisztrátorral:
```bash
python3 /data/LGBM_copilot/src/register_instrument_model_system.py --symbol {SYMBOL}
```
Ez automatikusan elvégzi:
1. **Fizikai biztonsági mentés:** `/data/LGBM_copilot/backup_models/{SYMBOL}_optuna_verified/`
2. **CortexDB:** `doc_verified_models_{symbol}_optuna_tra_tcn_ensemble`
3. **MegaMemory Tudásgráf (`knowledge_graph.db`):** `{symbol}-optuna-verified-model-ensemble` csomópont és relációk
4. **YantrikDB (`yantrikdb_cognitive`):** Kognitív csomópont és szemantikus memória

### 6. Lépés: Indítás és Ellenőrzés
```bash
INSTRUMENT={SYMBOL} bash /data/LGBM_copilot/tv_hmm_start.sh restart
bash /data/LGBM_copilot/tv_hmm_start.sh status
```
Ellenőrizendő:
- Bridge: `[Bridge] ✅ Kezdeti HMM állapot inicializálva`
- HMM Panel: `[HMM Viz] ✅ Előzmények sikeresen inicializálva a panel grafikonjaiban!`
- Advisor: Mind az 5 modell betöltve, és a Horizons tábla élőben követi a piacot (nem ragad le CHOP/FLAT-ban).
- 3 ellenkező irányú gyertya esetén a modell azonnal irányt vált vagy HOLD-ra ugrik, soha nem ragad bent ellentétes pozícióban.

---

## 7. KERESKEDELMI VÉGREHAJTÁS ÉS CHARTHÚZÁS SZABÁLYAI (2026. NOVEMBER 20.)

### A. Forex vs Index/Nemesfém Végrehajtási Filozófia
1. **Forex Párok (EURUSD, GBPUSD stb.):**
   - **Tilos a kétirányú OCO Bracket (Stop + Limit straddle) alkalmazása:** A szűk spread (0.1–0.3 pip) miatt a bróker minimális stop/freeze távolsága aránytalanul messzire kényszerítené ki a szinteket.
   - **Hagyományos Direct Market / Single Limit elv:** A kereskedési panel automatikusan `DIRECT` módba vált Forex pároknál. A gyorsgombok közvetlen piaci megbízást (`MARKET_BUY` / `MARKET_SELL`) küldenek be (`m_trade.Buy()`, `m_trade.Sell()`), azonnali végrehajtással.
   - A `TRAP BOTH` gomb Forexen automatikusan inaktiválva van.
2. **Indexek és Nemesfémek (US500, XAUUSD):**
   - A nagyobb volatilitás és pontérték miatt a kétoldali OCO Bracket (`FIRE|dir|lot|dist`) és a `TRAP BOTH` megengedett és aktív marad.

### B. Lightweight Charts Pending Vonalvezérlés és Anti-Snapback Szabályok
1. **Ticket-alapú Követés (`_sync_pending_lines_by_ticket`):**
   - A chart pending vonalai szigorúan az MT5 egyedi jegyszámához (`ticket`) kötődnek (`dict[ticket -> line]`), sosem tömbpozícióhoz (`i`).
   - Megszűnik a vonalak felcserélődése és duplikálódása megbízás-átrendeződés esetén.
2. **Célár-alapú Anti-Snapback Zárolás:**
   - Húzáskor a vonal 3 másodpercig zárolt (`_drag_lock_until`).
   - A zár kizárólag akkor old fel korábban, ha az MT5-ből érkező tick ára megegyezik a húzott célárral (`abs(p - target_p) <= tol`). Régi tick nem bánthatja a vonalat.
3. **MT5 EA `10025` Hiba Megelőzés:**
   - Ha a módosítani kívánt ár egybeesik a nyitóárral (`abs(cur_open - new_price) < 0.5 * tick_size`), az EA nem küld módosítást a brókernek, elkerülve a retcode `10025` "skipped as it changes nothing" hibákat.


---

## 8. Tactical Duelist `ResMLP_LN_v2` & Kosármenet-RL Multi-Asset Adaptáció (2026-12-09)

A [DUELIST_RESMLP_KOSARMENET_RL_BLUEPRINT.md](file:///data/LGBM_copilot/docs/DUELIST_RESMLP_KOSARMENET_RL_BLUEPRINT.md) szerint minden új Major Index és Major Forex adaptációnál kötelező:
1. **`px_scale` + `tick_value` normalizálás**:
   - **Major Index (`US500`, `NAS100`, `GER40`)**: `px_scale` az adott index `15-30s` medián sávjához igazítva (`US500: 1.50 pt`, `NAS100: 6.0 pt`, `GER40: 5.0 pt`), `same_near = 1.0 * px_scale`, RTH Killzone-fókusz, aréna `tick_value` + jutalék paraméterezése `train_adversarial_duelist.py`-ban (`--symbol`).
   - **Major Forex (`EURUSD`, `GBPUSD`, `USDJPY`)**: `px_scale = 0.0008` (`USDJPY: 0.08`), `spr_norm <= 0.18` (`<= 1.4 pip`), **csak Direct Market + Single Limit**, LDN+NY overlap sáv.
2. **Szimbólum-elkülönített fájlok**:
   - Alapháló + Horgony: `models/tactical_duelist_ppo_{SYMBOL}.pt` és `models/tactical_duelist_anchor_replay_{SYMBOL}.npz`
   - Élő öntanulás: `models/tactical_duelist_live_{SYMBOL}.pt` és `state/tactical_duelist_replay_{SYMBOL}.npz`
   - Soha nem írhatja felül a már validált `XAUUSD` súlyokat vagy replay buffert.
