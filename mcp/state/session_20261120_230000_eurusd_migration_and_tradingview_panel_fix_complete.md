# SESSION ARCHIVE: EURUSD 3RD GEN MIGRATION & TRADINGVIEW PENDING/PANEL UNIVERSAL FIX
**Dátum:** 2026-11-20 23:00 CET  
**Státusz:** TELJESEN KÉSZ, DOKUMENTÁLVA ÉS VERIFIKÁLVA  
**Érintett Instrumentumok:** EURUSD, US500, XAUUSD  

---

## 1. VEZETŐI ÖSSZEFOGLALÓ

A 2026. november 20-i kereskedési session során négy kulcsfontosságú mérföldkövet értünk el:
1. **US500 HMM & TRA-TCN reszponzivitás javítása:** Megszüntettük a túlzott inerciát (beragadást), elérve a ~4.5 báros átlagos tartózkodási időt.
2. **XAUUSD módszertani paritás:** Az aranyra is kiterjesztettük a multi-start EM és Sinkhorn TRA router architektúrát.
3. **EURUSD 3. Generációs teljes gyártósor és élesítés:**
   - 60,000 M5 báron tanított 5-start Rabiner HMM modell (`EURUSD_hmm_v1.pkl`).
   - 5-idősíkos (1m, 2m, 3m, 5m, 10m) TRA-TCN Sinkhorn Router MTF modellcsalád 10 Zero-Lag Micro-Feature-rel.
   - OOS Win Rate: 5m: **54.76%**, PF: 1.20 | 1m: **51.62%**, PF: 1.14 | 2m: **50.94%** | 3m: **51.47%**.
   - Sikeres betöltés és online verifikáció Quadro P4000 GPU-n.
4. **TradingView Standalone Chart és Kereskedelmi Panel Pending Vonal & Végrehajtás Gyökeres Javítása:**
   - Feltártuk és kijavítottuk a pending vonalak elcsúszását, snapback beragadását, ticket-összekeveredését és az MT5 `10025 no changes` hibát.
   - Forex / EURUSD specifikus **DIRECT MARKET** adaptációt építettünk a panelbe, megszüntetve a Forexen értelmetlen kétirányú OCO Bracket korlátait.

---

## 2. EURUSD 3. GENERÁCIÓS ARCHITEKTÚRA ADATOK

### A. HMM Rezsiváltó Motor
- **Modell fájlok:** `/data/LGBM_copilot/models/hmm/EURUSD_hmm_v1.pkl` és `models/EURUSD/EURUSD_hmm_v1.pkl`
- **Tanító adathalmaz:** 60,000 M5 gyertya (IC Markets valós adatok)
- **Log-Likelihood:** -382,839.65 (5-start Multi-EM konvergencia)
- **Inercia-fékezés:** `max_diag = 0.80` $\rightarrow$ Átlagos várható tartózkodási idő: **4.3 – 5.0 bár (~21–25 perc)**.
- **Állapot-eloszlás:** S0 (Normal/Bull): 37.8%, S1 (Sideways/Range): 31.2%, S2 (High-Vol/Bear): 31.0%.

### B. MTF TRA-TCN Sinkhorn Hálózat
- **Feature Set:** `FAST_MICRO_FEATURES` (10 Zero-Lag mikromutató: ret_m1, ret_m5, hl_spread, tick_momentum, flow_delta, micro_sr_dist, secondary_sr_dist, tertiary_sr_dist, pulse, mfi).
- **Hálózati hiperparaméterek:** `seq_len = 4`, `max_bars = 3`, 3-fejes Sinkhorn TRA Router, TCN blokkok Residual csatlakozással, Dropout = 0.15.
- **Mentési útvonal:** `/data/LGBM_copilot/models/tra_tcn_rag_{tf}_EURUSD.pt` és `.pkl`
- **Biztonsági mentés:** `/data/LGBM_copilot/backup_models/EURUSD_high_winrate_models/`

---

## 3. TRADINGVIEW PENDING ORDER & DRAG HIBAFELTÁRÁS ÉS JAVÍTÁS

### A. Gyökérokok Elemzése (Root Cause Analysis)
1. **Positional Index vs Ticket Tracking Bug:**
   - A `tv_chart_standalone.py` korábbi `_sync_lines` implementációja a pending vonalakat a beérkező tömb indexe (`i = 0..n`) alapján térképezte fel.
   - Amikor az MT5-ben egy megbízás módosult (`OrderModify`), az MT5 belső `OrdersTotal()` sorrendje átrendeződött. Emiatt a vonalak szerepet cseréltek, a lockok rossz jegyre vonatkoztak, és a chart duplikálta a vonalakat.
2. **Anti-Snapback Tolerancia Hiba:**
   - Az MT5 visszaigazolási ellenőrzése korábban `abs(p - line.price) < 2e-4` volt.
   - EURUSD-n a `2e-4` értéke 20 pont (2 pip). Bármely 2 pipnél kisebb húzás esetén a beérkező régi tick azonnal feloldotta a zárat és visszarántotta a vonalat az eredeti szintre!
3. **MT5 EA Auto-Clamp Vonal-Összeolvadás és Error 10025:**
   - Az EA `ModifyPendingOrderPrice` függvényében az auto-clamp logika a bidhez túl közel húzott BUY LIMIT rendeléseket kényszerítve a `bid - min_dist` (EURUSD-n `1.09613`) szintre nyomta.
   - Amikor a felhasználó több szintet is a piac felé próbált húzni, az EA mindegyiket `1.09613`-ra kényszerítette, így a megbízások egymásra olvadtak egyetlen vonallá.
   - Újabb húzási kísérletnél az EA megpróbálta ugyanarra az árra (`1.09613`) módosítani a már ott lévő ordereket $\rightarrow$ MT5 retcode `10025 no changes` ("skipped as it changes nothing").

### B. Elvégzett Javítások
1. **`tv_chart_standalone.py` — Ticket-alapú Vonalvezérlés (`_sync_pending_lines_by_ticket`):**
   - Létrehoztuk a `_ticket_to_line_pl`, `_ticket_to_line_ps`, `_ticket_to_line_sl`, `_ticket_to_line_ss` szótárakat.
   - Minden egyes vonal permanensen a valós MT5 ticketjéhez van kötve.
   - A zár feloldása mostantól szigorúan a célárral vet össze: `abs(p - target_p) <= tol` (EURUSD-n 0.00003, US500-on 0.05).
2. **MT5 EA (`Merkava_Behavioral_Profiler_v3.0_Online.mq5`):**
   - `ModifyPendingOrderPrice`: ha `abs(cur_open_price - new_price) < tick_size * 0.5`, nem indít módosítást, felszámolva a `10025` hibát.
   - Újrafordítva `MetaEditor64.exe` CLI-vel: 0 errors, 0 warnings.

---

## 4. KERESKEDELMI PANEL: ADAPTÍV INSTRUMENTUM MÓD (DIRECT VS BRACKET)

### A. A Forex / EURUSD Specifikum
- Forexen a spread rendkívül szűk (0.1–0.3 pip). A kétirányú OCO Bracket (Stop + Limit straddle) óriási távolságot igényelt a bróker Stop/Freeze szintjei miatt, és Forexen nem életszerű.
- A felhasználói igény alapján EURUSD-re **hagyományos, közvetlen pozíciófoglalást** vezettünk be.

### B. Megvalósítás
- **`control_panel.py` (`_update_symbol_ui_mode`):**
  - EURUSD (és Forex párok) kiválasztásakor a Bracket spinboxok inaktiválódnak (`DIRECT`), a `TRAP BOTH` gomb kikapcsol.
  - A gombok szövege: **`BUY (DIRECT)`** és **`SELL (DIRECT)`**.
  - US500 és XAUUSD esetén a Bracket opciók és a TRAP gomb automatikusan aktívak maradnak.
- **`live_data.py` (`fire_buy`, `fire_sell`, `add_grid_positions`):**
  - EURUSD esetén közvetlen `MARKET_BUY|lot` és `MARKET_SELL|lot` TCP parancsot küld a bridge-en át az EA-nak.
- **MT5 EA (`ProcessChartModifyCommand`):**
  - Implementáltuk a natív `MARKET_BUY` és `MARKET_SELL` parancsokat: `m_trade.Buy()` és `m_trade.Sell()` aszinkron végrehajtással.
- **Gombnyomás védelem (Debounce):**
  - 1.0 másodperces kattintási cooldown (`_last_fire_ts`), ami megakadályozza a véletlen dupla beküldéseket.

---

## 5. RENDSZER KOMPONENS ÁLLAPOT & JÖVŐ HETI INDÍTÁS

Péntek 23:00-kor a devizapiacok zárultak. A hétvégi szünet után a rendszer az alábbi konfigurációval indul azonnal:
- **Quadro P4000 GPU:** MultiTimeframeTRATCN online motor aktív mindhárom instrumentumra (US500, XAUUSD, EURUSD).
- **ZMQ Bridge (5557/5558) & TCP Server (5556):** Folyamatosan fut.
- **TV Chart Standalone:** Ticket-alapú drag motorral és 10,000 gyertyás M1 előzménnyel él.
- **Trading Panel:** Adaptív DIRECT/BRACKET móddal és kattintásvédelemmel készen áll a hétfői piaci nyitásra.
