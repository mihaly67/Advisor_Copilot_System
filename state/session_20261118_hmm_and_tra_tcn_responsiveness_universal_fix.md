# Session 2026-11-18: HMM és TRA-TCN Reszponzivitási Gyökérok Feltárás és Univerzális Tudástár Javítás

## 1. Kontextus és Problémafelvetés
Éles US500 tesztelés során két kritikus hibát azonosított a felhasználó:
1. **HMM horizontok:** Az 5m és 10m horizontok indokolatlanul folyamatosan CHOP/FLAT állapotban ragadtak.
2. **TRA-TCN 1m reszponzivitás:** 3 egymást követő határozott 1 perces eső (short) gyertya után is a modell megingathatatlanul LONG-ban maradt, ami skalpolásnál elfogadhatatlan fáziskésést okozott.

A felhasználói elvárás:
- A modellrendszer készítésének módszertanát úgy kell javítani a teljes tudástárban (Cortex, MegaMemory KG, YantrikDB, markdown specifikációk), hogy az **bármely instrumentumra (US500, EURUSD, BTCUSD, XAUUSD)** érvényes és reprodukálható legyen.

## 2. Azonosított Gyökérokok és Megoldások

### A. HMM: Miért ragadt FLAT-ban 5m/10m-en?
* **Chapman-Kolmogorov propagáció hiánya:** A korábbi kód az 5m és 10m horizontokon nem a Markov átmeneti mátrix hatványozását számolta, hanem egy heurisztikus makró küszöböt (`diff_15 <= -0.0020`, `ret_15 <= -0.0035`). Mivel US500-on a 15 perces elmozdulás ritkán érte el a fix 25 pontot, a modell mereven `RANGE`-nek látta a piacot, és hardkódolt `p_chop = 0.44, p_long = 0.28, p_short = 0.28` (CHOP/FLAT) értéket adott.
* **Javítás:**
  1. Chapman-Kolmogorov állapotpropagáció: $\gamma_{t+k} = \gamma_t \cdot P^k$, ahol $k \in \{5, 10, 15\}$.
  2. ATR-normalizált impulzus fúzió: 60% Markov eloszlás + 40% ATR-rel normalizált short/long lendület.
  3. Statikus pont/dollár határok azonnali megszüntetése, átállás dinamikus ATR-skálázásra ($\Delta P / \text{ATR}$).

### B. TRA-TCN 1m: Miért maradt LONG-ban 3 short gyertya után?
* **A `shift(1)` fáziskésés:** A feature pipeline végén lévő `feat.shift(1)` miatt az élő modell soha nem látta az éppen lezárult legfrissebb gyertyát.
* **Túl hosszú simítások:** A 10–20 perces mozgóátlagok (`ret_10`, `ret_20`, `cmo_14`) és a 10-es szekvenciahossz miatt 8 korábbi zöld gyertya után 2-3 piros gyertya súlya elenyészett.
* **Javítás:**
  1. Gyors idősíkokra (1m, 2m, 3m) betanítottuk a 10 ultra-gyors mikro-feature készletet (`FAST_MICRO_FEATURES`: `ret_1, ret_2, ret_3, body_ratio, close_pos, candle_streak_3, instant_accel, flow_delta, laguerre_fast, atr_pct`).
  2. Szekvenciahossz minimalizálása: `seq_len = 4, max_bars = 3`, zéró lag (`shift(0)`).
  3. **Zero-Lag Streak Guard:** Ha 3 egymást követő gyertya piros, a Long szavazat azonnal és kényszerítve 0-ra vált (`bull_votes = 0`). A konszenzus azonnal átbillen SHORT-ba vagy FLAT-ba.

## 3. Ellenőrzött Verifikáció
- Szimulált 3 short gyertya esés: Konszenzus azonnal átváltott `SHORT`-ra (Agreement: 0 Long, 3 Short, 2 Hold).
- Éles stack újraindítva: Minden modul (Bridge, MT5, TV Chart, HMM Panel, Trading Panel, Indicator, Advisor, Watchdog) stabilan fut.
