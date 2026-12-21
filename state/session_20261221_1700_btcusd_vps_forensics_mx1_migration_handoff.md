# Session Handoff — BTCUSD VPS Forenzika, Adatminőségi Ítélet & `mx-1` HP Z440 Migráció (`2026-12-21 17:00 CET`)

- **Closed:** `2026-12-21T17:00:00+01:00`
- **Instrument:** `BTCUSD` (strictly DEMO account `53141920`, `ICMarketsEU-Demo`)
- **Previous Handoff:** [session_20261218_1715_btcusd_v5_c1_big_corpus_tv_fix_close_handoff.md](file:///data/LGBM_copilot/state/session_20261218_1715_btcusd_v5_c1_big_corpus_tv_fix_close_handoff.md)
- **JSON Snapshot:** [btc_fa_lgbm_mcts_session_memory_20261221_close.json](file:///data/LGBM_copilot/state/btc_fa_lgbm_mcts_session_memory_20261221_close.json)

---

## 1. Adatminőségi Ítélet: VPS (KUKA) vs Helyi `Jules` Z440 (HASZNÁLHATÓ)

### A) Contabo VPS (`vmi2665315` / `5.189.163.88`) — **HASZNÁLHATATLAN / KUKA**
- **Hardver:** `8 vCPU` AMD EPYC (KVM), `24 GB` RAM, **ZÉRÓ hardveres GPU** (`VGA Device 1234:1111`).
- **Ítélet:** Kereskedési benchmarkként **nem használható** — leszerelésre kijelölve.
- **2 kritikus üzemi gyökérok:**
  1. **48,5 óra vak repülés (halott NSA/SIGINT Deep-L2):** a `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` **`2026-12-19 15:50 CET`-kor leállt** (`nsa_sigint.fresh = False`, `age_s = 174476.27`, `nn_ob.nn_fresh = False`). A `scalper_watchdog.py` nem felügyelte, így a 62-dim Dual-Head Parancsnok 2 teljes napon át orderbook, Futures lead-lag és `BLITZ_TREND` nélkül próbált kereskedni (`dec. 20. 09:00–14:59`: 6 óra, `0` kötés egy `+$530`-es rali alatt).
  2. **CPU-dugulás (`load 8.52`) szoftveres grafika miatt:** `advisor_window.py` **`103.0%` CPU**, `terminal64.exe` ~`100%`, `wineserver` **`53.5%`**, `hmm_viz_panel.py` **`35.6%`**, `copilot_panel.py` **`30.7%`**, `indicator_panel.py` **`20.8%`**, `QtWebEngineProcess` **`17%`**, `tv_chart_standalone.py` **`7.9–12%`**. Következmény: folyamatos `15+ mp`-es MT5 EA tick-kimaradások (`watchdog.log`, pl. `2026-12-21 15:09–15:18` percenként 2–3×) és 45 mp-enkénti `tv_chart` JS-hibák (`chart_errors.log`, `717 KB`).
- **Csak referenciaként rögzített 47,5 órás vak/akadozó VPS futás (`2026-12-19 16:40 → 2026-12-21 16:18 CET`):**
  - *FIGYELEM:* záráskor a VPS `smc_live_trader.py` (`PID 1466740`) **még futott** (`trading_enabled = True`, `Balance = $3,158,160.11`, `Equity = $3,158,160.63`, `1` nyitott `BUY` `+$0.53`). Leállítása a következő szezon `P1` lépése!
  - `61` epizód (`flat → open → flat`): `31W / 30L` (`50.8%`), `SumWin = +$22.17`, `SumLoss = -$28.72`, `Net = -$6.55`, `PF = 0.77`, `MaxDD = $8.62`, `0` SL reset.
  - `AvgWin = +$0.72` (`AvgMFE = +$1.06`, `AvgHold = 884s`), `AvgLoss = -$0.96` (`AvgMFE = +$0.27`, `AvgMAE = -$0.97`, `AvgHold = 735s`), `R:R = 0.75`.
  - `maxPend = 0`, ~92%-ban `maxPos = 1`, `pb_switches = 6153` (`~128/ó`), `10` db `T0_WAVE` (átlag `+$0.60`), `0` db `T1_3+` / `T2_8+`.
  - `11/30` vesztes epizód járt korábban `+$0.40 .. +$0.71` profitban mielőtt bukóba fordult (`-$1.12 .. -$1.53`); `17/30` vesztes sose járt `+$0.20` felett (DOA); `11` db `MFE >= $1.00` nyerő átlag `$0.59`-et adott vissza.
- **KIZÁRÓLAGOS MENTENDŐ ÉRTÉK a VPS-ről (lekapcsolás előtt kötelező!):**
  - `/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl` (`544.5 MB`, `2026-12-14 23:51 → 2026-12-19 15:50 CET`, ~5 nap). Áthúzás után **gap- és integritás-ellenőrzés kötelező** a tanítás előtti használathoz!

### B) Helyi `Jules` Workstation (`HP Z440`) — **FOLYAMATOS, HASZNÁLHATÓ BENCHMARK**
- **Hardver:** `Intel Xeon E5-2673 v4` (**20 mag / 40 szál**, `2.30 GHz`), **`64 GB` RAM (`8×8 GB`)**, **`Quadro P4000` (8 GB) + `Quadro P2000` (5 GB)**.
- **Ítélet:** Folyamatos, lagmentes, megbízható mérések (éjszakai DEMO futások + tiszta offline OOS aréna).
- **Dec. 18–19 fejlesztési mérföldkő (`v5 C1 → v6.5`):**
  - `v5 C1` → `v6.0`: Dev `-$3.65 → -$1.21`, Blind Holdout `-$20.28 → -$17.91` (`3/6`).
  - `v6.1`: Dev `+$10.79` (`2/6`, `DD $19.57`, `WR 61.7%`, `R:R 0.82`) / Holdout `+$14.24` (`4/6`, `DD $18.75`, `WR 51.3%`, `R:R 1.02`).
  - `v6.2`: Dev `+$13.07` (`2/6`, `DD $18.48`) / Holdout `+$12.41` (`4/6`, `DD $14.99`, `WR 56.1%`, `R:R 0.82`).
  - `v6.3`: Dev `+$25.65` (`3/6`, `DD $25.07`) / Holdout `+$14.71` (`5/6`, `DD $16.50`, `WR 59.3%`, `R:R 0.78`).
  - **`v6.4 → v6.5` (aktív):**
    - [btc_commander_v6_4_holdout_report.json](file:///data/LGBM_copilot/state/btc_commander_v6_4_holdout_report.json): **`+$17.20`** (`5/6` pozitív ablak, `DD $16.50`, `WR 59.5%`, `R:R 0.78`).
    - [btc_commander_v6_5_dev_report.json](file:///data/LGBM_copilot/state/btc_commander_v6_5_dev_report.json): **`+$20.38`** (`2/6` pozitív ablak, `DD $25.02`, `WR 48.7%`, `R:R 0.68`).
    - `v6.4.1–v6.5` Auto Wingman ([btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py)): 1:1 pilóta-támogató pending-létra, `PILOT_PEND_FOLLOW`, `REARGUARD_SHIELD`, `WINGMAN_RES_EXIT`.
- **Helyi éjszakai/nappali tiszta bot DEMO eredmények (`53141920`, [grid55_analytics.csv](file:///data/LGBM_copilot/logs/grid55_analytics.csv)):**
  - `2026-12-18 02:00 → 07:33` (`v5 C1`, 5,5 ó, alvás): **`+$5.77`** (`64.2% WR`, `R:R 0.62`, `0` SL reset).
  - `2026-12-18 19:11 → 22:54` (`S05`, 3,72 ó, esti chop): **`-$9.87`** (`DD $14.15`, `maxPos=3`; `19:00–20:59`: `-$10.81`, `8W/15L`, `34.8% WR`), majd **57 perc MT5 EA TCP 5556 kiesés** (`22:55 → 23:52`).
  - `2026-12-18 23:53 → 2026-12-19 08:59` (`S06a`, 9,09 ó, éjszakai alvás): **`+$3.13`** (`DD $5.07`, `maxPos=2`, `maxPend=1`; `02:00–02:59` `+$759` BTC rali: **`+$7.12`**, `85.7% WR`, de `maxPos=1`; `03:00–08:59` drift: `-$0.10`, `22W/11L`).
  - `2026-12-19 10:00 → 10:59` (`S06c`, 1 ó, lapos BTC `+$9.9`): **`-$4.82`** (`0W/5L`).
  - `2026-12-19 09:00–09:59` & `11:00–12:49` (**Ember + Szárnysegéd**): **`+$36.70`** (`T3_18+ +$30.13`, `maxPos=39`) & **`+$31.27`** (`DD $27.06`).
  - Helyi Deep-L2 SIGINT korpusz: **`425 MB`** ([btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl](file:///data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl)).

---

## 2. Igazolt Parancsnok-stratégiai hibák (VPS-től függetlenek!)

Ezeket a tiszta offline OOS aréna **és** a helyi `Jules` futások is egyértelműen bizonyítják — fizikai gépen is megmaradnak, amíg nem javítjuk:

1. **Felesleges belépések oldalazásban/chopban:**
   - OOS `4_CHOP_RANGE`: **`-$14.64`** (`BLITZ_RAID_L1` `-$11.40`, `31.8% WR`), `H3_TREND_DOWN`: **`-$11.65`**.
   - Helyi élő: `12-18 19:00–20:59` (`34.8% WR`, `-$10.81`) és `12-19 10:00` (`0W/5L`, `-$4.82`).
2. **Rossz kilépés & fordított `R:R` (`0.68–0.78`):**
   - `CMD_HARD_COUNTER_CUT` + `CMD_FLANK_PRUNE` vérzés: **`-$155.56`** (`v6.4` Holdout: `86` cut `-$128.08`, átlag `-$1.49` + `22` prune `-$27.48`) és **`-$179.78`** (`v6.5` Dev: `84` cut `-$153.17`, átlag `-$1.82` + `17` prune `-$26.61`), miközben a nyerőket a `T0_WAVE_TP` / `BASKET_TRAIL` átlag `+$0.95–$1.35`-nél zárja.
   - A `btc_l4_units_exec_fa_lgbm_mcts.py` `cut_thr_macro` `-$2.20`-ig, `cut_thr_abs` `-$2.60`-ig engedi szaladni a veszteséget.
   - Korai `BE-SL` pajzs hiánya (`+$0.35..$0.40` csúcsnál) → nyerő irányok bukóba fordulnak (VPS: `11/30` bukó járt `+$0.40..+$0.71`-ben).
   - Lassú `DOA` vágás (VPS: `17/30` bukó sose járt `+$0.20` felett, átlag `735s` tartás) + `MFE >= $1.00` nyerők nagy visszaadása (átlag `$0.59`).
3. **Trendek alul-kihasználása & playbook-rángatás:**
   - Önálló módban `maxPos = 1` még `+$759`–`+$1,295` trendralin is (dec. 19. `01:00–03:00`).
   - Túlzott `pb_switches`: `500–1,007` váltás / 6 óra (21–43 mp-enként).
   - `6_LIVE_DEC15_L2` ablakban **`0` kötés regresszió** `v6.4/v6.5`-ben (`AZINCOURT_HOLD: 8,058 / 9,000` tick), miközben `v6.3`-ban ugyanitt `+$8.76` volt.

---

## 3. Konkrét technikai / üzemeltetési bugok

1. **`tv_chart_standalone.py`:** 45 mp-enként `Uncaught TypeError: window.*.series.attachPrimitive(...) / setMarkers(...) is not a function` → `chart_errors.log` spam + `exit 137` crash (`2026-12-19 14:34`).
2. **`advisor_window.py`:** `103%` CPU pörgés hardveres GPU nélküli környezetben.
3. **`scalper_watchdog.py`:** nem felügyeli és nem indítja újra a `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` daemont, és nincs automata MT5 EA TCP `5556` reconnect / riasztás.
4. **`btc_eval_multiday_oos_arena.py`:** `224` offline teszt-sor (relatív `ts`, pl. `1015.7`) beleírt az élő [copilot_decisions_BTCUSD.jsonl](file:///data/LGBM_copilot/logs/copilot_decisions_BTCUSD.jsonl)-be (csak az experience log volt izolálva!).
5. **`human_feedback_log.jsonl`:** ugyanaz a `seq` minden újraindításkor újra-rögzül (`10×` helyben `seq: 1797551390845`, `8×` VPS-en `seq: 1796237800964`).

---

## 4. Új fizikai 24/7 demókereskedő gép (`mx-1`, HP Z440) hardver-audit & terv

- **Elérés:** LAN `mx-1` (`192.168.1.105`) / Tailscale `mx-1-tailscale` (`100.118.197.74`), user `misi`, kulcs `~/.ssh/id_ed25519`.
- **OS:** Debian 12 Bookworm / MX Linux (`6.1.0-35-amd64`).
- **CPU:** **`Intel Xeon E5-2640 v4`** — **10 mag / 20 szál**, `2.40 GHz` base, **`3.40 GHz` max turbo**, `ondemand` governor (`1.20 GHz` idle), **`23–24°C` mag / `31°C` package**.
  - **Döntés:** **MARAD az `E5-2640 v4`!** Nem cseréljük `2618L`/`2628L`/`2650L`-re, mert az MT5 élő + Wine + Python GIL egyszálas órajel-érzékeny (`2628L` `2.4 GHz` / `2650L` `2.5 GHz` max turbo 26–30%-kal lassabb lenne!).
- **RAM:** jelenleg **`64 GB` (`4×16 GB`)**. Későbbi terv: RAM-csere `Jules`-szel (`Jules`: `4×16 GB` = 64 GB Quad-Channel + 4 szabad slot; `mx-1`: `Jules` `8×8 GB`-jának fele = `4×8 GB` = 32 GB Quad-Channel).
- **GPU:** `NVIDIA NVS 310` (`GF119`, `nouveau`, `42°C`, 19W) — egyelőre marad (nincs CUDA driver).
- **Tárhely:** `120 GB` (`111.8 GiB`) Intenso SATA SSD (`/` `54 GB` szabad, `/home` `30 GB` szabad) + **felhasználó most szereli be mellé a `250 GB`-os SSD-t `/data`-nak!**

---

## 5. Következő Szezon Prioritások (`P1 → P4`)

1. **`P1` — `mx-1` 250 GB SSD + VPS mentés/leállítás + tiszta `mx-1` telepítés:**
   - `mx-1` új `250 GB` SSD formázása és csatolása `/data`-nak (`fstab`).
   - VPS `544.5 MB` Deep-L2 SIGINT korpusz lementése (`Jules`-re / `mx-1`-re) + gap/integritás-audit.
   - VPS `smc_live_trader.py` (`PID 1466740`), `scalper_watchdog.py` és MT5/GUI-k tisztán leállítása.
   - Tiszta `mx-1` demókereskedő stack telepítése (CPU Python venv, Wine + MT5, `/data/LGBM_copilot`, `btc_nsa_sigint_orderbook` watchdog-felügyelettel, logrotáció).
2. **`P2` — Technikai/üzemi bugfixek:**
   - `tv_chart_standalone.py` `attachPrimitive`/`setMarkers` JS crash fix + `advisor_window.py` CPU terhelés kivizsgálás/csökkentés.
   - `scalper_watchdog.py` SIGINT daemon őrzés + MT5 EA TCP `5556` reconnect riasztás.
   - `btc_eval_multiday_oos_arena.py` decision log izolálása + `human_feedback_log.jsonl` `seq` dedupe.
3. **`P3` — Parancsnok `v6.6` sebészeti fejlesztés (szigorúan 6+6 Dev + Vak Holdout OOS kapun mérve):**
   - Korai `BE-SL` pajzs (`+$0.35–$0.40` csúcsnál `BE + $0.05`).
   - Gyorsabb `DOA` + feszesebb `HARD_COUNTER_CUT` (`-$1.15..-$1.35` ATR-arányos plafon).
   - Valós `mh_eff_30m` / `mh_eff_60m` + 2-bukó utáni chop-cooldown (`BLITZ_RAID_L1` szűrés).
   - BE-SL védett `BLITZ_PYRAMID_L2` trend-skálázás + `T0_WAVE_TP` ne vágja le túl korán a trendnyerőt.
   - L2 hiszterézis növelése (`pb_switches` csökkentése) + `6_LIVE_DEC15_L2` `0`-trade regresszió javítása.
4. **`P4` — Tiszta Deep-L2 korpusz összevonás & újratanítás:**
   - `Jules` (`425 MB`) + gap-ellenőrzött VPS (`544.5 MB`) összefésülése → 30-dim TCN (`btc_ob_seq_net.pt`) + Parancsnok újratanítás & `B2` vs `B1` vak A/B kapu.
