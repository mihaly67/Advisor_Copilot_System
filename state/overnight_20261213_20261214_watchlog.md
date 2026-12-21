# BTCUSD Fa-LGBM + MCTS + NSA/SIGINT Éjszakai 30 Perces Őrszolgálati Napló (2026-12-13 22:59 → 2026-12-14 05:00 CET)

## 22:59 CET — Kiinduló Alapállapot & Tehetetlenség-Kalibráció
- **Mért rendszertehetetlenség:**
  - `CLOSE_POS -> HUD Ack` RTT (6 élő zárásból): `413–640 ms` (átlag **`491.5 ms`**, csúcs **`640 ms`**)
  - ZMQ `5557` tick jitter: `7.0/s`, átlag `157.7 ms`, `p95=406.2 ms`, `max=481.4 ms` (teljes reakció-tehetetlenség: **`0.55–1.0 s`**)
  - IC Markets `19,932` minta (`166.1` perc) árfolyam-ugrások: `0.5s` `p99=$10.5 / p99.9=$24.7 / max=$66.9`; `1.0s` `p99=$12.8 / p99.9=$35.9 / max=$94.1`; spread medián `$5.0` (`p99=$12.5`).
- **Alkalmazott védelmek:** `>= 0.55s` RTT-padló (`ema_rtt_sec`), L5 csali `d_abort >= $42.0` (`Turbo >= $48.0`), `d_pull >= $56.0` (`Turbo >= $72.0`), `BtcSpearheadUnit` `15s` ellentétes piaci anti-bunker tiltás (`cd_sec >= 5.0s`).
- **Aktív daemonok:**
  - `smc_live_trader.py`: `PID 1703445` (`28.0%` pillanatnyi CPU, `tel_age_s=0.67s`)
  - `copilot_panel.py --preserve-state`: `PID 497725` (`20.8%` CPU)
  - `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py`: `PID 3728143` (`2.1%` CPU, `3/3` tőzsde élő, `age_s=0.35s`)
- **Számla & könyv:** `Balance: $18,299.18`, `Equity: $18,298.48`, `open_pos: 3 (1 BUY / 2 SELL, NetPL: -$0.70)`, `pends: 2/10` (`L5 SELL_LIMIT 0.04 @ $89.6 / 2.72 ATR`), **`0` véletlen csali teljesülés**.
- **Ütemezés:** 30 percenkénti őrjárat (`0,30 * * * *`) `2026-12-14 05:00 CET`-ig, majd `overnight_20261214_0500_summary.md` záróösszegzés a délutáni teljes értékeléshez.

---
## 23:11 CET (Őrjárat #1 — Bugfix & Újraindítás)
- **Talált & javított hiba:** A `23:00:01 CET`-es bróker-rollover / HUD-pillanatkép 1-tickes üres tömböket (`pos_tickets=[]`, `pending_tickets=[]`) küldött, ami hamis egyedi zárásokat és hamis `-2.50`-es `MANUAL_CANCEL` RL büntetéseket okozott. Beépítve `1.2s`-os (`equity != balance` védett) üres-tömb debounce a [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)-ba (`py_compile` + unit teszt `PASS`).
- **Daemonok:** `smc_live_trader.py` (`PID 1814246`, **`30.0%`** pillanatnyi CPU, `tel_age_s=0.28s`), `copilot_panel.py` (`PID 497725`, `20.8%`), `btc_nsa_sigint` (`PID 3728143`, `2.2%`, `3/3` tőzsde, `age_s=0.37s`, `21,471+` sor).
- **Számla & könyv:** `Balance: $18,299.88` (új csúcs!), `Equity: $18,298.50`, `open_pos: 1 (BUY -$1.38)`, `pends: 3/10` (`L5 BUY_LIMIT 0.04 @ $101.3 / 2.06 ATR`), **`0` véletlen csali teljesülés**.

---
## 23:41 CET (Őrjárat #2 — Ellenoldali Lot-Halmozás Javítva & Újraindítva)
- **Események (`23:11 → 23:39`):** Sikeres `HARVEST_WING` és `BTC MINIMÁLIS VESZTESÉG KOSÁRZÁRÁS` (`23:23:12` `SELL +$0.42`, `23:23:20` `SELL +$0.51`, `23:31:00` `BUY +$0.42`, `23:35:24` `BUY +$0.74`).
- **Talált & javított hiba ([btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py)):** `cur_ctr_pends == 1` mellett az L3 `allow_double_ctr` ismételten `0.02` lotos ellenoldali csapdát tudott kihelyezni (`2x 0.02 = 0.04` lot halmozás `0.02` lot nyitott `SELL` ellen). Beépítve a `cur_ctr_lots < 1.5 * lot_unit` és `max_ctr_lots` össz-lot korlát (`py_compile` + unit teszt `PASS`).
- **Daemonok:** `smc_live_trader.py` (`PID 2085552`, `36.0%` pillanatnyi CPU, `tel_age_s=0.69s`), `copilot_panel.py` (`PID 497725`, `21.4%`), `btc_nsa_sigint` (`PID 3728143`, `2.4%`, `3/3` tőzsde, `age_s=0.45s`, `25,047` sor).
- **Számla & könyv:** `Balance: $18,298.89`, `Equity: $18,295.58`, `open_pos: 2 (0 BUY / 2 SELL, NetPL: -$3.31)`, `pends: 3/10` (`L5 SELL_LIMIT 0.04 @ $85.9 / 1.95 ATR`), **`0` véletlen csali teljesülés**.

---
## 00:09 CET (Őrjárat #3 — Stabilitási & Viharvédelmi Ellenőrzés)
- **Események (`23:41 → 00:09`):** Az egyenleg `00:00:37`-kor új csúcsra (`$18,301.08`) ért (`BUY +$0.45`, `BUY +$0.19`, `BUY +$0.99`, `BUY +$0.74`), majd egy hirtelen emelkedő viharban (`47,560 → 47,919`, `atr_m1 = $84.99`) a `FLANK_PRUNE` `00:04:20`-kor katasztrófhatárnál evakuálta a `#2168589569 SELL`-t (`-$3.65`), majd `00:08:10`-kor `#2168643014 BUY` (`-$0.18`).
- **Daemonok:** `smc_live_trader.py` (`PID 2085552`, **`34.0%`** pillanatnyi CPU, `tel_age_s=0.12s`), `copilot_panel.py` (`PID 497725`, `21.6%`), `btc_nsa_sigint` (`PID 3728143`, `2.6%`, `3/3` tőzsde, `age_s=0.13s`, `28,620` sor).
- **Számla & könyv:** `Balance: $18,297.25`, `Equity: $18,295.83` (`EqDD: $3.07`), `open_pos: 2 (0 BUY / 2 SELL, NetPL: -$1.42)`, `pends: 3/10` (`L5 SELL_LIMIT 0.04 @ $210.6 / 2.48 ATR`, `pulls: 21, aborts: 8`), **`0` véletlen csali teljesülés**, `0` hiba/újraindítás szükséges.

---
## 00:39 CET (Őrjárat #4 — Stabil Gyógyulás & Online Újratanítás)
- **Események (`00:09 → 00:39`):**
  - `00:11:20`: `BTC MINIMÁLIS VESZTESÉG KOSÁRZÁRÁS` `-$8.03`-as DD-mélypontból mentette ki a 2 pozíciós kosarat (`-$0.34` / `-$1.09` realizálás, online újratanítás `Össz=1846, Retrain=True`).
  - `00:17:06`: `KOSÁR TP ELÉRVE` **`+$1.20`** (`+$0.91` + `+$0.19`, újratanítás `Össz=1866, Retrain=True`).
  - `00:22:10`: `TREND TRAILING ZÁRÁS` `+$0.54` (`SELL +$0.66`, `SELL -$0.24`).
  - `00:38:09–15`: `BUY +$0.56`, `SELL -$0.21`.
- **Daemonok:** `smc_live_trader.py` (`PID 2085552`, `39.5%` pillanatnyi / `37.6%` átlag CPU, `tel_age_s=1.13s`), `copilot_panel.py` (`PID 497725`, `21.8%`), `btc_nsa_sigint` (`PID 3728143`, `2.8%`, `3/3` tőzsde, `age_s=0.15s`, `32,194` sor).
- **Számla & könyv:** `Balance: $18,298.70` (`+$1.45` visszanyerve `00:09` óta), `Equity: $18,297.99` (`EqDD: $0.91`), `open_pos: 2 (1 BUY / 1 SELL, NetPL: -$0.71)`, `pends: 3/10` (`L5 SELL_LIMIT 0.04 @ $109.1 / 2.26 ATR`, `pulls: 34, aborts: 14`; a `cur_ctr_lots` korlát pontosan max `0.01 + 0.02`-t engedett), **`0` véletlen csali teljesülés**, `0` hiba.

---

## 01:01 CET — Délutáni Értékelési Téma Rögzítve & Élő Állapot
- **Délutáni vizsgálati napirend (felhasználói megfigyelés alapján):** A visszatekintve tisztának látszó iránytrendek vs. ténylegesen realizált profit közötti eltérés alapos elemzése — annak szétválasztása, hogy a jelenség mögött bróker/piaci algo-manőverek állnak-e a parancsnokkal szemben, vagy a rendszer korai zárásai, ellenoldali csapdái (`counter-traps`) és fedezeti húzása (`hedging drag`) magyarázzák a lemaradást. (A `05:00 CET`-es összefoglalóban külön kiemelve lesz.)
- **Daemonok:** `smc_live_trader.py` (`PID 2085552`, `37.4%` átlag CPU, `tel_age_s=0.11s`), `copilot_panel.py` (`PID 497725`, `21.8%` CPU), `btc_nsa_sigint` (`PID 3728143`, `2.9%` CPU, `3/3` tőzsde élő), `task-329` 30 perces ütemezés aktív.
- **Számla & könyv:** `Balance: $18,299.78`, `Equity: $18,298.30`, `open_pos: 1 (1 BUY / 0 SELL, NetPL: -$1.48)`, `pends: 3/10`, `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE (defcon: 2)`, **`0` véletlen csali teljesülés**.

---

## 01:09 CET (Őrjárat #5 — Tiszta Futás, Nyereséges Félóra)
- **Események (`00:39 → 01:09`):**
  - Egyedi zárások: `00:43:04` `SELL +$0.05`, `00:46:58` `SELL +$0.51`, `00:53:14` `BUY +$0.46`, `00:55:10` `SELL -$0.37`, `00:59:29` `SELL +$0.43`.
  - `01:06:21`: `BTC MINIMÁLIS VESZTESÉG KOSÁRZÁRÁS` (`MinDD: -$2.22 → Zárva: -$0.34`, 2 `BUY` pozíció: `#2168719305 -$0.90` + `#2168768485 +$0.52`), online újratanítás (`+16` minta, `Össz=1921 → 1926`, `Retrain=True`).
- **Daemonok:** `smc_live_trader.py` (`PID 2085552`, **`3.0%`** pillanatnyi / `37.4%` átlag CPU, `tel_age_s=0.65s`), `copilot_panel.py` (`PID 497725`, `25.7%` pillanatnyi / `21.9%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `5.0%` pillanatnyi / `2.9%` átlag CPU, `3/3` tőzsde, `age_s=0.33s`, **`35,772`** sor).
- **Számla & könyv:** `Balance: $18,299.41` (`+$0.71` a `00:39`-es állapothoz képest, `BalDD: $1.67`), `Equity: $18,299.41` (`EqDD: $0.18`), `open_pos: 0`, `pends: 2/10` (`L5 BUY_LIMIT 0.04 @ 47555.51`, `dist -$102.44`; `BUY_LIMIT 0.01 @ 47620.44`, `pulls: 58, aborts: 19`), `L2: BLITZ_SPEARHEAD`, `L3: SPEARHEAD_MARKET (DEFCON_1_OFFENSE)`, **`0` véletlen csali teljesülés**, `0` nem-HMM hiba/anomália.

---

## 01:29 CET — 5-Pontos Beavatkozási Javítás Élesítve + Kitörési Mutatók Naplózva
- **Alkalmazott & tesztelt (5/5 `PASS`) javítások (`L2/L3/L4`):**
  1. [btc_l2_commander_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l2_commander_fa_lgbm_mcts.py): átmeneti `SIGINT`/`idle_sec` fallback már **nem fordíthatja meg** a nyitó irányt erős ellenkező `SMC` (`smc_dir`) ellen (min. `+0.12` kompozit előny nélkül).
  2. [btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py) (`BtcSpearheadUnit`): nyitott könyvnél **tilos** mínuszos (`same_side_pl < -$0.15`) oldalra piaci ráátlagolást küldeni (`01:12:40`-es `MARKET_SELL` hiba kizárva); továbbá `CHANCELLORSVILLE_JACKSON` `90s` állóháborúnál is nyithat ellenirányú mentő lándzsát (`worst_pl <= -$0.80` + erős ellenoldali kompozit/`SMC`/`SIGINT`).
  3. [btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py): egyoldali trend-ellenes vérzésnél már `n >= 2` pozíciónál is kiteszi a `DEFCON_2` `BUY_STOP`/`SELL_STOP` védőpajzsot, és megengedett a nem gyógyuló `<-$1.50` / `<-2 ATR` fő vesztő sebészeti `FLANK_PRUNE` vágása.
  4. `BtcHarvestTrailUnit` (`HARVEST_WING`): amíg a másik szárny `<= -$1.00` vérzik és a fedezeti szárny `<=` ellenoldali lot és trendirányú, tilos korán lezárni.
  5. `BtcAmbushPendingUnit`: `copilot_pending_tickets`-en kívüli friss (`< 90s`) manuális pending létrákat az `AMBUSH_TRIM`/`AMBUSH_CANCEL` békén hagyja.
- **Délutáni nagy átalakítási napirendhez feltárt tények (`01:06–01:19` kitörés-vizsgálat):**
  - A kitörés elején **SMC végig `BUY` (`+1.00`)**, **Polars `BUY` (`+0.45..+0.75`)**, **Chart State `LONG` (`+0.57..+0.68`)**, **TRA-TCN `LONG` (`tcn_edge +0.17..+0.23`)**, **`M5` `+1.00`** volt, az **Orderbook (`SIGINT`)** pedig többször fordult felfelé (`01:10:30 obi5=+0.35`, `01:11:10 +0.39`, `01:13:52 +0.53`, `01:15:32 +0.82`, `01:16:02 +0.70 cvd15=+75.9`, `01:18:44 fut15=+45.0 cvd15=+45.6`).
  - **Ami visszafogta és morzsázásra kényszerítette:** (a) **`MTF` `M15`/`M30` lemaradás** (`mtf=-0.76..-0.91` -> `01:15:50`-ig `BEARISH` és `mtf_drift * eff_dir < -0.35` blokk), (b) **`TICK HMM VÉSZFÉK`** (`PINGPONG`, `BURST_SNAPBACK`, `SPREAD=12.50`) pontosan a kitörési gyújtópillanatokban (`01:09:53`, `01:11:07`, `01:12:58`, `01:16:08`, `01:18:36`) blokkolt, miközben a bot `M1` `hmm_surprise` végig `0.00` volt (`01:07:01+`), (c) **`r_15s_atr` (`r15`) mindvégig `0.00` az `obs34` élménysorokban** (ellenőrizendő délután a bekötése!), (d) **rajtaütés / áttörés koncentráció és tétlenség-büntetés**: a `Fa-LGBM` jelenleg nem bünteti elég erősen az elszalasztott tiszta trend-iniciatívát és kis (`0.01` lot) morzsákra zár a te `5–9` pozíciós áttörési koncentrációd helyett.
- **Daemonok újraindítás (`task-535`) után (`01:29:53 CET`):** `smc_live_trader.py` (`PID 3098456`, **`5.0%`** pillanatnyi CPU, `🌲⚔️ Parancsnoki lánc betöltve (Fa-LGBM)`, `enabled: True`, `model_loaded: True`), `copilot_panel.py` (`PID 497725`, `1.0%` / `21.9%` CPU), `btc_nsa_sigint` (`PID 3728143`, `4.0%` / `3.0%` CPU, **`3/3` tőzsde**, `age_s=0.34s`).
- **Számla & könyv:** `Balance: $18,303.91`, `Equity: $18,302.16`, `open_pos: 3`, `pends: 5/10`, `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE`, **`0` véletlen csali teljesülés**.

---

## 01:38 CET — Teljes Rajtaütés & Áttörés + Tétlenség-Büntetés Fejlesztés Élesítve
- **Beépített & unit-tesztelt (`6/6 PASS`) teljes csomag (`avellaneda_bait_engine.py`, `btc_l2`, `btc_l3`, `btc_l4`, `btc_l5`, `smc_live_trader.py`):**
  1. [avellaneda_bait_engine.py](file:///data/LGBM_copilot/src/avellaneda_bait_engine.py): `self.ticks` `maxlen=120 → 1200` (`100–170s` tick-ablak), így az `r_15s` / `r_1m` mutatók többé nem `0.00`-k.
  2. [btc_l2_commander_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l2_commander_fa_lgbm_mcts.py): `detect_btc_raid_dir()` — ha `SMC + TRA-TCN` + élő `Orderbook/15s-momentum` (`obi5>=0.25 & wall>=0.20` vagy `cvd15>=8 & fut15>=8` vagy `short_lead>=0.22` vagy `15s` kitörés) együttáll (és `M15/M30` `mtf_d` nem extrém `<-0.85`), **felébreszti `BLITZ_SPEARHEAD` (`pb=3`) rajtaütést** (`target_units >= 3.5`, `same_pend_units >= 2.0`, `trail_patience >= 0.70`) és `raid_dir`-t ad tovább.
  3. [btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py): aktív rajtaütésnél szűkebb `3`-lépcsős visszateszt-limit létrát (`BUY_LIMIT`/`SELL_LIMIT`) rak le, kikapcsolja az ön-szabotáló ellenoldali csapdákat, és engedélyezi a nyertes `scale_in_dir`-t (`n < 4`, mentő ellencsapásnál `n < 3`).
  4. [btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py): `RAID_BREAKTHROUGH` azonnali áttörő belépés üres könyvnél + `RAID_PRESS` **kizárólag nyertes (`same_pl >= 0`) oldalra** épülő fokozatos piramisolás (`max 4` bot egység, `>= 8s` szünet; mínuszos átlagolás továbbra is tiltva!).
  5. [btc_l5_orchestrator_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l5_orchestrator_fa_lgbm_mcts.py): gyorsabb/szigorúbb tétlenség- és elszalasztott-áttörés büntetés (`idle >= 15s`, `MISSED_RAID_PENALTY` `+1.10`, `y_pb=3`, `w=2.4`), valamint a nyereséges (`+$0.15+`) `BTC_MIN_LOSS_BASKET` mentések `BLITZ_SPEARHEAD`/`CANNAE_FLANK` dicsérete (nem `DUNKIRK_EVACUATE`).
  6. [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py): BTC lánc-igazodó dinamikus `Trend Trailing` (`runner_cap` skálázódik `open_pos`-szal `$6.50`-ig, `$0.30` / `22–25%` visszavételi védelemmel a morzsázás helyett).
- **Daemonok újraindítás (`task-607`) után (`01:38:11 CET`):**
  - `smc_live_trader.py` (`PID 3173659`, **`22.0%`** pillanatnyi CPU, `🌲⚔️ Parancsnoki lánc betöltve (Fa-LGBM)`, `enabled: True`, `model_loaded: True`, `0` hiba).
  - `copilot_panel.py` (`PID 497725`, `28.0%` pillanatnyi / `22.0%` átlag CPU) és `btc_nsa_sigint` (`PID 3728143`, `8.0%` pillanatnyi / `3.1%` átlag CPU, **`3/3` tőzsde**, `age_s=0.3s`).
- **Számla & könyv:** `Balance: $18,304.03`, `Equity: $18,302.00`, `open_pos: 2 (1 BUY / 1 SELL, NetPL: -$2.03)`, `pends: 2/10`, `L2: DUNKIRK_EVACUATE (cmd_dir: -1)`, `L3: EVAC_PRUNE`, **`0` véletlen csali teljesülés**.

---

## 01:39 CET (Őrjárat #6 — Rajtaütés Aktív, Új Egyenlegcsúcs `$18,304.65`)
- **Események (`01:38 → 01:39`):** Az új rajtaütés-frissítés élesítése után `BEARISH` (`comp=-0.381`, `align=1.0`) irányba `4` db `SELL` épült ki a beragadt `BUY -$2.46` ellen; `01:39:22`-kor `#2168852702 SELL +$0.62` learatva (miközben `3` → `4` `SELL` fedezet maradt nyitva). **Új csúcs:** `Balance: $18,304.65` (`BalDD: $0.00`).
- **Daemonok:** `smc_live_trader.py` (`PID 3173659`, **`13.9%`** pillanatnyi CPU, `tel_age_s=0.56s`), `copilot_panel.py` (`PID 497725`, `17.8%` pillanatnyi / `22.0%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `3.0%` pillanatnyi / `3.1%` átlag CPU, **`3/3` tőzsde**, `age_s=0.13s`, **`39,339`** JSONL sor).
- **Számla & könyv:** `Balance: $18,304.65`, `Equity: $18,301.99` (`EqDD: $0.90`), `open_pos: 5 (1 BUY / 4 SELL, NetPL: -$2.66)`, `pends: 2/10` (`L4 SELL_LIMIT 0.04 @ 47763.58`, `dist +$110.9`, `pulls: 2, aborts: 1`; `BUY_LIMIT 0.01 @ 47565.94`), `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE (DEFCON_2)`, **`0` véletlen csali teljesülés**, `0` hiba/anomália.

---

## 01:55 CET — Nullszaldós Lenullázás & Korai Egység-Visszahívás Javítva (`task-677`)
- **Feltárt & javított okok (`01:40–01:50` hullámok elemzése):**
  1. `_btc_min_loss_exit` ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)): még nyereséges (`01:40:03 +$1.69`) és nagy/kézi kosarakat is (`01:43:03 -$0.19`, `01:50:22 18 poz -$0.16`) lezárt `MINIMÁLIS VESZTESÉG` címkével. **Javítva:** tilos nyereséges (`>= +$0.15`), kézi jegyeket tartalmazó (`_has_manual_pos`), `>= 5` pozíciós, `180s`-nál fiatalabb, vagy aktív lendületű (`_momentum_surge` / `_btc_chain_aligned_tr`) kosárnál; a `MinDD` határ pedig lot-arányos (`-max(1.80, 1.20 * _lot_mult_b)`).
  2. `TREND TRAILING` + `$0.90` kosárcél ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)): fix `$0.30` visszavételi határ `10–18` pozíciónál `$1.50–$3` tick-zajon `0.08–0.35 mp` alatt lenullázta a futó hullámokat (`01:44:25`, `01:45:24`, `01:48:31`, `01:48:45`). **Javítva:** lot-arányos kosárcél (`0.45..0.55 * _lot_mult_b`), `$20/$25`-ig skálázódó `runner_cap`, lot-arányos `giveback = max($0.35 * _lot_mult_b, 28% peak)`, plusz **`6.0s` indulási védelem** és **`1.5s` alátörés-debounce** (`4/4` unit teszt `PASS`).
  3. `BtcHarvestTrailUnit` ([btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py)): `HARVEST_CLOSE` / `HARVEST_WING` **már nem hívhatja vissza félúton** az aktív rajtaütés (`raid_dir`) irányába futó vagy kézi (`not in bot_opened_tickets`) egységeket (unit teszt `PASS`).
- **Daemonok (`01:55:25 CET`):** `smc_live_trader.py` (`PID 3369450`, **`9.9%`** pillanatnyi CPU, `🌲⚔️ Parancsnoki lánc betöltve (Fa-LGBM)`, `enabled: True`, `model_loaded: True`, `0` hiba), `copilot_panel.py` (`PID 497725`), `btc_nsa_sigint` (`PID 3728143`, `5.0%` CPU, **`3/3` tőzsde**, `age_s=0.17s`).
- **Számla & könyv:** `Balance: $18,302.87`, `Equity: $18,302.17`, `open_pos: 4 (2 BUY / 2 SELL, NetPL: -$0.70)`, `pends: 3/10`, `L2: CANNAE_FLANK`, `L3: EVAC_PRUNE`, **`0` véletlen csali teljesülés**.

---

## 02:09 CET (Őrjárat #7 — 15s-es Rajtaütés-Visszacsatolás Aktív, Stabil Futás)
- **Események (`01:55 → 02:09`):**
  - Az `r_15s` tick-ablak javítása élesben visszaigazolva: `01:55` óta az összes (`16/16`) új `experience.jsonl` sorban valós nem-nulla `r_15s_atr` érték rögzült.
  - `01:59–02:07` között a `MIN_LOSS_EXIT` 4+ perces oldalazó lábakat mentett közel nullán (`-$0.10..-$0.16`, `+$0.09`, illetve 3 visszahúzódó láb `-$0.21..-$0.36`), majd `02:07:24 → 02:09:01` között a `BLITZ_SPEARHEAD` (`cmd_dir=-1`, `align=1.0`, `obi5=-0.87`, `wall=-0.84`) `4` `SELL` egységből álló támadást épített fel (`2` régi `BUY` ellen).
- **Daemonok:** `smc_live_trader.py` (`PID 3369450`, **`9.0%`** leülepedett pillanatnyi / `41.8%` átlag CPU, `tel_age_s=0.05s`), `copilot_panel.py` (`PID 497725`, `37.0%` pillanatnyi / `22.0%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `5.0%` pillanatnyi / `3.2%` átlag CPU, **`3/3` tőzsde**, `age_s=0.19s`, **`42,914`** JSONL sor).
- **Számla & könyv:** `Balance: $18,301.21` (`BalPeak: $18,302.87`, `BalDD: $1.66`), `Equity: $18,298.65` (`EqDD: $3.77`), `open_pos: 6 (2 BUY / 4 SELL, NetPL: -$2.62)`, `pends: 4/10` (`L4 SELL_LIMIT 0.04 @ 47759.13`, `dist +$151.0`, `pulls: 19, aborts: 10`), `L2: BLITZ_SPEARHEAD (cmd_dir=-1)`, `L3: HOLD_FORMATION (DEFCON_1)`, **`0` véletlen csali teljesülés**, `0` hiba/anomália.

---

## 02:41 CET (Őrjárat #8 — `FLANK_PRUNE` Fedezett Csonkolás Javítva & Újraindítva)
- **Események (`02:09 → 02:39`):** `32` egyedi zárás (`17` nyerő / `15` vesztő, nettó `-$3.68`; egyenleg `$18,301.21 → $18,296.83`), `BalDD: $7.11`. A `$12.03`-nyi nagy veszteségből `-$6.13` valódi katasztrófavágás (`02:12:38 -$3.11`, `02:15:24 -$3.02`), `+$0.65` nettó `PAIR_RESCUE` (`02:21:58 -$2.01` vs `+$2.66`), viszont `02:20:25` (`-$1.59`) és `02:39:29` (`-$2.30`) fedezett/korai vágás volt.
- **Talált & javított hiba ([btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py)):** a `trend_against_bleed` ág `-$1.50` / `2.0 ATR` határon fedezett (`both_sides=True`) és fiatal pozíciókat is egyoldalúan csonkolt hadikassza nélkül (`02:20:25 -$1.59`, `02:39:29 -$2.30`). **Javítva:** `trend_against_bleed` kizárólag fedezetlen (`one_sided_against`), `worst_bad_age >= 120s` és `<= -max(2.10, 2.8 * unit_atr_usd)` esetén vághat egyoldalúan (`py_compile`, Numba cache újraépítve, unit teszt `PASS`).
- **Daemonok (`task-709`, `02:41:07 CET`):** `smc_live_trader.py` (`PID 3786058`, `43.0%` indulás utáni leülepedő CPU, `tel_age_s=0.20s`, `Fa-LGBM enabled: True`, `model_loaded: True`, `0` hiba), `copilot_panel.py` (`PID 497725`), `btc_nsa_sigint` (`PID 3728143`, `4.0%` CPU, **`3/3` tőzsde**, `age_s=0.02s`, **`46,483`** JSONL sor).
- **Számla & könyv:** `Balance: $18,296.83`, `Equity: $18,295.11`, `open_pos: 3 (1 BUY / 2 SELL, NetPL: -$1.72)`, `pends: 3/10`, `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE`, **`0` véletlen csali teljesülés**.

---

## 03:09 CET (Őrjárat #9 — Viharos (`$93` ATR) Szakasz Stabilan Kezelve, `+$0.49` Realizált)
- **Események (`02:41 → 03:09`):** `25` egyedi zárás (`15` nyerő / `10` vesztő, **nettó `+$0.49`**, `0` téves `FLANK_PRUNE` csonkolás!). A `$47,700 → $47,230`-as nagy esésben csak a `-$3.09` / `-$3.13` valódi katasztrófák (`02:49:07–53`) és egy `-$0.77`-es vágás (`02:56:20`) lett lezárva; `02:57:16`-kor (`+$0.15`, csúcs `+$1.31`) és `03:00:01`-kor (`+$0.14`, csúcs `+$1.67`) a `$93`-as ATR visszarántásnál a nullába-esés előtti védelem pluszban zárta a kosarakat; online újratanítás (`Össz=2373, Retrain=True`).
- **Daemonok:** `smc_live_trader.py` (`PID 3786058`, **`11.0%`** pillanatnyi / `42.9%` átlag CPU, `tel_age_s=0.42s`), `copilot_panel.py` (`PID 497725`, `34.0%` pillanatnyi / `22.2%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `5.0%` pillanatnyi / `3.6%` átlag CPU, **`3/3` tőzsde**, `age_s=0.13s`, **`50,052`** JSONL sor).
- **Számla & könyv:** `Balance: $18,296.69` (`BalDD: $1.25`), `Equity: $18,294.85` (`EqDD: $4.03`), `open_pos: 3 (1 BUY / 2 SELL, NetPL: -$1.84)`, `pends: 3/10` (`L4 SELL_LIMIT 0.04 @ 47422.84`, `dist +$187.5`, `pulls: 22, aborts: 11`; `2x BUY_LIMIT 0.01`), `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE (DEFCON_2)`, **`0` véletlen csali teljesülés**, `0` hiba/anomália.

---

## 03:41 CET (Őrjárat #10 — `+$8.39` Félórás Helyreállás & `TREND TRAILING` Szellemcsúcs Javítva)
- **Események (`03:09 → 03:39`):** `44` egyedi zárás (`27` nyerő / `17` vesztő, **nettó `+$8.39` realizált**!), egyenleg **`$18,296.69 → $18,303.14`** (új egyenlegcsúcs `$18,305.57`, tőkecsúcs `$18,306.45`), online újratanítás (`Össz=2453, Retrain=True`, majd `Össz=2502`).
- **Talált & javított hiba ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)):** amikor aktív `TREND TRAILING` közben egy nyerő jegy egyedileg lezárult (`03:22:32 +$1.66`, `03:32:12 +$1.31`, `03:37:08 +$0.56`), a `_basket_trail_peak` a régi több-pozíciós csúcson (`$3.79` / `$2.40` / `$2.60`) maradt, így a maradék kisebb lebegő profit (`+$0.10..+$0.15`) azonnal pánik-`TREND TRAILING ZÁRÁS`-t indított. **Javítva:** `_basket_trail_pos_n` nyomon követi a pozíciószámot; ha nyerő zárás miatt csökken a nyitott darabszám, a szellemcsúcsot törli (`basket_target` alatt kikapcsolja a régi trailt, felette újrahúzza a maradékhoz; `2/2` unit teszt `PASS`).
- **Daemonok (`task-748`, `03:41:25 CET`):** `smc_live_trader.py` (`PID 142580`, **`9.9%`** pillanatnyi CPU, `tel_age_s=0.81s`, `Fa-LGBM enabled: True`, `model_loaded: True`, `0` hiba), `copilot_panel.py` (`PID 497725`, `18.8%` pillanatnyi CPU), `btc_nsa_sigint` (`PID 3728143`, `6.9%` pillanatnyi CPU, **`3/3` tőzsde**, `age_s=0.20s`, **`53,619`** JSONL sor).
- **Számla & könyv:** `Balance: $18,303.14` (`BalDD: $2.43`), `Equity: $18,302.75` (`EqDD: $3.55`), `open_pos: 2 (2 BUY / 0 SELL, NetPL: -$0.45)`, `pends: 3/10` (`L4 BUY_LIMIT 0.04 @ 47696.18`, `dist -$125.6`, `pulls: 40, aborts: 14`), **`0` véletlen csali teljesülés**.

---

## 04:09 CET (Őrjárat #11 — Szellemcsúcs-Védelem Működik, `+$1.77` Nettó Realizált & `$18,306.88` Új Tőkecsúcs)
- **Események (`03:41 → 04:09`):** `20` egyedi zárás (`13` nyerő / `7` vesztő, **nettó `+$1.77`**), `0` téves `TREND TRAILING ZÁRÁS` pánik-ürítés! `04:02:58 → 04:05:54` között `4`x aktiválódott a skálázott `TREND TRAILING` (`Küszöb: $1.35..$2.20`, `MaxCél: $3.60..$5.60`), és az egyedi nyerők realizálása után is szépen védte/visszaállította a maradékot. Új session tőkecsúcs: **`$18,306.88`**.
- **Daemonok:** `smc_live_trader.py` (`PID 142580`, `48.0%` pillanatnyi / `42.5%` átlag CPU, `tel_age_s=0.92s`), `copilot_panel.py` (`PID 497725`, `35.0%` pillanatnyi / `22.4%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `4.0%` pillanatnyi / `3.8%` átlag CPU, **`3/3` tőzsde**, `age_s=0.37s`, **`57,191`** JSONL sor).
- **Számla & könyv:** **`Balance: $18,304.28`** (`+$1.14` a `03:41`-es állapothoz képest, `BalPeak: $18,305.17`, `BalDD: $0.89`), **`Equity: $18,303.41`** (`EqDD: $3.47`, `SessPL: +$1.29`), `open_pos: 3 (1 BUY / 2 SELL, NetPL: -$0.87)`, `pends: 3/10` (`L4 SELL_LIMIT 0.04 @ 47668.69`, `dist +$132.5`, `pulls: 18, aborts: 5`; `BUY_LIMIT 0.01`, `BUY_STOP 0.01`), `L2: CANNAE_FLANK`, `L3: HOLD_FORMATION (DEFCON_1)`, **`0` véletlen csali teljesülés**, `0` hiba/anomália.

---

## 04:39 CET (Őrjárat #12 — `+$5.08` Runner Célár Teljesülve, Új Egyenlegcsúcs `$18,306.26`)
- **Események (`04:09 → 04:39`):** `28` egyedi zárás (`12` nyerő / `16` vesztő, nettó `-$0.78`), közte **`04:27:12`**-kor **`🏆 [RUNNER CÉLÁR ELÉRVE] Csúcs: +$5.08 → Zárva: +$5.08 (>= +$4.80)`** (`EQ: $18,306.85`), ami új egyenlegcsúcsra (**`$18,306.26`**) emelte a számlát! Online újratanítás: `Össz=2656, Retrain=True`. A `04:27:03`-as `-$3.06`-os `BUY` katasztrófavágás után tisztán kifutott a `BEARISH` hullám.
- **Daemonok:** `smc_live_trader.py` (`PID 142580`, `62.4%` pillanatnyi / `43.4%` átlag CPU, `tel_age_s=0.21s`), `copilot_panel.py` (`PID 497725`, `12.9%` pillanatnyi / `22.5%` átlag CPU), `btc_nsa_sigint` (`PID 3728143`, `4.0%` pillanatnyi / `3.9%` átlag CPU, **`3/3` tőzsde**, `age_s=0.27s`, **`60,762`** JSONL sor).
- **Számla & könyv:** `Balance: $18,303.40` (`BalPeak: $18,306.26`, `BalDD: $2.86`), `Equity: $18,302.56` (`EqPeak: $18,306.88`, `EqDD: $4.32`), `open_pos: 5 (3 BUY / 2 SELL, NetPL: -$0.85)`, `pends: 2/10` (`L4 BUY_LIMIT 0.04 @ 47212.26`, `dist -$118.7`, `pulls: 34, aborts: 11`; `SELL_LIMIT 0.01`), `L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE (DEFCON_2)`, **`0` véletlen csali teljesülés**, `0` hiba/anomália.

---

## 05:09 CET (Őrjárat #13 — Éjszakai Teszt Lezárása & 05:00-ás Összefoglaló Elkészítve)
- **Események (`04:39 → 05:09`):** `88` egyedi zárás (`51` nyerő / `37` vesztő, **nettó `+$1.26` realizált**). `04:47:44`-kor `TREND TRAILING AKTÍV` (`+$2.13`), `04:53`-kor új éjszakai **`EqPeak: $18,317.96`** (`27` `BUY`, `+$10.34`), majd `$150`-es esésben (`47,464 → 47,310`) külső/MT5-ös forrásból **`77` `BUY` + `12–36` pending** alakult ki (a Python bot `04:47:50` után `0` `MARKET_BUY`/`SELL`-t küldött!), miközben `PAIR_RESCUE` folyamatosan faragta a terhelést (`51` nyerő zárás).
- **Daemonok (`05:09:53 CET`):** `smc_live_trader.py` (`PID 142580`, `task-748`, `53.6%` átlag CPU / `130%` pillanatnyi a `77` pozíciós könyvön, `tel_age_s=0.57s`, `0` hiba), `copilot_panel.py` (`PID 497725`, `1.0%` / `22.6%` CPU), `btc_nsa_sigint` (`PID 3728143`, `5.0%` / `3.9%` CPU, **`3/3` tőzsde**, `age_s=0.07s`, **`64,344`** JSONL sor / `9.00` óra).
- **Végső éjszakai mérleg (`22:50 → 05:10 CET`):** `381` egyedi zárás (`222` nyerő `+$105.38` / `159` vesztő `-$95.56`, **nettó `+$9.82` realizált**), `19` online `Fa-LGBM` újratanítás (`3,301` összesített élménysor), **`0` véletlen csali teljesülés**.
- **Aktuális számla (`05:09`):** `Balance: $18,298.37` (`BalPeak: $18,306.28`, `BalDD: $7.91`), `Equity: $18,270.69` (`EqPeak: $18,317.96`), `open_pos: 77 (77 BUY / 0 SELL)`, `pends: 12/10` (`L2: DUNKIRK_EVACUATE`, `L3: EVAC_PRUNE (DEFCON_2)`).
- **Lezárás:** elkészült a [overnight_20261214_0500_summary.md](file:///data/LGBM_copilot/state/overnight_20261214_0500_summary.md), a `task-329` cron automatikusan befejeződött (`MaxIterations=13` után már nem aktív a futó feladatok listáján), mindhárom kereskedő/panel/SIGINT daemon tisztán fut tovább.

---