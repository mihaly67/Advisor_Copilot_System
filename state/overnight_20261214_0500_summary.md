# BTCUSD Fa-LGBM + MCTS + NSA/SIGINT Éjszakai Teszt Záróösszegzés (2026-12-13 22:59 → 2026-12-14 05:10 CET)

> [!NOTE]
> Összefoglaló a `13` félórás őrjárat ([overnight_20261213_20261214_watchlog.md](file:///data/LGBM_copilot/state/overnight_20261213_20261214_watchlog.md)) és a `5` élő trader-log alapján a **délutáni teljes kiértékeléshez**.

---

## 1. Számlamozgás, Drawdown & Összesített Teljesítmény

| Mutató | Kiinduló (`22:59 CET`) | Éjszakai Csúcs | Záró (`05:09 CET`) |
| :--- | :--- | :--- | :--- |
| **Balance** | `$18,299.18` | **`$18,306.28`** (`04:27–04:39` között `$18,306.26+`) | `$18,298.37` |
| **Equity** | `$18,298.48` | **`$18,317.96`** (`04:53` körül) | `$18,270.69` |
| **Realizált egyedi jegyek (`22:50 → 05:10`)** | — | — | **`381` pozíció** (`222` nyerő **`+$105.38`** / `159` vesztő **`-$95.56`**) |
| **Nettó realizált P&L (egyedi zárásokból)** | — | — | **`+$9.82`** (`58.3%` találati arány) |
| **Kosárzárások összesen** | — | Legjobb: **`+$5.08` Runner** (`04:27:12`) | `29` kosár (`6` TP/Runner, `8` MinLoss mentés, `15` Trend Trailing) |
| **Online `Fa-LGBM` újratanítások** | — | — | **`19`x (`Retrain=True`)**, **`3,301`** összesített élménysor (`+1,217` éjszaka) |
| **`0.03–0.05` lotos L4/L5 csali véletlen teljesülés** | `0` | `0` | **`0` az egész éjszaka alatt** (`53` elrántás, `15` abort a `03:41–05:09` szakaszban) |

**Megjegyzés a záró nyitott könyvhöz (`05:09 CET`):** `04:49 → 05:09` között (közvetlenül a `$18,317.96`-os csúcs után) **`77 BUY` pozíció és `12` (`max 36` BL) pending** halmozódott fel egy `$150`-es esés közben (`Net=-$48.88`). A `task-748` Python log tanúsága szerint `04:47:50` után a Python stratégia **`0` `MARKET_BUY`/`SELL`-t** küldött ki — a halmozódás külső (kézi/MT5 FireGrid) forrásból származott, miközben a `PAIR_RESCUE` `51` nyerőt zárt (`+$1.26` nettó realizált `04:39–05:09`).

---

## 2. Rendszertehetetlenség, Daemonok & NSA/SIGINT Gyűjtés

- **Mért valós késleltetés (`22:56 CET`):** `CLOSE_POS -> HUD Ack` átlag **`491.5 ms`** (csúcs `640 ms`), ZMQ `5557` jitter `p95=406.2 ms`, teljes fizikai tehetetlenség **`0.55–1.0 s`**, amihez minden L4/L5 csali küszöb kalibrálva lett (`>= 0.55s` RTT, `d_abort >= $42`, `d_pull >= $56`).
- **NSA/SIGINT (`btc_nsa_sigint_orderbook_fa_lgbm_mcts.py`, `PID 3728143`):** **`3/3` tőzsde (`Binance`, `Bybit`, `OKX`) 100%-os üzemidővel**, `age_s=0.07s`. Összegyűjtött adatsor ([btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl](file:///data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl)): **`64,344` sor** (`2026-12-13 20:10:01 → 2026-12-14 05:09:54 CET`, **`9.00 óra`** megszakításmentes felvétel!).
- **Aktív daemonok (`05:09 CET`):**
  - `smc_live_trader.py` (`PID 142580`, `task-748`, `--clean-slate` nélkül fut tovább): `53.6%` átlag CPU (`77` pozíciós könyvnél `130%` 1s csúcs; `<=6` pozíciónál `5–22%`).
  - `copilot_panel.py --preserve-state` (`PID 497725`): `22.6%` átlag CPU (`1.0%` pillanatnyi).
  - `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` (`PID 3728143`): `3.9%` átlag CPU (`5.0%` pillanatnyi).
- **Időzítő (`task-329`):** a 13. iterációval automatikusan befejeződött (`manage_task` szerint nincs több aktív cron).

---

## 3. Éjszaka Közben Talált & Kijavított Hibák

1. **MT5 Éjféli Rollover 1-tickes üres tömb hiba (`23:11 CET`)** — [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py): `23:00:01`-kor üres `pos_tickets=[]`/`pending_tickets=[]` hamis zárásokat okozott → `1.2s` + `equity != balance` debounce-szal védve.
2. **Ellenoldali lot-halmozás (`23:41 CET`)** — [btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py): `allow_double_ctr` `2x 0.02 = 0.04` lotot tudott stackelni → `cur_ctr_lots < 1.5 * lot_unit` & `max_ctr_lots` korlát beépítve.
3. **Vak `SMC`-ellenes nyitás + mínuszos ráátlagolás + kézi pending törlés + korai `HARVEST_WING` (`01:29 CET`)** — [btc_l2_commander_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l2_commander_fa_lgbm_mcts.py), `btc_l3`, [btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py): `01:10–01:19` beavatkozás után tiltva a vak `SMC`-ellenes nyitás, a mínuszos piaci ráátlagolás, az utolsó trendirányú védőszárny korai aratása és a friss (`<90s`) manuális pendingek vágása; `DEFCON_2` stop-pajzs kiterjesztve `n >= 2`-re.
4. **Teljes Rajtaütés & Áttörés + `r_15s` Tick-ablak + Tétlenség-Büntetés (`01:38 CET`)** — [avellaneda_bait_engine.py](file:///data/LGBM_copilot/src/avellaneda_bait_engine.py), `btc_l2/l3/l4`, [btc_l5_orchestrator_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l5_orchestrator_fa_lgbm_mcts.py), `smc_live_trader.py`: `ticks` `maxlen 120 → 1200` (azóta `16/16` friss sorban valós `r_15s`!), `detect_btc_raid_dir()` rajtaütés-felismerés, nyertes piramisolás (`RAID_PRESS`), `MISSED_RAID_PENALTY` (`w=2.4`), és skálázódó `runner_cap`.
5. **Nullszaldós Kosár- és Egység-Visszahívás (`01:55 CET`)** — `smc_live_trader.py`, `btc_l4`: `_btc_min_loss_exit` eltiltva nyereséges/kézi/`>=5` pozíciós/lóduló kosarakról; `TREND TRAILING` lot-arányos `giveback` + `6.0s` grace + `1.5s` debounce; `HARVEST_CLOSE`/`HARVEST_WING` nem zárhat aktív rajtaütés-lábat vagy kézi jegyet.
6. **`FLANK_PRUNE` fedezett csonkolás (`02:41 CET`)** — `btc_l3`: `trend_against_bleed` szigorítva kizárólag fedezetlen (`one_sided_against`), `>=120s`, `<= -max(2.10, 2.8*atr)` lábakra.
7. **`TREND TRAILING` Szellemcsúcs-pánik (`03:41 CET`)** — `smc_live_trader.py`: `_basket_trail_pos_n` figyeli az egyedi zárások utáni pozíciószám-csökkenést, így az egyedi nyerők bezárása után többé nem zárta le pánikban a maradékot (utána jött `04:27:12`-kor a **`+$5.08`-os Runner Célár**!).

---

## 4. Délutáni Teljes Kiértékelés — Napirendi Pontok

1. **Tiszta trendek vs. realizált profit rés & „Algo-manőver vs. Parancsnok” vizsgálat (`01:01` és `01:22` megfigyelések alapján):**
   - Összevetni a `64,344` soros `NSA/SIGINT` (`IC Bid/Ask` vs `Binance/Bybit/OKX`) és az `MT5` végrehajtási log adatait (`01:10–01:21`, `01:40–01:50`, `03:18–03:39`, `04:27`): mennyi profit veszett el bróker/piaci stop-vadászat (`spread=12.50` tüskék, gyors snapbackek) miatt vs. a bot korai kivonulásai (`0.01` lot morzsázás, `01:40–01:50` korai nullszaldó).
2. **`MTF (M15/M30)` lemaradás & `TICK HMM VÉSZFÉK` áthangolása:**
   - Miért blokkolta `M30` és a `TICK_BURST_SNAPBACK_WAIT` / `TICK_PINGPONG_SWEEP` pontosan a kitörések első `2–4` percében (`01:09–01:18`), miközben `SMC + TRA-TCN + M5 + SIGINT CVD` együtt mutatott irányt? Trend-irányú `BURST` átminősítése támadási megerősítéssé.
3. **Újra-tanítás (`btc_train_exam_fa_lgbm_mcts.py`) a friss `3,301` élménysorral + valódi `r_15s_atr` jellemzővel:**
   - Mivel `01:55` előtt `r_15s_atr` végig `0.00` volt az `obs34`-ben, érdemes a délutáni kiértékelés után az immár `9` órás `NSA/SIGINT` adatsoron és a javított `r_15s` + `MISSED_RAID_PENALTY` tapasztalatokon új kalibrációs vizsgát / statisztikai backtestet futtatni.
4. **Külső / EA `04:49–05:09`-es `77 BUY / 36 BL` tömeges nyitás forrásának tisztázása:**
   - Ellenőrizni délután, mi indította el a `04:49`-es `77` pozíciós BUY-létrát (`MT5` EA belső `FIREGRID` paraméter vagy manuális akció) és szinkronizálni a `10/10` kemény védőkorlátot az EA-oldallal is.
