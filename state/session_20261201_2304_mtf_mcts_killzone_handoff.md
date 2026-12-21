# LGBM Copilot — Session Handoff (2026-12-01 23:04 CET)

## 1. Fő Stratégiai Döntések ebben a Sessionben
- **$100 mikroszámla profil elhagyva**: a teljes fókusz a **`$20,000` demó/éles profilon** van.
- **M1 csőlátás megszüntetve**: az M1-re képzett `TRA-TCN` és `StatePredictor` M15/M30-on nincs kiképezve, ezért tiszta árszerkezet- és ATR-alapú **M5/M15/M30 Folyamatos Drift Detektor + Könnyűsúlyú UCB1 MCTS Szimulátor** (`mtf_drift_mcts.py`) védi az ellentrendű belépésektől.
- **Időzóna (Killzone vs. Dead-Session) & Bunker-doboz tudatosság**: `21:30–02:00 CET` között (`DEAD_SESSION`) és szűk M30 Bunker-dobozban (`<= $6.50` XAUUSD-n) a Trend Trailing kikapcsol, a Kosár TP **`$0.90–$1.05`**-ra csökken, hogy `$1` körül azonnal kiszálljon.

---

## 2. Elkészült Fejlesztések és Fájlok
1. **`/data/LGBM_copilot/src/smc_live_trader.py`**:
   - **Valós lotméret & MT5 `pos_profit` visszacsatolás**: `_record_order_intent`, `_match_intent_lot`, `self.ticket_lots`, `self.pending_lots` — a korábbi fix `0.01`-es becslés helyett pontos pozíciónkénti `lot` és `pnl_usd`.
   - **Sniper + Bunker-szűrő + Trend Trailing (`_check_basket_tp_or_trail`)**: erős konfluenciánál (`>=65%`) `lot_max`-szal indul, erős trendben `16.6%`-os giveback ratchettel futtatja a nyertest, oldalazó zajban / gyenge konfluenciánál viszont várakozik.
   - **Optuna `$20k` alapértelmezések**: `wrong_cut = -$9.69`, `hard_cut = -$23.52`, `min_floor = $2.50` (normál/killzone) és `$0.90` (`DEAD_SESSION` / szűk doboz).
   - **`max_pos` szigorítás** az `AvellanedaBaitEngine` kimenetén (`MARKET_` és új pendingek blokkolva `max_pos` felett; `MODIFY`/`CANCEL` engedve).
   - **MTF Drift & MCTS Vétó integráció**: erős MTF drift (`>=48%`) felülbírálja az M1 FVG pattanásokat a `_get_directional_consensus`-ban, és `veto_counter=True` esetén blokkolja az ellentrendű parancsokat.
   - **CET Időzóna & Doboz-tömörödés (`_get_session_regime`)**: `KILLZONE_LONDON` (`08–12`), `KILLZONE_NY` (`14–18:30`), `DEAD_SESSION` (`21:30–02:00`), `NORMAL`.

2. **`/data/LGBM_copilot/src/mtf_drift_mcts.py`** *(ÚJ modul)*:
   - `MTFDriftAnalyzer` (M5/M15/M30 OHLCV resample, `HH+HL`/`LH+LL` szerkezet, `EMA(5)/EMA(13)` lejtés, ATR-normalizált 3–6 baros drift).
   - `MCTSTacticalSimulator` (`45` UCB1 rollout × `6` előretekintő lépés: `ALLOW_BOTH` / `TREND_ONLY` / `PRUNE_COUNTER`).

3. **`/data/LGBM_copilot/src/replay_walkforward_exam.py`** *(ÚJ vizsgapad)*:
   - `SimulatedMT5Broker` (`500 ms` RTT, valós spread, tick-szintű töltés) + `4`-foldos Walk-Forward + `Optuna` IS/OOS hangolás + `500` körös Monte Carlo bootstrap.
   - **`XAUUSD` (`9,090` tick, `$20k`, `RTT=500ms`, `25` Optuna trial)**: Nettó `+$1,944.59` (OOS: `+$421.29`), MC `100.0%` profit valószínűség, `95% VaR DD: $248.03`.
   - **`BTCUSD` (`13,874` tick, `$20k`, `RTT=500ms`, `25` Optuna trial)**: Nettó `+$575.28` (OOS: `+$863.84`), MC `99.4%` profit valószínűség, `95% VaR DD: $247.56`.

---

## 3. Élő Demó Tapasztalat (`XAUUSD`, `2026-12-01 21:36 → 22:59 CET`)
- **Teljes este (`21:36 → 22:53`)**: `EQ: $18,443.96 → $18,389.70` (`-$54.26`).
  - `21:36–21:45`: `3/3` nyereséges Trend Trailing zárás (`+$2.31`, `+$2.33`, `+$2.49`), csúcs: `$18,451.04` (`session_peak_pl: +$22.03`).
  - `21:45–22:17`: `-$5.65` esés (`3617.78 → 3612.13`) alatt az M1-es `StatePredictor` `"Bika FVG (58%)"`-ot mondott, és `max_pos: 12` miatt `13` pozíció ragadt be (`-$51.71` ebből jött).
  - `22:37–22:53` (**`MTF DRIFT & MCTS` + `DEAD_SESSION $0.90` frissítés után**): `EQ: $18,392.25 → $18,389.70` (`-$2.55`), `MTF` végig `BEARISH (51–86%) + Veto:True`, kézi `SELL_STOP` után `22:53:13`-kor `+$1.44` `[KOSÁR TP ELÉRVE]`.
  - `22:53:39 → 22:59:29`: tiszta üres könyv (`0` pozíció, `0` pending) a brókerzárásra (kimaradt a zárás előtti `$2`-es short-squeeze ugrásból).

---

## 4. Következő Session Teendői (Folytatás)
1. **Brókerzárás Előtti Pajzs (`22:45–23:05 CET`)**: kemény belépési tiltás az utolsó 15–20 percben (csak meglévő pozíciók zárása engedélyezett, új kör / pending nem indulhat).
2. **`copilot_config.json` hangolás**: `max_pos` `12`-ről `6–8`-ra csökkentése a túlhalmozás elkerülésére, és a `pending_only` vs. `Sniper` indulás összehangolása.
3. **Offline Replay frissítése**: `MTFDriftAnalyzer` + `MCTSTacticalSimulator` + `_get_session_regime` bekötése a `replay_walkforward_exam.py`-ba is, és visszatesztelése a teljes `2026-11-30 – 2026-12-01` `XAUUSD` anyagon (beleértve a `21:45–22:53` szakaszt).
4. **Aktív Killzone teszt**: London (`08:00–12:00 CET`) / NY (`14:00–18:30 CET`) élő megfigyelése a `2026-12-02`-es kereskedési napon.
5. **Rendszer állapot jelenleg**: `smc_live_trader.py` (`PID 4133379`), `copilot_panel.py`, `scalper_v6_online_bridge.py`, `tv_chart_standalone.py` fut; `EQ: $18,389.70`, `0` nyitott pozíció, brókerzárás.
