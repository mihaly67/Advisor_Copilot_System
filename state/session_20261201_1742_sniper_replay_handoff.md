# LGBM Copilot — Session Handoff (2026-12-01 17:42 CET)

## 1. Cél és Stratégiai Irány (Önálló vizsgáztatás -> Érett Copilot)
- **Alapelv**: Ha a rendszer **önállóan (robotként) nem nyereséges**, akkor Copilotként sem megbízható. Ezért először önállóan képezzük és vizsgáztatjuk (`$20,000` demo és `$100` mikroszámla profilon is) a bróker lassú, egyirányú/ellenséges algója ellen.
- **Éjszakai tanulság**: `500 ms` körüli MT5 bridge RTT-vel (`ema_rtt_ms = 457–583 ms`) a tiszta 100 ms-os tick-párbajban a bróker-algó van előnyben. Az ellenszer **nem a tick-spam**, hanem:
  1. **Valós adat-hűség** (pozíciónkénti valódi lot és MT5 dollár-P&L),
  2. **Sniper + Trend Trailing** (M5/M15 SMC + Chart Elemző + TRA-TCN konfluenciára lépés, zajban várakozás, nyertesek futtatása `$1.34`-es korai lecsapás helyett),
  3. **Offline Walk-Forward Replay Vizsgapad** (a már összegyűlt `2026-11-27`–`2026-12-01` valós log/piaci adatokon `Optuna` + `Monte Carlo` előzetes vizsga, mielőtt újra éles demóra megy).

---

## 2. Fontos Fejlesztések ebben a Sessionben

### A) Kereskedő Motor & Anti-Adversarial Finomhangolás
1. **`/data/LGBM_copilot/src/smc_live_trader.py`**:
   - **Egységes 3-forrású Irány-Konszenzus (`_get_directional_consensus`)**: Chart Elemző (`state_predictor`) + `TRA-TCN` (`hud_tcn`) + `last_smc_bias` egyesítése (`BULLISH` / `BEARISH` / `NEUTRAL`).
   - **Irány-védett gyűrűlerakás (`OUTER_BUY_LIMIT` / `OUTER_SELL_LIMIT` / `STOP`)**: ellentrendbe nem pakol közvetlenül az ár mellé limiteket (megszüntette a `274× ROSSZ IRÁNY` darálási hurkot).
    - **Session P&L pálya & Önoptimalizáló Dinamikus TP (`_update_session_pl_and_tp`)**: követi a `session_pl`, `session_peak_pl`, `session_pl_trend` (`NÖVEKSZIK` / `STABIL` / `CSÖKKEN`) pályát, visszacsatolja az RL jutalomba, és a `basket_tp` plafon alatt dinamikusan számolja az `effective_basket_tp` / `effective_ind_tp` értékeket (`$100` vs `$20k` skálázással).
   - **Zaj- és Hedge-védett vágók**:
     - `$20k`-n: `wrong_cut <= -$6.00` (min. `60s` kor, `45s` cooldown), `hard_cut <= -$14.00` (csak `total_pos_profit <= -$15.0`), `ALGO-SPIKE <= -$2.50`.
     - `hedge_protected`: kétirányú könyvnél (`$20k`: `TotPL > -$35.0`, mikro: `> -$2.50`) nem vágja el a fedező lábakat.
     - `VEGYES ARATÁS`: `$20k`-n `TotPL <= -$8.00` alatt, `+$1.20` lábtól, `15s` cooldownnal, min. `2` fedező láb meghagyásával.
     - `IDŐ-VÁGÁS`: csak nem fedezett, nem irányhelyes, kis/lapos beragadt pozíciókra (`-$3.00 .. -$0.80`, `480–900s`, `30s` cooldown).
     - `_arm_post_close_pending_shield`: `max_pos + 2` korláttal és `4.0s` cooldownnal.
   - **Telemetria javítás**: `rl_reward_history` feltöltése a `step_and_learn` után (`rl_last_reward`, `rl_avg_reward`, `rl_reward_trend` élőben frissül).

2. **`/data/LGBM_copilot/src/avellaneda_bait_engine.py`**:
   - **`INSTANT_BALANCE` / `INSTANT_MOMENTUM` / `SPIKE_PULLBACK` irányvédelem**: soha nem nyit vakon ellentrendbe `local_bias` ellenében (`inst_cd >= 6.0s`).
   - **Spike küszöb emelés**: XAUUSD `spike_v_thr` `0.42 → 0.85`, pullback cooldown min. `4.0s`.

3. **`/data/LGBM_copilot/src/agy_session_gauge.py`** (ÚJ eszköz):
   - PyQt6 Breeze Dark, tálcaikonos (`QSystemTrayIcon`) + lebegő **Antigravity Session & Token Terheltség Sávjelző**.
   - Élőben olvassa a legfrissebb `~/.gemini/antigravity/brain/*/transcript.jsonl` `PLANNER_RESPONSE` token-adatait (`input_tokens + cache_read_tokens`).
   - 4 színzóna (Zöld/Sárga/Narancs/Piros), `250k / 1M` skálaváltó, **`Session Compact`** gomb (`/compact` vágólapra másolása).
   - Telepítve Antigravity SVG ikonnal (`~/.local/share/icons/agy-session-gauge.svg`), menüvel és asztali autostarttal (`~/.config/autostart/agy-session-gauge.desktop`).

---

## 3. Éjszakai Kísérlet Eredményei (`XAUUSD`, `2026-11-29` – `2026-12-01`)
- **Ázsia nyitás előtt (`11.29 17:32 → 12.01 00:17`)**: folyamatosan emelkedett (`$19,312.81 → $19,723.38`, csúcs: `$19,729.94`).
- **Ázsia nyitástól (`00:17 → 05:43`)**: `EQ: $19,723.38 → $19,196.46` (`-$526.92`).
  - A korai körökben (`00:17–02:27`) a túl szűk vágók (`-$0.42` / `-$3.00`), a fedezet-lecsupaszító `VEGYES ARATÁS` (`319×`) és a `274× ROSSZ IRÁNY` darálás vitték el a legtöbbet.
  - A körönkénti javítások után `02:28–02:57` között (`-$10.69` Gold esésben) `12× TICK KOSÁR TP` és `WinP: 75.6%` lett; `04:27–04:57` között (`+$20.59` Gold raliban) **`+$49.80` nettó EQ-nyereség**, `13× TICK KOSÁR TP` és `95.4% WinP` született `0` pánikvágással.
  - `05:43`-kor leállítva (`smc_live_trader.py` és 30 perces ütemező kikapcsolva).

---

## 4. Nyitott Gyengeségek & Következő Feladatok (Új Session Induló Terv)
1. **Valós lotméret és pontos P&L**: `smc_live_trader.py` jelenleg `self.lot_size`-zal (`0.01`) becsüli az egyedi pozíciók P&L-jét, miközben `calc_tactical_lot` `0.03` lottal is nyit (`3×` torzítás!). Az MT5 EA-ból (`pos_volumes`, `pos_profits`) vagy helyi ticket-lot nyilvántartásból a **valós dollár-P&L** kell.
2. **Sniper + Trend Trailing mód**: `DynTP: $1.34` túl korán lezárja a jó trendet, miközben a túloldalon `-$35` lebegő ragadhat be. Kell egy **Bunker-szűrő** (oldalazó zajban ne nyisson gyűrűt) + **Trend Trailing** (erős konfluenciánál futni hagyni a nyertest).
3. **Offline Walk-Forward Replay Vizsgapad**: a `2026-11-27`–`2026-12-01` valós adatokon offline visszaellenőrizni (`$20k` és `$100` profilon is) éles demó előtt.
4. **Rendszer állapot**: jelenleg `smc_live_trader.py` és `copilot_panel.py` nem fut (csak `agy_session_gauge.py` fut a tálcán/asztalon).
