# Session Handoff — 2026-11-28 23:20 (`Scalper Station Pro`, `Copilot Panel`, `XAUUSD/US500` PPO + Optuna, `STOP`/Diagnosztika/Sebesség)

## 1. Scalper Station Pro — Asztali / Háttér Mód (`HMM` & `Flow Momentum`)
- **Preferencia-perzisztencia (`/data/LGBM_copilot/state/launcher_prefs.json`):**
  - [scalper_station_launcher.py](file:///data/LGBM_copilot/src/scalper_station_launcher.py): `hmm` és `indicator` sorokhoz **🖥️ Asztalon / 🕶️ Háttérben** váltógomb (`toggle_panel_mode`), keretezés és függőleges méretezés javítva (`112×32` gomb, `136×32` pill, `54px` brókergombok).
  - [hmm_viz_panel.py](file:///data/LGBM_copilot/src/hmm_viz_panel.py) & [indicator_panel.py](file:///data/vizualizácio/indicator_panel/indicator_panel.py): `--background` / `--desktop` kapcsolók és `SIGUSR1` (megjelenítés) / `SIGUSR2` (elrejtés) élő jelzéskezelés `QTimer` segítségével.
  - [tv_hmm_start.sh](file:///data/LGBM_copilot/tv_hmm_start.sh) & [scalper_watchdog.py](file:///data/LGBM_copilot/src/scalper_watchdog.py): induláskor és auto-recovery esetén is öröklik a mentett módot.

## 2. Copilot Motor Indítás, SL/RL Audit & Tüskék Elleni Védelem
- **Copilot végrehajtó motor ([smc_trader_start.sh](file:///data/LGBM_copilot/smc_trader_start.sh), [tv_hmm_start.sh](file:///data/LGBM_copilot/tv_hmm_start.sh)):**
  - Javítva a `smc_trader_start.sh` (`jules_venv` aktiválás, `PYTHONPATH=/data/LGBM_copilot/src`, `--symbol "$SYM" --strategy as_bait --mode sl`), és bekötve a `tv_hmm_start.sh` `start_copilot`/`stop_copilot`/`nuclear_kill` folyamatokba.
  - A [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py) alapértelmezett CLI paraméterei is `as_bait` + `sl`-re állítva.
- **SL-vadász tüskék elleni védelem ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)):**
  - Kikapcsolva a régi `Pure SMC / Bulldozer` végrehajtás és a `manage_active_position()` (`SL_ZONE` / `BREAKEVEN` `CEASE_FIRE`).
  - A `SMART PRUNE` és `SHRINK_RANGE` veszteségvágások `sl_per_001 > 0` feltételhez kötve (ha `0.0`, nem zár vesztest szúrásra).
- **SL/RL Audit ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py), [online_regime_rl.py](file:///data/LGBM_copilot/src/online_regime_rl.py)):**
  - SL emberi MT5 figyelés (`_sl_primed`) `STOP` módban és `0` pendingről indulva is aktív; `CEASE_FIRE` is frissíti a `_bot_last_cancel_ts`-t.
  - `rl_enabled` kapcsoló bekötve a `step_and_learn(..., rl_enabled=...)` hívásba.
  - `Pend[0,0,0,0]` / `max_pos` deadlock feloldva (`need_buy_pend` / `need_sell_pend`).

## 3. Szabad Paraméterezés, Tickszintű Kosár TP/SL, ACK, Sebesség & Ébresztő
- **Szabad paraméterezés & Tickszintű Kosárzárás ([copilot_config.py](file:///data/LGBM_copilot/src/copilot_config.py), [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)):**
  - Bekötve a korábban beégetett `tp_per_001 == 0.0` (`999999.0`), `pair_prune_min`, `lot_min`/`lot_max`, `max_pos` mezők.
  - `basket_tp` és `arena_reset_loss` áthelyezve **tickszintre** a `process_tick()`-be (már `>= 1` pozíciónál, 15s várakozás nélkül azonnal zár).
- **Oda-vissza ACK & Animált Save gomb ([copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)):**
  - `sp.interpretText()` minden mezőn; `config_seq` → `/data/LGBM_copilot/state/copilot_config_ack.json` → animált **`✅ VISSZAIGAZOLVA! (XX ms)`** gomb.
- **Sebesség & Ébresztő & Diagnosztika ([avellaneda_bait_engine.py](file:///data/LGBM_copilot/src/avellaneda_bait_engine.py), [copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)):**
  - `Sebesség Szorzó (speed_mult: 0.25x–5.00x)` skálázza a trader és `AvellanedaBaitEngine` ciklusidőit/cooldownjait.
  - **⚡ ÉBRESZTŐ** gomb (`wake_seq`): azonnal `AKTÍV` állapotba kapcsol, elindítja a Tradert ha áll, és törli az összes cooldownt.
  - **🩺 Élő Diagnosztika (Felugró ablak)** (`QDialog`, 1s auto-frissítés): folyamatok, TCP 5556, modell, `[ONLINE RL]`/`[SL TANULÁS]`, konfig/ACK szinkron, `[GRID ANALYTICS]` + utolsó 22 logsor.

## 4. `XAUUSD` & `US500` PPO GPU Tanítás + Optuna & Multi-Instrumentum Támogatás
- **2-modelles PPO GPU (`Quadro P4000`, [train_nn_rl_gpu.py](file:///data/LGBM_copilot/src/train_nn_rl_gpu.py)):**
  - **XAUUSD:** `nn_actor_critic_XAUUSD_adv100.pt` (`NoKZ_24h`: `+$4.23`, `PF=99.9`), `nn_actor_critic_XAUUSD_adv0.pt` (`NoKZ_24h`: `+$1.06`, `PF=99.9`).
  - **US500:** `nn_actor_critic_US500_adv100.pt` (`$0.00` DD), `nn_actor_critic_US500_adv0.pt` (`KZ_Only`: `-$4.11`, `PF=0.981`).
- **Optuna Pending-Geometria ([optuna_pending_geometry.py](file:///data/LGBM_copilot/src/optuna_pending_geometry.py), [broker_algo_sim.py](file:///data/LGBM_copilot/src/broker_algo_sim.py), [optuna_presets.json](file:///data/LGBM_copilot/state/optuna_presets.json)):**
  - **XAUUSD (`5$–25$` kör):** `XAUUSD_Geom_Adv0_Top1` → **`+$238.77`**, DD `$572.19` (`5.35%` `$10k`-n), `PF=1.277`, `4` gyűrű, `11.0$` alap, `12.0$` lépés, `vol=0.3`.
  - **US500:** `US500_Geom_Adv0_Top1` → **`+$45.43`**, DD `$36.74` (`0.36%` `$10k`-n), `PF=2.996`, `3` gyűrű, `8.0` alap, `2.0` lépés.
  - **BTCUSD, XAUUSD, US500** presetek egységesítve az `optuna_presets.json`-ban.
- **Automatikus instrumentum-felismerés ([online_regime_rl.py](file:///data/LGBM_copilot/src/online_regime_rl.py), [copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)):**
  - Ablakcím eltávolítva a beégetett `BTCUSD`-ről (`🎛️ RL + SL Copilot Vezérlő Panel`), aktív instrumentum + modell kijelzés és dinamikus `.pt` betöltés (`set_symbol`).

## 5. Biztonságos `STOP` Indulás & `Positions` Ablak
- **Kötelező `STOP` indulás ([tv_hmm_start.sh](file:///data/LGBM_copilot/tv_hmm_start.sh), [copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)):** Induláskor mindig `trading_enabled = False`.
- **Trading Panel `Positions` ([main.py](file:///data/LGBM_copilot/src/trading_panel/main.py)):** Induláskor rejtve marad, csak a **POSITIONS** gombra nyílik meg.
