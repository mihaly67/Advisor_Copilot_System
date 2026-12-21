# Session Handoff — 2026-11-28 03:46 (`BTCUSD` Szimulátor Audit, 2-Modelles PPO, Optuna, PyQt6 Copilot Panel)

## 1. Szimulátor-Audit & 4+ Éves Adatvizsgálat
- **4+ éves M1 CSV (`/data/dev/LGB_copilot_system/RAW_CSV/BTCUSD/M1_BTCUSD_20220103_20261030.csv`):** `2,499,631` bár (`$15,488 → $126,209`), extrém farok-kockázat (`kurtosis = 122.74`), erős volatilitás-klasztereződés (`ARCH-LM p = 5.37e-234`), enyhe 1M–15M mean-reversion (`VR(5)=0.9666, VR(15)=0.9338`), `15–21h` csúcs (`17h: 10.29 bps`).
- **Javított szimulátor ([broker_algo_sim.py](file:///data/LGBM_copilot/src/broker_algo_sim.py)):**
  - Javítva a hamis `min(ask_c, px + slip)` limit-kitöltési hiba (pontos limitár), beépítve az `O->L->H->C` / `O->H->L->C` gyertyán belüli út, Killzone-végi pozíciózárás (`close_on_kz_end`), `bps`/volatilitás-skálázás (`use_bps_scaling`), ütemezett TP, többgyűrűs pending-geometria és `$1,000` / `$10,000` tőke + margin `stopped_out`.
  - Őszinte 1 éves benchmark ([sim_1year_results.csv](file:///data/LGBM_copilot/logs/sim_1year_results.csv)): a korábbi vak skalp-hálók valós költségekkel mind veszteségesek (`-$3,261` .. `-$58,259`).

## 2. Két PPO GPU Modell (`Quadro P4000`) & Folyamatos Online Tanulás
- **2-modelles PPO GPU tanító ([train_nn_rl_gpu.py](file:///data/LGBM_copilot/src/train_nn_rl_gpu.py)):** szabályalapú tanító nélkül, valós szimulátor-jutalommal tanítva (`ppo_2models_oos_results.csv`):
  - **Modell 1 (100% ellenséges algó ellen):** `/data/LGBM_copilot/models/nn_actor_critic_adv100.pt`
  - **Modell 2 (Tiszta piac, `adv=0`):** `/data/LGBM_copilot/models/nn_actor_critic_adv0.pt` (`DEEP_SHIELD`: `$0.00` DD)
- **Folyamatos online tanulás ([online_regime_rl.py](file:///data/LGBM_copilot/src/online_regime_rl.py)):**
  - `SGDRegressor` átállítva `invscaling`-ről **`constant` (`eta0=0.015`)** tanulási rátára (nem tompul el `37k+` frissítés után sem).
  - Élő `TD(0)` Actor-Critic frissítés az `NNPolicyNet`-en + `SL` emberi MT5 beavatkozás-tanulás (`learn_from_human`) az aktív modellre.
  - Panel kapcsolók: `set_model_profile("adv100" | "adv0")`, `set_killzone_only(True | False)`.

## 3. Optuna Optimalizálás (`$1,000` és `$10,000` tőkével, `12` hét OOS)
- **Belépések & TP ütemezés ([optuna_sim_optimizer.py](file:///data/LGBM_copilot/src/optuna_sim_optimizer.py), [optuna_tp_schedule.py](file:///data/LGBM_copilot/src/optuna_tp_schedule.py)):**
  - A korai egyedi skalpolás (`tp > 0`) rontja a kosarat (`-$664` .. `-$934`). A nyerő szabály: **`tp = 0.0` + `Kosár TP` + `Páros tisztítás`**.
- **Pending geometria ([optuna_pending_geometry.py](file:///data/LGBM_copilot/src/optuna_pending_geometry.py)):**
  - **Tiszta piac (`Geom_Adv0_Top2`):** **`+$21.65`**, DD `$21.76` (`2.17%` `$1k`-n, `0.22%` `$10k`-n), `2` gyűrű, `32$` alap, `8$` lépés, `0` reset.
  - **Ellenséges algó (`Geom_Adv100_Top1`):** **`+$9.17`**, DD `$20.78` (`2.06%` `$1k`-n, `0.21%` `$10k`-n), `2` gyűrű, `40$` alap, `20$` lépés, `vol_mult=0.60`, `0` reset.

## 4. PyQt6 Copilot Vezérlő Panel & Scalper Station Pro Integráció
- **Hot-reload konfig ([copilot_config.py](file:///data/LGBM_copilot/src/copilot_config.py), `/data/LGBM_copilot/state/copilot_config.json`):**
  - Fő **`trading_enabled` START/STOP** kapcsoló (alapértelmezetten `False` = STOP, `0` parancs küldése).
  - `arena_reset_loss = 0.0` alapértelmezett (eltávolítva a beégetett `-$7.00`-os és `185$`-os pozíciótörlés a [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)-ból).
  - Szabad paraméterezés minden mezőre (`TP/SL 0–10000$`, `Kosár TP 0–10000$`, `Reset -100000..0`, `MaxPos 1–200`, `Lot 0.01–10.0`, `Gyűrűk 0–20`).
- **PyQt6 Panel ([copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)) & Útmutató ([COPILOT_PANEL_GUIDE.md](file:///data/LGBM_copilot/docs/COPILOT_PANEL_GUIDE.md)):**
  - Felugró `QDialog` súgó ablak jól látható `#3daee9` görgetősávval.
- **Scalper Station Pro ([tv_hmm_start.sh](file:///data/LGBM_copilot/tv_hmm_start.sh), [scalper_station_launcher.py](file:///data/LGBM_copilot/src/scalper_station_launcher.py)):**
  - `copilot` modul bekötve `start`/`stop`/`restart`/`status`/`nuclear_kill` folyamatokba.
  - Javítva az `is_proc_alive()` `shell=True` ön-egyezési hiba (`shell=False`, saját PID kizárva).
