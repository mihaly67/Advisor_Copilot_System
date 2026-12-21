# Session Handoff — 2026-12-06 02:20 CET

## 1. Mi történt ebben a sessionben?
1. **6-HMM Meta-NN bővítés + OOS A/B teszt (`BTCUSD`)**:
   - `meta_nn_controller.py` és `qwen_meta_controller.py` frissítve, hogy mind a 6 vízszintes HMM bar (`KL Div`, `Entropy`, `Surprise`, `LL`, `Trans`, `Osc`, `glob_dim=14`) átmenjen, 100% visszafelé kompatibilitással (`6`/`10`/`14`).
   - Külön kísérleti modell: `models/meta_nn_btcusd_6hmm.pt` (`data/meta_nn_btc_6hmm_ds.npz`).
   - Nov 2–13 OOS A/B (`data/btc_full_spectrum_eval.npz`): **maradt a nyerő `4-HMM + PPO_GYM` (`+16.90$`, `MaxDD=15.15$`, `149` kötés)** a `6-HMM + PPO_GYM` (`-71.83$`, `MaxDD=138.65$`, `242` kötés) ellenében.
2. **Élő BTCUSD éjszakai HMM + Kombinatorikai + Statisztikai Audit (`21:48–01:55`)**:
   - A 3 nagy krízisnél (`23:07–23:16`, `23:58–00:52`, `01:25–01:50`) a `bayesian_surprise` (`1.11–2.69`) és a `dq_speed` (`0.73–1.41`) **minden egyes rendkívüli ütésnél** jelzett, miközben az `anomaly_score` (`0.331–0.351`) gyakran `"normal"` maradt.
   - `01:54–01:56` között az `ICMarketsEU-Demo` 2 másodpercenként bontotta a kapcsolatot (`[no connection]`), ezért blokkolódtak a `CLOSE_POS` és `FIREGRID` parancsok.
3. **500k valós BTCUSD tick-csoport (`N=25` tick) vizsgálat**:
   - `Tick-Burst` (`ER>=0.60`, `1.14s`): **`62.6%` visszafordulás** már a következő `+1` csoportban (`-1.72$`, `+3` csoportra `-2.69$`).
   - `Ping-Pong Sweep` (`ER<0.25`): **`1.32x`** várható volatilitás.
   - `Spread-Ugrás`: **`1.34x`** várható volatilitás.
4. **Beépített védelem és újraindítás**:
   - Új modul: `/data/LGBM_copilot/src/tick_hmm_guard.py` (`TickHMMGuard`: tick-burst snapback wait, pingpong/spread/gap freeze, M1 `Surprise >= 1.08` / `dq_speed >= 0.70` / `is_interrupted` / `rare_trans` vészfék, és `15s/60s` bróker zárás-blokk védelem).
   - Bekötve: `src/qwen_meta_controller.py` -> `src/smc_live_trader.py`.
   - Jelenleg futó élő folyamatok: `advisor_window.py --symbol BTCUSD` (`PID 3491063`) és `smc_live_trader.py --symbol BTCUSD --strategy as_bait --mode sl` (`PID 3491418`).

## 2. Következő session feladat: 0–24 Ubuntu VPS költöztetés
- A felhasználó megadja az Ubuntu VPS (RDP képernyő + Wine MT5) IP-címét / hozzáférését.
- **Teendők a VPS-en**:
  1. Környezet ellenőrzése (CPU/RAM/GPU, Wine + MT5 IC Markets EU, Python venv, `systemd` / `tmux` / auto-restart).
  2. `/data/LGBM_copilot` (forráskódok: `smc_live_trader.py`, `advisor_window.py`, `tick_hmm_guard.py`, `qwen_meta_controller.py`, `meta_nn_controller.py`, `hmm_anomaly_detector.py`, aktív modellek: `meta_nn_btcusd_hmm.pt`, `meta_nn_xauusd_hmm.pt`, `btc_asbait_gym_ppo.zip`, `models/hmm/*`, `config/*`) átvitele és útvonalak igazítása.
  3. MT5 Wine + `Merkava_Behavioral_Profiler_v3.0_Online` EA + ZMQ `5557/5558` + `Algo Trading` ellenőrzése.
  4. 0–24 órás felügyelt szolgáltatás (`systemd` / watchdog auto-restart) beállítása `advisor_window` + `smc_live_trader` számára az RDP kijelzőn (`DISPLAY`).
