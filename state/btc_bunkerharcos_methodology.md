# BTC Bunkerharcos — Módszertan, Betanítás és Ellenlépés-Architektúra

## 1. Hogyan lett betanítva a jó BTC Twin modell?
1. **Valós Bróker Algo Kalibráció (`src/calibrate_broker_algo.py`)**:
   - `1,232,011` valódi `Merkava_BTCUSD_v1.10_*.csv` tickből kimért csatorna-eltérések (`channel_dev`), spread-tágulás (nyitott pozícióval vs anélkül) és snapback valószínűségek (`state/broker_algo_profile_BTCUSD.json`).
2. **Broker Algo Twin Szimulátor (`src/broker_twin_sim.py`)**:
   - 4-állapotú makró rezsim (`Range`, `TrendUp`, `TrendDown`, `VolShock`) + középszintű hullámok + korlátos bróker mikro-csatorna (`generate_twin_market`).
3. **Gym PPO Betanítás (`src/train_twin_ppo.py`, `180,000` lépés)**:
   - `19`-dimenziós megfigyelés (`Box(-5, 5)`), `6` diszkrét kar (`TIGHT_PRESSURE`, `BAIT_AND_TRAP`, `DEEP_SHIELD_0.90`, `BAIT_TREND_2.50`, `DEEP_SHIELD_1.50`, `BUNKER_PAUSE`).
   - Paraméterek: `ent_coef=0.02`, `max_pos=12`, `pos_pen = 0.05 * max(0, pos - 6)`, `dd_pen = 0.02 * max(0, eq_dd - 15)`.
   - Kimenet: `models/btc_asbait_gym_ppo_twin.zip` (MD5 `de8d7771f0dfe58a4e67b8ba373435c7`).
4. **Teljes élő Bunkerharcos csomag**:
   - Twin PPO + `models/online_algo_policy_v2_twin.pkl` + `models/nn_actor_critic_adv100_twin.pt` + `models/meta_nn_btcusd_6hmm.pt`.

## 2. Miért viselkedett rosszul XAUUSD-n korábban (`2026-12-07 20:26` audit), és hogyan javítottuk?
1. **`BUNKER_PAUSE` bénulás**: `8 db SELL (-$41.79)` mellett `Act=5 (BUNKER_PAUSE, AllowNew=False)` befagyasztotta az új ellenlépéseket, miközben a külső gyűrű 2 másodpercenként `OUTER_BUY_LIMIT_8`-at szórt lefelé.
2. **Vágás (`wrong_cut`) túl szigorú küszöbe**: a `SELL#2153504047 (-$13.85)` nem lett levágva, mert a `c_conf_tick` (`47%`) `< 0.55` volt.
3. **Javítás (`src/smc_live_trader.py` & `src/train_xauusd_twin_ppo.py`)**:
   - Egyoldalú elúszásnál (`>=3` pozíció egy oldalon vagy `TotPL <= -$12`) tilos a `BUNKER_PAUSE` lefagyás (`Act=4 DEEP_SHIELD_1.50`-re vált).
   - `>=4` egyoldalú vesztő pozíciónál (`TotPL <= -$18`) és ellenkező irányú `SMC/MTF` biasnál azonnali vész-ellenlépés (`MARKET_BUY` / `MARKET_SELL`) + enyhített `wrong_cut` vágás lép életbe.
   - `BUNKER_PAUSE` nyitott pozícióval büntetve van a `train_xauusd_twin_ppo.py` jutalmában (`pause_pen = 0.15`).
