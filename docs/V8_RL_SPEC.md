# BTCUSD v8 RL Motor — Architektúra Specifikáció (`CARD-01`)

> **Dátum:** 2026-12-28 | **Verzió:** `v1.1` (Ön-Audit lezárva — 7 logikai/élő él-eset javítva) | **Állapot:** `CARD-01 [DONE]` → `CARD-02 [IN_PROGRESS]`  
> **Célcsomag:** `/data/LGBM_copilot/src/btc_v8_rl/` (teljesen önálló, tiszta csomag — **0 sor módosítás** a régi `btc_l4_units_exec_fa_lgbm_mcts.py`-ban)  
> **Fejlesztő/GPU gép (`Jules`):** Python 3.11.2 (`/home/Jules/jules_venv/bin/python3`), `torch 2.7.1+cu118` (`Quadro P4000`), `numba 0.67.0`, `optuna 5.0.0`, `gymnasium 1.0.0`  
> **Élő/Demó gép (`mx-1`):** `Xeon E5-2640 v4`, `NVS 310` (**nincs CUDA** → CPU-n gyors, `< 0.5 ms` inferencia kötelező)

> **v1.1 Ön-Audit módosítási napló (7 kijavított él-eset):**
> 1. **`basket_pnl` / `basket_mfe_usd` követés:** `basket_pnl = basket_realized_since_flat + floating_upnl` (nullázás csak `n_open == 0`-nál) → részleges nyereséges `CUT_WORST` nem vált ki hamis givebacket.
> 2. **`giveback_frac` (`obs[48]`) zaj-padló:** `0.0`, ha `basket_mfe_usd < $0.25` (nincs `1e-6` felrobbanás); `obs[44]` és `obs[47]` pontos egységei rögzítve.
> 3. **MT5 `INVALID_STOPS` őr aszinkron `LOCK_BE_SL`-re:** `t+1s`-nél `new_sl` csak akkor lép érvénybe, ha `new_sl < bid[t+1] - 2.0` (LONG) / `new_sl > ask[t+1] + 2.0` (SHORT) és szigorúan javítja a régi SL-t.
> 4. **Explicit MT5 mikroszámla-szerződés:** `E_0 = $100.00`, `leverage = 100.0`, `contract_size = 1.0` (`0.01 lot = 0.01 BTC`), `stop_out_level = 0.50`.
> 5. **ATR padlók & `obs[15]`/`obs[30]` de-duplikálás:** `atr_m1_f = max(atr_m1, 15.0)`, `box_width >= 15.0`, `atr_m15_f = max(atr_m15, 20.0) if atr_m15 > 1.0 else 3.0 * atr_m1_f`; `obs[15] = log(atr_m1_f / max(ema_60m(atr_m1_f), 15.0))`.
> 6. **Pontos 2-sub-tick sorrend & cooldown szabály:** Sub-tick 1 (`t→t+1`: meglévő SL/stop-out → késleltetett parancs) → Sub-tick 2 (`t+1→t+2`: összes aktív SL/stop-out → zárás `t+2`-n); univerzális `cooldown_rem` **minden** zárásra, irányított `sl_dir_cd_rem` **csak** veszteséges bróker SL/stop-out (`pnl < 0`) esetén.
> 7. **`LIVE_DEEP_L2` cache rögzítés, `high/low` paritás & `DEV6` gap-kezelés:** `ts <= engine_cache_live_deep_l2["ts"][-1]` (`2026-12-19T14:50:22Z`, kizárva az utólag érkező `+26 540` sort); `12` diszjunkt `TRAIN_DAYS` szegmens (`155.00h`) + `1` tiszta `LIVE_DEEP_L2` (`104.81h`, `377 311` sor) = `259.81h`, mindegyikben `>= 3600s` warmup; `LIVE_DEEP_L2` esetén `high_ask = ic_ask`, `low_bid = ic_bid`; `dt > 10s` gapnél közvetlen ugrás `idx_next`-re fantom sub-tick nélkül.

### Forrás-jelölési fegyelem (Nulla Hallucináció)

Minden állítás, képlet és paraméter ebben a dokumentumban az alábbi **három címke** egyikét viseli:

- **`[RAG-IGAZOLT]`** — Közvetlenül a `/data/ml/` lemezen lévő forráskódból, pontos fájlútvonallal és sorszámmal ellenőrzött módszer, képlet vagy hiba.
- **`[PROJEKT-IGAZOLT]`** — Közvetlenül a `/data/LGBM_copilot/` kódból, a `commander_lab.db`-ből, a `TRAIN_DAYS` adatokból vagy a `btc_v8_rl_cards.md` naplókból mért tény.
- **`[KALIBRÁLANDÓ — CARD-03/04 ABLÁCIÓ]`** — Projekt-specifikus küszöbérték vagy hiperparaméter, amely **nem** szakirodalmi konstans; kizárólag a `DEV` (6 ablak) adatokon végzett szisztematikus ablációban szabad rögzíteni (`HOLDOUT_DAYS` vakon marad).

---

## 1. Cél, Baseline és Felszámolt Rendszerhibák

### 1.1 Hivatalos `V7B` Baseline (megverendő elfogadási küszöb)

`[PROJEKT-IGAZOLT]` Forrás: `/data/LGBM_copilot/lab/commander_lab.db`, `experiments` tábla, `exp_id = V7B_GUERRILLA_ZERO_OB` (`2026-12-23T17:57:42Z`):

| Blokk | Ablakok | Nettó P&L | MaxDD | WR% | R:R |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev 6w** | `5` Binance + `1` Live Deep-L2 | **`+$46.673`** | `$26.526` | `57.1%` | `0.92` |
| **Holdout 6w** | `6` diszjunkt vak Binance nap | **`+$26.009`** | `$14.011` | `55.4%` | `0.88` |
| **Összesített 12w** | **12 Blind OOS ablak** | **`+$72.682`** | — | — | — |

### 1.2 A v8 architektúra által gyökerestől felszámolt bizonyított hibák

`[PROJEKT-IGAZOLT]` Forrás: `/home/Jules/.gemini/config/rules/btc_v8_rl_cards.md` §1 és `/data/LGBM_copilot/src/` forrásaudit:

1. **Kódkomplexitás és ál-RL:** A régi `~17 200` soros rendszer (`smc_live_trader.py` + `btc_l4_units_exec_fa_lgbm_mcts.py` + L2/L3/L5) felügyelt LightGBM-re épülő, kézi `if/else` szabályhalmaz volt (`live_updates=0`), amelyben `REARGUARD_SHIELD ↔ AMBUSH_CANCEL` ping-pong (`18× / 36s`) és árva `FLANK_HEDGE BUY_STOP` megbízások (`4` bukó kötés = `-$2.69`) keletkeztek. A v8-ban **egyetlen RL ügynök** dönt minden belépésről, ráépítésről, védelemről és kiszállásról, **0 árva pending** mellett.
2. **Szisztematikus `MTF` vs `M1 SMC` / `TRA-TCN` irányellentmondás:** A `TRAIN_DAYS` (`2 286` cache sor) mérése szerint amikor `|mtf_signed| >= 0.50` (az idő `61.7%`-a), az `M1 SMC` **`37.6%`-ban**, a `TRA-TCN` pedig **`22.5%`-ban** szembemegy az `MTF` főtrenddel — ez pontosan tükrözi az `mx-1` 5 órás éjszakai hibát (`85.7% BEARISH MTF`, `30.6% BULLISH SMC`, `7/7` bukó főtrend elleni `BUY` = `-$4.56`). A v8-ban ezt **hard `MTF` akciómaszk** + **`MacroHFT`-stílusú `adaLN` feltételes kapuzás** + explicit `mtf_smc_agree` / `mtf_tcn_agree` feature-ök kezelik.
3. **`07:43–07:47` BE-SL cooldown hiba és MFE giveback:** A [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py#L4970-L4971) csak a bot által kibocsátott `CLOSE_POS|` parancsnál frissítette a `_last_bot_close_pos_ts`-t, a **bróker által kiütött BE-SL zárást figyelmen kívül hagyta**. A v8-ban **bármely** nyitott pozíciószám-csökkenés univerzális cooldown-t indít szimulátorban és élőben egyaránt, és a `LOCK_BE_SL` / `CLOSE_ALL` akciók közvetlenül az RL ügynök kezében vannak.
4. **Zajos/halott feature-ök kizárása:** `NOISY_OB_IDX [58, 59]` (`obi_5`, `wall_skew`), `DOM` és `TCN30` továbbra is **`[INFO-ONLY]`**; a `polars_dir` (`0.0%` nemnulla) és `polars_conf` (konstans `50.0`) szintén kizárva.
5. **IC Markets ECN végrehajtási fizika:** `DIRECT_MARKET` (`MARKET_BUY` / `MARKET_SELL`, `0` kezdeti SL) + aszinkron `MODIFY_POS_SL`, `USD_PER_PT_001 = 0.01`, dinamikus spread `clip(5.0 + 0.015 * max(0, rng_1m - 120), 5.0, 15.0)` ([btc_eval_multiday_oos_arena.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_eval_multiday_oos_arena.py#L216)).

---

## 2. `/data/ml` Tudásbázis-Integráció & Teljes Forráskód-Audit

### 2.1 Új SOTA GitHub repók klónozása és RAG-integrációja

`[RAG-IGAZOLT]` A `CARD-01` kutatás során **10 hiányzó SOTA RL repó** került `--depth 1`-gyel `/data/ml/` alá, teljes vektorizálással és tudásgráf-szinkronnal:

| Repó | Chunks | Forrás | Fő szerep a v8-ban |
| :--- | :---: | :--- | :--- |
| `EarnHFT` | `189` | `TradeMaster-NTU/EarnHFT` | Bid/ask MTM jutalom, Risk-Bounded PES, v8.1 DP Q-tanár |
| `MacroHFT` | `33` | `ZONG0004/MacroHFT` | DiT `adaLN` feltételes adapter, 0-init hyper-router |
| `TradeMaster` | `1 029` | `TradeMaster-NTU/TradeMaster` | `PRUDEX` 6-tengelyű kiértékelés, AuxVol ötlet *(DeepScalper bugok kiszűrve)* |
| `FinRL_Contest_2024` | `94` | `Open-Finance-Lab/FinRL_Contest_2024` | Vektorizált 1s/2s szim, Boltzmann ensemble, flat-entry gate |
| `FinRL_Contest_2025` | `198` | `Open-Finance-Lab/FinRL_Contest_2025` | Multi-horizon kvantilis címkék, RNN burn-in *(leakage bugok kiszűrve)* |
| `cleanrl` | `607` | `vwxyzjn/cleanrl` | PPO 37 implementációs részlet (init, `eps=1e-5`, `k3` KL) |
| `d3rlpy` | `1 136` | `takuseno/d3rlpy` | Regularizált `DiscreteBC` warm-start képlet *(IQL/CalQL csak continuous!)* |
| `gym-mtsim` | `48` | `AminHP/gym-mtsim` | MT5 margin/free_margin/stop-out képletek *(lassú/vak részek kiszűrve)* |
| `CPPO` | `267` | `yingchengyang/CPPO` | Auditálva → **ELUTASÍTVA** (kritikus buffer-bug) |
| `omnisafe` | `716` | `PKU-Alignment/omnisafe` | Truncation bootstrap, `PPOSaute` DD budget, v8.1 `CPPOPID` matek |

**Ellenőrzött tudásbázis-metrikák (előtte → utána):**
- `ml_rag_v2.db`: `chunks: 1 072 566 → 1 076 883` (`+4 317`, `100%` GPU-beágyazva P4000-en, `0` NULL), `graph_edges: 512 785 → 513 051` (`+266`).
- `ml_faiss.index` / `ml_faiss_id_map.npy`: `595 003 → 599 320` (`IndexFlatIP`, `dim=384`, `0` régi vektor elvesztve).
- `knowledge_graph.db`: `concepts: 417 626 → 421 383` (`+3 757`), `edges: 501 121 → 505 124` (`+4 003`), `10/10` új repó jelen.

### 2.2 Átvett, forráskódból igazolt minták (`[RAG-IGAZOLT]`)

| # | Forrás (pontos fájl + sorszám) | Átvett technika / képlet | Hol használjuk a v8-ban |
| :-: | :--- | :--- | :--- |
| 1 | `/data/ml/cleanrl/cleanrl/ppo.py:L56-277`; `docs/rl-algorithms/ppo.md:L78-92` | Ortogonális init (hidden $\sqrt{2}$, critic `1.0`, actor `0.01`, bias `0.0`), `Adam(eps=1e-5)`, lineáris LR csökkentés, per-minibatch advantage norm, `clip_coef=0.2`, Schulman `k3` `approx_kl`, `max_grad_norm=0.5` | `ppo_agent.py`, `train_ppo.py` |
| 2 | `/data/ml/sb3-contrib/sb3_contrib/common/maskable/distributions.py:55-68` | FP32 `-1e8` logit maszkolás (soha `-inf`, soha FP16) + valid-only entrópia `torch.where(mask, p_log_p, 0.0)` | `ppo_agent.py` `MaskedCategorical` |
| 3 | `/data/ml/omnisafe/omnisafe/adapter/onpolicy_adapter.py:L119-135` | Helyes **truncation bootstrapping** (`truncated and not terminated` → $V(s_{\text{final}})$ bootstrap; `terminated` → `0`) — javítja a CleanRL `ppo.py:192` hibát! | `train_ppo.py` GAE |
| 4 | `/data/ml/omnisafe/omnisafe/adapter/saute_adapter.py:L61-75` | `PPOSaute` hátralévő kockázati költségkeret feature (`remaining_dd_budget`) közvetlenül az `obs`-ban (duális változó instabilitás nélkül) | `obs[53]` |
| 5 | `/data/ml/omnisafe/omnisafe/common/pid_lagrange.py:L107-125`; `onpolicy_buffer.py:L224-229` | v8.1 `CPPOPID`: külön $V^C$, **csak átlag-centrált** cost advantage (nincs std osztás!), skála-invariáns $(A^R - \lambda A^C)/(1+\lambda)$, pozicionális PID explicit $\lambda_{\max}$ plafonnal | v8.1 opció (`train_ppo.py`) |
| 6 | `/data/ml/tradingbot-aurum/aurum/execution/simulator.py:1-60,92-125,360-530`; `costs.py:349-535` | 4-fázisú kauzális bar-elszámolás, pesszimista SL-before-TP, gap-fill stopok, aszimmetrikus `CostModel` (SL csúszik, limit nem; spread + fix + range-arányos slippage) | `btc_rl_env.py` |
| 7 | `/data/ml/tradingbot-aurum/aurum/rl/env.py:424-465,553-563`; `train.py:119-167,242-259,474-476` | Train-fitted `RobustScaler` (`[-5, 5]`, `obs` clip `[-10, 10]`), `norm_obs=False, norm_reward=True`, skálafüggetlen ügynökállapot, MTM/log-wealth − inkrementális DD − turnover jutalom | `data_loader.py`, `rewards_and_masks.py` |
| 8 | `/data/ml/tradingbot-aurum/aurum/backtest/engine.py:395-401`; `live/mt5.py:463-507` | Irányított post-stop cooldown + MT5 `MID ↔ BID/ASK` SL/TP konverzió | `btc_rl_env.py`, `live_adapter.py` |
| 9 | `/data/ml/MLP/torchtrade/envs/offline/sequential.py:153-163,561-657`; `vectorized_sequential.py:41`; `core/default_rewards.py:46-48`; `core/state.py:18-62`; `core/offline_base.py:72-83,211-247` | Egységes `account_state` paritás, `float64` belső könyvelés, csőd/kill-switch padlóbüntetés, `SeedSequence(seed).spawn(K)`, `POSITION_UNKNOWN` truthy élő fail-safe | `btc_rl_env.py`, `train_ppo.py`, `live_adapter.py` |
| 10 | `/data/ml/MacroHFT/model/net.py:15-55,77-78` | DiT-stílusú **`adaLN`** feltételes adapter: `modulate(x, shift, scale) = x * (1 + scale) + shift` (a micro stream-et MTF + portfólió kontextus kapuzza; L55 bug javítva `dim=-1, keepdim=True`-ra) + 0-init router (v8.1) | `ppo_agent.py` (`v8-AdaLN`) |
| 11 | `/data/ml/EarnHFT/EarnHFT_Algorithm/tool/demonstration.py:189-294`; `data/split_data.py:13-25`; `env/low_level_env.py:176-245`; `RL/util/episode_selector.py:194-230`; `ddqn_pes_risk_aware.py:325-329` | Bid/ask MTM lépésjutalom, **Risk-Bounded Inverse-KDE PES** (`[5%, 95%]` kvantilis clamp), véletlen kezdő portfólió-állapotok; v8.1 kétirányú DP Q-tanár + `future_sight` farok + csökkenő hőmérsékletes KL | `train_ppo.py`, v8.1 fallback |
| 12 | `/data/ml/FinRL_Contest_2024/Task_1_starter_kit/trade_simulator.py:99-101`; `erl_run.py:430-436`; `Submission/Task_1/Cryptocurrency_Trading_with_Ensemble_Learning.pdf` | Pre-allokált NumPy/Tensor vektorizált szimulátor 1 lépés késleltetéssel, **Boltzmann valószínűség-összeadás** ($\bar\pi = \frac{1}{K}\sum_k \pi_k$) & **szorzás** ($\sum_k \log \pi_k$) ensemble, flat-entry margin gate | `btc_rl_env.py`, `eval_v8_oos.py` |
| 13 | `/data/ml/gym-mtsim/gym_mtsim/simulator/mt_simulator.py:45-54,75-94,147,257-267` | MT5 `free_margin = equity - margin`, `margin_level = equity / margin`, azonnali spread-levonás nyitáskor, bróker stop-out (legrosszabb láb zárása először), hívható sztochasztikus spread | `btc_rl_env.py` |
| 14 | `/data/ml/qlib-main/qlib/rl/reward.py:17-50`; `finite_env.py`; `data_queue.py` | `PAPenaltyReward` négyzetes burst-halmozási büntetési elv, komponensenként logolt `RewardCombination`, pontosan-egyszeri eval sor | `rewards_and_masks.py`, `eval_v8_oos.py` |
| 15 | `/data/ml/Reinforcement-Learning-for-Market-Making-main/code/environments/mc_environment_deep.py:534-537` | Végrehajtható likvidációs MTM $H_t$ (mid helyett valódi bid/ask kilépési érték) | `btc_rl_env.py` |
| 16 | `/data/ml/MARLlib-master` (`ppo_family.rst`, `ippo.yaml`) | Külön `p_encoder`/`vf_encoder`, `obs`-ba csomagolt action mask (nincs extra IPC hívás), nagyobb minibatch + kevesebb epoch (`4..8`) | `ppo_agent.py`, `train_ppo.py` |
| 17 | `/data/ml/d3rlpy/d3rlpy/models/torch/imitators.py:176-192` | Regularizált `DiscreteBC` (`CE + β * mean(logits^2)`, `β ∈ [0.1, 0.5]`) tiszta PyTorch-ban, kizárólag v8.1 warm-startként (soha régi `trades` táblán!) | v8.1 fallback |
| 18 | `/data/ml/GRU/machine-learning-for-trading-main` (`06_strategy_definition/02_cv_foundations.py:157-170,364-662,931-1067`; `16_strategy_simulation/{11_sharpe_ratio_inference.py,12_dsr_validation.py:820-1210,13_ras_protocol.py:211-360,617-668,14_cost_sensitivity.py:130-260}`; `21_rl_execution_hedging/{01_algorithms_comparison.py:22-27,03_market_making_ppo.py:402-406,04_crypto_execution_rl.py:152-186}`); `FinRL_Crypto/function_{CPCV,PBO}.py`; `fold-main/fold/splitters.py:310-346` & `src/fold/loop/backtesting.py:114-136` | Purged/Embargoed CV, CSCV/PBO, DSR, **Rademacher Anti-Serum (RAS)** (annualizálás kizárólag a korlát *után*!), párosított SE a baseline-hoz képest, teljes újra-szimulációs költség-érzékenységi görbe | `data_loader.py`, `eval_v8_oos.py` |
| 19 | `/data/ml/TradeMaster/trademaster/evaluation/market_dynamics_labeling/PRUDEX_README.MD`; `environment.py:251-263` | `PRUDEX` 6-tengelyű kiértékelés (akció-entrópia, variancia, rezsim-bontás) + opció: ténylegesen bekötött forward log-volatilitás segédfej (`v8-AuxVol` abláció) | `eval_v8_oos.py`, `ppo_agent.py` |

### 2.3 Igazolt bugok, cikk-vs-kód eltérések és ELUTASÍTOTT minták (`[RAG-IGAZOLT]`)

| Forrás | Igazolt hiba / eltérés (fájl + sorszám) | Döntés |
| :--- | :--- | :--- |
| `TradeMaster` (`DeepScalper`) | `dqn.py:85` eldobja a `{"volidality": self.var}` segédjelet; `algorithmic_trading_BTC_deepscalper_*.py:48` `soft_update_tau=0` (**befagyott target net!**); napi adat; `environment.py:231-237` hindsight jutalomban `0` költség; `196-247` short duplalevonási bug; `utils.py:229-233` globális-max MDD bug | **ELUTASÍTVA** (csak a koncepció + PRUDEX marad) |
| `FinRL_Contest_2024` | `trade_simulator.py:74,158-160` SL `1e-3` nyers USD árkülönbségként összehasonlítva; `task1_eval.py:90-101` szétkapcsolt spot ledger + index desync; `task1_ensemble.py:108` `Counter(tensors)` mindig `actions[0]`; `erl_agent.py:60-61,186` régi target háló + `.argmax()` Q-norm bug; `erl_replay_buffer.py:84-93` wrap-seam korrupció | **ELUTASÍTVA** (csak az elvek + Boltzmann ensemble marad) |
| `FinRL_Contest_2025` | `seq_run.py:119` a validáció a `train` splitet méri!; `seq_data.py:317-318` `alpha001` helyben felülírja a `self.mid_price`-ot; `1223-1224` teljes adatbázison fitelt kvantilisek (lookahead); `255-256` `bfill`; `seq_run.py:175,212` + `trade_simulator.py:47` **900 mp-es eltolás**; `train_cppo.py:274` egész bufferes kivonási bug | **ELUTASÍTVA** (csak a kauzális `wup_dim` burn-in elv hasznos) |
| `CPPO` (IJCAI 2022) | `cppo.py:67` többepizódos `adv_buf = adv_buf - valupdate_buf` bug (az 1. epizód büntetését $K$-szor levonja), nem korlátozott/negatív dual változó, jutalom-CVaR nem CMDP cost | **TELJESEN ELUTASÍTVA** |
| `omnisafe` (közvetlen könyvtárként) | `actor_builder.py:73-120` csak folytonos `Box` akciótér; `wcsac.py`/CVaR hiányzik (`15603dd`); `pid_lagrange.py:121-124` `sum_norm=True` mellett csendben megkerüli a `penalty_max` plafont | Csak a javított **matematika** portolva v8.1-hez |
| `d3rlpy` | `iql.py:187-188` **`IQL`/`CalQL` csak folytonos!**; `sac_impl.py:280` fix `0.98*ln(|A|)` entrópia; `decision_transformer_impl.py:191-196` maszkolatlan padded CE; `bc_impl.py:146` hiányzó `@property def policy` | Csak a 30 soros `DiscreteBC` képlet portolva (v8.1) |
| `EarnHFT` | `ddqn_pes_risk_aware.py:313-315` sima DQN + hiányzó `self.gamma`; `demonstration.py:206-247` LOB L5 `1e12` bug; `gamma=1` skálázatlan softmax; `50/50` oracle replay covariate shift; spot long-only | Javítva (kétirányú, hőmérsékletes, v8.1) |
| `MacroHFT` | `model/net.py:55` `advantage.mean()` egész batch-en; `memory.py:48-69` lassú `O(N)` Python ciklus + elavult 1-step Q + `0/0` NaN; `filtfilt` nem-kauzális; `close` árú végrehajtás; `low_level.py:365,373` `state_dict().state_dict()` crash | Javítva (`adaLN` megtartva, `episodicmemory` kidobva) |
| `gym-mtsim` | `mt_env.py:219` kihagyja az `order.type.sign`-t (**vak az irányra!**); `mt_simulator.py:84` csak `Close`, nincs SL/High-Low; `0` késleltetés; `Box(-1e2,1e2)` szaturáció; pandas `deepcopy` (`~500 lépés/mp`); csődnél nincs `terminated=True` | Csak a margin/stop-out képletek vektorizálva |
| `sb3-contrib` (`2.9.0`) & `SB3` | `action_masker.py:21-31` dupla-`self` bug; `ppo_mask.py:372-375` `NaN` ha `(n_steps*n_envs)%batch==1`; `callbacks.py:112-116` `best_model.zip` `VecNormalize` nélkül; `RecurrentPPO` nincs maszkolás + kihagyott LSTM `ortho_init` + cirkuláris buffer; `vec_normalize.py:308-321` visszakapcsolja a `training=True`-t | **Tiszta PyTorch CleanRL-stílusú PPO** választva helyette |
| `KTH-MM` / `rmm.arl` / `rl_markets` | Market-making célfüggvény: a vak `-φ Q_t^2` vagy `pnl_damped` (`base.cpp:178-180`) bünteti a nyerő irányított trendlábak tartását! | Csak `H_t` MTM átvéve; büntetés csak védtelen burst halmozásra |
| Egyéb csapdák | `rnd-openai` nyers RND ("Noisy TV" jutalmazza a crash-eket); `RewardShifting` (`b<0` öngyilkos stop-out csapda); `Risk-based_RL` (`dqn_agent.py:460-462` no-op); `QlibRL` `train_opds.yml` (nincs teacher/KL); `airl-market-making` (halott feature/akció + 2 soros szabály); `mlfinlab` (`pass` stubok); `Gym-Trading-Env`/`xauusd-*`/`Bull-Bear` (számviteli/lookahead bugok) | **Mind ELUTASÍTVA** |

---

## 3. BTCUSD Adatleltár, Leakage-Védelem & `MTF` Paritás-Fix (`[PROJEKT-IGAZOLT]`)

### 3.1 Elérhető tiszta adatkészletek

1. **Binance 1s corpus:** `/data/LGBM_copilot/data/binance_btc_1s_202612/`
   - `14` napi `BTCUSDT_1s_YYYY-MM-DD.npz` (`86 400` sor/nap; kulcsok: `ts, close, high, low, buy_btc, sell_btc, trade_count, cvd_5s, cvd_15s, cvd_60s, bd_imb_02pct, bd_imb_1pct, bd_imb_2pct, has_book_depth`).
   - `14` napi `engine_cache_YYYY-MM-DD.npz` (`eval_ts`, `engine_mat [M, 20]`, `flow_delta, flow_mfi, df_curve, macd_hist`).
   - **`ENGINE_COLS (20)`:** `box_lo, box_hi, smc_bias, polars_dir, polars_conf, chart_dir, chart_prob, zone_imb, sweep_dir, mtf_signed, tcn_p_long, tcn_p_short, tcn_p_noise, atr_m1, hmm_anom, hmm_entropy, hmm_kl, hmm_surprise, hmm_dq_speed, hmm_ret1`.
2. **Live Deep-L2 1s stream:** `/data/LGBM_copilot/data/engine_cache_live_deep_l2.npz` (`400 996` sor, `1 329` `eval_ts`, `ts[-1] = 2026-12-19T14:50:22.013Z`) + nyers sorok via `load_merged_1s_stream_rows()` (`cvd_5s_btc: 98.7%`, `cvd_15s_btc: 99.1%`, `cvd_60s_btc: 100.0%` nemnulla; `ic_spread p50 = $5.00`).
   - **Cache-rögzítés (v1.1 fix):** a `load_merged_1s_stream_rows()` jelenleg **`+26 540` újabb sort** tartalmaz (`2026-12-28`-ig) az `engine_cache_live_deep_l2.npz` vége után; ezért a `LIVE_DEEP_L2` forrás determinisztikusan **`ts <= engine_cache_live_deep_l2["ts"][-1]`** (`2026-12-19T14:50:22.013Z`) időpontig van rögzítve.
   - Rögzített időtartam: `2026-12-14T22:18:41.769Z .. 2026-12-19T14:50:22.013Z` (**1 gap:** `3 995.2s`, `2026-12-19T13:34:41.533Z → 14:41:16.779Z`).
   - Mivel a `LIVE_DEEP_L2` nem tartalmaz 1s `high`/`low` mezőket, végrehajtáshoz `high_ask = ic_ask`, `low_bid = ic_bid`, és `rng_1m = rolling_max_60(ic_mid) - rolling_min_60(ic_mid)` használt.

### 3.2 Szigorú `TRAIN` / `DEV` / `HOLDOUT` particionálás (3 kiszűrt leakage-csapda)

`[PROJEKT-IGAZOLT]` + `[RAG-IGAZOLT]` (`ML4T 02_cv_foundations.py:364-662`, `fold/splitters.py:310-346`):

- **`HOLDOUT_DAYS` (6 vak nap — SOHA nem nyitjuk meg tanításhoz vagy hangoláshoz!):**
  - `2026-12-05` (`H1_MEGA_VOL`), `2026-12-09` (`H2_TREND_UP`), `2026-12-10` (`H3_TREND_DOWN`), `2026-12-11` (`H4_CHOP_RANGE`), `2026-12-12` (`H5_QUIET_WKND`), `2026-12-14` (`H6_BEAR_DAY`).
- **1. csapda — `LIVE_DEEP_L2` átfedés Holdout-tal és `DEV6`-tal:**
  - A fájl `2026-12-14 22:18:41 UTC`-n indul (`1h41m` átfedés `H6_BEAR_DAY`-jel!) és `6_LIVE_DEC15_L2`-vel zárul (`2026-12-19 09:50:22 .. 14:50:22 UTC`, ahol a `3 995.2s` gap is van).
  - **Kötelező szűrő:** `ts >= 2026-12-15T00:30:00Z` ÉS `ts <= 2026-12-19T09:20:22Z` (`±30m` embargó mindkét végén).
  - **Ellenőrzött tiszta eredmény:** **`377 311` összefüggő sor (`104.81h`), `0` gap `> 10s`, `max_dt = 3.31s`**.
- **2. csapda — 5 Binance `DEV` 6h szelet a `TRAIN_DAYS`-en belül:**
  - `TRAIN_DAYS` (`8` nap = `192h`): `12-01, 12-02, 12-03, 12-04, 12-06, 12-07, 12-08, 12-13`.
  - A `btc_eval_multiday_oos_arena.py:175-194,267-298` által kiválasztott 5 pontos `DEV` szelet (mindegyik `6.5h` = `0.5h` warmup + `6h` OOS):
    - `1_MEGA_VOL` (`2026-12-04`): `idx [63000:86400]` (`17:30:00..23:59:59 UTC`) → `±1800s` embargóval **`7.0h` kivágva** (`17:00..24:00`)
    - `2_TREND_UP` (`2026-12-06`): `idx [30600:54000]` (`08:30:00..14:59:59 UTC`) → **`7.5h` kivágva** (`08:00..15:30`)
    - `3_TREND_DOWN` (`2026-12-03`): `idx [30600:54000]` (`08:30:00..14:59:59 UTC`) → **`7.5h` kivágva** (`08:00..15:30`)
    - `4_CHOP_RANGE` (`2026-12-02`): `idx [41400:64800]` (`11:30:00..17:59:59 UTC`) → **`7.5h` kivágva** (`11:00..18:30`)
    - `5_QUIET_WKND` (`2026-12-13`): `idx [16200:39600]` (`04:30:00..10:59:59 UTC`) → **`7.5h` kivágva** (`04:00..11:30`)
  - **Összes tiszta tanítóadat:** `12` diszjunkt `TRAIN_DAYS` szegmens (`192h - 37.0h = 155.00h`, mindegyik `>= 4.00h`) + `1` tiszta `LIVE_DEEP_L2` szegmens (`104.81h`, `377 311` sor, `0` gap `> 10s`, `max_dt = 3.31s`) = **`259.81h` (`~935k` 1s sor)**. Minden szegmensben legalább `3 600s` (`1h`) belső warmup előzi meg a választható epizód-kezdőpontokat (`first_valid_idx`). Így **mind a 12 kiértékelő ablak (`6 DEV + 6 HOLDOUT`) valóban OOS**.
- **3. csapda — Kizárt örökölt fájlok:**
  - `btc_50_50_corpus_fa_lgbm_mcts.npz` (`exam_live` átlóg `2026-12-11..12-12` Holdout-ra!) → **tiltva**.
  - `commander_lab.db` `trades` tábla (`2 334` zajos sor, össz `-$2 146.33`) és minden kézi `!= 0.01 lot` / nem-bot ticket → **tiltva**.
- **Kötelező futásidejű `assert`-ek** (`data_loader.py` & `train_ppo.py`): nulla Holdout dátum a tanítószegmensekben; nulla `ts` átfedés bármely `DEV` vagy `HOLDOUT` ablakkal (`±1800s` embargó); nulla `gap > 10s` egy szegmensen belül; `obs` véges (`0` NaN/Inf).

### 3.3 Zárt M1-es `MTFDriftAnalyzer` Paritás-Fix (`[PROJEKT-IGAZOLT]`)

- A [btc_project_causal_engines_cache.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_project_causal_engines_cache.py#L172) csak `240` M1 bart adott át `300s` lépésközben, holott az [mtf_drift_mcts.py](file:///data/LGBM_copilot/src/mtf_drift_mcts.py#L535-L537) **`500` M1 bart** vár (`M30` ághoz), az élő [smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py#L7906-L7911) pedig `5s`-onként frissíti (és már visszaadja a `m5, m15, m30, strength, bias, atr_m15` mezőket!).
- **Megoldás (`CARD-02` `data_loader.py`):** Szegmensen belül (nulla napközi/Holdout átnyúlás!) minden zárt M1 barra (`bar_open_time <= floor(t/60)*60 - 60`) előre kiszámítjuk a kauzális `MTFDriftAnalyzer.analyze(bars[-500:], close_prev_m1)` értékeket → 100%-os szim/élő paritás, `causality diff == 0.0`.

---

## 4. Kauzális 1s–2s `Gym` Szimulátor Szerződés (`CARD-02`: `btc_rl_env.py`)

- **Kettős API:** Standard Gymnasium `BtcRlEnv` (egységtesztekhez, parity-checkhez) + tiszta NumPy/Numba memória-rezidens vektorizált `VecBtcRlEnv` (`num_envs = 32..64`, nincs lassú `SubprocVecEnv` pickle IPC; CPU cél `>= 5 000 lépés/mp`, reálisan `50k+ lépés/mp`).
- **Lépésköz:** alapértelmezett `step_sec = 2` (konfigurálható `1` vagy `2`; `FinRL_Contest_2024` paritás).
- **Pontos kauzális 2-sub-tick lépéssorrend (`step_sec = 2`, v1.1 fix)** (`[RAG-IGAZOLT]` `aurum/simulator.py:423-485`, `torchtrade/sequential.py:561-657`, `FinRL_Contest_2024/trade_simulator.py:99-101`):
  1. **Megfigyelés & döntés (`t`):** $s_t$ kizárólag `<= t` adatokat és zárt M1 barokat (`<= floor(t/60)*60 - 60`) tartalmaz → maszkolt $a_t \in \{0..5\}$.
  2. **Gap-kezelés (`dt > 10s`, pl. `DEV6` `13:34:41..14:41:16 UTC`):** fantom sub-tickek nélkül közvetlenül `idx_next`-re lépünk, ott ellenőrizzük az aktív SL-eket/stop-outot és elvégezzük a mark-to-marketet.
  3. **Sub-tick 1 (`t → t+1`):**
     - **Először** a már aktív SL/BE-SL és MT5 stop-out ellenőrzése `(t, t+1]`-on (LONG: `low_bid <= sl`, SHORT: `high_ask >= sl`, gap-through fill + `slip_sl`, `aurum/simulator.py:92-125`; ha `margin_level < 0.50`, a legveszteségesebb láb zárul, `gym-mtsim/mt_simulator.py:45-94`).
     - **Ezután** a `t`-kor választott késleltetett parancs végrehajtása: `MARKET_BUY` (`ask[t+1] + slip_entry`), `MARKET_SELL` (`bid[t+1] - slip_entry`), `CLOSE_ALL`, `CUT_WORST` (`slot 0`), vagy aszinkron `LOCK_BE_SL` (`MODIFY_POS_SL`). **MT5 `INVALID_STOPS` őr:** `new_sl = entry ± be_buffer` csak akkor fogadható el, ha `new_sl < bid[t+1] - min_stop_dist` (LONG, `min_stop_dist = 2.0` pt) / `new_sl > ask[t+1] + min_stop_dist` (SHORT) és szigorúan javítja a meglévő `leg_sl`-t; ellenkező esetben visszautasítva (`be_locked` marad `False`, fantom fill kizárva!). Az újonnan nyitott láb katasztrófa vész-SL-je `t+2`-től aktív.
  4. **Sub-tick 2 (`t+1 → t+2`) & `float64` MTM:** Összes aktív SL/BE-SL és MT5 stop-out ellenőrzése, majd végrehajtható Bid/Ask MTM elszámolás `t+2`-nél `float64`-ben (`torchtrade/vectorized_sequential.py:41`, `KTH-MM mc_environment_deep.py:534-537`, `USD_PER_PT_001 = 0.01`).
- **Explicit MT5 mikroszámla-szerződés (v1.1 fix):** `initial_equity E_0 = $100.00`, `leverage = 100.0`, `contract_size = 1.0` (`0.01 lot = 0.01 BTC`, `USD_PER_PT_001 = 0.01`), `stop_out_level = 0.50` (`3` láb ≈ `$18` margin `$60k` BTC mellett — soha nem tiltja ok nélkül az érvényes belépéseket).
- **Spread & Csúszás Modell:**
  - `LIVE_DEEP_L2`: valós `ic_bid`, `ic_ask` (`p50 spread = $5.00`).
  - `Binance 1s`: hivatalos kauzális spread `clip(5.0 + 0.015 * max(0, rng_1m - 120.0), 5.0, 15.0)` ([btc_eval_multiday_oos_arena.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_eval_multiday_oos_arena.py#L216)).
  - Aszimmetrikus csúszás (`[RAG-IGAZOLT]` `aurum/costs.py:349-535`): `slip = s_fixed + s_rng * (high - low)` (`[KALIBRÁLANDÓ]` nominális alap: `s_fixed = $0.50` belépés / `$1.50` SL, `s_rng = 0.05`, `comm = $0.00`; `CARD-05` stressz-teszten `$8–$10` spread + `$10–$20` extra SL csúszás).
- **Pozíciókönyv invariánsok:**
  - `max_legs = 3`, egyirányú (`0` hedge), **`0` pending megbízás**.
  - Determinisztikusan `unrealized_pnl` szerint rendezett slotok (`slot 0` = legrosszabb láb — javítja a `gym-mtsim` permutációs nem-stacionaritását).
  - Kezdeti katasztrófa vész-SL (aszinkron `MODIFY_POS_SL`): `max($120, 3.0 * atr_m1)` `[KALIBRÁLANDÓ — CARD-03/04 ABLÁCIÓ]`.
- **Univerzális Cooldown Szabály (javítja a `07:43–07:47` bugot, v1.1 fix):** **Bármely** `n_open` csökkenés (ügynök `CLOSE_ALL`/`CUT_WORST` VAGY nyertes bróker BE-SL VAGY vesztes bróker SL/stop-out) azonnal bekapcsolja az univerzális `cooldown_rem` számlálót (`[KALIBRÁLANDÓ]`: pl. `30–90s`); az irányított `sl_dir_cd_rem` **kizárólag veszteséges** (`pnl < 0`) bróker SL/stop-out zárásnál indul (`aurum/backtest/engine.py:395-401`).
- **Epizód-végződés (`truncated` vs `terminated`):**
  - Tréning horizont `H_train = 1 800` lépés (`1h @ 2s`, ablálható `3 600`-ra = `2h`): `terminated = False, truncated = True` → PPO bootstrappel (`omnisafe onpolicy_adapter.py:L119-135`).
  - Kill-switch (`ep_dd >= DD_KILL`, pl. `$15.00` `[KALIBRÁLANDÓ]`, vagy csőd/stop-out): `terminated = True, truncated = False` → bootstrap `0`.
  - Eval mód: determinisztikus szekvenciális bejárás (`_if_random=False`), EOD kényszerzárás, szigorú könyvelési invariáns `|sum(closed_pnl) + open_pnl - (equity - E_0)| < 1e-6`.
- **`CARD-02` kötelező egységtesztek:** `causality diff == 0.0` (jövőbeli adatok megzavarása `> t` semmit nem változtat `<= t`-n), kézzel számolt P&L egyezés (`< 1e-9`), `>= 5 000 lépés/mp` CPU, `0` árva pending, BE-SL cooldown aktiválás teszt, `truncated` vs `terminated` teszt.

---

## 5. Állapottér Szerződés (`obs_dim = 55`, 100% Kauzális & Skálafüggetlen)

Mind a 55 jellemző szigorúan `<= t`, `float32`, **zero OB/DOM/TCN30**, **zero halott `polars_*`**, **zero `basis_dev` train-serve skew**. A warmup-padlók (v1.1 fix): **`atr_m1_f = max(atr_m1, 15.0)`**, **`box_width_f = max(box_hi - box_lo, 15.0)`**, **`atr_m15_f = max(atr_m15, 20.0) if atr_m15 > 1.0 else 3.0 * atr_m1_f`**. A `RobustScaler` kizárólag a tiszta `TRAIN` szegmenseken illeszkedik (`aurum/rl/train.py:242-259`), és atomikusan a `.pt` checkpointba mentődik (`obs_schema_hash`-sel).

### Stream A — Micro Piac, Trade-Flow & Kauzális Jelek (`26` dim, `[0..25]`)

| Idx | Név | Kauzális képlet / clip | Paritás / Címke |
| :-: | :--- | :--- | :--- |
| `0..5` | `ret_{2,10,30,60,300,900}s_atr` | `clip((p[t] - p[t-h]) / atr_m1_f, -6, 6)` | `[PROJEKT-IGAZOLT]` |
| `6` | `flow_delta_norm` | `(flow_delta - 50.0) / 50.0` (`btc_project_causal_engines_cache.py:92-127`) | `[PROJEKT-IGAZOLT]` |
| `7` | `flow_mfi_norm` | `(flow_mfi - 50.0) / 50.0` | `[PROJEKT-IGAZOLT]` |
| `8` | `df_curve_tanh` | `tanh(df_curve / atr_m1_f)` | `[PROJEKT-IGAZOLT]` |
| `9` | `macd_hist_tanh` | `tanh(macd_hist / atr_m1_f)` | `[PROJEKT-IGAZOLT]` |
| `10..12` | `cvd_{5,15,60}s_scaled` | Futures trade-tape CVD (nem OB!), train `RobustScaler`, clip `[-5, 5]` | `[PROJEKT-IGAZOLT]` |
| `13` | `spread_atr` | `clip(spread / atr_m1_f, 0, 2)` | `[PROJEKT-IGAZOLT]` |
| `14` | `rng_1m_atr` | `clip(rng_1m / atr_m1_f, 0, 5)` | `[PROJEKT-IGAZOLT]` |
| `15` | `vol_regime_log` | `clip(log(atr_m1_f / max(ema_60m(atr_m1_f), 15.0)), -3, 3)` *(1m vs 60m vol, nem duplikálja az `obs[30]`-at!)* | `[RAG-IGAZOLT]` (skálafüggetlen) |
| `16` | `box_pos` | `clip((p[t] - box_lo) / box_width_f, -0.5, 1.5)` | `[PROJEKT-IGAZOLT]` |
| `17` | `box_width_atr` | `clip(box_width_f / atr_m1_f, 0, 10)` | `[PROJEKT-IGAZOLT]` |
| `18` | `smc_bias` | `[-1, 1]` (`ENGINE_COLS`) | `[PROJEKT-IGAZOLT]` |
| `19` | `chart_dir` | `[-1, 1]` (`ENGINE_COLS`) | `[PROJEKT-IGAZOLT]` |
| `20` | `chart_prob_norm` | `(chart_prob - 50.0) / 50.0` | `[PROJEKT-IGAZOLT]` |
| `21` | `zone_imb` | `[-1, 1]` (`ENGINE_COLS`) | `[PROJEKT-IGAZOLT]` |
| `22` | `sweep_dir` | `{-1, 0, +1}` (`ENGINE_COLS`) | `[PROJEKT-IGAZOLT]` |
| `23..25` | `tcn_p_{long,short,noise}` | `[0, 1]` (`ENGINE_COLS`) | `[PROJEKT-IGAZOLT]` |

### Stream B — Macro Rezsim, MTF Összhang & HMM Kontext (`15` dim, `[26..40]` — `adaLN` feltétel)

| Idx | Név | Kauzális képlet / clip | Paritás / Címke |
| :-: | :--- | :--- | :--- |
| `26..28` | `mtf_{m5,m15,m30}` | Zárt M1 500-bar `MTFDriftAnalyzer` (`[-1, 1]`) | `[PROJEKT-IGAZOLT]` |
| `29` | `mtf_signed` | `strength * sign(bias)` (`[-1, 1]`) | `[PROJEKT-IGAZOLT]` |
| `30` | `atr_ratio_m15_m1` | `clip(log(atr_m15_f / atr_m1_f), -3, 3)` | `[PROJEKT-IGAZOLT]` |
| `31` | `ret_60m_atr` | `clip((p[t] - p[t-3600]) / atr_m15_f, -5, 5)` | `[PROJEKT-IGAZOLT]` |
| `32` | `eff_60m` | Előjeles Kaufman hatékonyság `(p[t]-p[t-3600]) / sum(|Δp_1m|)` (`[-1, 1]`) | `[PROJEKT-IGAZOLT]` |
| `33` | `mtf_smc_agree` | `mtf_signed * smc_bias ∈ [-1, 1]` | `[PROJEKT-IGAZOLT]` (éjszakai bug ellenszer) |
| `34` | `mtf_tcn_agree` | `mtf_signed * (tcn_p_long - tcn_p_short) ∈ [-1, 1]` | `[PROJEKT-IGAZOLT]` |
| `35..40` | `hmm_{anom,entropy,kl,surprise,dq_speed,ret1}` | `ENGINE_COLS`, train `RobustScaler`, clip `[-5, 5]` | `[PROJEKT-IGAZOLT]` |

### Stream C — Egységes Skálafüggetlen Portfólió, Kockázati Keret & Lábállapot (`14` dim, `[41..54]`)

| Idx | Név | Kauzális képlet / clip | Címke |
| :-: | :--- | :--- | :--- |
| `41` | `side_dir` | `{-1, 0, +1}` (javítja a `gym-mtsim:219` vakságot!) | `[RAG-IGAZOLT]` `torchtrade:153-163` |
| `42` | `n_legs_frac` | `n_open / 3.0 ∈ [0, 1]` | `[RAG-IGAZOLT]` `aurum/env.py:424-465` |
| `43` | `be_locked_frac` | `n_be_locked / max(1, n_open) ∈ [0, 1]` | `[PROJEKT-IGAZOLT]` |
| `44` | `net_upnl_atr` | `clip(net_upnl_pts / max(n_open * atr_m1_f, atr_m1_f), -6, 6)` *(átlag lábankénti uPnL ATR-ben)* | `[RAG-IGAZOLT]` `aurum/env.py:424-465` |
| `45` | `best_leg_upnl_atr` | `clip(best_leg_pts / atr_m1_f, -6, 6)` (`0` ha flat) | `[PROJEKT-IGAZOLT]` |
| `46` | `worst_leg_upnl_atr` | `clip(worst_leg_pts / atr_m1_f, -6, 6)` (`0` ha flat) | `[PROJEKT-IGAZOLT]` |
| `47` | `basket_mfe_atr` | `clip((basket_mfe_usd / USD_PER_PT_001) / max(n_open * atr_m1_f, atr_m1_f), 0, 8)` | `[PROJEKT-IGAZOLT]` |
| `48` | `giveback_frac` | `clip((basket_mfe_usd - max(0, basket_pnl)) / basket_mfe_usd, 0, 1) if basket_mfe_usd >= 0.25 else 0.0` *(v1.1 fix: nincs `1e-6` zaj-robbanás és nincs részleges `CUT_WORST` hamis giveback!)* | `[PROJEKT-IGAZOLT]` |
| `49` | `min_sl_dist_atr` | `clip(min_dist_to_sl / atr_m1_f, 0, 6)` (`6.0` ha flat) | `[RAG-IGAZOLT]` `torchtrade:381-411` |
| `50` | `time_in_trade_norm` | `min(2.0, log1p(oldest_age_s) / log1p(1800))` | `[RAG-IGAZOLT]` `aurum/env.py:424-465` |
| `51` | `cooldown_norm` | `clip(cooldown_rem_s / cooldown_max_s, 0, 1)` | `[PROJEKT-IGAZOLT]` |
| `52` | `last_exit_sl_signed` | `{-1, 0, +1}` (ha aktív irányított post-SL CD) | `[RAG-IGAZOLT]` `aurum/engine.py:395-401` |
| `53` | `remaining_dd_budget` | `clip(1.0 - ep_dd / DD_KILL, 0, 1)` | `[RAG-IGAZOLT]` `omnisafe saute_adapter:61-75` |
| `54` | `pos_mtf_align` | `side_dir * mtf_signed ∈ [-1, 1]` | `[PROJEKT-IGAZOLT]` |

*Normalizálási szabály:* A tréning során `norm_obs=False, norm_reward=True` (`aurum/rl/train.py:474-476`); a teljes 55 elemű vektor `[-10, 10]`-re vágva érkezik a hálóba.

---

## 6. Akciótér (`Discrete(6)`) & Hard Biztonsági Akciómaszk (`CARD-03`)

| Akció | Név | Szemantika | Hard `mask[a]` feltétel (`assert mask.any()`) |
| :-: | :--- | :--- | :--- |
| `0` | `HOLD` | Semmi új parancs | **Mindig `True`** |
| `1` | `BUY +0.01` | `MARKET_BUY\|0.01` + async vész-SL | `n_open < 3` ∧ `side_dir >= 0` ∧ `cooldown_rem == 0` ∧ `sl_dir_cd_buy == 0` ∧ `mtf_signed > -MTF_BLOCK` ∧ `spread <= MAX_SPREAD` ∧ `remaining_dd_budget > DD_FLOOR` ∧ `free_margin >= req_margin + entry_cost` ∧ `(n_open == 0 ∨ (sec_since_last_entry >= MIN_SCALE_GAP ∧ worst_leg_upnl_pts >= -AM_MAX_LOSS))` |
| `2` | `SELL +0.01` | `MARKET_SELL\|0.01` + async vész-SL | `n_open < 3` ∧ `side_dir <= 0` ∧ `cooldown_rem == 0` ∧ `sl_dir_cd_sell == 0` ∧ `mtf_signed < +MTF_BLOCK` ∧ `spread <= MAX_SPREAD` ∧ `remaining_dd_budget > DD_FLOOR` ∧ `free_margin >= req_margin + entry_cost` ∧ `(n_open == 0 ∨ (sec_since_last_entry >= MIN_SCALE_GAP ∧ worst_leg_upnl_pts >= -AM_MAX_LOSS))` |
| `3` | `CLOSE_ALL` | Összes nyitott láb piaci zárása | `n_open >= 1` |
| `4` | `LOCK_BE_SL` | Async `MODIFY_POS_SL` a még nem védett, nyereséges lábak `entry ± be_buffer` szintjére *(MT5 `INVALID_STOPS` őr: `new_sl < bid[t+1] - 2.0` LONG / `> ask[t+1] + 2.0` SHORT, különben visszautasítva!)* | `n_open >= 1` ∧ `∃` nem-BE láb ahol `leg_upnl_pts >= BE_TRIGGER_PTS` *(anti-aliasing: soha ne legyen álcázott `HOLD`!)* |
| `5` | `CUT_WORST` | Legveszteségesebb láb (`slot 0`) piaci zárása | `n_open >= 2` *(anti-aliasing: 1 lábnál `CUT_WORST ≡ CLOSE_ALL`!)* |

**Kezdő `DEV` abláció-keretek (`[KALIBRÁLANDÓ — CARD-03/04 ABLÁCIÓ]`):**
`MTF_BLOCK ∈ {0.35, 0.45, 0.55}`, `MAX_SPREAD = $25..30`, `DD_FLOOR = 0.15`, `MIN_SCALE_GAP ∈ {20s, 45s, 90s}`, `AM_MAX_LOSS ∈ {0.5*atr_m1, 1.0*atr_m1}`, `BE_TRIGGER_PTS ∈ {max(25, 0.8*atr_m1), max(35, 1.0*atr_m1)}`, `be_buffer = $8..12` (spread-biztos).

---

## 7. Jutalomfüggvény & Ablációs Létra (`CARD-03`)

Kompozit, komponensenként logolt `RewardCombination` (`[RAG-IGAZOLT]` `qlib/rl/reward.py:38-50`):

$$r_t = r_{\text{pnl}, t} - r_{\text{dd}, t} - r_{\text{burst}, t} - r_{\text{gb}, t} - r_{\text{kill}, t}$$

| Tag | Képlet | Eredet / Címke |
| :--- | :--- | :--- |
| $r_{\text{pnl}, t}$ | `(E_{t+1} - E_t) / E_unit` (alap `E_unit = $1.00`; ablálható vs `s * ln(E_{t+1}/E_t)`), végrehajtható bid/ask MTM, minden költség azonnal levonva | `[RAG-IGAZOLT]` `EarnHFT:176-245`, `aurum/env.py:553-563` |
| $r_{\text{dd}, t}$ | $\lambda_{\text{dd}} \cdot \max(0, \text{DD}_{t+1} - \text{DD}_t)$ | `[RAG-IGAZOLT]` `aurum/env.py:553-563` |
| $r_{\text{burst}, t}$ | $\lambda_{\text{turn}} \cdot |\Delta q_t| + \lambda_{\text{stack}} \cdot \mathbb{I}[\text{add}_t] \cdot \left(\frac{n_{\text{unprotected}, t}}{3}\right)^2$ *(a BE-védett nyerő láb **nincs** büntetve!)* | `[RAG-IGAZOLT]` `qlib/rl/reward.py:17-49` (irányított adaptáció) |
| $r_{\text{gb}, t}$ | $\lambda_{\text{gb}} \cdot \max\!\Big(0, \Delta\big(\text{basket\_mfe\_usd}_t - \max(0, \text{basket\_pnl}_t)\big)\Big) \cdot \mathbb{I}[\text{basket\_mfe\_usd}_t \ge P_{\min}]$ *(v1.1 fix: `basket_pnl = basket_realized_since_flat + floating_upnl`, szigorúan inkrementális; `0`, ha $\text{mfe} < P_{\min}$)* | `[PROJEKT-IGAZOLT]` `CARD-03` |
| $r_{\text{kill}, t}$ | $\lambda_{\text{kill}} \cdot \mathbb{I}[\text{terminated}_t]$ | `[RAG-IGAZOLT]` `torchtrade/default_rewards.py:46-48` |

> **Szigorú tiltás (`[RAG-IGAZOLT]` `RewardShifting`):** Tilos konstans negatív `HOLD`/idő büntetést (`b < 0`) alkalmazni, mert az korai terminálással párosítva **öngyilkos stop-out stratégiához** vezet.

**4 igazolt védelem `HOLD`-összeomlás ellen:**
1. Valid-only entrópia-bónusz lineáris/koszinusz csökkentéssel (`sb3-contrib/distributions.py:55-68`).
2. `20%` véletlen kezdő pozíció-állapot (`1..3` nyitott nyerő/vesztő láb, `EarnHFT`-elv) → sűrű felügyelet a `LOCK_BE_SL`, `CUT_WORST`, `CLOSE_ALL` akciókra.
3. Risk-Bounded Inverse-KDE PES epizódsampler (`EarnHFT/episode_selector.py:194-230`).
4. Szükség esetén v8.1 `EarnHFT` DP Q-tanár / `d3rlpy` regularizált `DiscreteBC` warm-start.

**Kötelező jutalom ablációs létra (`CARD-03/04`, kizárólag `DEV`-en):**

| Szint | Aktív tagok | `[KALIBRÁLANDÓ]` rács |
| :---: | :--- | :--- |
| **`R0`** | Csak $r_{\text{pnl}} - r_{\text{kill}}$ | `λ_kill ∈ {5.0, 10.0}` |
| **`R1`** | `R0` + $r_{\text{dd}}$ + $r_{\text{burst}}$ | `λ_dd ∈ {0.0, 0.25, 0.5, 1.0}`, `λ_turn ∈ {0.0, 0.02, 0.05}`, `λ_stack ∈ {0.0, 0.1, 0.25}` |
| **`R2`** | `R1` + $r_{\text{gb}}$ | `λ_gb ∈ {0.0, 0.15, 0.3, 0.5}`, `P_min ∈ {$0.50, $0.75, $1.00}` |

---

## 8. Algoritmus, Hálózat & Offline Tréning (`CARD-04`)

### 8.1 Miért tiszta PyTorch CleanRL-stílusú Masked Discrete PPO?

`sb3_contrib.MaskablePPO` helyett önálló `~250` soros `src/btc_v8_rl/ppo_agent.py` + `train_ppo.py`:
- Nincs `SubprocVecEnv` IPC palacknyak, nincs `ActionMasker` dupla-`self` bug, nincs `MaskableEvalCallback` `VecNormalize` desync, és `mx-1`-en **zéró** `sb3-contrib` függőség.
- Közvetlen `adaLN` feltételes architektúra, hibátlan truncation bootstrap (`omnisafe`), és könnyű v8.1 bővíthetőség (`DP Q-tanár`, `CPPOPID`).

### 8.2 Hálózati variánsok (`DEV` összehasonlítás)

1. **`v8-MLP` (Baseline):** külön Actor & Critic, `2 × 128` (vagy `2 × 256`), `LayerNorm + SiLU/Tanh`, CleanRL ortogonális init (`sqrt(2)`, `1.0`, `0.01`, bias `0.0`).
2. **`v8-AdaLN` (Elsődleges jelölt, `[RAG-IGAZOLT]` `MacroHFT/model/net.py:15-55`):**
   - Micro ág: `Stream A (26)` → `Linear(26, H) → LayerNorm(H, elementwise_affine=False)`.
   - Feltétel ág: `concat(Stream B [15], Stream C [14])` → `Linear(29, H) → SiLU → Linear(H, 2H) → (shift, scale)`.
   - Kapuzás: `h = x * (1.0 + scale) + shift`, majd `Linear(H, H) → SiLU` és külön Actor (`H -> 6`, FP32 `-1e8` maszk) / Critic (`H -> 1`) fejek.
3. **`v8-AuxVol` (Opcionális abláció, `DeepScalper` koncepció):** közös törzshöz csatolt segédfej, amely a kauzális előretekintő `60s` log-realizált volatilitást becsli `HuberLoss`-szal (`coef = 0.1`, **csak tréningben**).

### 8.3 PPO Hiperparaméter-keret

| Paraméter | Kezdő érték | Tartomány / Forrás |
| :--- | :---: | :--- |
| `num_envs` | `32` | `{32, 64}` (`VecBtcRlEnv`) |
| `n_steps` | `512` | `{512, 1024}` (`assert (n_steps * num_envs) % minibatch == 0`) |
| `minibatch_size` | `512` | `{256, 512, 1024}` (`MARLlib` nagyobb batch elv) |
| `update_epochs` | `6` | `{4, 6, 8, 10}` (`MARLlib` / `cleanrl`) |
| `gamma` / `gae_lambda` | `0.995` / `0.95` | `[RAG-IGAZOLT]` `cleanrl` / `aurum` (`[KALIBRÁLANDÓ]`: `0.99..0.997`) |
| `optimizer` | `Adam(lr=2.5e-4, eps=1e-5)` | `[RAG-IGAZOLT]` `cleanrl/ppo.py:L157` (lineáris anneal `-> 1e-5`) |
| `clip_coef` / `max_grad_norm` | `0.2` / `0.5` | `[RAG-IGAZOLT]` `cleanrl/ppo.py:L56,274` |
| `target_kl` | `0.02` | Schulman `k3` (`cleanrl/ppo.py:L238-242`, per-epoch early stop) |
| `ent_coef` | `0.02 → 0.002` | Lineáris anneal (`[KALIBRÁLANDÓ]`) |
| `vf_coef` / `clip_vloss` | `0.5` / `False` | Kapcsolható abláció (`cleanrl` szerint `clip_vloss` nem hozott bizonyított előnyt) |
| `seeds` | **`K = 5`** | `np.random.SeedSequence(seed).spawn(5)` (`torchtrade`) |
| Mentés | `/data/LGBM_copilot/models/v8_rl/` | Atomikus `.pt` (súlyok + `RobustScaler` + `obs_schema_hash` + `reward_cfg`) |

**Epizód-mintavétel:** `EarnHFT` **Risk-Bounded Inverse-KDE PES** (`[5%, 95%]` kvantilis clamp, `episode_selector.py:194-230`) + `20%` véletlen kezdő portfólió-állapot.

### 8.4 Dokumentált v8.1 Fallbackek (CSAK ha az MVP elhasal `DEV`-en)

1. **`EarnHFT` kétirányú DP Q-tanár:** $q \in \{-3..+3\}$ (7 állapot), pontos bid/ask spread + csúszás, `+30m` `future_sight` farok, hőmérsékletes `softmax((Q^* - max Q^*)/T)`, csökkenő $\lambda_{\text{KL}} \to 0$.
2. **`d3rlpy` regularizált `DiscreteBC` warm-start:** `CE + β * mean(z^2)` (`β ∈ [0.1, 0.5]`, `imitators.py:176-192`) kizárólag DP demókon + befagyasztott actor critic-warmuppal (**soha** zajos `commander_lab.db trades`-en!).
3. **`OmniSafe` `CPPOPID`:** külön Cost Critic $V^C$, nemnegatív DD költség $c_t \ge 0$, csak átlag-centrált $A^C$, $(A^R - \lambda A^C)/(1+\lambda)$, pozicionális PID explicit $\lambda_{\max}$ plafonnal.

---

## 9. 12-Ablakos Blind OOS Kapu, Multi-Seed Ensemble & Overfitting Védelem (`CARD-05`)

- **Kizárólag a közös `btc_rl_env.py` motoron értékelünk** (`_if_random=False`, determinisztikus sorrend, zéró különálló eval-ledger — `FinRL_Contest_2024 task1_eval.py:90-101` hiba kizárva!).
- **Kemény `GO / NO-GO` Kapu (`V7B_GUERRILLA_ZERO_OB` ellenében):**
  - Összesített 12 ablakos P&L **`> +$72.68`** ÉS
  - Holdout 6w MaxDD **`<= $14.01`** (és Dev MaxDD `<= $26.53`, VAGY szigorúan jobb `P&L / MaxDD` arány mindkét 6-ablakos blokkon) — **stressz-teszten is állva**.
- **Multi-seed (`K = 5`) Ensemble (`[RAG-IGAZOLT]` `FinRL_Contest_2024` Team fermion):**
  - Mindegyik seed külön mérve (medián, IQR, legrosszabb seed).
  - **Boltzmann összeadás** ($\bar\pi = \frac{1}{K}\sum_k \pi_k$) és **Boltzmann szorzás** ($\sum_k \log \pi_k$) összehasonlítása, opcionális flat-entry konfidencia-kapuval (`max(π) - π(HOLD) > τ`, `erl_run.py:430-436`, kizárólag `DEV`-en kalibrálva).
- **Statisztikai anti-overfitting csomag (`[RAG-IGAZOLT]` `ML4T 3rd Ed` + `FinRL_Crypto` + `PRUDEX`):**
  1. Párosított SE vs `V7B` (`21_rl_execution_hedging/03_market_making_ppo.py:402-406`).
  2. **CSCV / PBO** (`<= 0.25`, `function_PBO.py`, `12_dsr_validation.py:820-1210`).
  3. **DSR** (`>= 0.95` őszinte próbaszámmal $K$, `11_sharpe_ratio_inference.py`, `12_dsr_validation.py`).
  4. **RAS** (`13_ras_protocol.py:211-360,617-668` — standardizálás *demeaning nélkül*, korlát **annualizálás előtt**!).
  5. **Teljes újra-szimulációs költség-stressz görbe** (`14_cost_sensitivity.py:130-260`): Nominális (`$5` din spread + `$0.50/$1.50` slip) → Stressz 1 (`$8` + `$10` extra slip) → Stressz 2 (`$10` + `$20` extra slip).
  6. **PRUDEX 6-tengelyű diagnosztika:** akció-entrópia, tartási idő W/L, `giveback%`, `BE-SL` találat, legrosszabb trade, `< 1e-6` könyvelési invariáns.

---

## 10. Élő / Shadow Paritás & `mx-1` Telepítési Keret (`CARD-06` Előkészítés)

- **CPU inferencia (`mx-1`):** tiszta PyTorch/NumPy forward pass (`< 0.5 ms / tick` Xeon E5-2640 v4-en, `CUDA` és `sb3-contrib` nélkül).
- **Minimális adapter (`live_adapter.py`):** külön `btc_v8_rl_enabled` kapcsoló mögött a `smc_live_trader.py`-ban; a `V7B` azonnal visszakapcsolható marad.
- **Élő biztonsági szabályok:**
  - `POSITION_UNKNOWN` truthy sentinel (`torchtrade/core/state.py:18-62`) — sikertelen MT5 hívás soha nem tekinthető `flat`-nek!
  - Univerzális cooldown bróker-tick alapú pozíciócsökkenésre is (ugyanaz az állapotgép, mint a `btc_rl_env.py`-ban).
  - `24h` tét nélküli shadow log (`0` megbízás, `0` traceback, `0` árva pending), majd `0.01 lot` demó `mx-1`-en.
  - Kétgép-fegyelem szinkronizáláskor: `sed /home/Jules/.wine -> /data/wine_mt5` (`grep -c "/home/Jules" == 0`), `py_compile OK`, soha `--clean-slate`, `copilot_panel.py` mindig `COPILOT_PRESERVE_STATE=1 --preserve-state`.

---

## 11. Csomag-Térkép & `CARD-01` Jóváhagyási Kapu

```text
/data/LGBM_copilot/src/btc_v8_rl/
├── __init__.py
├── data_loader.py         # CARD-02: tiszta szegmensek, ±30m embargó, zárt M1 500-bar MTF, assert-ek
├── btc_rl_env.py          # CARD-02: BtcRlEnv + VecBtcRlEnv (float64, delay=1s, bid/ask, 0 pending)
├── rewards_and_masks.py   # CARD-03: Discrete(6) hard maszk + RewardCombination (R0/R1/R2)
├── ppo_agent.py           # CARD-04: v8-MLP / v8-AdaLN / v8-AuxVol + MaskedCategorical
├── train_ppo.py           # CARD-04: CleanRL-stílusú PPO, PES, multi-seed, atomikus .pt mentés
├── eval_v8_oos.py         # CARD-05: 12-ablakos Blind OOS, Boltzmann ensemble, DSR/PBO/RAS/Stressz
├── live_adapter.py        # CARD-06: shadow / 0.01 lot adapter (btc_v8_rl_enabled)
└── tests/                 # CARD-02/03: causality==0.0, P&L paritás, sebesség, maszk/jutalom tesztek
```

### `CARD-01` Kész-feltétel (DoD) Ellenőrzőlista

- [x] Helyi `/data/ml` RAG audit lezárva + `10` hiányzó SOTA GitHub repó klónozva, vektorizálva (`ml_rag_v2.db`, `ml_faiss.index`, `knowledge_graph.db`) és forrásszinten ellenőrizve.
- [x] BTCUSD 1s + Live Deep-L2 adatok, `V7B` baseline (`+$72.682`), `3` leakage-csapda és `MTF` / BE-SL cooldown bugok egzaktul leltározva.
- [x] Teljes `obs_dim = 55`, `Discrete(6)` + hard maszk, `R0 → R1 → R2` jutalom ablációs létra, CleanRL/AdaLN PPO és `CARD-05` statisztikai kapu rögzítve.
- [x] Egyetlen `.py` fájl sem lett módosítva, futó folyamat nem lett érintve, `HOLDOUT_DAYS` érintetlen.
- [x] **Ön-Audit (`v1.1`) lezárva (`2026-12-28`):** `7` logikai/élő él-eset kijavítva → `CARD-01 [DONE]`, `CARD-02 [IN_PROGRESS]`.
