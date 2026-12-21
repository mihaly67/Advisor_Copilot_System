# BTCUSD Fa-LGBM + MCTS + USA Command & NSA/SIGINT Session Handoff (2026-12-13 21:42 CET)

## 1. Live State Snapshot (2026-12-13 ~21:41 CET)
- **Active Instrument & Mode:** `BTCUSD | AKTÍV`, `trading_enabled: true`, `btc_fa_lgbm_mcts_enabled: true`, `btc_wingman_autonomous: true`, `wingman_mode: false`, `max_pos: 10`, `max_pend: 10` (`/data/LGBM_copilot/state/copilot_config.json`).
- **Account / Live Progress:** Last observed balance in session ~$18,298.19 (`#2168449239 SELL +$0.73` harvested after re-enable), `0` accidental `0.03–0.05` lot bait fills across all `6/6` monitoring cycles (`max_pend <= 8` strictly below 10).
- **Episode Buffer & Model:** `/data/LGBM_copilot/models/btc_fa_lgbm_mcts_commander.pkl` loaded cleanly (`1599` online/episode samples logged at `21:38:00`).
- **NSA/SIGINT 10-Level Multi-Exchange DOM (`3/3` exchanges live):**
  - `Binance Futures (BTCUSDT depth10)`: `10` lvls
  - `Bybit Linear (BTCUSDT orderbook.50)`: `20` lvls
  - `OKX Swap (BTC-USDT-SWAP books)`: `20` lvls
  - `IC Markets ZMQ 5557`: `ic_age_s=0.03s`, `ic_msgs=39462`, `basis_usd=+$13.05`, `obi_5=+0.1392`, `obi_10=+0.1513`, `sigint_score=+0.116`.
- **Running Background Daemons (DO NOT KILL):**
  - `smc_live_trader.py`: PID `1046709` (`task-1243`)
  - `copilot_panel.py --preserve-state`: PID `497725` (`task-1055`)
  - `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py`: PID `3728143` (`task-1008`)

## 2. BTCUSD Fa-LGBM + MCTS + USA Command Chain Architecture
Every module in `/data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/` follows the strict naming convention (`btc`, `fa_lgbm`, `mcts`):

1. **`btc_l1_recon_intel_fa_lgbm_mcts.py`**
   - `52-dim` observation vector: `34` base features + `18` orthogonal multi-horizon & volatility-weighted features (`BTC_MH_FEATURES`, indices `34..51`):
     - `mh_ret_{2h,4h,12h,24h,72h,7d}`, `mh_pos_{2h,4h,12h,24h,72h,7d}`, `mh_rv_{4h,12h,7d}`
     - `vol_regime_ratio`, `vol_macro_weight = sigmoid(2.5 * log(ATR_1h / ATR_24h))`, `mh_ret_vol_weighted`, `mh_pos_vol_weighted`
     - `compute_btc_multi_horizon_intel(...)` fed by `self.bars[-10080:]` (7 days of M1 bars).
2. **`btc_l2_commander_fa_lgbm_mcts.py`**
   - LightGBM Commander (`colsample_bytree=0.72`, `reg_alpha=1.0`, `reg_lambda=3.0`) with strict `num_feature() == BTC_INTEL_DIM` (`52`) guard on load/anchor/online rows.
   - Single-row inference passes `num_threads=1` to `predict()`, eliminating OpenMP 4-thread barrier overhead and slashing L2 latency from `26.741 ms` to **`0.692 ms` mean (`~1.0 ms` live)**.
3. **`btc_l3_mcts_tactical_fa_lgbm_mcts.py`**
   - MCTS tactical tree search over live/pending/pair/duel states with asymmetric reward/penalty shaping (equity growth reward, drawdown/idleness/stalemate penalties, positive-equity basket close, minimal-loss rescue).
4. **`btc_l4_units_exec_fa_lgbm_mcts.py`**
   - **`BtcHarvestTrailUnit` (`MIN_LOSS_EXIT`):** cross-checks live bid/ask `px_pnl` to reject MT5 transient `pnl_usd=0.0` glitches (`abs(pnl) < 0.01 and abs(px_pnl) > 0.15`), uses conservative `eff_pnl = min(pnl, px_pnl)`, recovery exit band `[-0.12, +0.05]`.
   - **`BtcL5BaitDecoyUnit` (`0.03–0.05` lot pending decoy):** empirical safe bounds (`d_min_safe >= max(1.35*atr, 60.0)`, `d_target >= 1.75*atr`, `d_abort >= max(0.75*atr, 32.0)`, `d_pull_dist >= max(1.05*atr, 48.0)`, `d_escape >= max(1.90*atr, d_min_safe+18.0)`), `6.0s` `last_any_cancel_ts` post-cancel cooldown, `15.0s` placement cooldown, `BAIT_DEDUP` (keeps closest to `d_target`, cancels extras with `3.5s` per-ticket cooldown without premature `break`), **SIGINT 0.5s Turbo-Shield** (`BAIT_ABORT >= 0.90 ATR`, `BAIT_PULL >= 1.45 ATR` when `bait_threat_dir == -o_dir`), and Austerlitz repulsion detector (`austerlitz_dir`).
   - **`BtcSpearheadUnit`:** `AUSTERLITZ_STRIKE` (relaxed opening gate when L5 bait repels + SIGINT confirms) and `CHANCELLORSVILLE_JACKSON` (`0.01` lot contrarian exhaustion scalp when `stalemate_sec >= 180s`, `worst_pl <= -0.60`, and `|exhaustion_fade_signal| >= 0.45`).
   - **`BtcAmbushPendingUnit`:** `LEUTHEN_AMBUSH` (`0.10 ATR` shift toward active `wall_skew` institutional wall).
   - **`BtcHardSafetyGuard`:** `inflight_pends` tracking + per-step cap (`max_new_pends = 1 if cur_pends >= max_pend - 2 else 2`).
5. **`btc_l5_orchestrator_fa_lgbm_mcts.py`**
   - Coordinates L1–L5 execution, tracks `_inflight_pend_ts` (`8.0s` pruning), attaches `nsa_sigint` and `us_command` telemetry (`2.38 ms` full chain pass).
6. **`btc_us_command_sigint_fa_lgbm_mcts.py`**
   - USA Military Command chain (`JCS -> CJCS -> CCMD/BTCCOM -> STOCKCOM`) + classical tactics tags (Austerlitz, Chancellorsville, Leuthen, Gaugaméla, Cannae, Dunkirk).
   - Cached `read_nsa_sigint_snapshot()` (`0.25s` TTL) producing `short_lead_signal`, `exhaustion_fade_signal`, `bait_threat_dir`.
7. **`btc_nsa_sigint_orderbook_fa_lgbm_mcts.py`** & **`btc_sigint_leadlag_eval_fa_lgbm_mcts.py`**
   - Zero-API-key WebSocket collector (`Binance Futures depth10@100ms + aggTrade + forceOrder`, `Bybit Linear orderbook.50 + publicTrade + allLiquidation`, `OKX Swap books + trades`) paired with passive ZMQ `tcp://127.0.0.1:5557` (`HUD ` JSON) IC Markets live ticks.
   - Atomic state `/data/LGBM_copilot/state/btc_nsa_sigint_orderbook_fa_lgbm_mcts.json` + JSONL `/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl`.
8. **`btc_build_50_50_corpus_fa_lgbm_mcts.py`** & **`btc_train_exam_50_50_fa_lgbm_mcts.py`**
   - Zero-leakage `50%` historical + `50%` live BTC simulator corpus builder & blind out-of-sample exam evaluator.
9. **Host Integrations:**
   - `/data/LGBM_copilot/src/smc_live_trader.py`: feeds `self.bars[-10080:]`, enforces `6.0s` `_inflight_pend_send_ts` (`MAX_PEND_CAP <= 10`).
   - `/data/LGBM_copilot/src/copilot_panel.py`: cleans obsolete BTC duplicate controls (preserving XAUUSD), adds `--preserve-state`, renders `🛰️ NSA/SIGINT (3/3 DOM)` + `🇺🇸 STOCKCOM` HUD.
   - `scalper_station_pro`: Qwen slow decision option removed.

## 3. Verified Empirical Results
- **Multi-Horizon + Volatility-Weighted Study** (`333,049` M1 bars / `234.0` days + `15,749` unseen M1 bars `M1_BTCUSD_kulon_vizsga_20261102_20261113.csv`, 48h embargo):
  - `5m–12h` is mean-reverting (trough `12h: VR=0.8152`, `AC1=+0.0420`), `24h–72h` positive AC1 (`+0.0746 -> +0.1687`), `7d (10,080m)` macro trend (`VR=1.0781 > 1.0`).
  - Geometric horizons (`15m, 1h, 2h, 4h, 12h, 24h, 72h, 7d`) avoid linear hourly collinearity (`0.90–0.96` vs `0.58–0.64`).
  - Volatility-regime shift: `LOW_VOL` led by `2h/4h`, `HIGH_VOL` shifts to `12h/24h`, `SHOCK_VOL (>85%)` shifts leadership to `7d` (`IC=-0.036, MIv=0.0361`).
  - Compact `52-dim` boosted Shock OOS AUC `0.5808 -> 0.6556 (+7.48 pp)` and Unseen Exam `0.5796 -> 0.6881 (+10.85 pp)`, whereas `84f/160f` overfit (`+0.126..+0.133`) and hurt OOS.
- **Zero-Leakage 50/50 Retrain & Blind Exams:**
  - Corpus `/data/LGBM_copilot/data/btc_50_50_corpus_fa_lgbm_mcts.npz` (`1.36 MB`): `passed=True`, `future_corruption_max_abs_diff=0.0`, embargoes `HIST->RAW=1680.2h`, `LIVE->RAW=148.1h`, `TRAIN->LIVE_EXAM=314.7h`.
  - Commander `/data/LGBM_copilot/models/btc_fa_lgbm_mcts_commander.pkl`: `EpValAcc=0.573`, `MacroF1=0.438`, Top5 features `[net_pnl_atr (21.3), peak_pnl_atr (19.9), spread_atr (11.3), has_pilot (4.9), pilot_pnl_atr (4.0)]`.
  - `EXAM_LIVE_DEC11_13`: `A1 Fallback: -$4.62 (MaxDD $4.51, 1/6)` vs **`A2 50/50 Fa-LGBM+MCTS: +$3.05 (MaxDD $2.12, MeanDD $1.26, 5/6 Win, 30 trades)`**; `B1 Pilot: +$1.56 (MaxDD $6.48)` vs **`B2 Wingman: +$6.61 (MaxDD $4.03, 4/6 Win)`**.
  - `EXAM_RAW_NOV02_12`: `A1: -$2.73 (MaxDD $6.53, 2/6)` vs `A2: -$3.00 (MaxDD $4.18, MeanDD $1.49, 3/6)`; `B1: -$3.32` vs `B2: -$0.04 (3/6)`.
- **30.6-Min NSA/SIGINT Lead-Lag Empirical Proof** (`3,661` rows, `3.00/3` exchanges, 0 errors):
  - `Futures 1s -> IC Markets 1s`: peak `lag=0.0s (r=+0.6958)`, `lag=+0.5s (r=+0.3093)` (`~0.2–0.5s` Futures lead).
  - `basis_usd`: `+2s IC=+0.252 (t=+15.5)`, `+5s +0.145 (t=+8.7)`.
  - `basis_delta_5s`: `+2s IC=+0.216 (t=+13.1)`, `+10s +0.107 (t=+6.4)`; **`|basis_delta_5s| >= $4.0` (`n=488`): `63.9%` hit rate, `+$2.55` avg move at `+10s`**.
  - `obi_5 / wall_skew / obi_10`: `+15s IC = +0.122 (t=+7.3) / +0.116 (t=+6.9) / +0.110 (t=+6.6)`, flipping contrarian by `+60s` (`-0.098 / -0.104`).
  - `cvd_15s_btc & fut_ret_15s`: contrarian exhaustion fade at `+30s/+60s` (`-0.195/-0.212, t=-12.9` and `-0.160/-0.253, t=-15.6`).
  - `liq_net_30s_usd`: `+30s/+60s IC = +0.201/+0.209 (t=+12.2/+12.7)`.

## 4. Verified FREE (`$0`) Order Book (L2 DOM) Catalog

### A. Free LIVE Real-Time Zero-API-Key WebSocket / REST Order Books (HTTP 200 Verified 2026-12-13)
| Asset Class | Instrument / Proxy | Provider (No API Key, $0) | Verified Live Quote & L2 Depth | Notes |
|---|---|---|---|---|
| **BTC** | `BTCUSDT` / `BTC-USDT-SWAP` | Binance Futures, Bybit Linear, Bitget (`100/100`), OKX Swap, Kraken, Coinbase | Live `47976.15`, `10–100` lvls (`3/3` in SIGINT) | Leads IC Markets by `0.2–0.5s` |
| **Gold (`XAUUSD`)** | `XAUUSDT` / `xyz:GOLD` / `PAXG` / `XAUT` | Bitget (`XAUUSDT` `100/100`), Binance Fut (`XAUUSDT` `10/10`), Bybit (`XAUUSDT` `25/25`), OKX (`XAU-USDT-SWAP` `10/10`), Gate (`XAU_USDT`), MEXC (`XAU_USDT`), Hyperliquid (`xyz:GOLD` `20/20`) | `~3732–3734`, `$0.01–$0.10` spread | Multi-venue institutional gold L2 (`+ XAG` Silver) |
| **Indices (`US500` / `NAS100`)** | `xyz:SP500`, `xyz:XYZ100`, `SPYUSDT`, `QQQUSDT` | Hyperliquid HIP-3 (`xyz:SP500` `20/20`, `xyz:XYZ100` `20/20`), Binance Fut / Bybit / Bitget / Gate (`SPYUSDT`, `QQQUSDT`) | `SP500=7103.7/7103.8`, `XYZ100=26422/26423`, `SPY=710.89`, `QQQ=645.11` | `24/7` tokenized ETF/index L2 books (`$0`) |
| **Major Forex** | `EURUSD`, `GBPUSD`, `USDJPY`, `xyz:EUR`, `xyz:GBP`, `xyz:JPY` | Hyperliquid (`xyz:EUR/GBP/JPY` `20/20`), Bybit (`EURUSDUSDT`, `GBPUSDUSDT`, `USDJPYUSDT` `25/25`), Kraken Fiat Spot (`EURUSD`, `GBPUSD`, `USDJPY` `10/10`), Binance (`EURUSDT`) | `EUR=1.0798`, `GBP=1.2893`, `JPY=161.27` (Kraken `EUR=1.0775`, `GBP=1.2902`) | Note: Kraken `USDJPY` book can be wide off-hours; Bybit & Hyperliquid `xyz:` tighter |

### B. Free `$0` Broker Demo L2 DOM APIs (True OTC Broker / Bank Books)
- **IC Markets cTrader Demo + `spotware/OpenApiPy`** (`ctrader_open_api` on PyPI / GitHub): Free Demo account -> `ProtoOASubscribeDepthQuotesReq` -> streaming `ProtoOADepthEvent` real multi-level L2 DOM for **`XAUUSD`, `EURUSD`, `GBPUSD`, `USDJPY`, `US500`, `USTEC`, `US30`**.
- **Dukascopy Bank JForex Demo API** (Java / `dukascopy-api-websocket` / `dukascopy-node`): Free JForex Demo gives Swiss FX Marketplace (SWFX) multi-level bid/ask DOM + historical tick archive for FX, Gold, and Indices.
- **OANDA v20 Practice API** (`oandapyV20`, free unlimited Demo): Retail Order Book & Position Book (20-min / 5-min snapshot buckets showing stop/limit order clusters around current price — complementary liquidity map).
- **MetaTrader 5 (`MarketBookAdd` / `MarketBookGet`)**: Already in repo template `Merkava_Behavioral_Profiler_v3.0_Online.mq5`, free on brokers that expose DOM to EAs; however some OTC accounts return `ERR_BOOKS_CANNOT_ADD (4901)` when broker restricts EA DOM access.
- **US Equities Free-Tier Caveats (`US30`/`SPY`/`QQQ`):** Alpaca Markets & IEX free tiers expose **IEX-only exchange L1 / single-venue data** (NOT consolidated SIP / Nasdaq TotalView full L2 depth without paid upgrade).

### C. Critical Ticker Traps Verified (`DO NOT USE` for Indices!)
- **`SPXUSDT`** (~`$0.2376`): **SPX6900 memecoin**, NOT S&P 500! Use **`xyz:SP500`** or **`SPYUSDT`**.
- **`DIAUSDT`** (`$0.1048–$0.1052` on Binance/Bybit): **DIA crypto data-oracle token**, NOT Dow Jones (`DIA`) ETF! *(Dow `US30` L2 should come from IC Markets cTrader Demo or Dukascopy JForex Demo).*

### D. Free `$0` 1-Month Historical L2 Order Book Training Sources
1. **Databento (`$125` Free Signup Credit — zero monthly `$200` subscription for historical batch!):** Pay-as-you-go `~$0.50/GB` covers `~250 GB` of genuine CME Globex `GLBX.MDP3` `MBP-10` 10-level order books (`GC` Gold, `ES` E-mini S&P 500, `NQ` Nasdaq-100, `YM` Dow, `6E` Euro, `6B` GBP, `6J` JPY, `BTC`). Always check `client.metadata.get_cost(...)` before downloading.
2. **`data.binance.vision` (HTTP 200 verified, zero account):** Daily `bookDepth` ZIPs for `BTCUSDT` (`~561 KB/d`), `XAUUSDT` (`~568 KB/d`), `SPYUSDT` (`~517 KB/d`), `QQQUSDT` (`~523 KB/d`) + monthly `aggTrades`.
3. **`Tardis.dev` (`pip install tardis-dev`, zero API key):** Free 1st day of every month tick-by-tick `orderBookL2` / `book_snapshot_25` across Binance/Bybit/OKX.
4. **`public.bybit.com` (HTTP 200 verified, zero API key):** Historical orderbook/trade archives.

## 5. Known Pitfalls & Next Session Roadmap
- **Always** start panel with `--preserve-state` (`copilot_panel.py --preserve-state`).
- **LightGBM single-row speed:** always pass `num_threads=1` on 1-row `predict()`.
- **Pandas 2.x epoch bug:** convert `datetime64[us]` using `((ts - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s')).astype(np.int64)`, never `// 10**9`.
- **ZMQ 5557:** slice from `raw.find('{')` to skip the `"HUD "` prefix.
- **Next Phases:**
  1. Harvest `24h+` of `/data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl` -> Phase 3 retrain (`52 -> ~58` dims adding proven SIGINT lead/fade features).
  2. Spin up multi-asset `XAUUSD` / `US500` / `NAS100` / `EURUSD` zero-key SIGINT order book collector using verified Bitget + Binance + Bybit + OKX + Hyperliquid `xyz:` (`GOLD`, `SP500`, `XYZ100`, `EUR`, `GBP`, `JPY`) + optional free IC Markets cTrader Demo `ProtoOADepthEvent`.

## 6. 22:04 CET Záró Kiegészítés — Offenzív Holtpont Javítás, Élő Eredmény & Következő Session Ütemterv

### A. 21:56 CET 4-rétegű Offenzív Holtpont Javítás (`btc_l1`–`btc_l5`)
1. **`btc_l1_recon_intel_fa_lgbm_mcts.py` & `btc_l3_tactical_mcts_fa_lgbm.py`:** a `lot >= 0.029` L5 csalikat kizártuk a `same_pends`/`ctr_pends` számításból (a `max_pend <= 10` biztonsági limitben továbbra is benne maradnak), az MCTS-ben pedig `0.12`-re (`20s`-ra) csökkentettük az üres mezős `SPEARHEAD_MARKET` és anti-tétlenség küszöböket.
2. **`btc_l5_orchestrator_fa_lgbm_mcts.py`:** `BtcCapitalDoctrineTracker.update()` `open_pos == 0` mellett akkor is növeli az `idle_sec`-et (`0.85x` ütemmel), ha L5 csali vagy nem teljesült limit áll a könyvben; a friss NSA/SIGINT pillanatkép pedig már az L2 `decide()` **előtt** átadásra kerül.
3. **`btc_l2_commander_fa_lgbm_mcts.py`:** beépült a `BLITZ_SPEARHEAD` anti-tétlenség és NSA/SIGINT (`short_lead >= 0.14` vagy `obi_5 >= 0.22`) ébresztője.
4. **`btc_l4_units_exec_fa_lgbm_mcts.py`:** `BtcSpearheadUnit` közvetlen `AUSTERLITZ_STRIKE` és `30s+` `SPEARHEAD_IDLE` szondát indíthat (`|comp| < 0.16` miatti `align=0.0` holtpont feloldva SIGINT/idle mellett, `hmm_shock_against` és chase-védelem megtartva), a `BtcAmbushPendingUnit` pedig `60s / >= 1.85 ATR` felett takarítja a távoli árva pendingeket.

### B. Igazolt Élő Eredmény (8 perc alatt: `21:56 -> 22:04 CET`)
- **Számla:** `Balance: $18,298.00 -> $18,299.04 (+$1.04)`, `Equity: $18,298.58` (`Equity peak: $18,299.75`), `Session P&L: +$0.58`.
- **Statisztika:** `5 nyertes / 1 vesztes` (`83.3%`, utolsó realizált: `#2168530589 BUY +$0.45`), `open_pos: 1/10`, `pends: 3/10`, `0` véletlen csali teljesülés.
- **SIGINT adatbázis (`22:04 CET`):** `13,703` sor (`~114.2 perc`), `3/3` tőzsde élő.
- **Aktív daemonok (érintetlenül futnak):** `smc_live_trader.py` PID `1046709` (`task-1243`), `copilot_panel.py --preserve-state` PID `497725` (`task-1055`), `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` PID `3728143` (`task-1008`).

### C. Következő Session & Holnapi Ütemterv
1. **Következő session (Éjszakai tesztelés értékelése):** az éjszakai élő BTCUSD `Fa-LGBM+MCTS+SIGINT` teljesítmény elemzése, valamint a felgyűlt `~24h` [btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl](file:///data/LGBM_copilot/logs/btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl) adatbázis lead-lag statisztikai kiértékelése.
2. **Holnap délutáni fejlesztés:**
   - **VPS szétválasztás:** külön VPS-en az MT5 + ugyanazon EA többnapos 0–24 futtatásának szétválasztása a kutató/parancsnoki környezettől.
   - **Phase 3 BTC fejlesztés:** a bizonyított SIGINT feature-ök (`basis_delta_5s`, `obi_5`, `wall_skew`, `cvd_15s_btc`, `liq_net_30s_usd`) beemelése az L1 vektorba (`52 -> ~58` dim) és zéró-szivárgású `50/50` Fa-LGBM+MCTS parancsnok újratanítása.
   - **Többeszközös kiterjesztés (a BTC-módszer kiforrása után):** jelentős áthangolással átvitel `XAUUSD`-re, Major Forex-re és Major Indexekre az igazolt `$0` élő és historikus L2 forrásokkal.

