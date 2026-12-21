# Session Handoff — BTCUSD Parancsnok Deep-L2 + 4 Oszlopos UI + Véráldozat (`2026-12-15 15:55 CET`)

**Előző lezárás:** [session_20261214_2025_btcusd_overnight_forensics_offensive_blueprint_handoff.md](file:///data/LGBM_copilot/state/session_20261214_2025_btcusd_overnight_forensics_offensive_blueprint_handoff.md)  
**Párhuzamos JSON memória:** [btc_fa_lgbm_mcts_session_memory_20261215_close.json](file:///data/LGBM_copilot/state/btc_fa_lgbm_mcts_session_memory_20261215_close.json)

---

## 1. Teljesített Fejlesztések (`2026-12-14 20:25 → 2026-12-15 15:55 CET`)

### 1.1. 4-Pontos Offenzív Trend-Lovaglás + Mély-L2 Parancsnoki Lánc
* **`BLITZ_TREND` & Lead-Lag Védelem** ([btc_l2_commander_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l2_commander_fa_lgbm_mcts.py)): többtőzsdés (Binance + Bybit + OKX) 1m/5m globális trend-szűrő báziseltérés-védelemmel; `BLITZ_TREND_CLEAN` törli a vonat elé kerülő ellenoldali limiteket.
* **30-dim Deep-L2 Pure-TCN + 62-dim Dual-Head Fa-LGBM** ([btc_neural_ob_seq_net.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_neural_ob_seq_net.py), [btc_l5_orchestrator_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l5_orchestrator_fa_lgbm_mcts.py)): `180s`/`300s` irány- és forduló-előrejelzés + Anti-Trap csapda-vétó; `W1` Blind OOS A/B kapun (`promote_nn_ob_use_in_decisions=True`) drámaian veri a Pre-Deep-L2 baseline-t (`-$12.27 / DD $13.94` vs `-$28.00 / DD $31.62` a `10:40→15:18 CET` ralival és `-$645`-ös eséssel együtt).
* **Lépcsős Csúcsvédelem (`+$3 / +$8 / +$18`) + `T1_AMBUSH`** ([smc_live_trader.py](file:///data/LGBM_copilot/src/smc_live_trader.py)): lot-/ATR-arányos `T1_AMBUSH` lélegzőtér `$3..$8` sávban (kézi/soklábas rajtaütéseknél), miközben a normál `0.01–0.12` lotos `T1_3+` paritása sértetlen.

### 1.2. Élő Mély-L2 Orderbook `dom_ladder` + Csalás-Radar
* **[btc_nsa_sigint_orderbook_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_nsa_sigint_orderbook_fa_lgbm_mcts.py):**
  * 3 tőzsde élő mély könyvéből 5 ASK + 5 BID sáv (`$0..25`, `$25..75`, `$75..150`, `$150..300`, `$300..600`) + top-3 (`$10`-klaszer) bálnafal export `dom_ladder` néven (`STATE_OUT_JSON`-ban; `LEADLAG_OUT_JSONL` változatlan).
  * Folyamatos helyi 1s JSONL (`191,190+` sor `15:13+ CET`-ig) + VPS `5.189.163.88` párhuzamos adatgyűjtés.
* **`12s` Fal-Elrántás (Félrevezetés-Kivárás) & `5p` Villogás-Radar** ([btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py)): közeli `>=$15M` fal >=45%-os elrántásánál `12s` blokk a csapdairányba, `5` perces villogás-számlálóval.

### 1.3. Többegységes Pilóta-Támogatás, Távoli Pajzs, Rajtaütés-Feloldás & `L5_BAIT` Vészfék
* **Pilóta támogatás (`2–3` egység) + `DISTANT_FLANK_SHIELD` + `NO_CLOSE_COUNTER`** ([btc_l3_tactical_mcts_fa_lgbm.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l3_tactical_mcts_fa_lgbm.py), [btc_l4_units_exec_fa_lgbm_mcts.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/btc_l4_units_exec_fa_lgbm_mcts.py)):
  * Pilóta mögött akár `3` lépcsőzetes `same_traps` (orderbook abszorpció `>= 0.65` támogatással).
  * Ellenoldali `counter_traps >= max(2.2*ATR, $140)`, míg a védelmi `SELL_STOP`/`BUY_STOP` pajzs (`>= max(2.4*ATR, $150)`) `FLANK_HEDGE_TRAIL`-lel követi a nyerő rajtaütést (`MAX_PEND_CAP` kivétel: oldalanként max 1 db).
  * `NO_CLOSE_COUNTER`: tiltja az ellenoldali `MARKET` és `CHANCELLORSVILLE_JACKSON` nyitást pilóta vagy `>= 0.05` nettó lot-túlsúly ellen.
* **Védett Rajtaütés-Feloldás & Félretöltött `L5_BAIT` Vágása:**
  * Korábbi offenzív `SL_SHIELD_BE` (`max(30.0, 0.55*ATR)`, `eff_pnl >= +$0.28`),
  * `8s`-os gyorsított cooldown **kizárólag** BE-SL védett 1. láb mögött (`_has_prot_same_cd`) a L2..L5 piramishoz (`BLITZ_PYRAMID_L2/L3/L4` működik: `LIVE_1250_NOW` `+$0.68 → +$3.32` = **4,8× RAdj**),
  * Okos `AMBUSH_PULL`: normál visszatesztben tartja a `0.01` limitet (`max(28, 0.65*ATR)`), csak flash-tüskénél/sokkban ránt el (`max(12, 0.30*ATR)`),
  * `BAIT_FILL_CUT` (`-$1.20` vagy ellen-makró `-$0.55`) + `BAIT_FILL_EXIT` (`+$0.35`): megakadályozza, hogy véletlenül betöltött `0.04` lotos `L5_BAIT` `-$10.88`-ig vérezzen (`Worst -$9.94 → -$3.33`).

### 1.4. "Véráldozat / Áthelyeződött Csatamező" (`SACRIFICE_DETACHED`)
* Kizárólag saját bot-pozíción (`bot_set`, kézi pilóta szentély érintetlen), aktív visszapattanásnál (`r_15s` / `cur_v`) tiltva, `eff_pnl <= -$2.20` per `0.01` lot mellett:
  1. `wing_funded_sac`: `adverse_px >= max($240, 2.8*ATR)` + ellenoldali nyerő szárny `>= max($1.60, 0.70*|eff_pnl|)` — **csak** a leszakadt lábat áldozza fel, a nyerő szárny fut tovább!
  2. `relocated_struct_sac`: `>=90s`, `adverse_px >= max($240, 2.8*ATR)`, MTF `<= -0.55`, kompozit vagy 30d TCN `180s` ellen (`<= -0.22`).
  3. `extreme_detached_sac`: `adverse_px >= max($300, 3.6*ATR)`.

### 1.5. Három Ablak Teljes Vizualizációs Modernizációja (`DISPLAY=:0`)
* **[advisor_window.py](file:///data/LGBM_copilot/src/advisor_window.py)** (`PyQt5`, `1580×850`, zéró görgetősáv `vmax == 0`, `hmax == 0`):
  * 4 oszlopos nézet (`🔮 HMM`, `⚡ TRA-TCN MTF`, `🎖️ Parancsnok & MTF`, `📚 Élő Orderbook (L2)`), szellősebb `17px`/`19px` bárok, 4 élő magyar nyelvű elemző kártya az oszlopok alján (`lbl_hmm_analysis`, `lbl_tcn_analysis`, `lbl_cp_analysis`, `lbl_ob_analysis`), plusz fejléc `lbl_acc_result` (`Lebegő | Sess | Bank | W/L`). Instrumentum-profilos (`BTCUSD` / `XAUUSD` / FX / Index).
* **[copilot_panel.py](file:///data/LGBM_copilot/src/copilot_panel.py)** (`PyQt6`, `640×760`): új fejléc alatti `lbl_account_hud` eredmény-sáv (`Bal | Eq | P/L | Sess | Bank | Poz | W/L`); `--preserve-state` kötelező!
* **[tv_chart_standalone.py](file:///data/LGBM_copilot/src/tv_chart_standalone.py)** (`PyQt6`): kibővített 2. fejléc-sor (`_render_account_row2`: `BAL | EQ | Lebegő | Sess | Bank | Poz | W/L`) + 3. Parancsnok HUD sor (`format_commander_hud_html`).

---

## 2. Hitelesített Tesztek & Blind-OOS Mérőszámok

* **[test_offensive_upgrade_btc.py](file:///data/LGBM_copilot/src/btc_fa_lgbm_mcts_chain/test_offensive_upgrade_btc.py):** **14/14 PASS** (`test_1`..`test_14`).
* **Blind-OOS `15:18 CET`-ig (benne a `+$733` ralival és `-$645` eséssel):**
  * `UNSEEN_0736_NOW` (`07:36→15:18 CET`): `-$15.45 / DD $24.72 / Worst -$9.94` → **`-$8.07 / DD $20.44 / RAdj -0.39 / W% 59.3% / Worst -$3.33`** (`Sac=3`).
  * `LIVE_1250_NOW` (`12:50→15:18 CET`): azonos `-$7.28 / DD $11.44 / W% 62.8%` (`Sac=0`, nulla hamis vágás; előtte a `12:50→14:30` szakaszon `+$3.32 / RAdj +0.57` volt).
  * `W1` (`10:40→15:18 CET`, `btc_eval_deep_l2_commander_ab.py`): `B2 Full Deep-L2 = -$12.27 | DD $13.94 | R:R 0.59 | Worst -$3.16 | promote=True` (vs Pre-Deep-L2 `A = -$28.00 | DD $31.62`).
* **Élő állapot (`2026-12-15 15:53 CET`):**
  * Folyamatok: `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` (`PID 704896`), `smc_live_trader.py` (`PID 1136423`), `advisor_window.py` (`PID 1051671`), `copilot_panel.py --preserve-state` (`PID 1051649`), `tv_chart_standalone.py` (`PID 1051247` / `tv_chart_runner.sh 390898`), `trading_panel/main.py --live` (`PID 391443`).
  * Telemetria (`15:53 CET`): `Bal=$3,158,187.16 | Eq=$3,158,186.66 | SessPL=+$6,466.42 | 359W/18L`.
  * Lemezen lévő mentések: `*.bak_20261215_pre_col4_support`, `*.bak_20261215_pre_ambush_shield_trail`, `*.bak_20261215_pre_raid_unlock`, `*.bak_20261215_pre_col_analytics`, `*.bak_20261215_pre_acct_hud`, `*.bak_20261215_pre_header_pnl`, `*.bak_20261215_pre_sacrifice_detached`.

---

## 3. Következő Session Pontos Indítási Terve (Felhasználói Prioritás)

1. **ELSŐ FELADAT — Merkava Control Panel Nyilak Cseréje (`[-]` / `[+]`) + Megfigyelés Folytatása:**
   * Fájlok: [control_panel.py](file:///data/LGBM_copilot/src/trading_panel/control_panel.py), [breeze_theme.py](file:///data/LGBM_copilot/src/trading_panel/breeze_theme.py), [positions_window.py](file:///data/LGBM_copilot/src/trading_panel/positions_window.py) (`PyQt6`, jelenleg `PID 391443`).
   * **Követelmény:** A grid-állító és **minden** nyilas (`QSpinBox`/`QDoubleSpinBox` fel/le vagy bal/jobb nyíl) vezérlő helyett egymás mellett elhelyezett, vízszintes **`[-]` és `[+]`** gombokat tenni (`QAbstractSpinBox.ButtonSymbols.NoButtons` + mellette `[-]` és `[+]` nyomógombok minden spinerhez: `spin_bracket_buy`, `spin_bracket_sell`, `spin_lot`, `spin_mult_start`, `spin_mult_step`, `spin_layers`, `spin_min_dist`, `spin_vtp`, `spin_vsl` + minden egyéb nyilas elem átnézése), majd újraindítani a panelt és folytatni az élő megfigyelést.
2. **MÁSODIK FELADAT — Többhullámos Éles Csapásmérő Belépéssorozat & Nyomásgyakorló Pending-Skálázás + Védelem:**
   * **Felhasználói diagnózis (`15:53 CET`):** A Parancsnok még mindig nem képes több hullámban, éles (`MARKET`) belépéssorozattal ütőképes csapást mérni — a jelenlegi limit/kivárás **nyomásgyakorláshoz kevés** (csak pendingekkel nem tud áttörni, **éles belépéssorozattal is rajta kell ütni**, ÉS nyomásgyakorláskor a pendingek számát is növelni kell!), miközben az oldalsó és hátsó **védelem** itt is szigorúan kötelező (`SL_SHIELD_BE`, `DISTANT_FLANK_SHIELD`, `SACRIFICE_DETACHED`).
   * **Fejlesztési irány a következő session elején:**
     * Elemezni a mai élő log (`14:34–15:55+`) `MARKET` + `LIMIT` parancseloszlását,
     * Megtervezni és Blind-OOS-on (`W1` + `UNSEEN` + `LIVE`) végigszigorúztatni a **Többhullámos Éles Csapásmérő Sorozatot** (irányított 2–3 gyors hullámos `MARKET` sorozat erős OB/MTF/Abszorpció vagy Blitz-nyomásnál, anélkül hogy egyetlen lassú BE-SL-re beragadna az egész támadás) + **nyomásgyakorló `same_traps` pending darabszám növelést** (`want_same` skálázás megerősített nyomás alatt) + kötelező védelem (SL-pajzs + távoli STOP + `SACRIFICE_DETACHED`).
