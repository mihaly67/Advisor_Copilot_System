# BTCUSD v8 RL Teljes Rendszer-Revízió — Feladat-Kártyák

> **Dátum:** 2026-12-28 | **Projekt:** `/data/LGBM_copilot` | **Státusz:** `CARD-01 [DONE]` · `CARD-02 [DONE]` · `CARD-03 [DONE]` · `CARD-04 [DONE]` · `CARD-05 [NO-GO]` · `CARD-06 [TODO — ZÁROLVA]`
> **Környezet:**
> - **Jules (fejlesztés / GPU / kísérlet):** `/home/Jules/jules_venv/bin/python` · Wine: `/home/Jules/.wine` · Quadro P4000
> - **mx-1 (24/7 demó, jelenleg `STOP`):** `/data/venvs/trading_venv/bin/python` · Wine: `/data/wine_mt5`
> - **Helyi tudásbázis (RAG):** `/data/ml/_vectorized/ml_rag_v2.db`

---

## 1. Rögzített Tényalap (2026-12-27/28 bizonyított hibák)

Ezeket mért naplók támasztják alá — **ne nyomozzuk újra, hanem küszöböljük ki az alapoktól**:

1. **Kódkomplexitás és ál-RL:**
   - Régi kódméret: `~17 200` sor (`smc_live_trader.py` `10 393` + `btc_l4_units_exec_fa_lgbm_mcts.py` `3 398` + L2/L3/L5 `3 413`).
   - A jelenlegi `V7B` modell **nem RL**, hanem felügyelt LightGBM (6 durva Playbook címkével).
   - Az élő tanulás ki van kapcsolva (`allow_online_overwrite=False`, `live_updates=0`). A belépést, halmozást és kilépést kézi `if/else` szabályok végzik, amihez a modellnek nincs közvetlen akciója.
2. **`mx-1` tiszta 5 órás önálló éjszaka (`2026-12-28 02:44–07:42 CET`, `0.01 lot`, `-$700` medvetrend):**
   - Eredmény: **`-$4.74`** (`28` kötés: `10W / 18L`, `WR 35.7%`, `PF 0.59`, `MaxDD $6.40`).
   - **`MTF` főtrend:** **`85.7%` `BEARISH`**, mégis az 1 perces `SMC` (`self.last_smc_bias` = `M1 local_bias`) **`30.6%`-ban `BULLISH`-ra fordult**, a `TRA-TCN` pedig kis felpattanásoknál `LONG`-ba ugrott.
   - Mind a `7` bukó `BUY` (`-$4.56`) főtrend elleni vagy gyenge jelből született: ebből **`4` árva `FLANK_HEDGE BUY_STOP`** (`-$2.69`, `0.56–0.92 MTF BEARISH` mellett!).
   - Belépéstípusok: **`SPEARHEAD + STRIKE_WAVE`: `6W/3L (+$2.84`, SELL `6W/1L +$4.02`)** vs **`FLANK_HEDGE`: `2W/6L (-$2.38)`** vs **`BLITZ_RAID_L1`: `2W/9L (-$5.19)`**.
3. **`07:43–07:47` flash-sweep & bugok:**
   - `+$1.13 (+3.4 ATR)` nyereségből csak `+$0.46` maradt (`SL_SHIELD_BE` későn / lazán húzott).
   - Bróker BE-SL zárás **nem indított `POST_CLOSE_CD`-t** → `17 mp` múlva visszalépett az aljba (`48,198.23`), végül `-$1.22` (`SMC = BULLISH` mellett elcsúszott ATR vágás).
   - Egyetlen tickben küldött `CLOSE_POS` + `BUY_STOP` (`FLANK_PRUNE+FLANK_HEDGE`), ami `93 mp`-ig árva maradt.
4. **Orderbook / `TCN30` / `DOM`:**
   - `NOISY_OB_IDX [58, 59] = 0.0%` és `nn_ob_use_in_decisions = False`. Zajos, a döntésből továbbra is **kizárva marad** (`[INFO-ONLY]`).
5. **Kézi `Kentaur` tapasztalat (`Jules` `22:47–23:00`):**
   - A `KENTAUR_PEND_GUARD` már eltávolítva (szigorú kézi szentély). A `REARGUARD_SHIELD ↔ AMBUSH_CANCEL` ping-pong (`18× / 36s`) a régi L4 ütközését bizonyítja.

---

## 2. Nem-Tárgyalható Mérnöki Szabályok (Hard Rules)

- **Egy kártya egyszerre:** szigorúan egy kártya lehet `IN_PROGRESS`. A következő csak az előző igazolt `DONE` állapota után indulhat.
- **Nincs több L4-foltozás:** tilos újabb `if/else` réteget ragasztani a `btc_l4_units_exec_fa_lgbm_mcts.py`-ba. Az új v8 RL rendszer külön, tiszta csomagba kerül (`/data/LGBM_copilot/src/btc_v8_rl/`).
- **Adattisztaság:** kézi beavatkozások (`!= 0.01 lot` vagy nem-bot ticketek) **soha** nem kerülhetnek tanítási adatba. A `6` `HOLDOUT_DAYS` (`12-05, 12-09, 12-10, 12-11, 12-12, 12-14`) végig szigorúan vakon marad!
- **Nincs élő súly-átírás:** tilos élesben 10 kötésenként súlyt felülírni (katasztrofális felejtés). Tanítás csak offline (P4000 GPU) → szigorú Blind OOS kapu → shadow → demó.
- **Elfogadási küszöb (V7B baseline):** 12-ablakos Blind OOS (6 Dev + 6 Holdout) valós **`$5` spread + csúszás + jutalék** mellett kötelező megverni:
  - `V7B`: **Összesen `+$72.68`** (Dev 6w `+$46.67`, DD `$26.53` | Holdout 6w `+$26.01`, DD `$14.01`).
- **Kétgép-fegyelem:** `mx-1`-re szinkronizáláskor mindig `sed /home/Jules/.wine -> /data/wine_mt5` (`grep -c "/home/Jules" == 0`), soha `--clean-slate`, `copilot_panel.py` mindig `COPILOT_PRESERVE_STATE=1 --preserve-state`.
- **Titokkezelés:** jelszót soha nem írunk ki vagy mentünk el.

---

## 3. Feladat-Kártyák (`CARD-01` → `CARD-06`)

### `CARD-01` — RAG Kutatás, Adatleltár & v8 Architektúra Specifikáció
- **Státusz:** `[DONE]` (`2026-12-28` — `V8_RL_SPEC.md` v1.1 elkészült és 7 pontos ön-audittal javítva; `10` új SOTA RL repó klónozva, vektorizálva és integrálva: `ml_rag_v2.db 1 076 883` chunk, `ml_faiss.index 599 320`, `knowledge_graph.db 421 383` fogalom)
- **Cél:** A helyi ML RAG és a meglévő tiszta BTC adatok alapján pontos, végleges terv készítése a v8 RL motorhoz — **kódmódosítás nélkül**.
- **Bemenetek / Források:** `/data/ml/_vectorized/ml_rag_v2.db` (`QlibRL`: `framework.rst`, `quickstart.rst`, `reward.py`; `FinRL`: `env_btc_ccxt.py`; `AIRL-Market-Making`; `MARLlib`), `/data/LGBM_copilot/lab/`, `btc_project_causal_engines_cache.py`, `mx-1` tiszta logok (`02:44–07:42`).
- **Mit NEM érint:** egyetlen `.py` forrásfájlt sem módosít, nem indít/állít le futó folyamatot.
- **Konkrét teendők:**
  1. Kigyűjteni a RAG-ból a releváns RL-gyakorlatokat (állapot-normalizálás, akciómaszkolás, `PAPenaltyReward`, PPO hiperparaméterek, BC/AIRL előtanítás, overtrading/collapse védelem).
  2. Leltározni minden elérhető tiszta 1 mp-es adatkészletet (TRAIN vs HOLDOUT, causal feature-ök, elérhető MTF/SMC/TRA-TCN/ATR).
  3. Rögzíteni a v8 specifikációját: pontos állapottér (`obs_dim`), akciótér, akciómaszk (`MTF` főtrend + cooldown), jutalomfüggvény képlete és hiperparaméter-keret.
- **Mérhető Kész-feltétel (DoD):** Elfogadott tervezési dokumentum (`/data/LGBM_copilot/docs/V8_RL_SPEC.md`) konkrét RAG hivatkozásokkal és pontos `obs`/`action`/`reward` szerződéssel. **Felhasználói jóváhagyás szükséges a `CARD-02`-höz.**

### `CARD-02` — Tiszta, Kauzális 1 mp-es `Gym` BTC Szimulátor
- **Státusz:** `[DONE]` (`2026-12-28` — `src/btc_v8_rl/{__init__,data_loader,btc_rl_env}.py` + `tests/test_card02_env.py`: `5/5 PASS`, `causality diff == 0.0`, kézzel számolt P&L `< 1e-9`, `10k` stressz `max_acc_err = 3.98e-13`, `single = 17 249 lépés/mp`, `vec(E=32) = 266 534 lépés/mp` CPU, `0` árva pending, `12` Binance [`155.00h`] + `1` `LIVE_DEEP_L2` [`104.81h`, `377 311` sor], `6/6 HOLDOUT` lezárva)
- **Cél:** Kis méretű (`~300–500` sor), villámgyors, valósághű `Gym` környezet (`src/btc_v8_rl/btc_rl_env.py`) külső L4 szabályhalmaz nélkül.
- **Bemenetek / Források:** `CARD-01` specifikáció + `TRAIN_DAYS` causal cache-ek.
- **Mit NEM érint:** a régi `smc_live_trader.py` és `btc_fa_lgbm_mcts_chain/` érintetlen marad.
- **Konkrét teendők:**
  1. `reset()` / `step(action)` API megvalósítása 1–2 mp-es lépésközön.
  2. Valós piaci fizika: `$5` spread (vagy nyers bid/ask), belépési/SL csúszás, bróker `BE-SL` szimuláció, pozíciólista, max `3–4` egyidejű láb, **0 árva pending**.
  3. **Szigorú kauzalitás:** az `MTF` főtrend (`M5/M15/M30/H1`), `M1 SMC`, `TRA-TCN`, `ATR`, `box_pos` és pozíció-állapot csak `<= t` adatokból számolható.
- **Mérhető Kész-feltétel (DoD):** Egységteszt csomag `PASS`: `causality diff == 0.0`, pontos P&L egyezés kézzel számolt tesztútvonalon, `>= 5 000 lépés/mp` CPU sebesség, `0` árva pending.

### `CARD-03` — Egységes RL Akciótér, Akciómaszk & Jutalomfüggvény
- **Státusz:** `[DONE]` (`2026-12-28` — `src/btc_v8_rl/rewards_and_masks.py` + `btc_rl_env.py` audit-fixek + `tests/test_card03_rewards_and_masks.py`: `5/5 PASS`, `CARD-02` regresszió `5/5 PASS`; `13` maszk-szabály bitpontos paritás, `+$0.87 -> -$0.76` fokozatos és 1-lépéses flash-crash giveback `0.261` vs tiszta `+$1.00` `gb=0.002`, `burst` rendezés `0.0200 < 0.0478 < 0.2700 < 0.4644`, `0` idle penalty, `vec_diff = 0.00e+00`, `10 200` smoke lépés `max_decomp_err < 1e-12`, `vec(E=32, R2) = 210 375 lépés/mp` CPU)
- **Cél:** Olyan akció- és jutalomréteg (`src/btc_v8_rl/rewards_and_masks.py`), amelyben **maga az ügynök** tanulja meg a belépést, a fegyelmezett lépcsős ráépítést és a gyors kilépést.
- **Bemenetek / Források:** `CARD-01` + `CARD-02`.
- **Mit NEM érint:** a régi `V7B` modellt és a `Jules`/`mx-1` élő konfigurációkat.
- **Konkrét teendők:**
  1. Elemi akciók (példa, `CARD-01` szerint véglegesítve): `0: HOLD`, `1: BUY +0.01`, `2: SELL +0.01`, `3: CLOSE_ALL`, `4: LOCK_BE_SL`, `5: CUT_WORST`.
  2. Hard biztonsági maszk: BE-SL / zárás utáni kötelező cooldown; erős `MTF` főtrenddel ellentétes nyitás korlátozása/tiltása; max pozíciószám sapka.
  3. Jutalom (`QlibRL PAPenaltyReward` elv): `(Δrealizált + Δlebegő P&L) − spread/csúszás − λ_vol * vol_t² − λ_dd * ΔMaxDD − λ_gb * giveback` (plusz enyhe idő/inaktivitás-kontroll, hogy ne ragadjon 100% `HOLD`-ban).
- **Mérhető Kész-feltétel (DoD):** Smoke-teszt `PASS`: 10 000 véletlen + scriptelt lépés (`BUY/HOLD/LOCK_BE_SL/CLOSE_ALL`) `NaN/Inf` nélkül; a jutalomfüggvény ellenőrzötten bünteti a `+$0.87 -> -$0.76` givebacket és a 4+ lábas vaktában halmozást, de jutalmazza a tiszta `+$0.60..+$1.50` kiszállást.

### `CARD-04` — Offline PPO Tréning Pipeline (P4000 GPU)
- **Státusz:** `[DONE]` (`2026-12-28` — `src/btc_v8_rl/{ppo_agent,dp_teacher,train_ppo}.py` + `tests/test_card04_ppo.py`: `10/10 PASS`, teljes regresszió `20/20 PASS`, `py_compile OK`, `0` `HOLDOUT` szivárgás, `0` legacy `.py` módosítás. **Bajnok modell (torzításmentes `last.pt == stage1_bc.pt`, `max_diff=0.0`, nulla `DEV`-kilesés):** `models/v8_rl/p11_obc_ema_5s/` — `v8_adaln(H=128, max_legs=2)`, volatilitás-normalizált Bellman DP Q-tanár [`c=$0.25+1.20*ATR, ir=0.0015, γ=0.998, T=0.10`] + rétegzett offline desztilláció [`3000 lépés, lr 3e-4→5e-6, ema=0.995`]. **Mért eredmények (`dev_5seed_audit.json`, `DEV-6w` / `STRESS1` / `TR5`):** `nc=5/5` (`pos DEV=5/5, STR1=5/5, TR5=5/5`); medián `DEV +$59.21, DD $27.50, P&L/DD +2.07` (`TR5 +$68.06, STR1 +$31.26`); **`ENS-ADD`: `DEV +$76.49, DD $29.04, P&L/DD +2.63, Pos 5/6, Tr 241, WR 66.0%, RR 0.79, B/S 111/130, hold 356s (W:356/L:355), gbR 29.3%, STR1 +$40.60, TR5 +$89.62 (5/5)`**; `ENS-MUL`: `DEV +$68.45, DD $27.90, P&L/DD +2.45, Pos 5/6, STR1 +$32.16, TR5 +$93.85 (5/5)`; CPU késleltetés (`1` szál): `0.346 ms/tick` (1 modell) / `1.778 ms/tick` (5-seed). *Megjegyzés:* a Stage-3 on-policy PPO (`p10 last.pt`, `p11_ppo_ema_1s`) enyhe `TRAIN`-memorizációt és gyengébb torzításmentes `DEV`/`STRESS1` eredményt mutatott az `OBC-EMA`-hoz képest, ezért a `CARD-05` vak OOS kapura a tiszta `p11_obc_ema_5s` megy tovább.)
- **Cél:** Stabil, reprodukálható offline PPO tréner (`src/btc_v8_rl/train_ppo.py`) kizárólag `TRAIN_DAYS` (+kézi-mentes tiszta naplók) alapján.
- **Bemenetek / Források:** `CARD-02`, `CARD-03`, `TRAIN_DAYS`, opcionálisan `BC/AIRL` előtanítás tiszta nyerő mintákból.
- **Mit NEM érint:** **`HOLDOUT_DAYS` szigorúan tiltott a trénerből (assert ellenőrzéssel!)**; élő `V7B` fájlokat nem ír felül.
- **Konkrét teendők:**
  1. Multi-seed PPO tréning (`Mask-aware PPO` vagy `Stable-Baselines3` / tiszta `PyTorch`), checkpoint-mentés `/data/LGBM_copilot/models/v8_rl/`.
  2. Diagnosztika minden futásnál: akció-eloszlás (nincs-e `HOLD`-összeomlás vagy túlpörgés), `Dev` görbe, `MaxDD`, átlag tartási idő, átlag W/L, `giveback` arány.
  3. **Minden kézi `!= 0.01 lot` / nem-bot epizód automatikus kizárása.**
- **Mérhető Kész-feltétel (DoD):** Legalább 3 seed reprodukálhatóan konvergál, nincs `HOLD`/`BUY`-only összeomlás, a `Dev` 6 ablakon pozitív nettó P&L + kontrollált `MaxDD`.

### `CARD-05` — 12-Ablakos Blind OOS Kapu (`V7B` Baseline Ellenében)
- **Státusz:** `[NO-GO]` (`2026-12-28` — `src/btc_v8_rl/eval_v8_oos.py` + `tests/test_card05_oos.py`: `4/4 PASS`, teljes regresszió `24/24 PASS`, `py_compile OK`, `DEV` paritás `diff=$0.0010`. **Egyszeri vak 12-ablakos mérés (`p11_obc_ema_5s`, nulla `HOLDOUT`-hangolás, report: `models/v8_rl/p11_obc_ema_5s/blind_oos_12w_report.json`):** `ENS-ADD` (elsődleges): **`DEV +$76.49 (DD $29.04, P/D +2.63, 5/6)` | `HO -$23.82 (DD $23.22, P/D -1.03, 3/6, B/S 168/87, BE/SL 36/68, gbR 36.4%)` | `Combined +$52.67` (vs `V7B +$72.682`)** | `STRESS_A (+$3/+$10): +$16.76 (HO -$42.67)` | `STRESS_B (+$5/+$20): -$14.57 (HO -$54.82)` | `STRESS_EXTREME (+$8/+$10): -$12.32 (HO -$52.92)` → **`NO-GO` (0/4 DoD kapu)**. `ENS-MUL`: `DEV +$68.45 | HO -$13.49 (4/6) | Combined +$54.96` → **`NO-GO`**. Egyedi 5 seed `HO`: `3/5` pozitív (`+$43.39, +$14.82, +$7.22` vs `-$22.44, -$40.38`; medián `HO +$7.22`, `Comb +$59.45`). `commander_lab.db`-be naplózva: `V8_RL_P11_OBC_EMA_ENS_ADD`, `V8_RL_P11_OBC_EMA_ENS_MUL` (`V7B_GUERRILLA_ZERO_OB` érintetlen). **`CARD-06` zárolva marad — visszalépés `CARD-03/04` revízióra; `H1..H6` tovább nem hangolható, friss `2026-12-19` utáni `LIVE_DEEP_L2` előretekintő validáció szükséges.**)
- **Cél:** Kíméletlen, vak összehasonlító mérés (`src/btc_v8_rl/eval_v8_oos.py`): **v8 RL vs V7B (`+$72.68`)** mind a 12 ablakon.
- **Bemenetek / Források:** `CARD-04` jelölt modell + `6 Dev` + **`6 Blind Holdout`** ablak.
- **Mit NEM érint:** éles MT5/trader folyamatokat; nincs paraméter-csavargatás a Holdout látványa alapján!
- **Konkrét teendők:**
  1. Minden ablakra táblázat: `P&L`, `MaxDD`, `WR%`, `PF`, `Trades`, `AvgW/AvgL`, `Giveback`.
  2. Stressz-teszt: emelt spread (`$8–$10`) és `+$10–$20` csúszás mellett is állja-e a sarat.
  3. Egyértelmű **`GO / NO-GO`** döntés + eredmény mentése a `commander_lab.db`-be.
- **Mérhető Kész-feltétel (DoD):** **`GO` csak akkor**, ha `v8 RL` **Össz P&L > `+$72.68`** ÉS **Holdout DD <= `$14.01`** (vagy jobb `P&L/DD` arány mindkét 6-ablakos blokkon) stressz-teszten is. Különben visszalépés `CARD-03/04`-re!

### `CARD-06` — 24h Shadow Mód & Kontrollált `0.01 lot` Demó Élesítés
- **Státusz:** `[TODO]`
- **Cél:** Minimális adapter a `smc_live_trader.py` felé (külön `btc_v8_rl_enabled` kapcsolóval), 24 órás tét nélküli shadow futás, majd `0.01 lot` demó `mx-1`-en.
- **Bemenetek / Források:** `CARD-05` `GO` modell + meglévő `commander_hud_formatter.py`.
- **Mit NEM érint:** `V7B` visszakapcsolható marad; `Jules` és `mx-1` külön demó számlák maradnak.
- **Konkrét teendők:**
  1. Shadow mód: valós időben logolja a v8 akciót és a `MTF/SMC/TCN` állapotot megbízás küldése nélkül (24h ellenőrzés).
  2. Szinkronizálás `mx-1`-re (`/home/Jules/.wine -> /data/wine_mt5`, `0` hivatkozás, `py_compile OK`, `COPILOT_PRESERVE_STATE=1 --preserve-state`).
  3. Egységes HUD-megjelenítés (minden ablakban látszik, hogy `V8 RL` aktív, és miért választotta az adott akciót).
- **Mérhető Kész-feltétel (DoD):** `24h` shadow → `0` traceback, `0` árva pending, élő döntések konzisztensek a szimulátorral; `0.01 lot` demó próba tiszta naplóval.

---

## 4. Munkamenet-Protokoll az Agent Számára

Minden új beszélgetés / `/boost` / `/plan` indításakor:
1. Ellenőrizd ezt a kártyalistát és jelezd, **melyik kártya az aktuális**.
2. Egyszerre csak **1 kártyán** dolgozz; tartsd be a „Mit NEM érint” határt.
3. Kártya zárásakor frissítsd a státuszt **mindkét példányban** (`[DONE]` + rövid mért eredmény + dátum):
   - `/home/Jules/.gemini/config/rules/btc_v8_rl_cards.md`
   - `/data/LGBM_copilot/docs/V8_RL_REVISION_CARDS.md`
4. Mielőtt bármilyen kódot módosítasz a `CARD-01` lezárása után, kérd ki a felhasználó jóváhagyását a kártya végrehajtására.
