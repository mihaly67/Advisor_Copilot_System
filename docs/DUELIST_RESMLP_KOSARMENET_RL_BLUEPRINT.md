# Tactical Duelist `ResMLP_LN_v2` — Zárt Láncú Tőke-RL, Kosármenet-Replay & Multi-Asset Adaptációs Terv

> **Dátum:** 2026-12-09 17:40 CET  
> **Fő komponensek:** `src/train_adversarial_duelist.py`, `src/tactical_duelist_brain.py`, `src/online_regime_rl.py`, `src/smc_live_trader.py`, `src/copilot_config.py`, `src/copilot_panel.py`  
> **Aktív referencia modell (`XAUUSD`):** `/data/LGBM_copilot/models/tactical_duelist_ppo.pt` (`ResMLP_LN_v2`, 70,663 paraméter, 6 akció) + `/data/LGBM_copilot/models/tactical_duelist_anchor_replay.npz` (`18,400` lépés)

---

## 1. Zárt Láncú Tőkenövekedési Jutalmazás ("Nincs kibúvó")

Minden tanuló ciklusban (`online_regime_rl.py` és `train_adversarial_duelist.py`) pontosan ugyanaz a tőke-irányelv érvényes:
1. **Tőke csökkenés (`d_eq < -0.015`)**: **BÜNTETÉS** negatív és pozitív tartományban egyaránt (profit visszaadása ugyanúgy büntetve van).
2. **Tőke növekedés negatív tartományban (`d_eq > +0.015`, `TotPL < -0.05`)**: **DICSÉRET** (aktív gyógyulás; eltávolítva a korábbi vak mínusz-levonás).
3. **Tőke növekedés pozitív tartományban (`d_eq > +0.015`, `TotPL >= -0.05`)**: **ERŐSEBB KONVEX DICSÉRET**.
4. **Egyhelyben toporgás (`|d_eq| <= 0.015`)**: fokozódó büntetés nyitott pozícióval (`stag_steps`) és pozíció nélküli üresjáratban (`flat_stag_steps`) egyaránt.
5. **Kosár- és egyedi zárások**: konvex profit-jutalom nagy nyertes kosarakra (saját átlag felett `×1.25`, `+40.0`-ig), és kemény arányos büntetés minden negatív zárásra (`ABANDON_EARLY`, `SAFETY SHIELD`, `-$10` `ARENA_SL_RESET` -> `-30.0`-ig).

---

## 2. Éjszakai Log-Audit Tanulságai (`2026-12-09 00:54 – 05:23`, `XAUUSD`)

- **Mért eredmény**: Equity `$17,071.04` ➔ **`$17,085.67`** (`+$14.63` nettó növekedés, `BalPL: +$11.63`), csúcs **`$17,118.80`** (`+$47.76`), **`44` db Trend Trailing** (`+$315.14`, max `+$26.65`), **`4` db Kosár TP** (`+$22.79`).
- **Azonosított és kijavított 3 szűk keresztmetszet**:
  1. **Vak `in_bunker` + azonos árú halmozás (`11` db `-$10` reset = `-$111.95`)**: korábban `abs(n_b - n_s) >= 2` már bunkernek számított nyereségben is, így `92–97% WAIT_HOLD` mellett is halmozott `5–6` azonos irányú pozíciót egyetlen `$1` sávban. **Javítás**: `in_bunker` csak valódi mínusznál (`<= -$2.20`) él, és kötelező **`1.00 * px_scale`** (`$1.00` aranyon) árlépcső védi az azonos irányú `PROBE_MARKET`/`PRESS_WAVE` lépéseket.
  2. **Kapkodó `ABANDON_EARLY` (`101` db = `-$275.45`)**: a korai vágások `48/101`-szer kedvező `Edge > 0.0` mellett és gyakran aktív gyógyulás közben csaptak le `-$1.80..-3.56`-nál. **Javítás**: `ABANDON_EARLY` **tiltva** aktív tőkegyógyulás (`d_tot_pl > +0.03`) és kedvező csatornaszél közben; küszöbök lazítva.
  3. **Bő `32%` trailing csúcs-visszaadás + gyors újranyitás**: `$8+` profitnál szigorított **`20%` csúcsvédelem**, nagy szüret / `-$10` reset után **`25s` lehűlés**, plusz tanult **`HARVEST_BASKET`** (`6.` akció).

---

## 3. `ResMLP_LN_v2` + Kosármenet-RL Architektúra ("Nem Felejt, Nem Esik Szét")

- **Hálózat**: `18 bemenet -> Linear(128)+LayerNorm+tanh -> 2× ResidualBlock(LN+tanh, x+0.5h) -> 6 Policy / 1 Value` (**70,663 paraméter**).
- **Kiképzési benchmark (1,200h GPU + 200h látatlan OOS vs ellenséges LP-MCTS)**:
  - `BestVal`: **`+$11.19/2h`** *(előző `v7`: `+$5.65/2h`, `v6`: `+$5.13/2h`)*
  - `TacticalDuelist_PPO`: **`+$615.40` (átlag `+$6.15/2h`) | `71.0%` WR | `17.1` kötés/2h | Nyerő/ep: `+$25.93` | Vesztes/ep: `$-0.02`**
- **Élő öntanuló kosármenet-hurok (`on_round_closed()` + 4 biztosíték)**:
  1. **Teljes menet rögzítése**: minden lezárt kosár (`KOSAR_TP`, `TREND_TRAILING`, `HARVEST_BASKET`, `ARENA_SL_RESET`, `HUMAN_CLOSE`) GAE hozammal és csúcs-visszaadás büntetéssel tananyag lesz.
  2. **Perzisztens Replay Buffer (`state/tactical_duelist_replay_{SYMBOL}.npz`, max `12,000` lépés)**: vágáskor mindig megtartja a legnagyobb nyertes/vesztes szélső meneteket + a friss felét.
  3. **50% Régi Horgony + 50% Élő Replay keverés + `KL`-horgony (`kl_beta=0.22`)**: a fagyasztott alaphálóhoz (`ref_net`) és a `18,400` lépéses `anchor_replay`-hez rögzít (`lr=8e-5`, `clip=0.12`, `grad_clip=0.5`).
  4. **Auto-Rollback**: ha `entropy < 0.35`, `max_action_share > 0.94`, `KL > 0.25` vagy `NaN` lép fel, azonnal visszaállítja az előző jó súlyállapotot; egészséges frissítésnél menti `models/tactical_duelist_live_{SYMBOL}.pt`-be és újratölti a Numba motorba.
- **Emberi felügyeleti vezérlők (`copilot_panel.py`)**:
  - `🔒 Auto Kosárzárás (BE/KI)`, `✂️ Korai Vágás (BE/KI)`, `💰 Kosár Zárás Most` (azonnali zárás + `+2.0` szakértői tanítás mindkét RL agynak).

---

## 4. Adaptálhatósági Terv: Major Indexek & Major Forex Párok

A rendszer már eleve `px_scale`- és `lot_mult`-normalizált bemeneteken dolgozik (`tactical_duelist_brain.py`), így **ugyanaz a tanítási és élő RL-módszer** tisztán átvihető mindkét eszközosztályra az alábbi paraméter-mátrix és lépéssor alapján:

### A) Eszközosztály-kalibrációs Mátrix
| Paraméter | `XAUUSD` (Referencia) | Major Index (`US500` / `NAS100` / `GER40`) | Major Forex (`EURUSD` / `GBPUSD` / `USDJPY`) |
| :--- | :---: | :---: | :---: |
| **`px_scale`** | `1.00` ($1.00) | `US500: 1.50 pt` • `NAS100: 6.0 pt` • `GER40: 5.0 pt` | `0.0008` (8 pip) • `USDJPY: 0.08` (8 pip) |
| **Árlépcső (`same_near`)** | `$1.00` | `1.0 * px_scale` (`1.5 pt` / `6 pt` / `5 pt`) | `1.0 * px_scale` (~`8 pip`, `1.25 * px_scale` chopban) |
| **Trailing / `HARVEST_BASKET`** | `$1.80` / `$3.60+` (0.01 lot) | Tick-értékre normálva `0.01/0.1 lot`-ra (`~$1.50` / `~$3.20` ekv.) | `+$1.20` / `+$2.40` (kisebb ATR és spread miatt) |
| **Részidős fókusz (`Killzone`)** | 24h / LDN+NY | **RTH Open + NY (15:30–22:00 CET)**; `GER40`: **09:00–17:30 CET** | **LDN + NY Overlap (08:00–17:00 CET)**; ázsiai sávban tiltott market üldözés |
| **Spread-kapu (`spr_norm`)** | `<= 0.16` ($0.16) | `<= 0.25 * px_scale` (nyitási csúcsban dinamikus) | `<= 0.18 * px_scale` (`<= 1.4 pip`) |
| **Bróker Stop/Freeze Mód** | Bracket + Limit + Stop | Bracket + Limit + Stop (tőzsdenyitáson szélesebb Stop) | **Csak Direct Market + Single Limit** (tilos a szoros OCO straddle!) |
| **Jutalék & Csúszás (Aréna)** | `$0.07` / `0.01` lot | Valós bróker pontérték × lot (`tick_value`) beillesztve `adversarial_channel_arena.py`-ba | ECN jutalék + roll/swap + `0.15–0.35 pip` csúszás |

### B) Kötelező Adaptációs Lépéssor Új Instrumentumra (`--symbol US500` / `EURUSD` stb.)
1. **10s–1m Mikroszerkezet-Profil felvétel**: `p50/p90` 10s és 30s sáv, spread-eloszlás, 15s snapback ráta, és `tick_value` (1 USD mozgás értéke `0.01` loton) mentése `state/{symbol}_raw_profile.json`-be.
2. **Adversarial Aréna Szimulátor Paraméterezése**: Student-t3 zaj skálázása a valós profilhoz; MCTS `adv_skew_pen` és jutalék/tick-érték beállítása (ne `0.01 XAUUSD` feltételezéssel tanuljon!).
3. **Alapháló + Horgony-Replay Kitenyésztés (`--symbol {SYMBOL}`)**:
   - `train_adversarial_duelist.py` futtatása GPU-n (`ResMLP_LN_v2`), kimenet: `models/tactical_duelist_ppo_{SYMBOL}.pt` + `models/tactical_duelist_anchor_replay_{SYMBOL}.npz` *(meglévő `XAUUSD` érintetlen!)*.
   - Kötelező OOS küszöb élesítés előtt: **>= 55% epizód WR** és **pozitív nettó OOS összeg** 200 órán.
4. **Makró HMM + TRA-TCN + OnlineRL párosítás**: az `INSTRUMENT_ADAPTATION_METHODOLOGY.md` szerint (`train_rabiner_hmm.py`, `train_fast_micro_tra_mtf.py`), külön `tactical_duelist_live_{SYMBOL}.pt` és `tactical_duelist_replay_{SYMBOL}.npz` fájlokkal.
5. **Konzervatív Éles Bekötés ("Shadow -> Micro-Lot -> Full")**:
   - Első 2 órában `Figyelés` vagy `Auto Kosárzárás: KI` / minimális `arena_reset_loss` mellett tesztelve, figyelve az `EpRL` / `KL` / `Ent` telemetriát (`Rollbacks == 0`).

---

## 5. Követési Napló (Mérföldkövek)
- [x] **2026-12-08**: Zárt láncú tőkenövekedési jutalmazás (`v7` PPO `+$965.18` OOS) + `-$10` Arena Reset.
- [x] **2026-12-09 (hajnal)**: `00:54–05:23` éles XAUUSD futás `+$14.63` nettó nyereség; 3 fő szűk keresztmetszet feltárva.
- [x] **2026-12-09 (délután)**: **`ResMLP_LN_v2` (70.6k param, 6 akció)** + **Kosármenet-Replay + KL-Horgony + Auto-Rollback** + **Panel Emberi Kosárfelügyelet** megépítve és OOS-ben validálva (`BestVal +$11.19/2h`, `71.0% WR`, `+$615.40` OOS).
- [ ] **Következő (élő)**: Frissített `XAUUSD` éles menet-gyűjtés ellenőrzése (`tactical_duelist_replay_XAUUSD.npz` és `KL` alakulása).
- [ ] **Következő (terv)**: `train_adversarial_duelist.py --symbol {SYMBOL}` szimbólum-paraméterezése (`US500` Major Index és `EURUSD` Major Forex profilokra `tick_value` + spread + szesszió szűrővel).
