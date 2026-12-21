# Checkpoint — Sniper + Pending-Only + Human Pending-RL + Impulzus Kapu (2026-12-02)

## 1. Mentett állapot és összetevők
- **Élő kereskedő (`smc_live_trader.py`):**
  - Balance & Equity tracking (`balance_guard_active`), `VEGYES ARATÁS` trend-védelem (irányba álló nyerőket nem vág le).
  - Szigorú `pending_only` mód (`MARKET_` belépők tiltva, min `>= 2.50$` távolság XAUUSD-n).
  - `$20` Reserve Pool (`_redeploy_from_reserve_pool`), közeli klaszter védelem (`_is_in_near_cluster`), mikro-mozgás tiltás (`_meaningful_move >= 1.50$`).
  - Bróker-csend / mozdulatlanság fagyasztás (`_is_market_still`) + anti-stacking (`min_stack_gap = 1.50$`).
  - `[IMPULZUS KAPU]`: betölti a `/data/LGBM_copilot/state/optuna_sniper_params.json` paramétereket (`min_vel=0.269`, `min_score=0.354`, `instant_cooldown=57.7s`, `basket_tp=$2.38`, `max_pos=5`, `max_pend=5`), és csak az iránnyal megegyező árimpulzusnál enged belépőt (sweep zónán kívül).
  - **Automatikus Emberi Pending-Törlés RL Büntetés:** `_copilot_pending_tickets` követi a Copilot által kitett pendingeket; ha a felhasználó törli őket (nem bot-cancel, nem teljesülés), automatikusan `-2.50` RL büntetést és SL tanulást kap.
- **UI (`copilot_panel.py`, `trading_panel/control_panel.py`, `live_data.py`):**
  - `👁️ Csak Figyelés` gomb, `👍 Jutalmaz (+1)` / `👎 Büntet (-1)` pending-specifikus RL gombok (`state/rl_feedback.json`).
  - Top `BUY`/`SELL` `📌 BRACKET` / `⚡ INSTANT` váltó.
- **Szivárgásmentes Tesztpálya (`overnight_leakfree_exam.py`):**
  - `XAUUSD` `$20,000` tőke, `500 ms` RTT, `0%` jövőbelátás.
  - IS (`2026-12-01`, 40 Optuna trial): `BLIND +$6.28 (PF 4.61)`, `ASSISTED +$70.27 (WinR 59.3%, PF 1.18)`.
  - OOS (`2026-12-02`): `BLIND -$6.77`, `ASSISTED -$85.89 (WinR 58.3%, PF 0.60)`.

## 2. Ismert korlátok (miért kell következő architektúra)
- Jelenlegi irány-konfluencia ~50%-ban félrevezető oldalazó/csapkodó rezsimben; önállóan még nem elég stabil emberi felügyelet nélkül, és egy beragadt pozíciónál nincs magasabb szintű rezsim-vétója.
- Következő tervezett irány: **3 rétegű Aszinkron Event-Driven Pipeline** (`SMC JSON Feature Extractor` → `Helyi Qwen Meta-Kontroller Quadro P4000-en` → `MCTS Action-Mask + NN Gating`).
