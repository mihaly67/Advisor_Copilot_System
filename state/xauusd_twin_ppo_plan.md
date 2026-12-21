# XAUUSD Broker Algo Twin & Copilot Előkészítés — 2026-12-06

## 1. Módszertan és Terv
1. **Bróker Algo Kalibráció (`src/calibrate_xauusd_algo.py`)**:
   - Valós `Merkava_XAUUSD_v1.10_*.csv` felvételekből (`1,304,695` tick) kimérve a középárfolyamtól való átlagos/p90/p95/max eltérési csatornák, spread-eloszlás, snapback arány és mikro/közép/makró swingek.
   - Kimenet: `state/broker_algo_profile_XAUUSD.json`.
2. **XAUUSD Multi-Scale + Bróker Algo Hasonmás Szimulátor (`src/xauusd_twin_sim.py`)**:
   - `100.0 * lot * dP` kontraktus-szorzó (`0.01` lot × `$1.00` elmozdulás = `$1.00`).
   - 4-állapotú makró rezsim (`Range`, `TrendUp`, `TrendDown`, `VolShock`) + középszintű (`~2.8p`) hullámok + korlátos bróker mikro-csatorna + `+$5–$10` / `10–15p` jitter profit-szünet.
3. **XAUUSD Gym PPO Betanítás (`src/train_xauusd_twin_ppo.py`)**:
   - Drop-in kompatibilis az `smc_live_trader.py`-vel (`19`-dim `Box(-5, 5)`, `Discrete(6)`).
   - Paraméterezése pontosan megegyezik a BTC Twin-nel (`max_pos=12`, `pos_pen=0.05` `>6` pozíciótól, `dd_pen=0.02`, `ent_coef=0.02`, `180,000` lépés — nincs extra puhítás/lágyítás).
   - Kimenet: `models/xauusd_asbait_gym_ppo.zip` és `models/xauusd_asbait_gym_ppo_twin.zip`.
4. **Következő élő lépés (hétfői XAUUSD piacnyitás után)**:
   - Indítás demón (`--symbol XAUUSD --strategy as_bait --mode sl`), `0.02–0.03` lot, `MaxPos <= 8–12`, korai `wrong_dir_cut = $0.45` (`0.01`-re), `+$5–$10` / `10–15p` jitter szünettel.
   - Későbbi továbbfejlesztés: valódi `XAUUSD_hmm_v1.pkl` + `SMC` + `TRA-TCN` jelek bekötése közvetlenül a tréning-környezetbe.

---

## 2. Kalibrált XAUUSD Statisztikák (`1,304,695` tick)
- **Spread**: `p50 = $0.08`, átlag `$0.086`, `p90–p95 = $0.12`, `p99 = $0.15`, max `$3.75` (`no_pos: $0.0826`, `with_pos: $0.0884`).
- **Középárfolyamtól való eltérés (`channel_dev_usd`)**:
  - **Mikro (`10s`)**: átlag `$0.46`, `p90 = $1.06`, `p95 = $1.39`, `p99 = $2.15`, max `$7.52`.
  - **Közép (`60s`)**: átlag `$1.15`, `p90 = $2.59`, `p95 = $3.29`, `p99 = $4.87`, max `$13.49`.
  - **Makró (`5m / 15m`)**: átlag `$2.51 / $3.95`, `p95 = $7.22 / $10.79`, max `$17.48 / $26.84`.
- **Visszapattanás (`p90 = $2.59`)**: `49.62%` (trendkövetőbb, mint a BTCUSD).
- **Swingek (medián)**: Mikro `$1.88` (`20.1s`), Közép `$6.21` (`171s`), Makró `$16.73` (`21.2p`).

---

## 3. Monte Carlo & OOS Eredmények (`$20,000` számla)
### 5 × 24h Twin Monte Carlo (`xauusd_twin_sim.py`, `Cut=$0.45`)
| Lot | MaxPos | Átlag 24h PL | Legrosszabb 24h PL | Max EqDD | Átlag Szünet/nap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0.01` | `12` | `+$472.55` | `+$439.03` | `$38.26` | `49.0` |
| `0.02` | `12` | `+$745.76` | `+$655.58` | `$76.51` | `61.6` |
| `0.03` | `12` | `+$995.43` | `+$928.53` | `$114.77` | `67.2` |
| `0.03` | `8` | `+$1,012.89` | `+$933.57` | `$114.48` | `68.8` |
| `0.05` | `8` | `+$1,466.40` | `+$1,301.92` | `$190.80` | `75.0` |

### `xauusd_asbait_gym_ppo.zip` / `xauusd_asbait_gym_ppo_twin.zip` OOS (5 × 2 órás Twin epizód, `0.03` lot, BTC Twin-azonos tanítás)
- **Átlag 2h PL**: **`+$167.64`** (`Min: -$63.39`)
- **Max EqDD**: **`$256.76`** | **Átlag kosár**: `28.2`
- **Választott karok**:
  - `BAIT_TREND_2.50`: `4,439`x (37.0%)
  - `DEEP_SHIELD_0.90`: `4,251`x (35.4%)
  - `DEEP_SHIELD_1.50`: `2,265`x (18.9%)
  - `BAIT_AND_TRAP`: `822`x (6.9%)
  - `TIGHT_PRESSURE`: `179`x (1.5%)
  - `BUNKER_PAUSE`: `39`x (0.3%)
