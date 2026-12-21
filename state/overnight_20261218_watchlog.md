# Éjszakai DEMO Parancsnok Őrjárat Napló (2026-12-18, `v4.5a + v5 C1 + B1`)

- **Konfiguráció:** `v4.5a` + **`v5 C1` (Pure Counterfactual Big-Corpus 62-dim Dual-Head Parancsnok: `11,798` bázis + `34,538` SIGINT minta)** + `B1` (`nn_ob_use_in_decisions = False`, Nyers Deep-L2 Vétó ON), `auto_basket_close = True`, `max_pos = 15`, `max_pend = 15`
- **Helyi DEMO számla:** `53141920` (`ICMarketsEU-Demo`, `smc_live_trader.py` `PID 510055`, `btc_nsa_sigint` `PID 347242`)
- **VPS Adatgyűjtő (`misi@5.189.163.88`):** `terminal64.exe` (`4d 02h`), `scalper_v6_online_bridge.py` (`3d 00h`), `btc_nsa_sigint_orderbook_fa_lgbm_mcts.py` (`3d 00h`) → `418 MB` / **`492,417` sor** (`btc_nsa_sigint_leadlag_fa_lgbm_mcts.jsonl`, élő `00:23 CET`, `3` tőzsde, `ic_mid=45308.22`, `ic_spread=6.0`)
- **Ütemezés:** Félóránként (`25,55 0-5 * * *`, 10 kör ~`05:25 CET`-ig)
- **Induló állapot (`00:24 CET`):** `Balance = Equity = \$3,157,929.28` (`0` nyitott pozíció, `bal_guard=False`, `ACTIVE=True`)

| Időpont (CET) | Balance (\$) | Equity (\$) | Delta indítás óta (előző félóra) | Nyitott (B/S) + Pend | Lebegő (\$) | Rezsim (`eff60` / `eff30` / `slow_tr` / `chop`) | Ár (`ic_mid`) | Státusz / Megjegyzés |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `00:24:12` | `3,157,929.28` | `3,157,929.28` | `\$0.00` (alappont) | `0 (0B/0S) + 0P` | `0.00` | `0.613 / 0.929 / -1 / False` (`AZINCOURT_HOLD`) | `45,294.35` | **ALAPPONT** — `PID 510055` (`v5 C1` aktív), `ACTIVE=True`; ⚠️ **`20261218.log` `00:15:35` számlaváltás után az MT5 `Algo Trading` gomb kikapcsolva maradt (`00:24:01`/`11` küldött `MARKET_SELL`/`SELL_LIMIT` nem teljesült)!** |
| `00:25:27` | `3,157,929.28` | `3,157,929.28` | `\$0.00` (`\$0.00`) | `0 (0B/0S) + 0P` | `0.00` | `0.628 / 0.939 / -1 / False` (`BLITZ_SPEARHEAD`) | `45,280.42` | **OK (`0` hiba), VÁRAKOZÁS** — `PID 510055` (`11` jel `MARKET_SELL`/`SELL_LIMIT` elküldve), de MT5 `Algo Trading` még OFF (`20261218.log` sor 72-nél áll) |
| `00:55:30` | `3,157,971.50` | `3,157,969.99` | **`+\$42.22` / Eq `+\$40.71`** | `2 (1B/1S) + 0P` | `-1.51` | `0.767 / 0.573 / -1 / False` (`AZINCOURT_HOLD`) | `44,721.71` | **ERŐS PLUSZ (`-\$559` esés meglovagolva)** — `309` deal, **`9` aratás** (`T3_18+ +\$15.29`, `T2_8+ +\$5.79 / +\$4.20`), `EqDD \$10.00`, `0` hiba, `0` SL reset |
| `01:25:32` | `3,157,972.97` | `3,157,972.90` | `+\$43.69` (`+\$1.47`) / Eq `+\$43.62` (`+\$2.91`) | `1 (0B/1S) + 0P` | `-0.07` | `0.083 / 0.492 / 0 / False` (`BLITZ_SPEARHEAD`) | `45,097.34` | **OK** (`58` deal, `132W/51L = 72.1% WR`, `2` aratás `T1_AMBUSH +\$1.73`, `T1_3+ +\$1.79`, `EqDD \$7.09`, `0` hiba, `0` SL reset) |
| `01:55:29` | `3,158,017.14` | `3,158,015.97` | **`+\$87.86` (`+\$44.17`) / Eq `+\$86.69` (`+\$43.07`)** | `25 (0B/25S) + 12P` | `+0.07` | `0.556 / 0.194 / 0 / False` (`BLITZ_SPEARHEAD`) | `45,129.55` | **KIVÁLÓ FÉLÓRA** — `1,004` deal, `498W/168L (74.8% WR)`, `8` aratás (`T3_18+ +\$14.90`, négy `T2_8+ +\$5.3..+\$7.5`), `EqDD \$19.01`, `0` hiba, `0` SL reset |
| `02:25:28` | `3,158,015.69` | `3,158,015.40` | `+\$86.41` (`-\$1.45`) / Eq `+\$86.12` (`-\$0.57`) | `2 (2B/0S) + 2P` | `-0.29` | `0.252 / 0.644 / +1 / False` (`BLITZ_SPEARHEAD`) | `45,318.79` | **STABIL** (`109` deal, `543W/183L = 74.8% WR`, `1` aratás `T2_8+ +\$5.09`, `EqDD \$19.58`, `0` hiba, `0` SL reset) |
| `02:55:28` | `3,158,008.88` | `3,158,010.05` | `+\$79.60` (`-\$6.81`) / Eq `+\$80.77` (`-\$5.35`) | `3 (0B/3S) + 5P` | `+1.17` | `0.174 / 0.424 / 0 / False` (`BLITZ_SPEARHEAD`) | `45,196.43` | **OK** (`39` deal, `551W/193L = 74.1% WR`, `0` aratás lapos `eff60=0.174` sávban, `EqDD \$24.93`, `0` hiba, `0` SL reset) |
| `03:25:28` | `3,158,026.11` | `3,158,025.53` | **`+\$96.83` (`+\$17.23`) / Eq `+\$96.25` (`+\$15.48`)** | `1 (0B/1S) + 5P` | `-0.59` | `0.706 / 0.740 / -1 / False` (`BLITZ_SPEARHEAD`) | `44,554.40` | **ERŐS PLUSZ (`-\$642` esés meglovagolva)** — `60` deal, `577W/197L (74.5% WR)`, **`7` aratás** (`T2_8+ +\$6.68`, `T1_3+ +\$1.70/+\$1.22`), `EqDD \$9.45`, `0` hiba, `0` SL reset |
| `03:55:28` | `3,158,032.13` | `3,158,031.82` | **`+\$102.85` (`+\$6.02`) / Eq `+\$102.54` (`+\$6.29`)** | `3 (1B/2S) + 1P` | `-0.31` | `0.785 / 0.529 / -1 / False` (`BLITZ_SPEARHEAD`) | `44,409.66` | **ÁTLÉPTE A +\$100-AT** (`24` deal, `585W/200L = 74.5% WR`, `3` aratás `T2_8+ +\$8.28 / +\$6.24`, `T1_3+ +\$2.16`, `EqDD \$4.36`, `0` hiba, `0` SL reset) |
| `04:25:28` | `3,158,035.07` | `3,158,035.34` | **`+\$105.79` (`+\$2.94`) / Eq `+\$106.06` (`+\$3.52`)** | `2 (0B/2S) + 1P` | `+0.27` | `0.575 / 0.099 / 0 / False` (`BLITZ_SPEARHEAD`) | `44,396.47` | **ÚJ CSÚCS (`EqDD \$0.84`)** — `35` deal, `598W/205L (74.5% WR)`, `3` aratás (`T1_3+ +\$3.83`, `T0_WAVE +\$1.58 / +\$0.74`), `0` hiba, `0` SL reset |
| `04:55:30` | `3,158,033.01` | `3,158,032.54` | `+\$103.73` (`-\$2.06`) / Eq `+\$103.26` (`-\$2.80`) | `5 (5B/0S) + 2P` | `-0.42` | `0.575 / 0.615 / +1 / False` (`CANNAE_FLANK`) | `44,682.80` | **ŐRJÁRAT VÉGE (10/10)** — `29` deal, `605W/210L (74.2% WR)`, `2` `T0_WAVE` aratás (`+\$0.15 / +\$0.52`), `EqDD \$3.64`, `0` hiba, `0` SL reset |

---

## Teljes Éjszakai Összegzés (`2026-12-18 00:25 → 04:55 CET`, `v5 C1 + B1`, DEMO `53141920`)

- **Realizált `Balance` növekedés:** `\$3,157,929.28 → \$3,158,033.01` (**`+\$103.73`**)
- **Tőke (`Equity`):** `\$3,157,929.28 → \$3,158,032.54` (**`+\$103.26`**; csúcs `\$3,158,035.34`)
- **MT5 végrehajtás:** `1,681` teljesült deal (`605` nyerő / `210` vesztes, **`74.2% WR`**)
- **Védelem & aratás:** **`35` db `BTC LÉPCSŐS CSÚCSVÉDELEM` aratás**, **`0` db `KOSÁR SL RESET`**, **`0` Python hiba**
- **TV Chart (`tv_chart_standalone.py`):** javítás után **`9.3–16.6%` CPU** mellett akadásmentesen végigfutott.
