# Éjszakai DEMO Parancsnok Őrjárat Napló (2026-12-15 / 2026-12-16)

- **Konfiguráció:** `v4.4b + B1` (`nn_ob_use_in_decisions = False`, Nyers Deep-L2 Vétó ON, órás `slow_trend_dir` + `chop_hour_active`)
- **Számla szabály:** SZIGORÚAN CSAK DEMO (`smc_live_trader.py --symbol BTCUSD --strategy as_bait --mode sl`, `PID 2229664`)
- **Ütemezés:** Félóránként (`20,50 * * * *`, 10 kör ~`05:20 CET`-ig)

> [!NOTE]
> **Alappont megjegyzés (`22:55 → 00:22 CET` előtörténet):**
> A `22:55 CET` újraindítás és `00:13 CET` között a helyi `v4.4b` Parancsnok realizált `BalPL`-je `+\$44.82`-ig emelkedett.
> `00:15:58 CET`-kor `192 db BUY` (nem a helyi `max_pos=10` `v4.4b` Parancsnok által nyitott) pozíció zárása `-\$323.08`-cal `-\$278.26`-ra vitte le a számlát.
> `00:16–00:22 CET` között a helyi Parancsnok elkapta a tiszta eső trendet (`mh_eff_60m = 0.870`, `slow_trend_dir = -1`, `PURSUIT_EXPLOIT`) és `+\$11.94`-ot visszahozott (`-\$278.26 → -\$266.32`).
> Az alábbi táblázat a `00:22 CET` alapponttól méri a tiszta félórás teljesítményt.

| Időpont (CET) | Balance (\$) | Equity (\$) | BalPL (\$) | Delta alapponttól | Nyitott (B/S) + Pend | Lebegő (\$) | Rezsim (`eff60` / `slow_tr` / `chop`) | Ár (`ic_mid`) | Státusz / Megjegyzés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `00:22:38` | `3,157,774.59` | `3,157,773.45` | `-266.32` | `\$0.00` (alappont) | `5 (0B/5S) + 3P` | `-1.08` | `0.870 / -1 / False` (`PURSUIT_EXPLOIT`, `raid=-1`, `be=1`) | `44,373.66` | **ALAPPONT** — `PID 2229664` stabil, 0 hiba |
| `00:50:59` | `3,157,770.14` | `3,157,771.49` | `-270.77` | `-\$4.45` / Eq `-\$1.96` | `6 (0B/6S) + 3P` | `+1.39` | `0.861 / 0 / False` (`eff30=0.317`, `PURSUIT_EXPLOIT`, `be=2`) | `44,168.24` | OK (`9` nyitás, `19` zárás, `0` hiba; kontrollált vágások `-\$1.9..-\$2.2`) |
| `01:20:52` | `3,157,761.41` | `3,157,759.98` | `-279.50` | `-\$13.18` / Eq `-\$13.47` (előző félóra `-\$8.73` / `-\$11.51`) | `2 (1B/1S) + 0P` | `-1.43` | `0.090 / 0 / True` (`eff30=0.014`, `PURSUIT_EXPLOIT`, `raid=1`) | `44,244.38` | OK (`13` nyitás, `26` zárás, `0` hiba; forduló/csapkodó sávban `CHOP_HOUR` aktív) |
| `01:50:52` | `3,157,761.14` | `3,157,762.27` | `-279.77` | `-\$13.45` / Eq `-\$11.18` (előző félóra `-\$0.27` / `+\$2.29`) | `5 (0B/5S) + 5P` | `+1.13` | `0.251 / 0 / False` (`eff30=0.333`, `PURSUIT_EXPLOIT`, `be=2`) | `44,395.59` | OK (`16` nyitás, `22` zárás, `0` hiba; `+\$151` felpattanás Eq `+\$2.29`-cel átvészelve) |
| `02:20:53` | `3,157,755.14` | `3,157,754.55` | `-285.77` | `-\$19.45` / Eq `-\$18.90` (előző félóra `-\$6.00` / `-\$7.72`) | `2 (1B/1S) + 2P` | `-0.59` | `0.440 / +1 / False` (`eff30=0.633`, `PURSUIT_EXPLOIT`, `raid=1`) | `44,463.51` | OK (`9` nyitás, `19` zárás, `0` hiba; fordulóban régi SELL-ek vágva, átállt `slow_trend_dir=+1`-re) |
| `02:50:54` | `3,157,749.33` | `3,157,746.01` | `-291.58` | `-\$25.26` / Eq `-\$27.44` (előző félóra `-\$5.81` / `-\$8.54`) | `6 (1B/5S) + 3P` | `-3.30` | `0.422 / 0 / False` (`eff30=0.327`, `PURSUIT_EXPLOIT`) | `44,470.42` | **RIASZTÁS (-\$\$25+ küszöb átlépve):** `108` lezárt bot-trade `00:22` óta (`59.3% WR`, `+\$26.30` vs `-\$51.55`); a 64 nyerőből **60-at (`avg +\$0.41`) túl szűk `SL_SHIELD_BE` (`MOD_SL`) rázott ki**! Beavatkozás tervezése |

> [!IMPORTANT]
> **BEAVATKOZÁS (`02:53:34 CET`, kizárólag DEMO, újraindítás nélkül):**
> - **Ok:** `00:22 → 02:50 CET` között `108` lezárt trade `59.3%` találati aránnyal is `-\$25.25`-öt termelt (`R:R = 0.35`, `avg_win = +\$0.41` vs `avg_loss = -\$1.17`), mert a [copilot_config.json](file:///data/LGBM_copilot/state/copilot_config.json)-ban az **`auto_basket_close: false`** maradt bekapcsolva. Ez keményen tiltotta a `BTC LÉPCSŐS CSÚCSVÉDELEM` (`smc_live_trader.py:2115`) és a `HARVEST_CLOSE` (`btc_l4:1308`) profit-aratást (a 64 nyerőből 60-at a bróker BE-SL rázott ki átlag `+\$0.41`-en!), miközben a `HARD_COUNTER_CUT` aktív maradt.
> - **Javítás:** Mentés ([copilot_config.json.bak_20261216_0253](file:///data/LGBM_copilot/state/copilot_config.json.bak_20261216_0253)) után élesben átkapcsolva **`auto_basket_close: true`** (`config_seq = 1797386014639`). `PID 2229664` újratöltötte (`02:53:34`, 0 hiba), `duelist.auto_basket_close = True`.
> - **Beavatkozás utáni referenciapont (`02:53:38 CET`):** `Balance: \$3,157,745.21` | `Equity: \$3,157,744.09` (`BalPL: -\$295.70`, `3` nyitott pozíció, `net_pl: -\$1.16`).

| Időpont (CET) | Balance (\$) | Equity (\$) | BalPL (\$) | Delta `02:53` óta (és `00:22` óta) | Nyitott (B/S) + Pend | Lebegő (\$) | Rezsim (`eff60` / `slow_tr` / `chop`) | Ár (`ic_mid`) | Státusz / Megjegyzés |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `03:20:53` | `3,157,745.77` | `3,157,745.50` | `-295.14` | **`+\$0.56` / Eq `+\$1.41`** (`00:22` óta `-\$28.82` / `-\$27.95`) | `2 (2B/0S) + 4P` | `-0.29` | `0.021 / 0 / False` (`eff30=0.500`, `CANNAE_FLANK`, `cmd=+1`) | `44,610.92` | **PLUSZOS FÉLÓRA** — első éles `T0_WAVE` aratás (`+\$1.72`, csúcs `+\$2.67`), `0` hiba |
| `03:50:52` | `3,157,744.00` | `3,157,742.71` | `-296.91` | `-\$1.21` / Eq `-\$1.38` (előző félóra `-\$1.77` / `-\$2.79`; `00:22` óta `-\$30.59`) | `2 (2B/0S) + 2P` | `-1.36` | `0.659 / 0 / False` (`eff30=0.296`, `AZINCOURT_HOLD`) | `44,823.18` | OK (`20` nyitás, `33` zárás, `0` hiba; `2` csúcsvédelem-aratás `T0_WAVE +\$1.24`, `T1_3+ +\$2.15`) |
| `04:20:57` | `3,157,739.11` | `3,157,738.31` | `-301.80` | `-\$6.10` / Eq `-\$5.78` (előző félóra `-\$4.89` / `-\$4.40`; `00:22` óta `-\$35.48`) | `3 (1B/2S) + 4P` | `-0.79` | `0.130 / 0 / False` (`eff30=0.359`, `CANNAE_FLANK`, `cmd=-1`, `be=1`) | `44,708.46` | OK (`18` nyitás, `19` zárás, `0` hiba; `T0_WAVE` aratás `+\$1.44`, csapkodó forduló) |
| `04:50:55` | `3,157,738.74` | `3,157,738.14` | `-302.17` | `-\$6.47` / Eq `-\$5.95` (előző félóra `-\$0.37` / `-\$0.17`; `00:22` óta `-\$35.85`) | `4 (4B/0S) + 6P` (`pilot_n=2`) | `-0.60` | `0.154 / 0 / True` (`eff30=0.085`, `CANNAE_FLANK`, `raid=+1`) | `44,755.25` | OK (`15` nyitás, `17` zárás, `0` hiba; `T1_3+` aratás `+\$2.70`, `chop_hour` nullszaldó közelében) |
| `05:17:04` | `3,157,744.77` | `3,157,744.56` | `-296.14` | **`-\$0.44` / Eq `+\$0.47`** (`04:50` óta `+\$6.03` / `+\$6.42`; `00:22` óta `-\$29.82`) | `1` bot poz. | `-0.21` | `05:00→05:17` erős `+\$5.95` (`T1_3+ +\$1.91`) | — | **FUTÁS VÉGE (`05:17:04 CET`)** — reggel 5 után leállt |

---

## Teljes Éjszakai Értékelés (`22:55 → 05:17:04 CET`)

1. **`02:53`-as Beavatkozás Előtt (`00:22 → 02:53:34 CET`, `auto_basket_close = False`):**
   - `115` lezárt trade | `WR = 58.3%` | Nyerők: `+\$28.18` (átlag `+\$0.42`) vs Veszteségek: `-\$57.55` (átlag `-\$1.20`) → **`R:R = 0.35`** | **Nettó: `-\$29.37` (`~-\$11.6/óra`)**.
   - **Ok:** a `copilot_config.json`-ban kikapcsolva maradt `auto_basket_close` tiltotta a kosár-/csúcsvédelmi aratást (`0 db`), így a bróker `MOD_SL` sorban kisöpörte a nyerőket mikronyerővel.
2. **`02:53`-as Beavatkozás Után (`02:53:34 → 05:17:04 CET`, `auto_basket_close = True`):**
   - `107` lezárt trade | **`WR = 63.6%`** (`68` nyerő / `39` vesztes) | Nyerők: `+\$27.73` (átlag `+\$0.41`) vs Veszteségek: `-\$27.64` (átlag `-\$0.71`) → **`R:R = 0.58`** | **Zárt nettó: `+\$0.09`** (valós `Equity`: `\$3,157,744.09 → \$3,157,744.56`, **`+\$0.47`**; `Balance`: `-\$0.44`).
   - **8 db `BTC LÉPCSŐS CSÚCSVÉDELEM` aratás**, az utolsó `05:00 → 05:17` szakaszban `13` trade `69.2% WR`-rel, `R:R = 2.06`-tal **`+\$5.95`** profitot hozott.
3. **Következő Fejlesztési Tanulság (valóság vs számítás):**
   - Még a javítás után is a `68` nyerőből **55-öt (`80.9%`-ot)** a túl korai/szűk `MOD_SL` (`is_offensive_leg` `SL_SHIELD_BE` `0.44*ATR` lélegzőtérrel `\$5–\$6` spread mellett) zárt le átlag `+\$0.41`-en — ennek kiszélesítése (`1.0–1.5 ATR` Blind OOS teszten) tudja érdemben megemelni az átlagos nyerőt.
