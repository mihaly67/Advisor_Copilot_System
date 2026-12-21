# Scalper V6 Monitoring Rendszer

Stabilitás monitor + HMM auto-restart watchdog a Scalper V6 online bridge rendszerhez.

## Komponensek

| Script | Funkció | Gyakoriság |
|---|---|---|
| `stability_monitor.sh` | Process/port/stale ellenőrzés, alertek | 60s |
| `hmm_watchdog.sh` | HMM panel auto-restart | 30s |
| `monitor_start.sh` | Mindkettőt elindítja | — |
| `monitor_stop.sh` | Mindkettőt leállítja | — |
| `monitor_status.sh` | Gyors státusz lekérdezés | — |

## Használat

### Indítás (a rendszer már fusson: Bridge + TV Chart + HMM + MT5)
```bash
INSTRUMENT=XAUUSD /data/LGBM_copilot/monitoring/monitor_start.sh
```

### Státusz lekérdezés
```bash
/data/LGBM_copilot/monitoring/monitor_status.sh
```

### Élő figyelés
```bash
tail -f /tmp/stability_monitor_XAUUSD.log      # minden mérés
cat /tmp/stability_monitor_XAUUSD_ALERT.log     # csak alertek
```

### Leállítás (csak a monitort, nem a rendszert!)
```bash
/data/LGBM_copilot/monitoring/monitor_stop.sh
```

## Mit ellenőriz a stabilitás monitor?

1. **Process check**: Bridge, TV Chart, HMM Panel, MT5, TV Chart Runner
2. **Port check**: 5556 (TCP EA→Bridge), 5557 (ZMQ PUB), 5558 (ZMQ REQ/REP)
3. **Bridge stale**: bridge log mtime >120s → BRIDGE_STALE
4. **TV chart stale**: TV chart watchdog log mtime >300s → TV_STALE
5. **TV chart watchdog alert**: Zygote crash, CALLBACK TIMEOUT → WATCHDOG_ALERT
6. **Restart count**: TV chart runner attempt számláló

## Alert típusok

| Alert | Jelentés | Súlyosság |
|---|---|---|
| `BRIDGE_DOWN` | Bridge process leállt | 🔴 kritikus |
| `TV_CHART_DOWN` | TV chart process leállt | 🔴 kritikus |
| `HMM_DOWN` | HMM panel leállt | 🟡 nem kritikus (watchdog restartolja) |
| `MT5_DOWN` | MT5 terminal leállt | 🔴 kritikus |
| `ZMQ_5557_DOWN` | ZMQ PUB port nem hallgatózik | 🔴 kritikus |
| `BRIDGE_STALE_Ns` | Bridge log N másodperce nem frissült | 🟡 figyelmeztetés |
| `TV_STALE_Ns` | TV chart watchdog log N másodperce nem friss | 🟡 figyelmeztetés |
| `WATCHDOG_ALERT` | TV chart belső watchdog riasztott | 🟡 figyelmeztetés |

## HMM Watchdog

A HMM vizualizációs panel (PyQt5) néha csendes segfault-okkal leáll.
A watchdog automatikusan újraindítja, **max 5x/óra** limit mellett
(végtelen restart loop ellen).

A HMM panel **NEM része a kereskedési láncnak** (Bridge→EA→TV Chart),
csak vizualizáció — ha leáll, a kereskedés zavartalanul folytatódik.

## Tesztelve

- **Dátum**: 2026-11-06
- **Időtartam**: 69 perc (20:43 → 21:52)
- **Instrument**: XAUUSD
- **Eredmény**:
  - Bridge: stabil (tick=25563, 257 FIRE/SET_ENTRY signal)
  - MT5: stabil (végig futott)
  - TV Chart: stabil (hamis TV_STALE alert javítva: standalone log → watchdog log)
  - HMM Panel: 2× crash, watchdog auto-restartolta sikeresen

## Log fájlok

| Fájl | Tartalom |
|---|---|
| `/tmp/stability_monitor_{INSTRUMENT}.log` | Minden mérés (60s-onként) |
| `/tmp/stability_monitor_{INSTRUMENT}_ALERT.log` | Csak alertek |
| `/tmp/stability_monitor_{INSTRUMENT}_stdout.log` | Monitor stdout (alertek duplikálva) |
| `/tmp/hmm_watchdog_{INSTRUMENT}.log` | HMM restart történet |
| `/tmp/hmm_restart_count_{INSTRUMENT}` | Restart timestamp-ek (óra limithez) |

## Fontos megjegyzések

- A monitor a **TV chart watchdog log** mtime-ját nézi (15s frissítés),
  NEM a standalone log-ot (az csak startup-nál ír sort → hamis stale alert)
- A Zygote crash detektálást a TV chart saját watchdog-ja végzi
  (`/tmp/tv_chart_watchdog_ALERT.log`), a stabilitás monitor csak ezt figyeli
- A `monitor_stop.sh` **csak a monitort** állítja le, nem a rendszert!
  A rendszer leállításához: `/data/LGBM_copilot/tv_hmm_start.sh stop`
