# Scalper Trading Panel — Breeze Dark

KDE Plasma 6 Breeze Dark stílusú PyQt6 kereskedési panel a Scalper Copilot rendszerhez.

## Architektúra

```
trading_panel/
├── main.py              # Entry point — TradingPanelApp + system tray icon
├── breeze_theme.py      # Breeze Dark QSS + QPalette (KDE Plasma 6 kompatibilis)
├── control_panel.py     # Fő kontrol panel (V3 EA mirror)
├── positions_window.py  # Pozíció kezelő ablak (QTableWidget)
└── dummy_data.py        # Szimulált adatgenerátor (dummy mode, ZMQ/MT5 bridge váltja)
```

## Komponensek

### ControlPanel (`control_panel.py`)
- **Live Price Ticker** — 5 symbol real-time árfolyam (XAUUSD, BTCUSD, EURUSD, GBPUSD, USDJPY)
- **FIRE / CEASE** gombok — EA grid indítás/leállítás
- **BUY / SELL** gombok — piaci order dummy szimulációval
- **CLOSE LOSSES** — összes veszteséges pozíció azonnali zárása
- **POSITIONS** — positions window mutatása/elrejtése
- **EA GRID** — V3 EA grid paraméterek dialog (Lot/MultStart/MultStep/Layers/MinDist/VTP/VSL)
- **Mode/Entry** checkboxok — AUTO/MANUAL, LONG/SHORT
- **pyqtgraph SpinBox** — 7 grid paraméter (SI prefix, dec stepping, ▲▼ arrows)
- **Statistics** — Floating P/L, Realized P/L, Equity, Balance, Positions, Win Rate, Free Margin, Max DD
- **System tray icon** — KDE Plasma native (QSystemTrayIcon)
- **Close-to-tray** — ablak bezárása → tray-be minimalizálás
- **Keyboard shortcuts** — Ctrl+F/C/B/S/L/P/G/R, Esc

### PositionsWindow (`positions_window.py`)
- **QTableWidget** 11 oszloppal: Ticket | Symbol | Type | Vol | Entry | Current | P/L | SL | TP | Trail | Close
- **Inline SL/TP szerkesztés** — QDoubleSpinBox cellák per pozíció
- **Trailing stop checkbox** per sor
- **Close gomb** per sor (X)
- **CLOSE LOSSES** gomb a footer-ben
- **500ms timer** — valós idejű ár/P/L frissítés
- **Summary footer** — Total P/L, losing count

### BreezeTheme (`breeze_theme.py`)
- KDE Plasma 6 Breeze Dark színpaletta: `#232629` bg, `#3daee9` accent
- QPalette + QSS stylesheet (300+ sor)
- Támogatott widgetek: QPushButton, QSpinBox, QTableWidget, QCheckBox, QGroupBox, QScrollBar, QHeaderView, QLineEdit, QToolTip, QStatusBar

## Indítás

```bash
cd /data/LGBM_copilot/src/trading_panel
python3 main.py            # GUI indítása
python3 main.py --check    # Import + syntax ellenőrzés
```

## Keyboard Shortcuts

| Shortcut | Akció |
|----------|-------|
| Ctrl+F   | FIRE |
| Ctrl+C   | CEASE |
| Ctrl+B   | BUY |
| Ctrl+S   | SELL |
| Ctrl+L   | CLOSE LOSSES |
| Ctrl+P   | Toggle Positions window |
| Ctrl+G   | EA Grid dialog |
| Ctrl+R   | Refresh stats |
| Esc      | Help message |

## V3 EA Grid Paraméterek (PanelControl_v2_23.mqh mirror)

| Paraméter | SpinBox | Default | Leírás |
|-----------|---------|---------|--------|
| Lot Size  | dec, 0.01 | 0.01 | Kezdő lot méret |
| Mult Start| dec, 0.1  | 1.0  | Szorzó kezdőérték |
| Mult Step | dec, 0.1  | 1.5  | Szorzó lépés |
| Layers    | int, 1    | 5    | Grid rétegek száma |
| Min Dist  | int, 1    | 15   | Min távolság pontokban |
| VTP       | int, 1    | 50   | Virtual Take Profit pontokban |
| VSL       | int, 1    | 100  | Virtual Stop Loss pontokban |

## Technikai részletek

- **PyQt6** binding (pyqtgraph `PYQTGRAPH_QT_LIB=PyQt6`)
- **pyqtgraph SpinBox** — SI prefix notation, decimal stepping, delayed signals
- **OpenGL desktop backend** — NVIDIA GPU optimalizált (`QT_OPENGL=desktop`)
- **QSystemTrayIcon** — KDE Plasma natív tray integráció
- **QPainter app icon** — programmatikusan generált (nincs külső fájl függőség)
- **Timer-based updates** — 500ms tick (control panel stats + positions table)

## Következő lépések

1. **ZMQ bridge bekötés** — `dummy_data.py` cseréje `scalper_v6_online_bridge.py` ZMQ SUB-re (port 5557)
2. **Setter metódusok** — `PanelControl_v2_23.mqh` kiegészítése (SetLotSize, SetMultStart, stb.)
3. **TCP parancs küldés** — FIRE/CEASE/BUY/SELL → bridge TCP 5556
4. **Real-time pozíciók** — MT5 `positions_get()` → positions table
5. **Trailing stop implementáció** — MT5 `position_modify()` SL frissítés

## Függőségek

```
PyQt6 >= 6.5
pyqtgraph >= 0.13
pyzmq (később bridge bekötéshez)
```

## fájl lista

| Fájl | Sorok | Leírás |
|------|-------|--------|
| breeze_theme.py | ~300 | Breeze Dark QSS + QPalette |
| dummy_data.py | ~250 | DummyDataGenerator + Position/PanelStats/EAParams dataclass-ok |
| control_panel.py | ~340 | ControlPanel QMainWindow |
| positions_window.py | ~250 | PositionsWindow QMainWindow |
| main.py | ~200 | TradingPanelApp + tray icon + entry point |
