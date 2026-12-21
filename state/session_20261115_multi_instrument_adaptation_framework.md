# 🌐 Univerzális Multi-Instrumentum Adaptációs Rendszer & Architektúra Kézikönyv
**Dátum:** 2026-11-15 03:55 CET  
**Projekt:** Scalper Copilot (BTCUSD, XAUUSD, SP500, Major Forex)  
**Hardver:** HP Z440 Workstation (Xeon E5-2673 v3, 32GB RAM, Nvidia Quadro P4000 8GB GPU)  
**Infrastruktúra:** Wine MT5 (Stealth Isolation) ➔ Python Bridge ➔ ZMQ ➔ HMM / TRA-TCN / TV / Panels  

---

## 1. A Lopakodó (Stealth) Kétoldali Rendszerarchitektúra

A rendszer alapvető elve a **teljes bróker-izoláció**:
```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             BRÓKER OLDAL (MT5 / Wine)                            │
│  • MT5 terminal64.exe tálcára minimalizálva, grafikus terhelés nélkül fut         │
│  • A charton NULLA indikátor, nulla trendvonal, nulla gyanús grafikus elem        │
│  • A bróker felé kizárólag szabványos OrderSend (piaci vagy pending OCO) és      │
│    PositionClose parancsok mennek — a bróker semmit sem lát a döntési logikából! │
│  • Merkava_Behavioral_Profiler_v3.0_Online EA:                                   │
│    - TCP 127.0.0.1:5556 kliens kapcsolat (Winsock non-blocking)                 │
│    - M1 Tick stream küldése a Python rétegnek                                    │
│    - Bejövő parancsok fogadása és végrehajtása (s_cmd_recv_buffer \n-re bontva)  │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ TCP 5556 (Belső loopback, titkosítatlan)
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                         PYTHON KÜLSŐ ANALITIKAI ÉS DÖNTÉSI RÉTEG                 │
│  • scalper_v6_online_bridge.py (TCP 5556 ➔ ZMQ PUB 5557 / PULL 5558)            │
│  • tv_chart_standalone.py (Különálló TradingView widget, zéró MT5 terhelés)      │
│  • hmm_viz_panel.py (PyQt5 valós idejű HMM rezsim állapot és valószínűség)      │
│  • trading_panel/main.py (Független panel, FIRE, FIREGRID, CEASE, MODIFY gombok)│
│  • indicator_panel.py (Momentum Pulse + Flow ZMQ SUB 5557)                       │
│  • advisor_window.py / MultiTimeframeTRATCN (GPU inferencia 1m, 2m, 3m, 5m, 10m)│
│  • scalper_watchdog.py (Hibanapló, 2.5s auto-recovery, tick freeze figyelés)    │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. A Matematikai Mag: HMM-Vezérelt TRA Router & Tight Causal TCN

A neurális rendszer szigorúan elválasztja a **makro piaci rezsimet** a **mikro impulzusoktól**:

### A) Rabiner Kauzális Forward HMM (15-d Rezsim Vektor)
- **Bemenet:** 6 robusztus statisztikai jellemző:
  1. `ret_1`: 1-báros százalékos hozam
  2. `atr_pct`: Normalizált True Range az árhoz képest
  3. `rv_10`: 10-báros realizált volatilitás
  4. `rsi_14`: Relatív Erősség Index
  5. `mom_persist_15`: 15-báros momentum perzisztencia
  6. `poc_dist`: Távolság a Volume Profile Point of Control-tól
- **Feldolgozás:** 6 rejtett állapotú GaussianHMM kizárólag a múltbeli gyertyákon (Forward log-alpha algoritmus alulcsordulás-mentes skálázással). Nincs lookahead (anti-cheating `shift(1)`).
- **Kimenet:** 15-dimenziós reprezentációs vektor:
  - 6-d állapoti valószínűségi eloszlás ($\alpha_t$)
  - 6-d stacionárius átmeneti momentum
  - 1-d Shannon Entrópia: $H = -\sum p_i \log p_i$ (Piac bizonytalansági index)
  - 1-d Bayes Meglepetés: $D_{KL}(P_{\text{posterior}} \parallel P_{\text{prior}})$
  - 1-d Log-Likelihood anomália mutató: $\log P(X_t \mid \lambda)$

### B) Szűk Kauzális TCN (Tight Causal TCN, RF=15)
- **Architektúra:** $K=3$ kernel méret, $d \in \{1, 2, 4\}$ dilatációs faktorok, 1 konvolúció szintenként.
- **Receptív Mező:** $RF = 1 + (K - 1) \sum d_i = 1 + 2 \times (1 + 2 + 4) = 15$ gyertya.
- **Előnye:** Zéró fáziskésés az 1m–10m skalpolási ablakban. A `Chomp1d` réteg garantálja a 100%-os kauzalitást (jövőbeli adat nem szivároghat be).
- **Bemenet:** 18 RAG indikátor (Order Flow Delta, Garman-Klass vol, Laguerre RSI, Variance Ratio, FVG, stb.).
- **Kimenet:** 128-dimenziós látens reprezentáció ($h_{\text{tcn}}$).

### C) HMM-Gated Early Fusion & Sinkhorn Optimal Transport MoE Router
- **Fúzió:**
  $$g = \sigma(W_g \cdot h_{\text{hmm}})$$
  $$h_{\text{fused}} = \left[ (h_{\text{tcn}} \odot g) \;\|\; h_{\text{hmm}} \right] \in \mathbb{R}^{143}$$
- **4 Specializált Szakértői Fej (Mixture-of-Experts):**
  - **Fej 0: Fast Trend** (Impulzus kitörés, erős momentum)
  - **Fej 1: Mean-Reverting** (Sávos oldalazás, visszahúzódás támaszhoz/ellenálláshoz)
  - **Fej 2: Liquidity Sweep** (Intézményi likviditási söprés, stop vadászat)
  - **Fej 3: High-Vol Shock** (Hirtelen hír, volatilitás tágulási rántás)
- **Sinkhorn OT Router:**
  - Log-domain Sinkhorn-Knopp algoritmus ($\varepsilon=0.05$, 3 iteráció).
  - Hőmérséklet-hűtés ($\tau: 1.0 \to 0.5$ a tanítás alatt).
  - Megakadályozza a router kollapszust; éles, szeparált fej-kiválasztást biztosít.

---

## 3. Univerzális Kalibrációs Mátrix: Instrumentum-Specifikus Jellemzők

| Paraméter / Jellemző | BTCUSD (Kripto) | XAUUSD (Arany) | SP500 / US500 (Index) | Major Forex (EURUSD / GBPUSD) |
|---|---|---|---|---|
| **Kereskedési Idő / Szeánsz** | 24/7 folyamatos | 23/5 Forex órák (London/NY csúcs) | US Cash Szeánsz: 09:30–16:00 EST | London (08–16 UTC), NY (13–21 UTC) |
| **Pontérték (0.01 lot esetén)** | 1.00 pont = **$0.01** | 1.00 pont = **$1.00** | 1.00 pont = **$0.10 vagy $0.50** | 1 pip (10 pt) = **$0.10** |
| **Tizedesjegyek (_Digits)** | 2 | 2 (vagy 3) | 2 (vagy 1) | 5 |
| **Tipikus Spread** | 500–1200 pt ($5–$12) | 10–25 pt ($0.10–$0.25) | 30–60 pt ($0.30–$0.60) | 1–8 pt (0.1–0.8 pip) |
| **L0 Vétó: Max megengedett spread** | 15.0 pt ($15.00) | **0.60 pt ($0.60)** | **1.20 pt ($1.20)** | **1.8 pip (18 pt)** |
| **Pending Bracket távolság** | 200–600 pt ($2.00–$6.00) | 30–80 pt ($0.30–$0.80) | 30–60 pt ($0.30–$0.60) | 15–30 pt (1.5–3.0 pip) |
| **Kauzális Zigzag Küszöb** | 0.0030 (0.30%) | **0.0015 (0.15%)** | **0.0010 (0.10%)** | **0.0008 (0.08%)** |
| **HMM Anomália LL Küszöb** | -282.0 | **-448.20** | **-320.00** | **-510.00** |
| **Hírvédelmi Blackout (L0)** | Kripto hírek (CPI mérsékelt) | CPI, NFP, Fed (15m tiltás) | CPI, FOMC, ISM, Nyitás ±15m | NFP, CPI, ECB/BoE (15m tiltás) |
| **Volatilitási Rezsim Tipológia** | Súlyos lefelé mutató farok (Skew) | Söprés-visszahúzódás orientált | Nyitási rés + trendirányú kitörés | Sávos oldalazás, ázsiai kitörés |

---

## 4. Lépésről-Lépésre Adaptációs Útmutató Bármely Új Piacra

Ha egy új instrumentumot (pl. `SP500` vagy `EURUSD`) akarsz bevonni a rendszerbe, az alábbi protokoll futtatandó le:

### 1. Lépés: Adatbázis & Idősíkok Előkészítése
1. Töltsd le az MT5-ből a tick vagy 1 perces történetet legalább 2 évre visszamenőleg.
2. Generálj 1m, 2m, 3m, 5m, 10m gyertyákat:
   - `bars_1m_full_<SYMBOL>.csv`
   - `bars_2m_full_<SYMBOL>.csv`
   - `bars_3m_full_<SYMBOL>.csv`
   - `bars_5m_full_<SYMBOL>.csv`
   - `bars_10m_full_<SYMBOL>.csv`
3. Készíts szigorúan elzárt Out-Of-Sample (OOS) fájlokat az utolsó 1 hónap adataiból (`bars_<tf>_kulon_vizsga_<SYMBOL>.csv`).

### 2. Lépés: Rabiner HMM Betanítása
Futtasd le a 6 állapotú GaussianHMM tanítást a 6 statisztikai feature-re:
```bash
python3 /data/LGBM_copilot/src/train_rabiner_hmm.py --symbol <SYMBOL> --n_states 6
```
Ez elmenti a `/data/LGBM_copilot/models/hmm/<SYMBOL>_hmm_v1.pkl` modellt és kiszámítja a log-likelihood anomália küszöböt.

### 3. Lépés: MTF TRA-TCN Tanítás GPU-n (Nvidia Quadro P4000)
Futtasd le a HMM-vezérelt Sinkhorn TRA-TCN tanítást mind az 5 idősíkra:
```bash
python3 /data/LGBM_copilot/src/train_hmm_guided_tra_mtf.py --symbol <SYMBOL> --epochs 6 --batch_size 256
```
- A modell aszimmetrikus Triple Barrier címkézést használ ($PT = 1.5\times ATR, SL = 1.0\times ATR$, max 5-6 gyertya).
- Létrejönnek a súlyfájlok:
  - `tra_tcn_rag_{1m,2m,3m,5m,10m}_<SYMBOL>.pt`
  - `tra_tcn_scaler_rag_{1m,2m,3m,5m,10m}_<SYMBOL>.pkl`

### 4. Lépés: Szigorú OOS Auditálás
A szkript leellenőrzi az érintetlen OOS adaton a modell valódi teljesítményét:
- Profit Factor $\ge 1.40\times$
- Winrate $\ge 48\%$
- Pozitív nettó ATR hozam
- Zéró adatszivárgás verifikálva.

### 5. Lépés: Konfiguráció és Indítás
1. Bővítsd az `AdvisorConfig` osztályt (`/data/LGBM_copilot/src/advisor/config.py`):
   ```python
   elif self.symbol.upper() == "SP500":
       self.hmm_model_path = Path("/data/LGBM_copilot/models/hmm/SP500_hmm_v1.pkl")
       self.hmm_ll_threshold = -320.0
       self.max_spread_pts = 1.20
       self.zigzag_threshold_pct = 0.0010
   ```
2. Indítsd el a teljes rendszert a kívánt szimbólummal:
   ```bash
   INSTRUMENT=<SYMBOL> /data/LGBM_copilot/tv_hmm_start.sh restart
   ```
3. A Watchdog és a komponensek automatikusan alkalmazkodnak az új szimbólumhoz.
