# Scalper Rendszer — Módosított Teljes Architektúra és Holnapi Tesztelési Terv
**Dátum:** 2026. november 18.  
**Cél:** A 2026.11.18-i session során elvégzett összes architekturális módosítás, adatfolyam-szabály és a holnapi éles piaci tesztelés forgatókönyvének egységes rögzítése.

---

## 1. Rendszerarchitektúra és Adatfolyam Áttekintés

```
             ┌─────────────────────────────────────────────────────────┐
             │       MetaTrader 5 Terminál (IC Markets EU)             │
             │   - MQL5 Socket Server: InpDomBridgePort = 5556         │
             │   - US500 / XAUUSD / BTCUSD élő tick- és számla-folyam  │
             └────────────────────────────┬────────────────────────────┘
                                          │ TCP Socket 5556
                                          ▼
             ┌─────────────────────────────────────────────────────────┐
             │      scalper_v6_online_bridge.py (Központi Híd)         │
             │   - DollarBarAggregator ($0.5M mikro-bárok)             │
             │   - M1BarAggregator (100% MT5 szinkron M1 gyertyák)     │
             │   - Rabiner Causal HMM Anomália & Rezsim Motor          │
             │   - ZMQ PUB 5557 ("HUD {...}" JSON adatszórás)          │
             │   - ZMQ PULL 5558 (Megbízás-végrehajtó csatorna)        │
             └─────────────┬─────────────────────────────┬─────────────┘
                           │                             │
               ZMQ 5557    │                             │    ZMQ 5557
         ┌─────────────────┴─────────────┐         ┌─────┴─────────────────┐
         ▼                               ▼         ▼                       ▼
┌─────────────────────────┐ ┌─────────────────────────┐ ┌─────────────────────────┐
│   Scalper Advisor       │ │   HMM Rich Viz Panel    │ │    Trading Panel        │
│   (advisor_window.py)   │ │   (hmm_viz_panel.py)    │ │ (trading_panel/main.py) │
│ - Bal: HMM Rezsim, Din. │ │ - Tab 1: Posterior&dq/dt│ │ - Valós idejű gombok    │
│ - Jobb: 4-Head TRA-TCN  │ │ - Tab 2: Folyamat idősáv│ │ - Pozíció és Fedezet őr │
│ - Alsó: Döntési Fúzió   │ │ - Tab 3: Entrópia/KL/S  │ │ - Auto-bracket & grid   │
│ - Vétó réteg & Kelly    │ │ - Tab 4: Sankey & Gauss │ └─────────────────────────┘
└─────────────────────────┘ │ - Tab 5: ⚙️ Paraméterek │
                            └─────────────────────────┘
```

---

## 2. HMM Rich Viz Panel — Módosított Architektúra

### A. Szerkezeti és Megjelenítési Változások (`hmm_viz_widgets.py`)
1. **⚙️ Paraméterek & Küszöbök fül előrehozása (`idx=0`):**
   * Korábban az 5. rejtett al-fül volt, így Tab 5 megnyitásakor a felhasználó csak görbét látott.
   * Most a legelső fülön azonnal, görgetés nélkül megjelenik a 6 analitikai szekció:
     * **① Anomália Score Képlet:** `score = w_LL·LL + w_Trans·Trans + w_Osc·Osc` (0.40 / 0.35 / 0.25 súlyozással).
     * **② Küszöbértékek:** `WARN = 0.256 | CRIT = 0.550 | Komponens = 0.154 | Csapda = 0.300` vizuális ASCII progress barral.
     * **③ Kalibráció (p_change adaptáció):** Instrumentum-profil mátrix ($p_{\text{change}}=0.090 \rightarrow \text{nagyon stabil}$).
     * **④ KL / S / H Küszöbök:** $KL_{\text{warn}}=1.78, KL_{\text{crit}}=2.68$ | $S_{\text{warn}}=0.54, S_{\text{crit}}=1.08$ | $H_{\text{warn}}=0.70$.
     * **⑤ Állapot Információ:** Aktuális állapot, konfidencia, alternatív (csapda) állapot valószínűsége, LL.
     * **⑥ Hozzájárulás:** LL (Hír), Trans (Szerkezeti váltás), Osc (Choppy manipuláció) vizuális megoszlása.
2. **Null-Safe Pufferkezelés:**
   * Kivédve az üres rolling puffer (`deque`) miatti hibák. Ha a puffer még nem telt meg, a legutolsó érvényes tick adatai jelennek meg azonnal.

### B. Eseménykezelés & Adatfolyam (`hmm_viz_panel.py`)
1. **Kétfokozatú Szignálkapcsolat:**
   * `self.tabs.currentChanged` és `self.params_subtabs.currentChanged` összekötve a `_refresh()` metódussal, így fülváltáskor a tartalom azonnal újrarenderelődik.
2. **Kettős Frissítési Logika (`append_history`):**
   * **Minden ticknél:** A statikus paraméterek, küszöbvonalak és szöveges címkék frissülnek (`append_history=False`).
   * **Csak valódi HMM frissülésnél:** Az idősoros gördülő pufferek csak új bar lezárásakor bővülnek (`append_history=True`), megakadályozva a görbék eltorzulását és ellaposodását.

---

## 3. Scalper Advisor — Kétoszlopos Fúziós Architektúra

### A. Adatfogadás és ZMQ Réteg (`advisor_window.py`)
* A háttérszál (`ZMQFeedWorker`) automatikusan lefejti a `HUD ` prefixet és JSON-ként kibontja a 30 HMM mezőt.
* A GUI szál és a számítási szál szétválasztva: az M1 gyertya aggregáció és fejléc azonnal frissül a tickekkel, a gépi tanulási és Markov kiértékelés aszinkron háttérszálban fut 1.0s ráta-korláttal.

### B. Bal Oszlop: HMM Rezsim & Piacstruktúra
* **Élő Rezsim Állapot:** Dinamikus színkódolás (BULL zöld, BEAR piros, NEUTRAL kék).
* **Folyamatdinamika ($dq/dt$):** $\Uparrow B$ Felépülő mozgás, $\Downarrow D$ Felbomló trend, $\triangle T$ Megtört rezsim (Likviditási csapda).
* **Markov Horizontok:** Valódi Chapman-Kolmogorov propagáció 5m, 10m és 15m távon.
* **Statisztikai Előrejelzés:** Várható hozam $E[r_1]$, $E[r_5]$, állapot tartózkodási idő, volatilitás ($\sigma$).
* **Dinamikus Taktikai Javaslat:** Szöveges skalpolási utasítás a rezsim fázisa és az anomália mértéke alapján.

### C. Jobb Oszlop: 4-Fejes MTF TRA-TCN Ensemble
* 5 idősík (1m, 2m, 3m, 5m, 10m) párhuzamos inferenciája NVIDIA GPU gyorsítással.
* Párhuzamos kétsávos megjelenítés (`DualBarRow`) dominancia-színezéssel és szürkítéssel.
* **5M + 3M Arany Szinergia Detektor:** Ha a 3m és 5m idősík egybehangzó impulzust mutat, arany badge jelenik meg célárral ($PT$), stop loss-szal ($SL$) és maximális tartási idővel.

### D. Alsó Fúziós Réteg & Pozíció Őr
* **Döntési Konszenzus:** 70% robusztus kauzális logika + 30% neurális konszenzus (kivédve a neurális módus-összeomlást).
* **L0 Vétó Réteg:** Azonnali kereskedési tiltás HMM anomália, extrém Meglepetés ($S \ge 1.08$), magas KL eltérés ($KL \ge 2.68$) vagy ritka átmenet esetén.
* **Pozíció Őr:** Valós idejű kitettség, margin szint és dinamikus tört-Kelly méretezés.

---

## 4. Optuna 4-Fejes Kvantitatív Modellrendszer (US500)

* **Modellfájlok:** `/data/LGBM_copilot/models/tra_tcn_rag_{1m,2m,3m,5m,10m}_US500.pt`
* **Scalerek:** `/data/LGBM_copilot/models/scaler_rag_{1m,2m,3m,5m,10m}_US500.pkl`
* **Validált Out-of-Sample Eredmények:**
  * 10M Macro: **54.55% WR | 1.44 PF**
  * 5M Trend: **51.65% WR | 1.24 PF**
  * 2M Scalp: **45.95% WR | 1.21 PF** (333 valós kereskedésen)
* **Figyelmi Fejek:** 1. Trend tartósság, 2. Momentum & Reversal, 3. Volatilitás & Kitörés, 4. Order Flow & Imbalance.

---

## 5. Holnapi Éles Piaci Tesztelési Protokoll

### A. Indítási Lépések
1. MT5 terminál indítása, US500 M1 chart, EA engedélyezve (port 5556).
2. Launcher indítása: `/data/LGBM_copilot/scalper_station.sh` vagy Asztali parancsikon.
3. Modulok ellenőrzése: Bridge, Advisor, HMM Viz, Trading Panel, TV Chart.

### B. Ellenőrzési Pontok (Checklist)
1. **HMM Paraméterek fül:** Megnyitáskor a képlet, küszöbök és kalibráció azonnal aktív.
2. **Advisor HMM szinkron:** Élő tickeknél a rezsim, $dq/dt$ és Markov horizontok folyamatosan frissülnek.
3. **Vétó és Csapda:** Hirtelen piaci ugrásnál a felső vétósáv azonnal lezárja a kereskedhetőséget.
4. **Arany Szinergia:** 3m és 5m konfluencia esetén kiemelt arany jelzés.
5. **Kötéskövetés:** Próba mini-pozíció nyitásakor a megbízások és a kitettség azonnal megjelennek.
