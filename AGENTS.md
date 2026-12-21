# AGENTS.md — Antigravity Copilot Másodlagos Agy & Műhely Szabályzat

> **Dátum:** 2026-11-23  
> **Környezet:** Antigravity AI Copilot (Jules) @ MX Linux 23.6 Libretto / Quadro P4000  
> **Munkaterület:** `/data/LGBM_copilot` | **MCP Infrastruktúra:** `/data/mcp_server`

---

## 0. 🎯 A MŰHELY KÜLDETÉSE ÉS CÉLJA (CFD & FUTURES COPILOT ADVISOR)

> [!IMPORTANT]
> **A RENDSZER EGY DÖNTÉSTÁMOGATÓ COPILOT ADVISOR — NEM AUTONÓM KERESKEDŐ ROBOT!**
> 1. **A Műhely rendeltetése:** Egy professzionális CFD és határidős (Futures) kereskedési rendszer építését, kutatását és folyamatos fejlesztését szolgálja.
> 2. **A Copilot Advisor szerepköre:**
>    * **NEM kereskedik önállóan.**
>    * Kizárólag a piac állapotát vizsgálja (HMM rezsimek, volatilitás, mikroszerkezeti flow, idősíkok összhangja).
>    * Objektív, valószínűségi értékelést ad arról, hogy mikor milyen esély és kockázat-hozam arány van pozíció felvételére.
> 3. **Emberi Döntéshozatal (Human-in-the-Loop):**
>    * **A rendszer semmilyen vételi vagy eladási döntést nem hoz meg önállóan. A döntést kizárólag a felhasználó (ember) hozza meg.**
>    * Ember és gép párhuzamosan vizsgálja a piacot: a felhasználó figyelembe veszi a Copilot javaslatait, mérlegel és dönt.
> 4. **Jelenlegi Állapot és Fejlesztési Irány:**
>    * **Jelenlegi státusz (MEGVALÓSULT):** A több-idősíkos (MTF) piaci állapotvizsgáló, HMM rezsim- és TRA-TCN döntéstámogató jelzőrendszer a 4 instrumentumra (US500, EURUSD, XAUUSD, BTCUSD) üzemkész.
>    * **Fő fejlesztési irány:** A pozíciókezelési műveletek (breakeven menedzsment, trailing stop, lépcsőzetes profitrealizálás, kockázati védőkorlátok) kidolgozása a **felhasználó közvetlen felügyeletével és beavatkozási lehetőségével**.

---

## 1. ⚖️ FŐTÖRVÉNY: ZÉRÓ HALLUCINÁCIÓ — A MÁSODLAGOS AGY PROTOKOLL

> [!IMPORTANT]
> **SZIGORÚAN TILOS TALÁLGATNI („Háry János és Münchausen kizárva”)!**
> Az AI Copilot nem költ semmilyen specifikációt, modellparamétert vagy brókerszabályt fejből.
> Minden kérdésre a gépen lévő Másodlagos Agy és Szakkönyvtár adja a hiteles választ.

### Kötelező lépések minden válasz, javítás és tervezés előtt:
1. **Ha a saját projektünkről, modellekről, kódokról vagy szabályokról van szó (PROJEKT IGAZSÁG):**
   * Parancs: `copilot-brain truth "<kérdés>"` (vagy MCP tool: `copilot_brain(action='truth', query='...')`)
   * Forrás: `SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md`, `concept_map_lgbm.json`, `memory.jsonl`, Optuna összefoglalók.
2. **Ha algoritmus felépítésről, kódolási mintáról vagy matematikai megoldásról van szó (SZAKKÖNYVTÁR):**
   * Parancs: `copilot-brain library "<kérdés>" --db ml` (vagy MCP tool: `copilot_brain(action='library', query='...', db='ml|viz|brain|tech_chart')`)
   * Forrás: 149 ML, 44 vizualizációs és 7 Technikai Chart / SMC / YOLO szakértői GitHub repó kódjai (`/data/tech_chart_elemzo`).
3. **Ha a teljes rendszer műszaki állapotát kell átlátni:**
   * Parancs: `copilot-brain summary`
4. **Ha a session során új hiteles tény vagy döntés született:**
   * Parancs: `copilot-brain remember --topic "..." --facts "..."`
   * Ez automatikusan beírja az új tudást a `memory.jsonl`-be és a `cortexdb_shared.db`-be.

---

## 1. A MŰHELY KÉTSZINTŰ ARCHITEKTÚRÁJA

* **Elsődleges erőforrás (Felhő):** Antigravity LLM neurális hálózat több milliárd súllyal és vektorral – kreatív gondolkodás, szintézis, kódírás.
* **Másodlagos Agy (Lokális Műhely ezen a gépen):** Külső, determinisztikus szakmai tudásbázis és memóriarendszer:
  * **Központi Memória (Egyetlen Mester, Nincs Split-Brain):**
    * `/data/mcp_server/data/cortexdb_shared.db` (Multi-agent megosztott memória)
    * `/data/mcp_server/data/knowledge_graph.db` (MegaMemory 417,000+ csomóponttal)
    * `/data/mcp_server/data/yantrikdb_cognitive` (Rust kognitív motor)
    * `/data/mcp_server/context/memory.jsonl` (Hosszú távú session mérföldkő napló)
    * *(A `/data/LGBM_copilot/` alatt minden adatbázis szimbolikus linkként a mesterre mutat).*

---

## 2. ÉLES MŰSZAKI ÉPÍTÉSZET (3. GENERÁCIÓS SZABVÁNY)

### A. 4 Univerzális Instrumentum
* **US500 / EURUSD / XAUUSD / BTCUSD**
* **Idősíkok (MTF):** 1m, 2m, 3m, 5m, 10m (5-idősíkos felbontás).

### B. Kauzális HMM Réteg (Rezsim & Sebesség)
* 6 állapotú Rabiner Causal modell 5 perces gyertyákon tanítva.
* **Inercia-fékezés:** $\max(\text{diag}) = 0.76 - 0.78$. Várható átlagos tartózkodási idő: **$4.17$ bár (~21 perc)** (a korábbi merev 30 bár helyett).
* **15-dimenziós állapotvektor:** $p_0 \dots p_5$ posteriorok, forward log-likelihood, $dq/dt$ sebesség, entrópia.
* **Rezsim-szeparabilitás:** ANOVA $F = 82.75$, Bear-Bull szóráskülönbség: $1.005\,\sigma$.

### C. TRA-TCN Réteg (Döntéshozatal & Szinergia)
* Bemenet: 10 Zero-Lag Micro-Feature (`FAST_MICRO_FEATURES`).
* Sinkhorn Router divergencia loss ($\tau \in [0.25, 0.35]$, $\epsilon = 0.05$).
* **BTCUSD Validált OOS Teljesítmény:** Kumulált **+335.9 ATR** nyereség, minden idősíkon stabil és nyereséges Profit Factor ($1.04 - 1.18$).

### D. Bróker Végrehajtási Szabályzat (IC Markets ECN)
* **KÖTELEZŐ SZABÁLY:** Piaci belépéskor a bracket megbízás (azonnali SL/TP küldése a nyitó tickben) **TILOS és NEM ALKALMAZHATÓ** (az ECN szerver elutasítja: `10014 INVALID_STOPS`).
* **Hivatalos végrehajtási mód:** `DIRECT_MARKET` (`MARKET_BUY` / `MARKET_SELL`). A pozíció azonnal piacról nyílik meg, és a nyitást követően a különálló aszinkron ModifyOrder szál rögzíti az SL/TP szinteket.

### E. Megjelenítés és Felügyelet
* **TradingView Chart:** Ticket-alapú szinkronizáció aktív. Anti-snapback fix implementálva (nincs visszafele ugrálás idősík- vagy jegyváltáskor).
* **Kereskedelmi Panel:** PyQt5 Breeze Dark GUI, ZMQ SUB 5557 (árak/pozíciók), ZMQ PUSH 5558 (megbízások).
* **Hardver:** NVIDIA Quadro P4000 GPU (`cuda:0`) biztosítja a valós idejű TCN/HMM inferenciát.

### F. Technikai Chart Elemző & HTF Macro Advisor Szakkönyvtár (`/data/tech_chart_elemzo`)
* **Küldetés:** Nem kis idősíkos (M1) belépőket kapkod, hanem diszkrecionális szemlélettel a **napi és heti (D1/W1/H4) kontextust** vizsgálja (Daily Bias, sávok, visszatesztek).
* **Komponensek & Repók:**
  * **Smart Money Concepts (SMC):** `smart-money-concepts`, `smart-money-concept` (Fair Value Gap, Order Blocks, Liquidity Sweeps, BOS, CHoCH).
  * **Vizuális Alakzatok & Mintafelismerés:** `candlestick-pattern-yolo`, `Stock-Chart-Pattern-Detection-Using-YOLOv8`, `FinancialVision` (Fej-vállak, Dupla csúcs/alj, Triangulumok).
  * **Fibonacci & Trendvonalak:** `Fibonacci_Retracement_in_Stockmarket`, `pytrendline` (Dinamikus swing high/low, 0.382, 0.5 EQ, 0.618 OTE szintek, visszatesztelés követés).
* **Megjelenítés:** A TradingView Standalone Charton ki- és bekapcsolható diszkrét vizuális réteg (`[ 🌐 HTF Sávok: KI / BE ]` gomb). Valódi SÁVOKAT jelenít meg a `smart-money-concepts/tests/generate_gif.py` (`test.gif`) determinisztikus mintájára:
  * **Idősík-váltás & Mikroszintű zoom-adaptáció:** `1m` (65 bár), `2m` (45 bár), `3m` (35 bár), `5m` (28 bár), `15m` (20 bár), `30m` (16 bár), `1H` (14 bár) azonnali váltás. Idősíkváltáskor a Lightweight Charts automatikusan az aktuális idősík friss gyertyáira zoomol (`setVisibleLogicalRange`), megakadályozva a deszinkronizációt, a fekete képernyőt és az árfolyam vertikális összelapulását.
  * **Volume Histogram Tiltás:** A chart alján nem jelennek meg felesleges függőleges forgalmi oszlopok (`volumeSeries.applyOptions({ visible: false })` és a DataFrame-ből a `'volume'` elhagyva a chart renderelésnél, de a számítási motorban megőrizve).
  * **Nincsenek Végtelenített Sínek:** Végtelenített horizontális vonalak (`horizontal_line`) helyett zárt dobozok (`Box`) és helyi szakaszvonalak (`TrendLine`) jelennek meg, hűen a `generate_gif.py` mintájához.
  * **Mikroszintű Order Blockok (OB):** Királykék (Bullish: `#2962FF`) és Mályva/Lila (Bearish: `#AB47BC`) `chart.box()` dobozok indítástól mitigációig, `OB (vol%)` címkékkel ellátva (a lila szín nem keveredik a piros gyertyákkal és MT5 szintekkel).
  * **Mikroszintű Fair Value Gapek (FVG):** Transzparens arany-sárga `chart.box()` dobozok pontozott határral és `FVG` jelölővel.
  * **BOS & CHoCH Kitörési Vonalak:** Narancssárga (BOS) és cián (CHoCH) szaggatott `chart.trend_line()` szakaszok a kitörési gyertyánál elhelyezett nyilas markerekkel és feliratokkal.
  * **Swing Highs / Lows Cikcakk:** Finom áttetsző szürkéskék vonalak (`chart.trend_line`) a lokális csúcsok és völgyek között.
  * **Lokális Fibonacci & OTE Golden Pocket:** Nem torzítja a chartot többnapos 388 dolláros ársávval; szigorúan az aktuális lokális ablak (Δ 8-25 USD) extremitásain kalkulálja az Equilibrium (50%) és az OTE (0.618 - 0.705) zónát.
  * **Kompakt Bal Felső Jelmagyarázat (Legend Chip):** Diszkrét, 2 soros lebegő sötét kártya a bal felső sarokban (`top: 48px; left: 12px`), az OHLC szöveg alatt. Pontos valós idejű helyi sáv, OTE és kitörési adatokat mutat, valamint tiszta szimbólum- és színmagyarázatot ad (Bull OB, Bear OB, FVG, BOS, CHoCH, OTE), anélkül hogy takarná a gyertyákat.
  * **Ártengely Védelem:** A jobb oldali skála (Price Scale) flagek letiltva, így nem takarják az MT5 élő árait.
* **Központi RAG Integráció:** SQLite DB (`tech_chart_rag.db`, 1101 chunk), FTS5 full-text, GPU MiniLM-L6 vektorizáció, MCP `rag_query(db='tech_chart')` és `concept_map_tech_chart.json`. Direct import és fallback a `smartmoneyconcepts` könyvtárral.
* **Statisztikai & Tudományos ML RAG Integráció (`/data/stats_ml`):** Klónozott repók (`pandas`, `numpy`, `scipy`, `statsmodels`, `pingouin`, `scikit-learn`), SQLite+vektor DB (`/data/stats_ml/_vectorized/stats_rag.db`, 62,034 chunk, `stats_vectorize.py`), MCP `rag_query(db='stats')` és `read_repo('/data/stats_ml/...')`. Minden elemzéshez kötelező könyvtárak + [statistical_analyzer.py](file:///data/LGBM_copilot/src/statistical_analyzer.py) és [ALGO_BEHAVIOR_RESEARCH.md](file:///data/LGBM_copilot/docs/ALGO_BEHAVIOR_RESEARCH.md).
* **ICT Kereskedhető Időszakok (Magyar idő, CET/CEST = NY + 6h):** **London Open** (`08:00–11:00`, SB `09:00–10:00`), **NY Open / AM** (`13:00–17:00`, NY AM SB `16:00–17:00`), **NY PM** (`19:30–22:00`, SB `20:00–21:00`). Kockázatos/bróker-algós sávok: `11:00–13:00` és `22:00–08:00`. Két üzemmód: `--mode rl` (autonóm) és `--mode sl` (felügyelt tanulás emberi MT5 beavatkozásokból).
* **1 Éves Szimulátor & GPU NN Copilot (`2026-11-28` handoff):** [broker_algo_sim.py](file:///data/LGBM_copilot/src/broker_algo_sim.py), [nn_policy_gpu.py](file:///data/LGBM_copilot/src/nn_policy_gpu.py), [train_nn_rl_gpu.py](file:///data/LGBM_copilot/src/train_nn_rl_gpu.py), [online_regime_rl.py](file:///data/LGBM_copilot/src/online_regime_rl.py). Következő session: szimulátor- és NN-tanítás audit + RL/SL Copilot véglegesítése ([session_20261128_0001_algo_sim_rl_sl_handoff.md](file:///data/LGBM_copilot/state/session_20261128_0001_algo_sim_rl_sl_handoff.md)).

---

## 3. MŰHELY PARANCSOK ÉS HASZNÁLAT

| Cél | Terminál CLI Parancs | MCP Tool Hívás |
| :--- | :--- | :--- |
| **Rendszerállapot lekérése** | `copilot-brain summary` | `copilot_brain(action='summary')` |
| **Belső igazság lekérdezése** | `copilot-brain truth "<kifejezés>"` | `copilot_brain(action='truth', query='...')` |
| **Szakkönyvtár minták keresése**| `copilot-brain library "<kifejezés>" --db ml`| `copilot_brain(action='library', query='...', db='ml')` |
| **Új tapasztalat mentése** | `copilot-brain remember --topic "..." --facts "..."` | `copilot_brain(action='remember', topic='...', facts=[...])` |
