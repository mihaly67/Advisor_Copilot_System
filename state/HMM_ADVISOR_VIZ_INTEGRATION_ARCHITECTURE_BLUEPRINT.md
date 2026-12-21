# HMM, Scalper Advisor és HMM Rich Viz Panel — Rendszerszintű Építészeti Blueprint és Bekötési Szabvány
**Verzió:** 2.0 (Gyártásérett, Robusztus, Végleges)
**Készült:** 2026-11-19
**Cél:** Végleges, megingathatatlan építési és relációs referencia, amely garantálja, hogy a HMM adatfolyam, a Scalper Advisor és a HMM Rich Viz Panel soha többé nem áll le, nem laposodik el, és hibamentesen működik minden piacon és instrumentumon (US500, XAUUSD, BTCUSD, EURUSD).

---

## 1. Rendszerszintű Összefüggésrendszer (System Relationship Graph)

Az alábbi ábra bemutatja az élő kereskedési ökoszisztéma valamennyi komponensét, fizikai fájlhelyét, portjait és irányított adatkapcsolatait.

```mermaid
flowchart TD
    subgraph MarketData ["1. Piac & Bróker Réteg"]
        MT5["MetaTrader 5 (Wine x64)<br/>terminal64.exe<br/>IC Markets Demo"]
        MQL_EA["Merkava EA (MQL5)<br/>Socket Tick Streamer<br/>Files/history_init.csv"]
        MT5 --> MQL_EA
    end

    subgraph BridgeLayer ["2. Adatfolyam & Aggregációs Réteg"]
        Bridge["scalper_v6_online_bridge.py<br/>TCP Server (0.0.0.0:5556)<br/>ModifyOrderServer (PULL: 5558)"]
        M1Agg["M1BarAggregator<br/>Valós M1 gyertyák<br/>RingBuffer: 500 bar"]
        DollarAgg["DollarBarAggregator<br/>Mikro dollár-bárok<br/>RingBuffer: 250 bar"]
        Heartbeat["Szívverés Motor<br/>1s timeout heartbeat<br/>Cold Start azonnali init"]
        HMMDet["HMMAnomalyDetector<br/>Rabiner Causal HMM<br/>Window: 30/50 bar<br/>Input: m1_df.iloc[-180:]"]

        MQL_EA -- "TCP 5556 (JSON tick)" --> Bridge
        Bridge --> M1Agg
        Bridge --> DollarAgg
        Bridge --> Heartbeat
        M1Agg -- "Valós M1 gyertyák (2ms)" --> HMMDet
        HMMDet -- "35 HMM metrika" --> Bridge
    end

    subgraph Messaging ["3. Üzenetközvetítő Réteg"]
        ZMQ_PUB["ZeroMQ PUB (127.0.0.1:5557)<br/>Topic: 'HUD'<br/>Thread-Safe (pub_lock)<br/>JSON Állapotcsomag"]
        Bridge --> ZMQ_PUB
    end

    subgraph Consumers ["4. GUI & Döntéshozó Fogyasztók"]
        Advisor["advisor_window.py<br/>Scalper Advisor<br/>Dual-Column MTF + HMM"]
        HMMViz["hmm_viz_panel.py<br/>HMM Rich Viz Panel<br/>5 Fül (Kör, Timeline, Ent/KL/S, Sankey, Params)"]
        TVChart["tv_chart_standalone.py<br/>TradingView Chart (M1)"]
        IndPanel["indicator_panel.py<br/>Technikai Indikátorok"]
        TradPanel["trading_panel/main.py<br/>Végrehajtó Panel"]

        ZMQ_PUB -- "ZMQ SUB 5557" --> Advisor
        ZMQ_PUB -- "ZMQ SUB 5557" --> HMMViz
        ZMQ_PUB -- "ZMQ SUB 5557" --> TVChart
        ZMQ_PUB -- "ZMQ SUB 5557" --> IndPanel
        ZMQ_PUB -- "ZMQ SUB 5557" --> TradPanel
    end

    subgraph ProcessManagement ["5. Folyamat- és Életciklus Menedzsment"]
        StartScript["tv_hmm_start.sh<br/>Orchestrator & Modulkezelő<br/>Port zombi cleanup (5556, 5557)<br/>Célzott restart (bridge|hmm|advisor)"]
        StartScript -. "Felügyeli & Indítja" .-> Bridge
        StartScript -. "Felügyeli & Indítja" .-> Advisor
        StartScript -. "Felügyeli & Indítja" .-> HMMViz
        StartScript -. "Felügyeli & Indítja" .-> TVChart
    end
```

---

## 2. A Rendszerben Résztvevő Szkriptek és Relációs Katalógusuk

| Komponens Neve | Abszolút Útvonal | Fő Feladat & Szerep | Bemenet (Input) | Kimenet (Output) | Kapcsolati Relációk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Online Bridge** | `/data/LGBM_copilot/src/scalper_v6_online_bridge.py` | Központi tick-elosztó, M1 aggregátor, HMM futtató és ZMQ broadcast | TCP 5556 (MT5 EA tickek) | ZMQ PUB 5557 (`HUD` topic), TCP 5558 (PULL) | `DEPENDS_ON: HMMAnomalyDetector`<br/>`PRODUCES: ZMQ_5557`<br/>`NEVER_WITH: DollarBarCoupling` |
| **HMM Detektor** | `/data/LGBM_copilot/src/hmm_anomaly_detector.py` | Kauzális Rabiner HMM anomália, rezsim, meglepetés és $dq/dt$ számítás | M1 gyertyák (`m1_df.iloc[-180:]`) | 35 db HMM metrika (szótár) | `USED_BY: scalper_v6_online_bridge.py`<br/>`USED_BY: advisor/engine.py` |
| **HMM Tanító** | `/data/LGBM_copilot/src/hmm_train.py` | 6-állapotú HMM illesztés és kalibráció modellekhez | Történeti M1/5M CSV fájlok | `/data/LGBM_copilot/models/hmm/{INSTRUMENT}_hmm_v1.pkl` | `PRODUCES: HMM_Model_PKL` |
| **HMM Rich Viz Főablak** | `/data/LGBM_copilot/src/hmm_viz_panel.py` | Különálló, 5-füles HMM diagnosztikai és folyamatvizualizációs ablak | ZMQ SUB 5557 | Qt6 interaktív vizualizáció (920x820 ablak) | `DEPENDS_ON: ZMQ_5557`<br/>`DEPENDS_ON: hmm_viz_widgets.py` |
| **HMM Widget Gyűjtemény** | `/data/LGBM_copilot/src/hmm_viz_widgets.py` | Nagy sebességű pyqtgraph és QPainter rajzoló osztályok | HMM adatok & rolling bufferek | QWidget/QPlot grafikonok | `USED_BY: hmm_viz_panel.py`<br/>`USES: _BRUSH_CACHE, numpy` |
| **Scalper Advisor Ablak** | `/data/LGBM_copilot/src/advisor_window.py` | Kétoszlopos döntési fúziós főablak (Bal: HMM, Jobb: TRA-TCN, Alul: Döntés & Vétó) | ZMQ SUB 5557 | Kereskedési jelzés, vétó, Kelly méretezés | `DEPENDS_ON: ZMQ_5557`<br/>`USES: advisor/engine.py` |
| **Advisor Döntési Motor** | `/data/LGBM_copilot/src/advisor/engine.py` | Szabályrendszer, HMM meglepetés/csapda vétók, konfluencia számítás | M1 bárok + ZMQ csomag | `EvaluationResult` (vétók, célárak) | `USED_BY: advisor_window.py` |
| **Indító & Kezelő Szkript** | `/data/LGBM_copilot/tv_hmm_start.sh` | Teljes állomás vagy célzott modul indítása/újraindítása, portfelszabadítás | CLI argumentumok | Shell processzek, PID fájlok | `ORCHESTRATES: ALL_MODULES` |
| **Instrumentum Konfiguráció**| `/data/LGBM_copilot/src/instrument_config.py` | Szimbólum-specifikus küszöbök, dollár küszöbök, offsetek izolációja | `INSTRUMENT` környezeti változó | Konfigurációs szótár | `USED_BY: Bridge, Training, Advisor` |

---

## 3. ZMQ PUB/SUB 5557 Adatmodell — HMM Adatszótár Szabvány

A Bridge által közzétett minden egyes ZMQ csomag (`HUD {json}`) **kötelezően** tartalmazza a következő kulcsokat. Ennek struktúráját tilos megtörni:

| Kulcs Neve | Adattípus | Értéktartomány / Mintapélda | Jelentés & Szerep az Advisorban és Panelben |
| :--- | :--- | :--- | :--- |
| `hmm_seq` | `int` | `1, 2, 3, ...` | Monoton növő HMM szekvenciaszám. **Kulcsfontosságú:** a panel ebből tudja, mikor történt új predikció! |
| `hmm_state` | `int` | `0 .. 5` | Aktuális állapot diszkrét indexe. |
| `hmm_state_name` | `str` | `"bull"`, `"bear"`, `"flat_up"`, stb. | Emberileg olvasható rezsim megnevezés. |
| `hmm_confidence` | `float` | `0.00 .. 1.00` | Állapot posterior konfidenciája: $\gamma_t[q_t]$. |
| `hmm_level` | `str` | `"normal"`, `"warning"`, `"critical"` | Összetett anomália szintjelzés. |
| `hmm_type` | `str` | `"none"`, `"manipulation"`, `"trend_reversal"`, `"unexplained"` | Anomália osztályozás. |
| `hmm_score` | `float` | `0.00 .. 1.00` | Súlyozott összetett anomália pontszám: $0.40 \cdot LL + 0.35 \cdot Trans + 0.25 \cdot Osc$. |
| `hmm_score_ll` | `float` | `0.00 .. 1.00` | Log-Likelihood szokatlansági komponens. |
| `hmm_score_trans`| `float` | `0.00 .. 1.00` | Állapotátmenet ritkasági komponens ($1 - A_{ij}$). |
| `hmm_score_osc` | `float` | `0.00 .. 1.00` | Choppy oszcillációs komponens. |
| `hmm_surprise` | `float` | $\ge 0.00$ (pl. `0.01 .. 1.50`) | **Bayesian Surprise:** $D_{KL}(\gamma_t \parallel \gamma_{t-1})$. Hirtelen rezsimváltás mértéke. |
| `hmm_kl` | `float` | $\ge 0.00$ (pl. `0.20 .. 3.50`) | **KL Divergencia:** $D_{KL}(\gamma_t \parallel \pi^*)$. Eltérés a hosszú távú stacionárius egyensúlytól. |
| `hmm_entropy` | `float` | `0.00 .. \ln(K)` | Shannon entrópia a 6-állapot eloszláson: $H(\gamma_t)$. |
| `hmm_entropy_norm`| `float` | `0.00 .. 1.00` | Normalizált entrópia: $H(\gamma_t) / \ln(K)$. Piac zavarossága/bizonytalansága. |
| `hmm_dq_speed` | `float` | $\ge 0.00$ (pl. `0.00 .. 0.50`) | Folyamat-sebesség a simplexfelületen: $\|\frac{d\gamma}{dt}\|$. |
| `hmm_dq_dir` | `list[float]` | 6 elemű lebegőpontos vektor | A posterior eloszlás elmozdulási egységvektora a 6 dimenziós térben. |
| `hmm_is_building`| `bool` | `True / False` | **Felépülő trend:** a jelenlegi domináns állapot valószínűsége növekszik. |
| `hmm_is_dissolving`| `bool`| `True / False` | **Felbomló trend:** a jelenlegi állapot valószínűsége gyengül. |
| `hmm_is_interrupted`| `bool`| `True / False` | **Megtört rezsim (Csapda!):** lefolyó trend + hirtelen sebességugrás. Azonnali Vétó! |
| `hmm_alt_state` | `int` | `0 .. 5` | A 2. legvalószínűbb alternatív állapot indexe. |
| `hmm_alt_name` | `str` | `"flat_up"`, `"bear"`, stb. | Alternatív állapot neve. |
| `hmm_alt_prob` | `float` | `0.00 .. 0.50` | Alternatív állapot valószínűsége. Ha $\ge 0.30$, manipulációs csapda aktív! |
| `hmm_posterior` | `list[float]` | 6 elem, összeg = 1.0 | A teljes $\gamma_t$ posterior valószínűségi vektor (Kördiagramhoz és Sankey-hez). |
| `hmm_transmat` | `list[list]` | $6 \times 6$ mátrix | A Markov modell átmeneti mátrixa ($A_{ij}$). |
| `hmm_stationary` | `list[float]` | 6 elem, összeg = 1.0 | A modell elméleti stacionárius eloszlása ($\pi^*$). |
| `hmm_transition_prob`| `float`| `0.00 .. 1.00` | Jelenlegi állapot perzisztencia valószínűsége ($A_{ii}$). |
| `hmm_duration` | `float` | `3.0 .. 30.0` bar | Várható tartózkodási idő az aktuális állapotban: $1 / (1 - A_{ii})$. |
| `hmm_rare_trans` | `bool` | `True / False` | Ritka, nemlineáris ugrás történt-e ($A_{ij} < A_{crit}$). Likviditási csapda! |
| `hmm_ret_1` | `float` | Lebegőpontos hozam | Várható jövőbeli return 1 bar távon: $E[r_{t+1} \mid q_t]$. |
| `hmm_ret_5` | `float` | Lebegőpontos hozam | Várható jövőbeli return 5 bar távon: $E[r_{t+5} \mid q_t]$. |
| `hmm_vol` | `float` | $\sigma$ érték | Rezsim-volatilitás a normalizált skálán. |
| `hmm_trend_str` | `float` | `0.00 .. 1.00` | Trend erősség. |
| `hmm_trend_dir` | `int` | `+1, -1, 0` | Trend irány (Long = +1, Short = -1, Semleges = 0). |
| `is_heartbeat` | `bool` | `True / False` | `True` esetén a csomag szívverésként érkezett piaci csendben. |

---

## 4. Lépésről Lépésre Bekötési Szabályzat

### A. A Bridge Réteg Szabályzata (`scalper_v6_online_bridge.py`)
1. **Függetlenített Detekció:** A HMM detekciót SOHA NEM SZABAD az LGBM v6 dollár-bár feature motor mögé láncolni! A `predict()` metódusban két külön blokk létezik:
   - 1. blokk: Dollár bár LGBM predikció (opcionális, ha van modell és elegendő bár).
   - 2. blokk: HMM anomália detekció valós M1 gyertyákon (kötelező, független).
2. **Kauzális Idősor Ablakolás:** A detektornak SOHA NEM SZABAD a teljes 10 000 báros DataFrame-et átadni! Mindig a legfrissebb ablakot adjuk át:
   ```python
   source_df = m1_df.iloc[-180:] if (m1_df is not None and len(m1_df) >= 30) else bars_df.iloc[-180:]
   ```
3. **Garantált Szívverés (Heartbeat):** Ha 1.0 másodpercig nem érkezik tick az MT5-ből, a Bridge a `pub_lock` alatt automatikusan kiküldi az utolsó ismert állapotot `is_heartbeat=True` jelöléssel, friss időbélyeggel. Ez megakadályozza a GUI modulok villogását.

### B. A HMM Rich Viz Panel Szabályzata (`hmm_viz_panel.py`)
1. **Ablakolás az Előzmény Betöltéskor (`_init_history`):** A panel indulásakor az M1 history-t közvetlenül az utolsó 200 barra vágjuk (`bars_df.iloc[-200:]`), így a panel indulása 0.2 másodperc alatt lezajlik 10 másodperces blokkolás helyett.
2. **`should_append` és Coalescing Szabály:**
   - A bejövő tickeket 50 ms-os időablakban coalescing-eljük (`_coalesce_timer`).
   - A gördülő idősor grafikonokhoz (Timeline, Ent/KL/S, Paraméterek) csak akkor appendálunk új pontot a 200 elemű rolling pufferhez, ha:
     ```python
     is_new_hmm = (hmm_seq != self._last_hmm_seq)
     should_append = is_new_hmm or (time.time() - self._last_chart_append_ts >= 1.0)
     ```
   - **KRITIKUS:** A Tab 5 `params_widget.set_data()` hívásának kötelező átadni: `append_history=should_append`. Tilos minden ticknél appendálni, mert az másodpercek alatt kinyírja a puffert!
3. **Fülváltási Geometria Biztosítás:** Pyqtgraph-ban a nem látható fül geometriája $0 \times 0$. Fülváltáskor (`currentChanged`) kötelező explicit `replot()` és egy késleltetett `QTimer.singleShot(25, self._refresh)` hívás!

### C. A Scalper Advisor Szabályzata (`advisor_window.py`)
1. **Kettős Frissítési Ütem (Dual-Rate Update):**
   - **Tickenként azonnal (0 ms):** `_update_fast_hmm(data)` lefut minden beérkező ZMQ csomagnál, és frissíti a fejlécet, a meglepetés/KL/entrópia sávokat, a kaszkádot és a csapda badge-eket.
   - **1.0 másodpercenként aszinkron háttérszálban (`AdvisorEvalWorker`):** Lefut a nehéz több-idősíkos TRA-TCN neurális háló, és az eredmény `_on_eval_ready` jelzésként fut be a GUI-ba.
2. **Sávok Képletei és Színezése:**
   - **Meglepetés S:** Normalizálva $S / S_{crit}$ alapján. Zöld ($S < S_{warn}$), Sárga ($S_{warn} \le S < S_{crit}$), Piros ($S \ge S_{crit}$).
   - **KL Div:** Normalizálva $KL / KL_{crit}$ alapján. Kék normál állapotban, Piros ha a rezsim kritikusan instabil.
   - **Entrópia H:** Normalizált $H \in [0, 1]$. Zöld (<40%), Sárga (40-70%), Piros (>70% - zavaros zajpiac).
3. **Vétók Beágyazása:**
   - **Manipulációs Csapda Vétó:** Ha $AltProb \ge 30\%$ és $AltName \ne \text{'---'}$, azonnali kereskedési vétó emelődik.
   - **Megtört Rezsim Vétó:** Ha $is\_interrupted = \text{True}$, azonnali vétó stop-söprés gyanú miatt.
   - **Bayesian Surprise Vétó:** Ha $S \ge S_{crit}$, a piac strukturális ugrás fázisában van, a pozíciónyitás tiltott.
   - **Hangriasztás:** `QApplication.beep()` 4 másodperces debounce idővel riaszt, a panelkeret vörösre vált.

---

## 5. Feketelista: Kidobott Hibás Megközelítések (Anti-Patterns)

> [!CAUTION]
> A következő minták szigorúan TILTOTTAK a rendszerben! Ezek okozták a korábbi fagyásokat, elcsúszásokat és lapos görbéket.

1. **TILTOTT: HMM futtatás kötése a dollár-bár feature engine-hez.**
   - *Miért:* Ha a dollár bárok száma nem éri el a 110-et vagy az LGBM feature engine hibát dob (pl. US500 esetén ahol nincs betöltött v6 modell), a HMM nem kap vezérlést, és a ZMQ csomagokból kiesik a HMM frissítés.
2. **TILTOTT: 10 000 bár átadása a `detect()` hívásnak.**
   - *Miért:* A `compute_hmm_features` és a `resample('5min')` 10 000 soron 1.5–2 másodpercig fut, ami blokkolja a tick-feldolgozást, TCP torlódást és memóriaszivárgást okoz.
3. **TILTOTT: `append_history=True` használata minden MT5 ticknél.**
   - *Miért:* 10 tick/sec mellett 20 másodperc alatt 200 azonos értékkel íródik felül a buffer, megsemmisítve a történeti görbéket (vízszintes vonallá laposodás).
4. **TILTOTT: Szálbiztonság nélküli ZMQ PUB használat.**
   - *Miért:* Ha a tick feldolgozó szál és a szívverés időzítő szál egyszerre próbál írni a ZeroMQ socketre, a folyamat szegmentálási hibával (SIGSEGV) összeomlik. Mindig használni kell a `pub_lock` zárat!
5. **TILTOTT: Statikus, hardkódolt küszöbök használata.**
   - *Miért:* A BTCUSD, XAUUSD és US500 más-más volatilitással és stacionárius entrópiával rendelkezik. A küszöbök mindig a betöltött `.pkl` modellből és a kalibrációs baseline-ból származnak.


---

## 6. EURUSD Betanítás és Adaptáció Részletes Auditja

### A. Modell Paraméterek és Tanítási Adatbázis
- **Fájl:** `/data/LGBM_copilot/models/hmm/EURUSD_hmm_v1.pkl`
- **Adathalmaz:** 60 000 minta (több hónapos M1/5M tick és gyertya adatok).
- **Állapotszám ($):** 6 rejtett állapot (Rejtett rezsimek: Csendes konszolidáció, Emelkedő trend, Zuhanó trend, Likviditás-gyűjtés / Rázás, Volatilis kitörés, Kimerülés).
- **Idősík & Ablak:** 5 perces újra-mintavételezés ( 	o 5M$), 30 gyertyás kauzális gördülő ablak.
- **Bemeneti Feature Készlet (6 dimenziós tér):**
  1. `ret_1`: 1-periódusos logaritmikus hozam.
  2. `atr_pct`: Normalizált True Range százalékos volatilitás.
  3. `rv_10`: 10-periódusos Realized Volatility.
  4. `rsi_14`: Wilder-féle Relatív Erősség Index normalizálva.
  5. `mom_persist_15`: 15-periódusos momentum perzisztencia mutató.
  6. `poc_dist`: Távolság a dinamikus Point of Control (POC) szinttől.

### B. Árlépték, Tick és Dollár-bár Konfiguráció
- **Ársáv:** .05000 - 1.15000$ (5 tizedesjegy pontosság).
- **Pontérték:** `pip_size = 0.0001`, `tick_size = 0.00001`.
- **Automatikus Szimbólum Detektor:** Az indítószkriptek (`tv_hmm_start.sh` és `scalper_station_launcher.py`) a `last_close < 20` feltétel alapján automatikusan EURUSD-ként azonosítják a bejövő tickeket (szemben az US500 ~7400 és XAUUSD ~4300 szintjeivel).
- **Dollár-bár Küszöb (`dollar_thr`):** `7.0` (mivel a devizapiacon nincs valós dollár forgalom, a nyers tick volumet integráljuk).
- **Időzóna eltolás (`mt5_tz_offset`):** `1` óra (IC Markets szerveridő igazítás).

### C. TRA-TCN Neurális Háló Teljesítmény Audit (Optuna Validált)
A többidősíkos Hierarchikus TRA-TCN modellrendszer tesztje EURUSD instrumentumon a legmagasabb Profit Factorokat és stabilitást mutatta a teljes portfólióban:
- **1m Idősík:** Winrate: **47.75%**, Profit Factor: **2.44x**, Net PnL: **+2176.5 ATR** (7096 trade)
- **2m Idősík:** Winrate: **58.10%**, Profit Factor: **3.70x**, Net PnL: **+621.6 ATR** (1440 trade)
- **3m Idősík:** Winrate: **58.18%**, Profit Factor: **3.09x**, Net PnL: **+875.5 ATR** (1989 trade)
- **5m Idősík:** Winrate: **51.93%**, Profit Factor: **3.39x**, Net PnL: **+439.2 ATR** (1386 trade)
- **10m Idősík:** Winrate: **54.82%**, Profit Factor: **3.64x**, Net PnL: **+287.2 ATR** (791 trade)

---

## 7. Hierarchikus MTF TRA-TCN RAG Architektúra

### A. TCN Felépítés és Idősíkok
A rendszer a `advisor.tra_tcn_mtf.MultiTimeframeTRATCN` osztályra épül, amely 5 párhuzamos idősíkon futtatja az időbeli konvolúciós hálókat (Temporal Convolutional Network):
- **Idősíkok:** 1m, 2m, 3m, 5m, 10m.
- **Kauzális Dilation:** Exponenciálisan növekvő dilatációs faktorok ( = 1, 2, 4, 8, 16$), amelyek biztosítják a tág befogadó mezőt (Receptive Field) anélkül, hogy jövőbeli adatok szivárognának be.

### B. Speciális Bemeneti Feature Réteg
1. **Fair Value Gap (FVG):** Intézményi likviditási hiányok és egyensúlytalanságok automatikus pásztázása.
2. **Garman-Klass Volatilitás:** Intrabar High-Low és Open-Close alapú hatékony volatilitásbecslés.
3. **Multi-Lag Momentum & Returns:** Különböző késleltetésű hozamok és volumennel súlyozott lendület-vektorok.
4. **Orderflow Delta:** Bejövő vételi és eladási agresszor volumen különbsége.

### C. TRA (Temporal Routing Aggregator) és Arany Szinergia
- **4-Head Routing Aggregator:** A modell 4 figyelem-fejjel (attention head) dinamikusan súlyozza az egyes idősíkok predikcióit a piaci rezsim függvényében.
- **Softmax Zajszűrő:** Ha az 1 perces idősík zaja túl nagy, a router automatikusan lecsökkenti annak súlyát a stabilabb 3m és 5m idősíkok javára.
- **5M + 3M Arany Szinergia:** Amikor a makro 5M és a mikro 3M/1M predikció azonos irányba mutat ({dir} > 0.65$), és ezt alátámasztja a HMM csendes vagy trendszerű rezsimje (alacsony entrópia  < 0.40$), az Advisor maximális konfidenciájú vételi/eladási jelet generál.

---

## 8. Python Indikátor Panel (`indicator_panel.py`)

### A. Funkció és Felépítés
- **Fájl:** `/data/LGBM_copilot/src/indicator_panel.py`
- **Kommunikáció:** ZMQ SUB kliens a `127.0.0.1:5557` porton, a `HUD` topicra feliratkozva.
- **GUI Motor:** PyQt5 + PyQtGraph hardveresen gyorsított renderelés.

### B. Indikátor Modulok
1. **Pulse Modul:** Mikro-volatilitás, tick-sebesség és spread terhelés monitorozása. Figyelmeztet, ha a spread hirtelen kitágul vagy a tick-sebesség anomális csúcsot ér el.
2. **Flow Modul (CVD):** Kumulatív Volumen Delta és mikro-áramlás követése. Detektálja az intézményi jéghegy megbízásokat (Iceberg orders) és az elnyelést (Absorption).
3. **Momentum Modul:** Kettős adaptív RSI és ROC (Rate of Change) görbék az extrém túlvett/túladott szintek szűrésére.
4. **Dinamikus Támasz / Ellenállás (S/R) Szintek:** Valós idejű Pivot és Value Area (VAH, VAL, POC) szintek kivetítése.

---

## 9. TradingView Chart Standalone (`tv_chart_standalone.py`)

### A. Működési Mechanizmus
- **Fájl:** `/data/LGBM_copilot/src/tv_chart_standalone.py`
- **Megjelenítő:** TradingView Lightweight Charts v4.1 JavaScript könyvtár beágyazva egy optimalizált `QWebEngineView` felületbe.
- **Fojtásvédelem (Throttling):** Beépített 0.25 másodperces frissítési limit. Megakadályozza, hogy a Chromium renderelő motor megfagyjon nagy tick-frekvencia vagy gyors híresemények idején.

### B. Élő Gyertya Szinkronizáció
- A Bridge-ből érkező `m1_bars` adatokat azonnal átadja a JavaScript hídnak (`QWebChannel` / `runJavaScript`).
- A chart az utolsó lezáratlan gyertyát valós időben (intrabar tickenként) frissíti, az új M1 gyertya nyitásakor pedig automatikusan lépteti az időtengelyt.

---

## 10. Scalper Station Pro Univerzális Vezérlőközpont

### A. Rendszer Architektúra és Indítási Útvonalak
1. **Asztali Parancsikon:**
   - Hely: `/home/Jules/Asztal/Scalper_Station.desktop`
   - Hívott parancs: `/data/LGBM_copilot/scalper_station.sh`
2. **Shell Indító Wrapper:**
   - Hely: `/data/LGBM_copilot/scalper_station.sh`
   - Funkció: Környezeti változók (`PYTHONPATH`, `DISPLAY`, Wine prefix), virtuális környezet aktiválása és a vezérlőpult indítása.
3. **Vezérlőközpont Főablak:**
   - Hely: `/data/LGBM_copilot/src/scalper_station_launcher.py`
   - Típus: PyQt5 monitorozó és vezérlő pult.

### B. A 9 Monitorozott és Vezérelt Alrendszer
A Scalper Station Pro valós időben felügyeli és egyenként újra tudja indítani az alábbi szolgáltatásokat:
1. `mt5`: MetaTrader 5 terminál (`terminal64.exe`, IC Markets).
2. `ealink`: MQL5 EA Socket kapcsolat (TCP 5556).
3. `bridge`: Online Bridge adatfolyam motor (`scalper_v6_online_bridge.py`).
4. `tvchart`: Standalone Lightweight Charts ablak (`tv_chart_standalone.py`).
5. `hmm`: HMM Rich Viz Panel (`hmm_viz_panel.py`).
6. `panel`: Kereskedési végrehajtó panel (`trading_panel/main.py`).
7. `indicator`: Python Indikátor Panel (`indicator_panel.py`).
8. `advisor`: Scalper Advisor döntéshozó központ (`advisor_window.py`).
9. `watchdog`: Automatikus összeomlás-érzékelő és újraindító háttérszolgáltatás.

### C. Vezérlő Funkciók és Eszközök
- **Instrumentum Választó Gombok:** Egykattintásos profilváltás az US500, XAUUSD, BTCUSD és EURUSD piacok között.
- **Nuke Process Cleaner:** Automatikusan lelövi a háttérben ragadt zombi Python, Wine vagy QtWebEngine folyamatokat, megtisztítva a portokat (5556, 5557, 5558).
- **Gazdasági Naptár:** Beépített egykattintásos makrogazdasági naptár hírblokkok és kamatdöntések előtti védelmi felkészüléshez.
- **Élő Hibanapló (Live Error Logs):** Valós idejű log-megjelenítő konzol a Bridge, Advisor és HMM hibák azonnali diagnosztikájához.


---

## 11. Python Kereskedelmi Panel (`trading_panel`) Rendszerszintű Blueprintje

### A. Architektúra és Cél
A **Python Kereskedelmi Panel** (`/data/LGBM_copilot/src/trading_panel/`) a Scalper ökoszisztéma közvetlen megbízáskezelő és végrehajtó interfésze. Biztosítja a manuális és félautomata skalp pozíciók azonnali nyitását, inline módosítását (SL/TP/Trailing) és pánik-zárását (Close Losses / Cease Fire) zéró MT5 GUI késleltetéssel.

```mermaid
flowchart LR
    subgraph GUI ["Kereskedelmi Panel GUI (PyQt6 Breeze Dark)"]
        CP["ControlPanel (control_panel.py)<br/>FIRE, CEASE, BUY, SELL, CLOSE LOSSES<br/>EA Grid Paraméterek"]
        PW["PositionsWindow (positions_window.py)<br/>11-oszlopos QTableWidget<br/>Inline SL/TP & Trailing"]
    end

    subgraph DataEngine ["live_data.py (LiveDataSource)"]
        ZMQ_SUB_In["ZMQ SUB (127.0.0.1:5557)<br/>Topic: 'HUD'<br/>Pozíciók, Árak, Egyenleg"]
        ZMQ_PUSH_Out["ZMQ PUSH (127.0.0.1:5558)<br/>Non-blocking Parancscsatorna"]
    end

    subgraph BridgeBroker ["Bridge & MT5 EA"]
        Bridge["scalper_v6_online_bridge.py<br/>ModifyOrderServer (PULL: 5558)"]
        MQL_EA["Merkava EA (MQL5)<br/>PanelControl_v2_23.mqh<br/>FireControl_v2_25.mqh"]
    end

    ZMQ_SUB_In --> CP
    ZMQ_SUB_In --> PW
    CP --> ZMQ_PUSH_Out
    PW --> ZMQ_PUSH_Out
    ZMQ_PUSH_Out -- "ZMQ PUSH 5558" --> Bridge
    Bridge -- "TCP Socket (Async)" --> MQL_EA
```

### B. Kétirányú Adatfolyam és Protokoll
1. **Bejövő Élő Adatfolyam (ZMQ SUB 5557 - `HUD` topic):**
   - Valós időben fogadja az MT5 nyitott pozícióit (`positions` tömb: ticket, symbol, type, vol, open_price, current_price, profit, sl, tp).
   - Fogadja a számlaegyenleg- és ármozgás-metrikákat (`balance`, `equity`, `floating_pl`, `free_margin`, `spread`).
   - A bejövő tickek alapján a `LiveDataSource` 500 ms-os ütemben frissíti a GUI táblázatot és a statisztikai fejlécet.
2. **Kimenő Parancscsatorna (ZMQ PUSH 5558 ➔ Bridge ➔ TCP ➔ EA):**
   - Non-blocking aszinkron megbízásküldés (`zmq.DONTWAIT`). A bridge automatikusan lezáró sortörést (`\n`) fűz hozzá és továbbítja az EA felé.

### C. Parancs-Szótár (`send_command`)
| Parancs Formátum | Leírás és Akció |
| :--- | :--- |
| `FIRE\|BUY\|lot` | Azonnali Bracket Entry Long irányba (szoros BUY_STOP + BUY_LIMIT). |
| `FIRE\|SELL\|lot` | Azonnali Bracket Entry Short irányba (szoros SELL_STOP + SELL_LIMIT). |
| `FIRE\|BOTH\|lot` | Kétoldali Straddle / Volatilitás kitörési bracket belépés. |
| `CEASE_FIRE` | PÁNIK LEÁLLÍTÁS: Minden nyitott pozíció bracket zárása és összes függő megbízás törlése. |
| `CLOSE_POS\|ticket` | Egy adott pozíció azonnali piaci vagy szűkített bracket zárása. |
| `CLOSE_LOSSES` | BATCH ZÁRÁS: Az összes negatív lebegő eredményű (veszteséges) pozíció azonnali likvidálása. |
| `CLOSE_PROFIT` | BATCH ZÁRÁS: Az összes nyereséges pozíció egyidejű lezárása (profit realized). |
| `CANCEL\|price` | Függő megbízás (Pending Order) visszavonása ár alapján. |
| `MODIFY_POS_SL\|ticket\|sl` | Pozíció Stop Loss szintjének valós idejű módosítása. |
| `MODIFY_POS_TP\|ticket\|tp` | Pozíció Take Profit szintjének valós idejű módosítása. |
| `SET_PARAMS\|lot\|mstart\|mstep\|layers` | EA Grid geometriai paraméterek felülírása a memóriában. |
| `SET_VSLTP\|vtp\|vsl` | Virtuális Stop Loss és Virtual Take Profit szintek beállítása pontokban. |

### D. Komponensek és Ergonómia
1. **Control Panel (`control_panel.py`):**
   - **Live Price Ticker:** 5 instrumentum (US500, XAUUSD, BTCUSD, EURUSD, USDJPY) színezett, azonnali tick-árfolyama.
   - **Végrehajtó Gombok:** Kiemelt vörös/zöld/sárga akciógombok (FIRE, CEASE, BUY, SELL, CLOSE LOSSES).
   - **EA Grid SpinBoxok:** Finomhangolható paraméterek (`Lot Size`, `Mult Start`, `Mult Step`, `Layers`, `Min Dist`, `VTP`, `VSL`).
   - **Statisztikai Sáv:** Valós idejű lebegő P/L, realizált P/L, egyenleg (Balance), tőke (Equity), Margin és Max Drawdown kijelzés.
   - **Gyorsbillentyűk (Shortcuts):** `Ctrl+F` (FIRE), `Ctrl+C` (CEASE), `Ctrl+B` (BUY), `Ctrl+S` (SELL), `Ctrl+L` (CLOSE LOSSES), `Ctrl+P` (Pozíció ablak kapcsoló).
2. **Pozíció Kezelő Ablak (`positions_window.py`):**
   - **11-Oszlopos QTableWidget:** Ticket, Symbol, Type, Vol, Entry, Current, P/L, SL, TP, Trail, Close.
   - **Inline Módosítás:** Közvetlenül a táblázat celláiban szerkeszthető SL/TP szintek (`QDoubleSpinBox`).
   - **Dinamikus Trailing Stop:** Pozíciónként aktiválható csúszó stop védelem.
3. **KDE Plasma 6 Breeze Dark Téma (`breeze_theme.py`):**
   - Modern, szemkímélő sötét felület (`#232629` háttér, `#3daee9` kék akcentus, `#27ae60` nyereség-zöld, `#da4453` riasztás-piros).
   - Rendszertálca (System Tray) integráció: bezáráskor nem áll le, hanem a tray-be minimalizálódik (`close-to-tray`).


### E. Merkava Kontroll Panel: Automatikus Instrumentum-Érzékelés (Auto-Detection)
A Merkava Kontroll Panel (`control_panel.py`) és az adatmotor (`live_data.py`) négylépcsős sziklaszilárd logikával azonosítja az aktív piacot:
1. **1. Szint — Környezeti Változó:** `os.environ.get("INSTRUMENT")` ellenőrzése (pl. `INSTRUMENT=EURUSD`).
2. **2. Szint — ZMQ HUD Állapotcsomag:** Ha fut a Bridge, a beérkező csomag `symbol` mezőjének automatikus átvétele (`data.get("symbol")`).
3. **3. Szint — MT5 Állapotfájl Vizsgálat (`detect_active_symbol_from_mt5`):**
   A terminál `/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/` mappájából beolvassa a `history_init.csv` utolsó gyertya záróárát (`close_p`), vagy a legfrissebb `Merkava_*_v1.10_*.csv` fájlnevet:
   - `close_p > 10000.0` $\implies$ **BTCUSD**
   - $4000.0 \le close\_p \le 9000.0$ $\implies$ **US500**
   - $close\_p < 20.0$ $\implies$ **EURUSD** (5 tizedes árszint, pl. 1.05..1.15)
   - Minden más esetben $\implies$ **XAUUSD** (Arany)
4. **4. Szint — GUI Interaktív Szimbólumváltó:** A fejlécben lévő `QComboBox` (`self.cmb_symbol`) szabadon átkapcsolható, és hívja a `_on_symbol_changed()` rutint.

### F. Instrumentumhoz Igazított Bracket és Grid Skálázás (`apply_symbol_scaling`)
Amikor az instrumentum detektálódik vagy átkapcsolásra kerül, a panel azonnal és automatikusan adaptálja a Bracket és EA Grid paramétereket:

| Instrumentum | Bracket Tizedes & Lépésköz | Bracket Alapérték | Grid Min Dist (`spin_min_dist`) | Kezdő Lot (`spin_lot`) | Megjegyzés / Szabály |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BTCUSD** | 2 dec, step: `0.01 $`, range: 0..999999 | `0.00 $` (**AUTO**) | `4000` pts ($40.00) | `0.01` lot | 1 pt = $0.01. Szabad 0.01 $ finomhangolás. |
| **US500** | 2 dec, step: `0.01 pt`, range: 0..999999 | `0.00 pt` (**AUTO**) | `100` pts ($1.00 index pont) | **`0.10` lot** | **Kritikus:** IC Markets bróker minimum megbízási méret: `0.10` lot! |
| **EURUSD** | **5 dec**, step: `0.00001 p`, range: 0..999 | `0.00000 p` (**AUTO**) | `20` pts (2.0 pip = 0.00020) | `0.01` lot | 5 tizedes Forex pipetta skálázás. |
| **XAUUSD** | 2 dec, step: `0.01 $`, range: 0..999999 | `0.00 $` (**AUTO**) | `100` pts ($1.00) | `0.01` lot | Arany standard skalp geometria. |

### G. Bracket Működési Logika az EA-val
- **AUTO Mód (`bracket_dist = 0.00`):**
  Ha a Bracket SpinBox értéke `0.00` (kijelzés: `AUTO`), a panel egyszerű `FIRE|BUY|{lot}` vagy `FIRE|SELL|{lot}` parancsot küld. Az MT5 oldali `FireControl_v2_25.mqh` és `BracketEntry()` belső logikája veszi át az irányítást: a valós bróker spreadből és a `GetMinStopDistance()` értékből dinamikusan kalkulálja ki a legszűkebb lehetséges Stop+Limit megbízáspárt.
- **Egyéni Távolság Mód (`bracket_dist > 0.0`):**
  Ha a kereskedő explicit értéket ad meg (pl. EURUSD-nél `0.00030 p` vagy US500-nál `1.50 pt`), a panel `FIRE|BUY|{lot}|{bracket_dist}` parancsot továbbít, így az EA pontosan a kért távolságra helyezi el a belépő bracket megbízásokat.
- **Paraméter Szinkronizáció:**
  A grid beállítások bármely módosításakor (`Lot`, `Mult Start`, `Mult Step`, `Layers`, `Min Dist`, `VTP`, `VSL`) a panel a `SET_PARAMS` és `SET_VSLTP` parancsokkal azonnal leküldi az új értékeket az EA belső memóriájába.


### H. Részletes MQL5 OCO Bracket & Grid Algoritmus (`Merkava_Behavioral_Profiler_v3.0_Online.mq5`)

A Python Kontroll Panel és az MQL5 EA közötti végrehajtás a legszigorúbb bróker-szintű garanciákkal valósul meg:

```mermaid
sequenceDiagram
    autonumber
    actor Trader as Scalper / Felhasználó
    participant Panel as Merkava Control Panel (PyQt6)
    participant LiveData as LiveDataSource (live_data.py)
    participant Bridge as Bridge Server (PULL: 5558)
    participant EA as Merkava EA (MQL5)
    participant MT5Broker as IC Markets MT5 Server

    Trader->>Panel: Megnyomja: FIRE BUY (vagy Ctrl+B)
    Panel->>LiveData: add_grid_positions("BUY", bracket_pts)
    Note over LiveData: Ha bracket_pts == 0 -> AUTO mód<br/>Ha bracket_pts > 0 -> Custom távolság
    LiveData->>Bridge: ZMQ PUSH 5558: "FIRE|BUY|0.10|100.0\n"
    Bridge->>EA: TCP Socketen továbbítva (0 ms késleltetés)
    EA->>EA: ProcessChartModifyCommand("FIRE|BUY|0.10|100.0")
    EA->>EA: BracketEntry(direction=+1, lot=0.10, bracket_dist=100.0)

    rect rgb(30, 40, 60)
        Note over EA: Dinamikus Távolság Kalkuláció:<br/>dist = (bracket_dist >= 0.5 * Point) ? bracket_dist : Point<br/>if (dist < broker_min) dist = broker_min<br/>sp = Normalize(Ask + dist, Digits)<br/>lp = Normalize(Bid - dist, Digits)
    end

    EA->>MT5Broker: OrderSend: BUY_STOP @ sp (ticket: ST)
    EA->>MT5Broker: OrderSend: BUY_LIMIT @ lp (ticket: LT)
    EA->>EA: AddBracketPair(ST, LT, dir=+1)

    Note over EA,MT5Broker: OCO (One-Cancels-the-Other) Háttérfigyelő:<br/>CheckBracketEntryOCO() minden ticknél fut
    alt Piaci Ár eléri a BUY STOP-ot (ST kitörés)
        MT5Broker-->>EA: ST pozícióvá vált (függő megbízás megszűnt)
        EA->>MT5Broker: m_trade.OrderDelete(LT) -> LIMIT azonnal törölve!
        EA->>EA: Bracket pár lezárva (kettős kitettség kizárva)
    else Piaci Ár eléri a BUY LIMIT-et (LT visszahúzódás)
        MT5Broker-->>EA: LT pozícióvá vált
        EA->>MT5Broker: m_trade.OrderDelete(ST) -> STOP azonnal törölve!
        EA->>EA: Bracket pár lezárva
    end
```

#### 1. MQL5 Matematikai Távolság- és Árkalkuláció
Az EA a bróker valós idejű kereskedési feltételeit és stop távolságait figyelembe véve kalkulál:
```cpp
double spread = tick.ask - tick.bid;
int stops_level = (int)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL);
double broker_min = (stops_level > 0) ? (stops_level * _Point) : _Point;

double dist = 0.0;
if(bracket_dist >= 0.5 * _Point) {
    // Felhasználói egyéni távolság
    dist = bracket_dist;
} else {
    // AUTO mód: közvetlenül a spread peremére, a legszorosabb csapda
    dist = _Point;
}

// Biztonsági korlátok: soha nem lehet kisebb a bróker StopLeveljénél
if(dist < broker_min) dist = broker_min;
if(dist < _Point) dist = _Point;
```

#### 2. Kétoldali Belépési Szintek (BUY és SELL Bracket)
- **BUY Irány ($dir = +1$):**
  - $\text{BUY\_STOP Ár} = \text{Normalize}(\text{Ask} + dist, \_Digits)$
  - $\text{BUY\_LIMIT Ár} = \text{Normalize}(\text{Bid} - dist, \_Digits)$
- **SELL Irány ($dir = -1$):**
  - $\text{SELL\_STOP Ár} = \text{Normalize}(\text{Bid} - dist, \_Digits)$
  - $\text{SELL\_LIMIT Ár} = \text{Normalize}(\text{Ask} + dist, \_Digits)$
- **Kétoldali Csapda ($dir = 0$ / BOTH):**
  - Egyidejűleg 4 megbízás kerül kihelyezésre (szimmetrikus straddle), két független OCO párban.

#### 3. OCO (One-Cancels-the-Other) Szálbiztos Törlési Garancia
A `CheckBracketEntryOCO()` függvény az EA `OnTick()` ciklusában fut le:
- Amikor az egyik megbízás aktiválódik és piaci pozícióvá alakul (a függő megbízási jegyzékből kikerül), a rendszer nem vár a következő másodpercre: azonnali `m_trade.OrderDelete()` hívással aszinkron módban törli a párját képező ellenoldali limit megbízást.
- Ez garantálja, hogy egy gyors kitörés után bekövetkező hirtelen visszafordulás nem ránt be véletlenül egy ellenirányú limit pozíciót, tisztán tartva a margin fedezetet és a kockázatot.

#### 4. Paraméter Szinkronizáció és Virtuális SL/TP (`SET_PARAMS`, `SET_VSLTP`)
A grid és a virtuális szintek kezelése:
- `SET_PARAMS|lot|mstart|mstep|layers`: Frissíti a `g_panel_lot`, `g_panel_mstart`, `g_panel_mstep`, `g_panel_layers` globális változókat.
- `SET_VSLTP|vtp|vsl`: Beállítja a `g_panel_vtp` (Virtual Take Profit) és `g_panel_vsl` (Virtual Stop Loss) pontértékeket.
- **Virtuális Zárás Előnye:** A virtuális SL és TP szintek nem kerülnek ki a bróker könyvébe (nincs stop-vadászat / stop fishing kitettség). Az EA belső ciklusa ellenőrzi a lebegő eredményt és piaci megbízással (`ExecutePositionClose`) zár, amint az ár eléri a láthatatlan küszöböt.
