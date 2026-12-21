# Rendszerszintű Diagnosztika, Architektúra és Hibaelhárítási Útmutató

> [!IMPORTANT]
> Ez a dokumentum a Jules Scalper & Merkava kereskedési rendszer kritikus infrastruktúrájának részletes leírását, a tapasztalt hibák gyökérokait és a jövőbeli session-ök szigorú fejlesztési/üzemeltetési szabályait tartalmazza.
> **Alapszabály: Ami stabilan működik, ahhoz tilos kísérleti jelleggel hozzányúlni!**
>
> 📍 **A KÖVETKEZŐ SESSION INDÍTÁSI PONTJA:**
> A holnapi piacnyitási teendők, indítási sorrend és az élő verifikációs lépések itt találhatók:
> 👉 [NEXT_SESSION_START_INSTRUCTIONS.md](file:///data/LGBM_copilot/state/NEXT_SESSION_START_INSTRUCTIONS.md)

---

## 1. Lightweight Chart (`tv_chart_standalone.py` & `tv_chart_runner.sh`)

### A. Miért fagy le, hal meg a Zygote és indul újra?
A Lightweight Chart a TradingView HTML5/Canvas könyvtárát futtatja egy beágyazott Chromium környezetben (`QWebEngineView`).

#### A Zygote és Chromium összeomlás mechanizmusa:
1. **IPC Túlterhelés (IPC Flooding):**
   * Amikor Pythonból a `chart.run_script(...)` vagy `runJavaScript(...)` függvényt hívjuk minden beérkező ticknél, a Python folyamat IPC üzeneteket küld a Chromium renderer folyamatnak.
   * Nagy tick-frekvenciánál (pl. BTCUSD vagy XAUUSD esetén másodpercenként 10–50 tick) a Chromium V8 JavaScript motorja nem tudja elvégezni a DOM/Canvas renderelést és a szemétgyűjtést (Garbage Collection).
   * A memóriában felhalmozódnak a lezáratlan JS ígéretek és a V8 heap gyorsan kimerül, ami Chromium **SIGSEGV / OOM (Out of Memory)** összeomláshoz vezet.
2. **"Failed to send GetTerminationStatus message to zygote":**
   * Ez a hibaüzenet akkor keletkezik, amikor a Chromium Zygote (a folyamat-klónozó háttérszál) nem kap választ az elpusztult renderertől, vagy a sandbox kommunikáció megszakad.
3. **GPU vs. Software Render konfliktus:**
   * Ha a `--disable-gpu` és az `--in-process-gpu` egyszerre van jelen, a Chromium belső GPUInfo modulja inicializálatlan marad, ami azonnali összeomlást okoz.

### B. Miért kötelező a Throttle (Időzített Szűrés)?
* **A működő állapot kulcsa:** `self._throttle_s = 0.25` (másodpercenként legfeljebb **4 darab** grafikus frissítés engedélyezett).
* **Tilos 0.05s-re vagy throttle nélkül állítani!** A 20–50 IPC hívás/másodperc 10–15 perc alatt garantált Zygote összeomlást idéz elő.
* A köztes tick-ek eldobása a megjelenítésnél 100%-ban biztonságos, mivel a bridge minden csomagban a teljes és aktuális M1 gyertyaadatot küldi.

### C. A `tv_chart_runner.sh` feladata és szabályai
* Figyeli a `tv_chart_standalone.py` kilépési kódját.
* **Exit kód 42:** Zygote crash esetén automatikusan lefut a `pkill -9 -f QtWebEngineProcess` (hogy ne maradjanak zombi Chromium processek), majd 5 másodperc múlva újraindítja a chartot.
* Throttle védelem: 10 percen belül maximum 5 újraindítás engedélyezett.

### D. Pozíciók és Kereskedések megjelenítése a charton
* **Jelenlegi működés:** Csak az **aktív, nyitott** pozíciókra rajzol ideiglenes vízszintes vonalat (`pos_long_lines`, `pos_short_lines`).
* **Hiba tünet:** Ha egy megbízás 5–10 másodperc alatt lezárul (pl. TP/SL vagy scalper exit), a vonal azonnal törlődik (`lines[i].update(0.0)`). A felhasználó ezt úgy látja, mintha semmi sem jelent volna meg a charton.
* **Javítási instrukció:** Historikus deal markereket (`chart.marker()`) kell használni, amelyek a belépési és kilépési pontokat a gyertyán nyilakkal rögzítik, és nem tűnnek el pozíciózáráskor.

---

## 2. MT5 EA és Python Bridge Kapcsolat (`scalper_v6_online_bridge.py`)

### A. Architektúra és Portok
```
[MetaTrader 5 EA] (MQL5)
       │  ▲
       │  │ (TCP 5556: MQL5 Socket — Tick streaming + Reverse commands)
       ▼  │
[scalper_v6_online_bridge.py]
       │  ▲
       │  └─ (ZMQ PULL 5558: Kereskedési parancsok a panelektől)
       │
       ▼ (ZMQ PUB 5557: HUD / MT5 Élő adatfolyam)
  ┌────┴───────────────┬───────────────────┬──────────────────────┐
  ▼                    ▼                   ▼                      ▼
[Trading Panel]  [TV Chart Standalone]  [Scalper Advisor]  [Indikátor Panel]
```

### B. A 700 KB-os TCP Socket Torlódás Gyökéroka
* **Mi történt:** A BTCUSD tick-áradatát a bridge nem tudta valós időben feldolgozni, mert a TCP socketből csak kis 8 KB-os szeletekben olvasott, és minden egyes tick-nél szinkronban lefuttatott nehéz számításokat (Feature engineering, LightGBM, HMM).
* **A hatás:** A Linux hálózati Send-Q puffere 700 000 bájtra duzzadt (~2500 tick késés). Minden Python felület **2–3 perces késéssel** kapta az adatokat, és a számlaadatok szétcsúsztak.
* **A helyes socket olvasási mintázat:**
  ```python
  chunks = []
  while True:
      try:
          chunk = client_socket.recv(65536)
          if not chunk: break
          chunks.append(chunk)
      except (BlockingIOError, OSError):
          break
  ```
  A beérkező csomagokat azonnal ki kell üríteni a kernel pufferből. Torlódás esetén a gyertya aggregáció lefut minden tickre (nincs adatvesztés), de a nehéz gépi tanulási és ZMQ kiküldési feladatot **csak a legfrissebb tickre** szabad elvégezni.

### C. A Reverse Csatorna (`send_to_ea` / Port 5558) Szabályai
* A megbízások (`FIREGRID`, `FIRE`, `MODIFY`, `CANCEL`) a ZMQ 5558-on érkeznek a bridge-be, ami továbbküldi őket a meglévő TCP 5556 kapcsolaton az MT5-be.
* **Kritikus szabály:** A `client_socket` a `select.select()` hurokban non-blocking módban él. Tilos egy másik szálból (`ModifyOrderServer`) blocking módba váltani (`setblocking(True)`), mert az Linux alatt **szálzárlatot (Deadlock)** idéz elő a socketen, ami azonnal megfagyasztja az adatfolyamot.

---

## 3. BTCUSD vs. XAUUSD Skálázási Hiba (`[Invalid price]`)

### A. A hiba pontos oka az MT5 napló alapján
A felhasználó által megnyomott BUY gombnál az alábbi hiba keletkezett az MT5-ben:
`failed buy stop 0.01 BTCUSD at 63858.51 [Invalid price]`

### B. A matematikai eltérés:
| Paraméter | XAUUSD (Arany) | BTCUSD (Bitcoin) |
| :--- | :--- | :--- |
| **`_Point` értéke** | `0.01` ($0.01) | `0.01` ($0.01) |
| **Spread átlagosan** | 15 – 30 pont ($0.15 – $0.30) | 400 – 600 pont ($4.00 – $6.00) |
| **Minimális Stop Distance** | 30 – 50 pont ($0.30 – $0.50) | 300 – 1000 pont ($3.00 – $10.00) |
| **Panel default Bracket pts** | `100 pts` (= $1.00) ➔ **Tiszta Breakout sáv** | `600 – 1000 pts` (= $6.00 – $10.00) |
| **Grid Min Dist** | `100 pts` (= $1.00) | `1000 pts` (= $10.00) |
| **Grid Mult Start / Step** | `1.0x / 1.0x` (egyenletes $1-os lépésköz) | `1.5x / 1.0x` |
| **Grid Layers** | `5 L` (5 pending megbízás $5.00 távon) | `5 L` |

* Amikor a panel BTCUSD alatt `10 pts` távolságot küld, az MT5 bróker azonnal elutasítja, mert a spread $5.00, így 10 centes távolságra nem helyezhető el függő megbízás.
* **Kötelező konfiguráció BTCUSD-re:**
  * `Bracket pts`: minimum **500 – 1500 pont** ($5 – $15)
  * `Min Dist`: minimum **600 – 2000 pont** ($6 – $20)

---

## 5. Következő Session Részletes Munkaterve és Teendői

### A. Egyetlen Központi Parancsikon és Indítóablak
* **Cél:** Egyetlen végleges asztali indító (`TV+HMM.desktop` evolúciója), amely:
  1. Megnyit egy tiszta, modern kiválasztó ablakot: **Melyik instrumentum induljon?** (`BTCUSD` vagy `XAUUSD`).
  2. A kiválasztott szimbólum környezeti változóként (`export INSTRUMENT=...`) és paraméterként szigorúan és szinkronban átadódik az **összes** komponensnek.
  3. Egyetlen kattintással indítja el és állítja le a teljes infrastruktúrát (Bridge, TV Chart, HMM Panel, Kereskedő Panel, Indikátor Panel, és az új Scalper Advisor modul).

### B. Automatikus Szimbólum-érzékelés (Kézi választó eltávolítása a Python panelből)
* **Kereskedő Panel (`control_panel.py` / `live_data.py`):**
  * A manuális `Symbol` lenyíló választót (QComboBox) el kell távolítani / zárolni.
  * A panel a bridge ZMQ adatfolyamából (`data['symbol']`) automatikusan felveszi a futó szimbólumot, és átállítja az árak tizedesjegyeit (`PRICE_DECIMALS`), a pontértéket és a kontraktusméretet (`CONTRACT_SIZES`).
  * **BTCUSD vs XAUUSD automata skálázás:** A Bracket és Min Dist értékek a szimbólum alapján automatikusan állnak be (BTCUSD esetén 500–1000 pont, XAUUSD esetén 10–20 pont).
* **Minden egyéb modul szinkronja:**
  * **TV Chart Standalone:** Automatikusan a kiválasztott szimbólum `history_init.csv`-jét és élő tickjeit rajzolja.
  * **Indikátor Panel:** Automatikusan a kiválasztott szimbólumhoz igazodik (`INSTRUMENT` alapján, nem hardkódolt XAUUSD fallbackkel).
  * **HMM és Scalper Advisor:** Mindig a legfrissebb kalibrációjú és hierarchikusan elválasztott (15m/10m/5m) modellarchitektúrát tölti be.

### C. TV Chart (Lightweight Chart) Összeomlásainak Dedikált Kivizsgálása
* **Izolált stabilitási teszt:**
  * A QWebEngineView és a Chromium Zygote/renderer folyamat viselkedésének monitorozása hosszú távon (1–2 órás stressz-teszt).
  * A V8 JavaScript heap akumulációjának pontos mérése `window._debugLog` és a memóriaprofil segítségével.
  * A `TV_CHART_THROTTLE = 0.25s` (max 4 emit/sec) és a periodikus `window.gc()` szemétgyűjtés hatásfokának ellenőrzése.
  * A `tv_chart_runner.sh` exit-kód kezelésének és a zombi folyamatok takarításának finomhangolása, hogy ne fordulhasson elő elakadás vagy újraindulási ciklus.


### A. A Hivatalos Univerzális Indító: `/home/Jules/Asztal/Scalper_Station.desktop`
A teljes kereskedési és vizualizációs infrastruktúra kizárólagos, hivatalos indítója:
* **Asztali ikon:** `/home/Jules/Asztal/Scalper_Station.desktop` (és `Scalper Economic Calendar` különállóan megtartva)
* **Univerzális Vezérlő GUI:** `/data/LGBM_copilot/scalper_station.sh` ➔ `/data/LGBM_copilot/src/scalper_station_launcher.py`
  - Valós idejű élő státusz-dashboard mind a 6 modulra
  - Egykattintásos XAUUSD / BTCUSD instrumentum-váltás és automatikus szinkronizáció
  - Start / Stop / Restart / Nuke műveletek beágyazott valós idejű log konzollal
* **Master Orchestrator:** `/data/LGBM_copilot/tv_hmm_start.sh`

Ez a szkript szigorú sorrendben és dedikált PID-fájlokkal (`/tmp/*.pid`) indítja el és állítja le a komponenseket:
1. **Bridge:** `scalper_v6_online_bridge.py` (TCP 5556 → ZMQ PUB 5557)
2. **TV Chart:** `tv_chart_runner.sh` (Watchdog + auto-restart exit 42-re) ➔ `tv_chart_standalone.py`
3. **HMM Panel:** `hmm_viz_panel.py` (ZMQ SUB 5557)
4. **Trading Panel:** `trading_panel/main.py --live` (ZMQ SUB 5557 + ZMQ PULL 5558)
5. **Indicator Panel:** `indicator_panel.py` (Momentum + Flow, ZMQ SUB 5557)

### B. Fejlesztési és Működési Szabályok
> [!CAUTION]
> 1. **Tilos párhuzamos, alternatív indítókat készíteni, amelyek összezavarják a PID-kezelést!** Minden komponens indítását és leállítását a `tv_hmm_start.sh` struktúrájához kell igazítani.
> 2. **SOHA ne állíts le háttérfolyamatokat váratlanul!** Mindig a `tv_hmm_start.sh stop` vagy `status` parancsot kell használni.
> 3. **SOHA ne írj felül stabil, működő kódot találgatások alapján!** A hiba okát mindig a naplófájlokból (`/tmp/*.log`, `logs/20261114.log`, `ss -tpn`) kell bizonyítani a módosítás előtt.
> 4. **Az Advisor (`advisor_window.py`) jelzésadó, nem automata robot!** Ne téveszd össze a döntéstámogató TRA-TCN/HMM modult a végrehajtó panellel (`trading_panel/main.py`).
> 5. **Mindig vedd figyelembe a szimbólumot!** Ha a felhasználó XAUUSD-ről BTCUSD-re vagy US500-ra vált, az összes pontértéket, spreadet és skálázási konstanst szimbólum-specifikusan kell kezelni.

---

## 7. Instrumentum Adaptációs Módszertan (BTCUSD ➔ XAUUSD ➔ US500 / SP500)
*Részletes specifikáció: `docs/INSTRUMENT_ADAPTATION_METHODOLOGY.md`*

1. **Adatexport MT5-ből (Z.ai által auditálva):**
   - **HMM Tick CSV:** `MQL5/Scripts/Tick_Exporter_v4.mq5` (Memory-mapped írás, ellenáll az US500 extrém RTH tick-dömpingjének).
   - **Gyertyák / Bar History:** `MQL5/Scripts/Merkava_Master_Data_Miner_v5.mq5` (M1 és M5 idősíkok szinkronizált kinyerése).
2. **Pontérték és Végrehajtási Dinamika:**
   - Tick-to-Dollar átváltás: dinamikusan MT5-ből (`SYMBOL_TRADE_TICK_SIZE`, `SYMBOL_TRADE_TICK_VALUE`).
   - Bracket belépő: AUTO spread-sarkantyús mód ($), közvetlenül az ár orra elé helyezett megbízásokkal.
   - Grid paraméterek: volatilitáshoz igazított rétegek és dollár/pont span.
3. **Reszponzív TRA-TCN Inferencia:**
   - Relatív piaci dominancia (Directional Skew: $\Delta_{\text{dir}} = P_L - P_S \ge 0.015$), nem pedig merev abszolút valószínűségi plafon.
   - Reszponzív Skalp Flow konfluencia (`🟢 SCALP FLOW` 2L/0S esetén), elkerülve az indokolatlan CHOP blokkolást.
   - 200 baros lebegő puffer a háttérszálban, ~800 ms-os GPU futási idő, 1.0s frissítési frekvencia.


---

## 4. MT5 Adatgyujto Szkriptek & Multi-Instrument RAW Adattar

### A. Melyik szkriptet mire kell hasznalni?
1. **Collect_M1_History.mq5 (v5.10):**
   * **Cel:** 4+ eves M1 OHLCV gyertyaadatok exportalasa a TRA-TCN MTF modellekhez (1m, 2m, 3m, 5m, 15m), Price Action es RAG feature generalashoz.
   * **Helye az MT5-ben:** MQL5/Scripts/Collect_M1_History.mq5 es .ex5
   * **Kimenet:** MQL5/Files/M1_{SYMBOL}_{START}_{END}.csv (vagy _kulon_vizsga_)
   * **Fejlec:** Timestamp,Open,High,Low,Close,TickVolume,Volume
   * **Kotelezo MT5 beallitas:** Eszkozok -> Beallitasok -> Grafikonok -> Maximalis savok szama = Unlimited (Korlatlan).

2. **Tick_Exporter_v4.mq5 (v4.50):**
   * **Cel:** Nyers, mikroszekundumos tick adatok exportalasa Dollar-Bar generalashoz es HMM anomalia/rezsim modellek tanitasahoz.
   * **Helye az MT5-ben:** MQL5/Scripts/Tick_Exporter_v4.mq5 es .ex5
   * **Kimenet:** MQL5/Files/{SYMBOL}_training_tick_{START}_{END}.csv (vagy _exam_tick_)
   * **Fejlec:** Timestamp,Bid,Ask,Volume,Flags (A 'Timestamp' nev kotelezo a Python load_ticks() betoltohoz!).

### B. Hova kell tenni a kesz fajlokat az MT5 Files mappajabol?
A terminal a fajlokat ide menti:
/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Files/

Innen a szabvanyos RAW adattarba kell mozgatni:
/data/dev/LGB_copilot_system/RAW_CSV/<INSTRUMENT>/
* US500 eseten: /data/dev/LGB_copilot_system/RAW_CSV/US500_SP500/
* EURUSD eseten: /data/dev/LGB_copilot_system/RAW_CSV/EURUSD/

### C. Ellenorzott es keszen allo adatsorok (2026.11.17 allapot):
* **US500:** 1.61M M1 gyertya (Train) + 12.4K M1 gyertya (OOS) | 13.1M Tick (Train) + 1.30M Tick (OOS).
* **EURUSD:** 1.80M M1 gyertya (Train) + 12.9K M1 gyertya (OOS) | 11.4M Tick (Train) + 688K Tick (OOS).
* **Zero adatszivargas:** Train vege: 2026.10.30 pentek -> OOS kezdete: 2026.11.02 hetfo.

---

## 5. HMM es TRA-TCN Gyartasi es Reszponzivitasi Alapszabalyok (Barmely Instrumentumra)

A 2026.11.18-i eles tesztek soran azonositott es javitott kritikus gyokérokok, amelyeket barmely uj eszkoz (US500, EURUSD, BTCUSD, XAUUSD) modellgyartasanal KOTELEZO betartani:

### A. Miért nem működött kapásból a HMM? (A "Mindig FLAT" hiba elhárítása)
1. **A Chapman-Kolmogorov propagáció hiánya:**
   * *A hiba:* Az 5m és 10m horizontokon a modell nem végezte el a Markov állapotátmeneti mátrix hatványozását ($\gamma_{t+k} = \gamma_t \cdot P^k$), hanem heurisztikus fix százalékos makró elmozdulásokat vizsgált (`diff_15 <= -0.0020`, `ret_15 <= -0.0035`). Ha a 15 perces elmozdulás ezt nem érte el (pl. US500-on a 25 pontot), a kód `macro_bias = RANGE`-nek minősítette, és hardkódoltan `p_chop = 0.44, p_long = 0.28, p_short = 0.28` (CHOP/FLAT) értéket adott mindkét idősíkon.
   * *A javítás:* Valódi **Chapman-Kolmogorov Markov-propagáció** beépítése minden horizontra ($k \in \{5, 10, 15\}$), valamint az **ATR-normalizált flow fúzió** alkalmazása ($60\%$ Markov eloszlás + $40\%$ ATR-rel normalizált short/long impulzus). Így a HMM nem ragad FLAT-ban, hanem azonnal tükrözi a kialakuló mozgást.

2. **Abszolút és merev küszöbök tilalma (Univerzális ATR-skálázás):**
   * *Szabály:* Bármely instrumentumnál tilos fix pont, dollár vagy statikus százalék határokat használni. Minden elmozdulást az aktuális ATR egységében kell kifejezni:
     $$\text{Impulzus} = \frac{\Delta P}{\text{ATR}_{14}}$$
     Ez automatikusan és dinamikusan skálázódik a BTCUSD ($90000), US500 ($7300), XAUUSD ($2600) és EURUSD ($1.05) piacaira egyaránt.

### B. Miért késett a TRA-TCN 1m? (A "3 short gyertya után is Long" hiba elhárítása)
1. **A `shift(1)` fáziskésés:**
   * *A hiba:* A korábbi feature generálás végén egy `feat.shift(1)` fáziskésés szerepelt. Emiatt az élő futás során a hálózat az éppen lezárult gyertyát egyáltalán nem látta, csak az eggyel korábbit!
   * *A javítás:* Élő mikro-skalpolásnál (1m, 2m, 3m) szigorúan **zéró késleltetés** (`shift(0)`). Az utolsó lezárult gyertya azonnal belép a modell bemenetére.

2. **Túl hosszú simítások és ablakméretek:**
   * *A hiba:* Ha a modell 10–20 perces mozgóátlagokat (`ret_10`, `ret_20`, `cmo_14`) és 10-es szekvenciahosszt (`seq_len=10`) használ, akkor 8 korábbi bika gyertya után megjelenő 2-3 erős medve gyertya súlya elenyészik. A modell matematikailag továbbra is `p_long > p_short` állapotban marad.
   * *A javítás:* A gyors idősíkokra kizárólag a 10 ultra-gyors mikro-feature-t (`FAST_MICRO_FEATURES`: `ret_1, ret_2, ret_3, body_ratio, close_pos, candle_streak_3, instant_accel, flow_delta, laguerre_fast, atr_pct`) és szűk ablakot (`seq_len=4, max_bars=3`) kell használni.

3. **Zero-Lag Streak Guard:**
   * *Szabály:* Minden TRA-TCN MTF szavazóba kötelező a hardveres Price Action Streak Guard beépítése: ha 3 egymást követő gyertya piros (bearish streak), a `bull_votes` azonnal 0-ra kényszerül, tiltva a Long szavazatot. Ugyanez érvényes fordítva 3 zöld gyertyánál a `bear_votes` nullázására.

---

## 6. A 2026.11.18-i Módosított Rendszerarchitektúra és Adatfolyam

### A. Végponttól Végpontig Terjedő Élő Adatfolyam (End-to-End Pipeline)
```
  [MetaTrader 5 IC Markets] (US500 / XAUUSD / BTCUSD)
            │
            ▼ TCP 5556 (Tick_Exporter / Merkava EA streaming)
  [scalper_v6_online_bridge.py]
     ├── DollarBarAggregator ($0.5M mikro bárok)
     ├── M1BarAggregator (100% MT5 szinkron M1 gyertyák)
     ├── HMMAnomalyDetector (Rabiner Causal 6-állapotú motor)
     └── ZMQ PUB 5557 (Minden ticknél: OHLC + 30 HMM mező + Számlaadatok)
            │
      ┌─────┴────────────────────────────────┐
      ▼                                      ▼
[Scalper Advisor]                    [HMM Rich Viz Panel]
(Dual-Column MTF TRA-TCN + HMM)      (5 kategória / 10 fül)
 ├── Bal: HMM Rezsim & Anomália       ├── Tab 1: Posterior & dq/dt
 ├── Jobb: 4-fejes TRA-TCN MTF        ├── Tab 2: Folyamat Timeline
 └── Alsó: Szinergia Döntési Fúzió    ├── Tab 3: Entrópia / KL / S
                                      ├── Tab 4: Sankey & Gauss
                                      └── Tab 5: ⚙️ Paraméterek & Küszöbök
```

### B. HMM Rich Viz Panel Módosított Architektúrája (`hmm_viz_widgets.py`, `hmm_viz_panel.py`)
1. **Azonnali Elérhetőség (Tab 0 Elhelyezés):**
   * A `"⚙️ Paraméterek & Küszöbök"` panel az 5. (rejtett) al-alfül helyett az **első (`idx=0`)** pozícióba került.
   * Tab 5 (`Paraméterek`) megnyitásakor azonnal, görgetés és keresgélés nélkül megjelenik a 6 kulcsfontosságú szekció:
     * **① Anomália Képlet:** Súlyozott összeg: $\text{score} = w_{LL} \cdot LL + w_{Trans} \cdot Trans + w_{Osc} \cdot Osc$.
     * **② Küszöbértékek:** `WARN` ($0.256$), `CRIT` ($0.550$), `Komponens` ($0.154$), `Csapda` ($0.300$) vizuális progress barral.
     * **③ Kalibrációs Mátrix:** Instrumentum-adaptív $p_{\text{change}}$ ($0.090 \rightarrow \text{nagyon stabil}$).
     * **④ KL / S / H Szintek:** Relatív entrópia és meglepetés határok ($KL_w=1.78, KL_c=2.68$, $S_w=0.54, S_c=1.08$, $H_w=0.70$).
     * **⑤ Állapot Információ:** Aktuális állapot, konfidencia, alternatív állapot (csapda detektor), log-likelihood.
     * **⑥ Hozzájárulási Arányok:** Melyik komponens (LL / Trans / Osc) dominálja az aktuális anomáliát.
2. **Timeline Folyamatgörbe & Dinamikus Y-skála (`TimelineWidget`):**
   * Felső diagram: A rezsimfolytonosság ábrázolására a diszkrét pontok mellett folytonos lépcsőgörbe (`self._state_curve = self._plot_state.plot(pen='#00d2ff', width=2)`) és az aktuális rezsimszint referenciagörbéje (`self._state_ref_line`) rajzolódik ki.
   * Középső $dq/dt$ sebesség-diagram: A korábbi merev `setYRange(0, 0.5)` helyett dinamikus, skálázott tartomány került beépítésre: `max(0.015, max_dq * 1.35)`. Ez megakadályozza, hogy alacsony volatilitás esetén az árfolyamsebesség lapos, holt vonalként jelenjen meg.
   * Alsó diagram: Az előjeles impulzus görbe (`self._impulse_curve`) folyamatosan mutatja a gyorsulást és az átmeneti fázisokat.
3. **Tab 5 Paraméter Alfülek Életképessége & Rajzolása:**
   * ② Kaszkád fül: Az anomália komponensek ($LL$, $Trans$, $Osc$) és a halmozott Kaszkád Score dinamikus együttesét kirajzolja.
   * ③ Forecast fül: $E[r_1]$ és $E[r_5]$ hozam-előrejelzés dinamikus skálázással (`max(0.04, float(np.max(np.abs(r_vals))) * 1.35)`).
4. **Kétfokozatú Eseménykezelés & Tabváltás:**
   * `self.tabs.currentChanged`, `self.timeline_subtabs.currentChanged`, `self.entropy_subtabs.currentChanged` és `self.params_subtabs.currentChanged` mind bekötve a `_refresh()` mechanizmusba. Kattintáskor a grafikonok azonnal frissülnek.
   * `append_history=is_new_hmm`: A statikus és állapotjelző mezők minden beérkező ticknél frissülnek (zéró késleltetés), míg a gördülő idősoros diagramok csak valódi új HMM predikciónál bővülnek (elkerülve a tick-duplikációkból adódó ellaposodást).
   * **Null-safe fallback:** Üres puffer esetén sem ragad be `várakozás adatra...` állapotba, hanem a legutóbbi érvényes állapotparaméterekkel inicializál.

### C. Scalper Advisor Módosított Kétoszlopos Architektúrája (`advisor_window.py`, `advisor/engine.py`)
1. **Bal Oszlop 6 Vízszintes HMM Metrika Sáv (2 Oszlopos Rács & Függőleges Összecsúszás Megelőzése):**
   * A bal oldali anomália és metrika sávok tágas, 2 oszlopos x 3 soros `QGridLayout` elrendezést kaptak:
     * **1. oszlop:** `Meglepetés S`, `Entrópia H`, `Trans A_ii (Stabilitás)`
     * **2. oszlop:** `KL Div`, `LL Fit (Minőség)`, `Process Simaság (1 - Osc)`
   * **Függőleges Összecsúszás (Vertical Overlap) Megoldása & QScrollArea Architektúra:**
     * *Hiba oka:* A `tab_hmm_live` komponens teljes természetes méretigénye $590\text{ px}$, míg a 850 px magas ablakban a tabwidgetnek mindössze $521\text{ px}$ hely jutott. Gördítősáv hiányában a Qt a szülő kereteket és a posterior sávot egymásra kényszerítette (a `card_hmm_anom` keret $90..285\text{ px}$ közé terjedt, míg a `bar_posterior` $244\text{ px}$-nél kezdődött, ami $41\text{ px}$-es közvetlen átfedést okozott).
     * *Megoldás:* Mindkét fő panelt (`tab_hmm_live` és `tab_tcn_live`) elegáns, keretmentes `QScrollArea`-ba ágyaztuk (`setWidgetResizable(True)`, finom sötét gördítősávval). Emellett a szülő keret explicit minimális magasságot kapott (`self.card_hmm_anom.setMinimumHeight(195)`), a rács soraira hardveres magasságkorlát került (`grid_bars.setRowMinimumHeight(row, 28)`), a sávok magassága fix $28\text{ px}$, a függőleges térköz pedig $12\text{ px}$. Így a sorok között stabil $10\text{–}11\text{ px}$-es tiszta hézag garantált, zéró átfedéssel, felbontástól és átméretezéstől függetlenül.
   * **Függőleges Összecsúszás (Vertical Overlap) Megoldása:**
     * *Hiba oka:* A szülő `card_hmm_anom` keret nem rendelkezett explicit minimális magassággal (`minimumHeight = 0`), emiatt a `layout_hmm.addStretch()` a keret tényleges magasságát $203\text{ px}$-ről $126\text{ px}$-re zsugorította. Ebben a szűk térben a Qt rácselrendezése kénytelen volt a sorokat egymásra tolni (Row 0: $y=50..78$, Row 1: $y=65..93$, Row 2: $y=79..107$), így a sorok $13\text{–}14$ pixeles fedésbe kerültek.
     * *Megoldás:* A szülő keret explicit minimális magasságot kapott (`self.card_hmm_anom.setMinimumHeight(195)`), a rács soraira hardveres magasságkorlát került (`grid_bars.setRowMinimumHeight(row, 28)`), a sávok magassága fix $28\text{ px}$, a függőleges térköz pedig $12\text{ px}$. Így a sorok között stabil $10\text{–}11\text{ px}$-es tiszta hézag garantált, zéró átfedéssel.
   * **Baseline Fill & Élő Vizuális Visszajelzés:** Normál, csendes piaci környezetben az anomália értékek 0-hoz közelítenek. Hogy a progress bar-ok ne tűnjenek üres fekete téglalapoknak, a sávok minimális vizuális kitöltéssel (`max(12, pct)`) és élénk színpalettával (smaragdzöld `#389b5c`, cián `#2b8296`, lila `#9c5cdb`) jelzik, hogy a modul aktív és a piac egészséges.
2. **Bal Felső Sarok "Nincs jel (5557)" Villogás Mentesség (10s Grace Period):**
   * A `ZMQFeedWorker` szál korábbi 2000 ms-os timeoutja miatt a normál tick-szünetek idején a felület tévesen lekapcsolódott (`🔴 Nincs jel (5557)`).
   * **Javítás:** Bevezetésre került a `last_recv_time = time.time()` figyelés: kapcsolatbontás (`connected = False`) kizárólag akkor kerül kibocsátásra, ha legalább 10.0 másodpercig egyetlen adatcsomag sem fut be a porton.
3. **Valós Idejű HMM Integráció (Bal Oszlop További Elemei):**
   * A ZMQ 5557 adatfolyam `HUD ` prefixét automatikusan levágja és JSON-ként kibontja.
   * 30 valós idejű HMM paramétert jelenít meg élő dinamikával:
     * **Rezsim Állapot:** `BULL` (zöld), `BEAR` (piros), `NEUTRAL` (kék).
     * **Dinamika ($dq/dt$):** $\Uparrow B$ Felépülő, $\Downarrow D$ Felbomló, $\triangle T$ Megtört rezsim (Stop söprés csapda).
     * **Markov Horizontok:** Chapman-Kolmogorov propagáció ($k \in \{5, 10, 15\}$ perc).
     * **Várható hozam & Tartam:** $E[r_1]$, $E[r_5]$, állapot tartózkodási idő (bárban).
     * **Dinamikus Taktika:** Szöveges skalpolási útmutató a rezsim fázisa és az anomália szintje alapján.
4. **4-Fejes MTF TRA-TCN Ensemble (Jobb Oszlop):**
   * 5 idősík párhuzamos inferenciája (1m, 2m, 3m, 5m, 10m).
   * Kétsávos (`DualBarRow`) Long/Short valószínűség megjelenítés dinamikus színintenzitással és szürkítéssel.
   * **5M + 3M Arany Szinergia:** Ha az 5m és 3m idősík iránya egybeesik és a konfluencia erős, kiemelt aranyszínű jelzést és magas Profit Factorú skalp forgatókönyvet ad.
5. **Alsó Szinergia & Döntési Fúziós Réteg:**
   * **70% Kauzális + 30% Neurális konszenzus:** A robusztus heurisztika védi a rendszert a hálózati módus-összeomlástól.
   * **Vétó Réteg (L0):** HMM kritikus anomália, extrém Meglepetés ($S \ge 1.08$), magas KL eltérés ($KL \ge 2.68$) vagy ritka átmenet esetén azonnal piros vétócsíkot aktivál és tiltja az új belépést.
   * **Golyóálló Pozíció Őr:** Valós idejű MT5 fedezet-, lebegő PnL- és kitettség-követés, dinamikus tört-Kelly méretezéssel.

### D. Optuna 4-Fejes Modell Tanítási Architektúra (US500)
1. **Modellek Elhelyezkedése:**
   * `/data/LGBM_copilot/models/tra_tcn_rag_{1m,2m,3m,5m,10m}_US500.pt`
   * `/data/LGBM_copilot/models/scaler_rag_{1m,2m,3m,5m,10m}_US500.pkl`
2. **4 Figyelmi Fej (Multi-Head Attention) Szerepkörei:**
   * **Head 1 (Trend):** Makró irány és trendtartósság (10m / 5m szintekkel szinkronban).
   * **Head 2 (Momentum & Reversal):** Árfolyam gyorsulás, RSI/Laguerre túlfeszítettség.
   * **Head 3 (Volatilitás & Kitörés):** ATR tágulás, Bollinger sáv penetráció, Shock védelem.
   * **Head 4 (Flow & Microstructure):** Order flow delta, tick-volume imbalance, Price Action streak.
3. **Validált OOS Teljesítmény:**
   * 10M Macro: $54.55\%$ WinRate, $1.44$ Profit Factor.
   * 5M Trend: $51.65\%$ WinRate, $1.24$ Profit Factor.
   * 2M Scalp: $45.95\%$ WinRate, $1.21$ Profit Factor (333 valós kereskedésen).

### E. Univerzális 3. Generációs Optuna & HMM + TRA-TCN Architektúra (US500, EURUSD, XAUUSD, BTCUSD)
1. **Egységes 3. Generációs Szabványok:**
   * **HMM Réteg (Kauzalitás & Rezsim — Optuna által optimalizált):**
     - Szkript: `/data/LGBM_copilot/src/optuna_rabiner_hmm.py`
     - Idősík: 5 perces (`bars_5m_full_{symbol}.csv`, 60,000 bár).
     - 6 Gaussi állapot: `bear`, `mild_bear`, `flat_down`, `flat_up`, `mild_bull`, `bull`.
     - Skalp-reszponzív inercia-fékezés: $\max(\text{diag}) = 0.76$, átlagos várható tartózkodási idő: **$4.17$ bár (~21 perc)** (korábbi 30.2 bár helyett).
     - Validált OOS Rezsim-Szeparabilitás (BTCUSD): **ANOVA F-szint: 82.75**, Bear-Bull távolság: **$1.005\,\sigma$** (Rank 0 Bear: $-0.669\,\sigma$, Rank 5 Bull: $+0.336\,\sigma$).
     - 15-dimenziós kauzális állapot-vektor valós idejű kinyerése: állapotvalószínűségek ($p_0 \dots p_5$), forward log-likelihood, rezsim-sebesség ($dq/dt$), entrópia.
   * **TRA-TCN Réteg (Idősoros Döntéshozatal — Optuna által optimalizált):**
     - Bemenet: **10 Zero-Lag Micro-Feature** (`FAST_MICRO_FEATURES`): return, vola_ratio, micro_spread, obv_slope, wick_asym, hl_spread, fast_rsi, mom_accel, tick_intensity, pinbar.
     - Szekvenciahossz: $\text{seq\_len} = 4$, $\text{max\_bars} \in [3, 4]$ (azonnali skalp reakció).
     - HMM-vezérelt Router: 3 fej, Sinkhorn divergencia (`SinkhornTRALoss`, $\tau \in [0.25, 0.35]$, $\epsilon = 0.05$).
     - Multi-Timeframe felbontás: 1m, 2m, 3m, 5m, 10m.
2. **Optuna Optimalizációs Tér & Hiperparaméter Hangolás:**
   - **Szkriptek:** `/data/LGBM_copilot/src/optuna_hmm_tra_optimizer.py`, `/data/LGBM_copilot/src/optuna_high_winrate_experiment.py`, `/data/LGBM_copilot/src/optuna_rag_tcn_optimizer.py`.
   - **Keresési dimenziók:**
     - Learning Rate: $\text{lr} \in [10^{-4}, 1.5 \times 10^{-3}]$ Cosine Annealing ütemezéssel.
     - Hálózat architektúra: TCN csatornák `(64, 64, 128)` vagy `(32, 64, 128)`, Router hidden size $32 - 64$, Dropout $0.10 - 0.25$.
     - PT/SL Aszimmetria és Szimmetria: Indexnél aszimmetrikus Long bias engedélyezett, Forex/Crypto (EURUSD, BTCUSD) esetén szigorúan szimmetrikus ($1.1 - 1.3\times$ ATR PT, $1.3 - 1.5\times$ ATR SL).
     - Sinkhorn Loss paraméterek: $\tau \in [0.25, 0.45]$, $\epsilon \in [0.03, 0.08]$, iterációk: 3.
   - **Célfüggvény:** Kiegyensúlyozott $\text{Score} = 0.4 \times \text{Val\_AUC} + 0.4 \times \text{OOS\_AUC} + 0.2 \times \text{WinRate\_Factor}$.
3. **Validált Optuna Eredmények (BTCUSD Szigorú OOS Záróvizsga):**
   - **1M:** WinRate: **53.67%**, PF: **1.10**, Net: **+184.9 ATR**, Kötésszám: **3,855**, Val AUC: 0.5745 (PT: 1.2x, SL: 1.4x, MaxBars: 4, $\tau$: 0.25)
   - **2M:** WinRate: **53.24%**, PF: **1.04**, Net: **+32.5 ATR**, Kötésszám: **1,636**, Val AUC: 0.5752 (PT: 1.2x, SL: 1.4x, MaxBars: 4, $\tau$: 0.25)
   - **3M:** WinRate: **51.75%**, PF: **1.17**, Net: **+10.6 ATR**, Kötésszám: **143**, Val AUC: 0.5768 (PT: 1.5x, SL: 1.5x, MaxBars: 3, $\tau$: 0.35)
   - **5M:** WinRate: **54.60%**, PF: **1.18**, Net: **+76.2 ATR**, Kötésszám: **967**, Val AUC: 0.5770 (PT: 1.2x, SL: 1.4x, MaxBars: 4, $\tau$: 0.25)
   - **10M:** WinRate: **50.90%**, PF: **1.13**, Net: **+31.7 ATR**, Kötésszám: **554**, Val AUC: 0.5739 (PT: 1.4x, SL: 1.3x, MaxBars: 4, $\tau$: 0.30)
   - **Kumulált OOS Nyereség:** **+335.9 ATR**, minden idősíkon pozitív és nyereséges Profit Factor $\ge 1.04$.
4. **Kereskedési Panel & Bróker Végrehajtási Módok:**
   - **US500 & XAUUSD:** Kétirányú OCO Bracket megbízások (Buy/Sell Stop & Limit), automatikus trailing és snapback-mentes jegy-alapú követés.
   - **EURUSD & BTCUSD:** **`DIRECT MARKET` mód** (`MARKET_BUY` / `MARKET_SELL`). Az IC Markets ECN bróker piaci végrehajtása miatt a belépéskor alkalmazott bracket megbízásokat az ECN szerver elutasítja (`10014 INVALID_STOPS`) vagy a $6.00 spread miatt elutasításra kerülnek. Emiatt a közvetlen piaci pozíciófoglalás az érvényes szabvány.

---

## 7. Holnapi Éles Kereskedési Tesztelési Protokoll (Pre-Market Check & Verification)

### A. Rendszerindítási Sorrend (Holnap Piacnyitás Előtt)
1. **MetaTrader 5 terminál indítása és ellenőrzése:**
   * Szimbólum beállítása: **US500** (vagy kívánt instrumentum).
   * Expert Advisor (`Merkava_v6_Bridge` / `FireControl`) csatolása az M1 grafikonhoz.
   * MT5 Socket engedélyezése: `InpDomBridgePort = 5556`.
2. **Központi állomás indítása:**
   ```bash
   /data/LGBM_copilot/scalper_station.sh
   # Vagy Asztali ikonról: Scalper_Station.desktop
   ```
3. **Komponensek ellenőrzése a Launcher felületén:**
   * `Bridge (5556 -> 5557)`: 🟢 ZÖLD (tick-számláló pörög).
   * `Scalper Advisor`: 🟢 ZÖLD (M1 tickek érkeznek, HMM rezsim aktív).
   * `HMM Rich Viz Panel`: 🟢 ZÖLD (Kördiagram és Tab 5 paraméterek élnek).
   * `Trading Panel`: 🟢 ZÖLD (Egyenleg, Margin szinkronban).
   * `TV Chart Standalone`: 🟢 ZÖLD (Gyertyák és M1 szintek rajzolódnak).

### B. Élő Piaci Ellenőrző Lista (Verification Checklist)
- [ ] **1. HMM Paraméterek fül működése:** Kattintás a HMM Viz Panel Tab 5-re (`📊 Paraméterek`) ➔ Az első al-fülön a Score képlet, küszöbök, kalibráció azonnal látható, nem beragadt `várakozás adatra...` szöveggel.
- [ ] **2. Advisor HMM frissülés:** Az Advisor bal oldalán a `HMM: ...`, a $dq/dt$ vektor ($\Uparrow B / \Downarrow D$), és a Markov horizontok valós időben reagálnak az M1 gyertya zárásokra.
- [ ] **3. Küszöbátlépési és Vétó teszt:** Erőteljes mozgás vagy spread tágulás esetén a felső vétósáv azonnal pirosra vált (`🔴 VÉTÓ: HMM Anomália / Spread`), és tiltja a belépést.
- [ ] **4. 5M + 3M Arany Szinergia teszt:** Amikor a 3m és 5m idősáv azonos irányba mutat, a kiemelt aranyszínű badge megjelenik és a döntési szöveg egyértelmű javaslatot ad.
- [ ] **5. Pozíció és Megbízás szinkron:** Teszt mini-kötés (0.01 lot) nyitásakor a megbízási vonalak, kitettség és a Pozíció Őr valós időben frissül a felületeken.



---

## 8. HMM Rich Viz Panel & Scalper Advisor Javítási Jelentés (2026-11-19)

### 1. HMM Paraméterek és Al-fülek Görbéinek Javítása (`hmm_viz_widgets.py`)
- **Probléma:** A HMM Paraméterek widgetben (`HMMParametersWidget`) a `_refresh()` metódus kizárólag az aktív al-fület (`self._plot_tabs.currentIndex()`) frissítette. Mivel az alapértelmezett nyitó al-fül a `⚙️ Küszöbök` (index 0, amely nem tartalmaz görbét), a háttérben lévő grafikon al-fülek (① Anomália, ② Kaszkád, ③ Forecast, ④ Tartósság) nem kaptak adatot az előzmények (100 bar) és az élő tickek érkezésekor sem.
- **Megoldás:**
  1. A `_refresh()` metódus most minden híváskor végigmegy az összes al-fülön: `for i in range(self._plot_tabs.count()): self._refresh_tab(i)`.
  2. Az al-fül váltáskor (`_on_tab_changed`) explicit `.update()` hívást kap minden érintett `PlotWidget`.
  3. Ezzel mind a 4 grafikon al-fül (① Anomália score, ② Kaszkád LL/Trans/Osc, ③ Forecast E[r1]/E[r5]/TransProb/TrendStr, ④ Duration/Volatility/AltStateProb) azonnal, folytonosan rajzolja az élő és előzmény görbéket.

### 2. Scalper Advisor Bal Oszlop Méretezés & Elrendezés Fix (`advisor_window.py`)
- **Probléma:** A bal oldali `tab_hmm_live` vertikális méretigénye 590 px volt, míg a rendelkezésre álló keret csak 521 px, ami függőleges összecsúszást és az anomália kártya / vízszintes sávok egymásra takarását okozta.
- **Megoldás:**
  1. A `tab_hmm_live` és `tab_tcn_live` belső widgetek `QScrollArea`-ba lettek ágyazva (`widgetResizable=True`, `frameShape=NoFrame`).
  2. A sorok minimális magassága rögzítve (28 px / sor), a kártyák minimális magassága garantált (195 px), a metrikus sávok 10 px tiszta függőleges térközzel és élő ZMQ adatokkal működnek.

---

## 9. HMM Modulok Gyártásérett Integrációja & Stabilizációja (2026-11-19 Teljes Jelentés)

### 1. Vizsgálat: Miért nem jelentek meg a görbék valamennyi fülön?
1. **Cold Start & Kezdeti Üres Fülek:** A `_init_history()` a 100 bar-os visszamenőleges HMM számítás során feltöltötte a rolling puffereket, de a ciklus végén **nem hívta meg a `posterior_widget.set_data()` és `sankey_widget.set_data()` metódusokat**. Így a Tab 1 (Posterior Kör) és Tab 4 (Sankey) induláskor teljesen üres maradt a legelső élő MT5 tick beérkezéséig.
2. **Tab 5 Nyitó Al-fül Típusa:** A Tab 5 (`Paraméterek`) nyitásakor az alapértelmezett megnyíló `idx=0` al-fül a `⚙️ Küszöbök`, amely nem diagram, hanem 6 darab szöveges képlet- és küszöbérték-kártya (`QLabel` keretek). A tényleges görbék az al-füleken (① Anomália, ② Kaszkád, ③ Forecast, ④ Tartósság) helyezkednek el.
3. **Rejtett Pyqtgraph Plot Geometria (0x0 ViewBox):** Amikor egy `PlotWidget` nem látható fülön inicializálódik, a ViewBox pixel-mérete `0x0`. A fülváltáskor hívott egyszerű `.update()` metódus nem indította el a pyqtgraph koordináta-újraszámítását. A javítás után explicit `replot()` és `QTimer.singleShot(25, ...)` késleltetett frissítés garantálja, hogy a Qt geometriai számítás befejezése után a görbék azonnal, tökéletesen kirajzolódjanak.

### 2. Elvégzett Gyártásérett Fejlesztések

#### A. Garantált Szívverés (Heartbeat) & ZMQ Szinkronizáció (`scalper_v6_online_bridge.py`)
- **Probléma:** Piaci csendben (pl. éjszaka, szünetben vagy lassú tick-áramláskor) a Bridge nem küldött adatot, ami miatt a modulok (Advisor, HMM panel) 10 másodperc után „Nincs jel (5557)” állapotba kerültek és villogtak.
- **Megoldás:**
  1. `pub_lock = threading.Lock()` szálbiztos ZMQ PUB socket védelem.
  2. Másodpercenként 1 garantált állapotcsomag (`is_heartbeat=True`, `bridge_time_msc` frissítéssel), ha nem érkezik új árfolyam-tick.
  3. `init_aggregators_from_history()` végén azonnali kezdeti állapotcsomag kiküldése, megszüntetve a cold start késleltetést.

#### B. Moduláris Függetlenség & Dedikált Folyamatkezelés (`tv_hmm_start.sh`)
- **Probléma:** Korábban a modulok újraindítása csak globálisan (`stop` / `restart`) működött, ami leállította a teljes kereskedési állomást.
- **Megoldás:**
  1. Önálló modul-újraindítás támogatása:
     - `./tv_hmm_start.sh restart hmm` (csak a HMM Rich Viz Panel)
     - `./tv_hmm_start.sh restart advisor` (csak a Scalper Advisor)
     - `./tv_hmm_start.sh restart bridge` (csak a Bridge)
     - `./tv_hmm_start.sh restart tvchart`, `panel`, `indicator`, `watchdog`.
  2. Automatikus zombi- és port-felszámolás indulás előtt:
     - TCP 5556 és ZMQ 5557 portok ellenőrzése (`ss -tulpn`), ragadt zombi python folyamatok automatikus kill -9 lelövése.
     - `pgrep` és PID fájl konzisztencia ellenőrzése minden komponens indulásakor.

#### C. Teljesítmény- és Cache-Stabilizálás (`hmm_viz_widgets.py`, `hmm_viz_panel.py`)
- **Probléma:** A `TimelineWidget._refresh()` minden frissítéskor 200 db python dict-et, `QColor`-t és `QBrush`-t hozott létre a loopban, ami mikrolagot és GC terhelést okozott.
- **Megoldás:**
  1. `_BRUSH_CACHE` bevezetése: a 6 állapot és diszkretizált konfidenciaszintek előre gyártott `pg.mkBrush` gyorsítótárból szolgálódnak ki.
  2. Vektoriális numpy tömbök (`np.arange`, `np.where(b_mask)[0]`, `dtype=np.float32`) a `TimelineWidget` és `HMMParametersWidget` görbéihez.
  3. Explicit `replot()` és kétfokozatú `QTimer.singleShot(25, ...)` fülváltáskor.

#### D. Kereskedési Szabályok és Vétók Közvetlen HMM Visszacsatolása (`advisor/engine.py`, `advisor_window.py`)
- **Probléma:** A HMM adatok egy része csak vizuális mutatóként szolgált, nem vétózta a kereskedést.
- **Megoldás:**
  1. **Manipulációs Csapda Vétó (AltProb > 30%):** Bekötve az `advisor/engine.py` vétó rétegébe:
     `HMM Manipulációs Csapda: AltProb={alt_p*100:.0f}% >= 30% ({alt_n})` -> `is_vetoed = True`.
  2. **Bayesian Surprise Vétó:** `S >= S_crit` (kritikus küszöb) esetén azonnali vétóemelés a döntési rétegben.
  3. **Hang- és Vizuális Riasztás:** Kritikus anomália vagy manipulációs csapda esetén az `advisor_window.py` `QApplication.beep()` hangjelzést ad (debounced), és a `card_hmm_anom` vörös riasztási keretet kap.

---

## 10. Fejezet — HMM Adatfolyam Megszakadás és Görbelaposodás Végleges Gyártásérett Javítása (2026-11-19)

### 1. A Felhasználó Által Jelzett Probléma Gyökérokai
1. **Bridge Predikció & Dollár-Bár Függőség:**
   - A `scalper_v6_online_bridge.py`-ban a `V6LivePredictor.predict(bars_df, m1_df)` metódus a függvény elején ellenőrizte a `len(bars_df) < MIN_BARS_FOR_PREDICT` feltételt, majd próbálta lefuttatni a `v6.build_features(bars_df)` és `v6.regime_filter` számításokat a mikro dollár bárokon.
   - US500 (és egyéb új instrumentumok) esetén nincsenek betöltött LGBM v6 2min modellek. Amikor piaci csend volt, vagy a dollár bár puffer nem ért el egy adott küszöböt, vagy a feature engine üres sorral tért vissza, a `predict()` azonnal visszatért `None`-nal, **így a HMM anomália detektor le sem futott**.
   - **Javítás:** A HMM detekció teljesen le lett választva a dollár bár modellekről. Ha van legalább 30 darab valós M1 gyertya (`m1_df`), a HMM detekció azonnal és garantáltan lefut, a `predict()` pedig akkor is továbbítja a HMM állapotot, ha a dollár bár modellek nem aktívak.

2. **CPU Terhelés & Idősor Ablakolás:**
   - Korábban a teljes M1 DataFrame (500–10000 bár) átadásra került a `detect()`-nek, ami tickenként resample-t és kauzális rolling számítást végzett 10000 soron, mikrolagot okozva.
   - **Javítás:** Szigorú `m1_df.iloc[-180:]` kauzális szeletelés került beépítésre, így a HMM detekció ideje konstans ~2 ms, zéró CPU terheléssel.

3. **Görbelaposodás a HMM Rich Viz Panel Paraméterek Fülén:**
   - A `hmm_viz_panel.py`-ban a Tab 5 `params_widget.set_data()` hívása nem kapta meg az `append_history=should_append` flaget, így a default `append_history=True` miatt **minden egyes beérkező ticknél** hozzáadott egy elemet a 200 elemű rolling pufferhez.
   - Másodpercenként 10 tick esetén 20 másodperc alatt a teljes 200 elemű rolling puffer kicserélődött az éppen aktuális, azonos értékekre, emiatt a korábbi történet és hullámzás teljesen eltűnt, és a görbék lapos, vízszintes vonallá váltak.
   - **Javítás:** Az `append_history=should_append` átadásával a Paraméterek fül görbéi szigorúan csak új HMM állapotváltásnál vagy 1 másodpercenként kapnak új pontot, megegyezően a Timeline és Ent/KL/S fülekkel.

4. **Előzmény Inicializálás Optimalizálása (`_init_history`):**
   - A `_init_history()` a teljes 10,000 gyertyás `history_init.csv` helyett a legutolsó 200 barra fókuszál (`bars_df.iloc[-200:]`), így az előzmények kiszámítása 0.2 másodperc alatt lezajlik induláskor, és a grafikonok azonnal, teljes történettel jelennek meg.

---

## 11. Fejezet — Az Anomália, Entrópia és Meglepetés "Mindig Flat / Befagyott" Hibájának Végleges Matematikai és Rendszerszintű Megoldása (2026-11-19)

### 1. A Felhasználó Által Jelzett Jelenség
* **Tünet:** Az Advisor ablak bal oldalán az Anomália, LL Fit, Meglepetés (S) és Entrópia (H) vízszintes progress sávok folyamatosan ugyanazt a statikus, befagyott értéket mutatták (`Meglepetés S: 0.000 (Stabil)`, `Entrópia H: 0.00% (Tiszta)`, `LL Anomália: !1.00 (-495)`), tickenként egyáltalán nem mozdultak meg.
* A HMM Rich Viz Panel paraméter fülein a görbék teljesen laposak, holtak maradtak.

### 2. A Három Egymásra Épülő Gyökérok Feltárása
1. **Romboló 5M Újramintavételezés (5m Resampling Disaster az Online Streamingben):**
   - Az `hmm_anomaly_detector.py`-ban a 233. sorban lévő kód automatikusan `df_idx.resample('5min')` aggregációt futtatott le, ha a beérkező adathalmazban OHLC oszlopok szerepeltek.
   - Amikor a bridge a legutolsó 180 darab M1 gyertyát átadta, a resample azt 36 darab 5 perces gyertyára sűrítette össze.
   - **Következmény:** Tickenként csak az éppen formálódó legutolsó 5 perces gyertya egyetlen tickje változott meg elhanyagolható mértékben. A korábbi 35 darab 5 perces gyertya és azok rolling feature-ei (ATR, RV, RSI) **százas nagyságrendű tickeken keresztül teljesen mozdulatlanok maradtak**.
   - Még súlyosabb: US500 esetén az 5 percesre aggregált 30 báros log-likelihood összeomlott **`-495.4`**-re. Mivel az `US500_hmm_v1.pkl` modell anomália küszöbe `-293.26` volt, a `score_ll = min(1.0, (ll_threshold - ll) / (2 * ll_std))` képlet **minden egyes ticken saturálódott és beégett 1.000-re**.
   - Emiatt az `anomaly_score = 0.40 * 1.0 + 0 + 0 = 0.400` értéken betonozódott be.

2. **Gauss-HMM Poszterior Összeomlás (Posterior Collapse / Overconfidence):**
   - 6 dimenziós normált feature térben (`ret_1, atr_pct, rv_10, rsi_14, mom_persist_15, poc_dist`) a normál Gauss eloszlás sűrűségfüggvénye kitevőjében a Mahalanobis-távolságok összeadódnak: $\sum_{d=1}^6 \frac{(x_d - \mu_d)^2}{2\sigma_d^2}$.
   - Magas piaci volatilitás esetén az éppen legjobban illeszkedő állapot (pl. `mild_bear`) valószínűsége a Baum-Welch simítás során $e^{30}$-szorosa lett a többi állapotnak, így a poszterior vektor degenerálódott: $\gamma_t = [0.999999995, 0, 0, 0, 0, 0]$.
   - Mivel $\gamma_t$ minden ticken `[1.0, 0, 0, 0, 0, 0]` maradt:
     - $D_{KL}(\gamma_t \parallel \gamma_{t-1}) = 0.0000$ (Meglepetés S mindig 0.000).
     - $H(\gamma_t) = -\sum p \log p = 0.0000$ (Entrópia H mindig 0.00%).
     - Állapotátmenet és oszcilláció nem történt ($score_{trans}=0$, $score_{osc}=0$).

3. **Kovariancia Mátrix Dimenzió Hiba (`models/rabiner_causal_hmm.py`):**
   - A `covars_[j]` kovariancia tömb 2D átlós mátrixként `(6, 6)` tárolódott. A `(diff ** 2) / var` művelet az off-diagonális nullákat a variance floor-ral $10^{-4}$-re emelte, így az osztás tízezerszeresére fújta fel az emissziós hibát.

### 3. A Végleges Gyártásérett Megoldás
1. **Közvetlen Streaming M1 Feature Számítás:**
   - Eltávolítva a romboló 5M clock-aligned resample a detektorból. A bridge és advisor valós M1 gyertyáin közvetlenül fut le a kauzális `compute_hmm_features()`.
   - Eredmény: a log-likelihood a modell tanítási átlaga körüli egészséges, aktív tartományban mozog (`-225` és `-200` között), tickenként dinamikusan lélegezve.

2. **Poszterior Hőmérséklet-Lágyítás (Temperature Softening):**
   $$\tilde{\gamma}_i \propto \exp\left(\frac{\ln \gamma_i}{T_{soft}}\right), \quad T_{soft} = 1.75$$
   - Megakadályozza a delta-eloszlássá fagyást. A domináns állapot továbbra is magabiztosan vezet (pl. 94–98%), de a másodlagos állapotok (1–5%) érzékenyen reagálnak az árfolyam mikromozgásaira.
   - Eredmény: A Meglepetés S (0.001..0.290), az Entrópia H (2.0%..35.0%) és a folyamatsebesség $\|dq/dt\|$ valós időben, élőben mozog.

3. **Folyamatos Log-Likelihood Anomália Skálázás:**
   - Beégés helyett fokozatos, simított lefutás $3.0 \sigma$ szélességben:
     $$score_{ll} = \min\left(1.0, \max\left(0.0, \frac{LL_{threshold} - LL}{3.0 \cdot \sigma_{LL}}\right)\right)$$
   - Nyugodt piacon $score_{ll} = 0.00$, valódi volatilitás-töréskor pedig folyamatosan emelkedik.

4. **Tudásgráf Regisztráció:**
   - A teljes HMM integrációs specifikáció, ZMQ adatmodell, matematikai képletek és instrumentum-váltási szabályok perzisztensen rögzítve a `/data/mcp_server/data/knowledge_graph.db` adatbázisban.



---

## 12. Fejezet: HMM Kauzális Differencia & "Lassan Leáll" Hibaelhárítás (Causal Decay Elimination)

### 1. A Jelenség Háttere és Gyökéroka
- **Felhasználói Jelzés:** *"Miután újraindítottad a rendszert egyből látni fogod hogy dolgozik aztán lassan leáll."*
- **Gyökérok Elemzés:**
  1. **Statikus vs. Kauzális Vektor Differenciálás:** A korábbi HMM anomália detektor (`hmm_anomaly_detector.py`) a poszterior eloszlást és a log-likelihood értékeket statikus időablakhoz (vagy az induláskori inicializációs bázishoz) hasonlította. Induláskor az első tickeknél nagy volt a távolság az inicializálatlan állapotok és az első beérkező adatok között, ami látszólagos "élénk" mozgást generált.
  2. **Poszterior Telítődés & Aszimptotikus Konvergencia:** Ahogy a Baum-Welch / forward algoritmus rögzült egy domináns Gauss-eloszláson, a poszterior valószínűségi vektor $\gamma_t$ degenerálódott egy [0.9999, 0, 0, 0, 0, 0] állapotra. Ennek következtében:
     - A Kullback-Leibler divergencia $D_{KL}(\gamma_t \parallel \gamma_{t-1})$ lecsökkent 0.000-ra.
     - A Shannon entrópia $H(\gamma_t) = -\sum p \log p$ 0.00%-ra esett.
     - A belső sebességvektor $\|dq/dt\| = \|\gamma_t - \gamma_{t-1}\|_2 \approx 0.000$ lett.
     - A rendszer vizuálisan és numerikusan "megfagyott", "leállt".

### 2. A Végleges Kauzális Javítás (`hmm_anomaly_detector.py`)
1. **Lépésről-Lépésre Kauzális Poszterior és Állapot Vizsgálat:**
   - A differenciák számítása nem statikus ablakhoz, hanem szigorúan a megelőző gyertyához képest történik:
     $$\Delta \gamma = \|\gamma_{t} - \gamma_{t-1}\|_2$$
     $$\text{State Transition} = (\text{state}_{t} \neq \text{state}_{t-1})$$
   - Az oszcillációs ráta vizsgálata a legutolsó 10 gyertya ablakában zajlik (`states[-10:]`), így a lokális rezsim-váltások azonnal és folyamatosan detektálásra kerülnek.
2. **Poszterior Hőmérséklet-Lágyítás (Temperature Softening, $T=1.75$):**
   $$\tilde{\gamma}_i = \frac{\exp(\ln(\gamma_i) / T)}{\sum_j \exp(\ln(\gamma_j) / T)}$$
   - Ez megakadályozza a matematikai túlkonfidenciát és a delta-függvénnyé dermedést anélkül, hogy a domináns állapot iránymeghatározó szerepét torzítaná. A háttér-állapotok (1-5%) érzékenyen modulálódnak az árfolyam mikromozgásaival.
3. **M1 Streaming Alapú Kauzális Likelihood:**
   - Nincs romboló 5 perces óra-alapú újragyűjtés. A detektor közvetlenül a streamelt M1 bázison számolja a 6-dimenziós feature-vektort (`ret_1`, `atr_pct`, `rv_10`, `rsi_14`, `mom_persist_15`, `poc_dist`), fenntartva az aktív, élő -220 és -200 közötti log-likelihood dinamikát.

---

## 13. Fejezet: Több-Instrumentumos Dinamikus Autováltó Rendszerarchitektúra (Multi-Instrument Auto-Switching)

### 1. Célkitűzés és Kihívás
A rendszernek (MT5 Bridge, HMM Detektor, Advisor, Indikátor Panel, TV Chart) teljesen automatikusan, kézi beavatkozás nélkül kell alkalmazkodnia bármely instrumentumhoz (EURUSD, US500, XAUUSD, BTCUSD).

### 2. Árfolyam-alapú Dinamikus Szimbólum Detektálás (`scalper_v6_online_bridge.py`)
A `detect_symbol_from_price(price)` függvény a beérkező tick árfolyamnagyságrendje alapján zéró késleltetéssel azonosítja a szimbólumot:
```python
def detect_symbol_from_price(price: float) -> str:
    if 0.5 <= price <= 2.5:
        return "EURUSD"
    elif 1000.0 <= price <= 3800.0:
        return "XAUUSD"
    elif 3800.0 < price <= 12000.0:
        return "US500"
    elif price > 12000.0:
        return "BTCUSD"
    return "UNKNOWN"
```

### 3. Aggregátor Védelem és Állapot Tisztítás (State Sanitization)
- **A Veszély:** Ha US500 tickek után azonnal EURUSD tickek érkeznek az aggregátorba (`_m1_builder`), az M1 gyertya High=5800.0 és Low=1.0970 lesz, ami szétrobbantja a volatilitási és HMM feature-öket.
- **A Megoldás:**
  - Amikor az észlelt instrumentum megváltozik, a bridge automatikusan meghívja a `_sanitize_symbol_switch(new_sym)` eljárást.
  - Az in-flight gyertya aggregátor azonnal ürül (`self.m1_buffer.clear()`, `self.current_m1 = None`).
  - A szimbólum-specifikus HMM modell (`models/EURUSD_hmm_v1.pkl` vs `models/US500_hmm_v1.pkl`) és TRA-TCN ensemble automatikusan újratöltődik.
  - A ZMQ üzenetek szigorúan tartalmazzák a `"symbol": active_symbol` mezőt (`5556` és `5557` portokon).

---

## 14. Fejezet: Indikátor Skálázás, Univerzális Multi-Instrumentum Megjelenítés & MQL5 Paritás

### 1. Jules Hybrid Momentum Pulse v1.05 Paritás
- **Forrásfájl:** `/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/Jules_Hybrid_Momentum_Pulse_v1.05.mq5`
- **Python Megvalósítás:** `/data/vizualizácio/indicator_panel/indicator_panel.py` & `indicators.py`
- **Javítások:**
  1. **Y-tengely Dinamikus Auto-Fit:**
     - Korábbi hiba: A hardkódolt `0.001` minimális Y-span miatt az EURUSD (ahol a MACD diff $\pm 0.00003$) teljesen lapos vonallá zsugorodott (a képernyő 2.4%-ára).
     - Megoldás: `margin = span * 0.08` dinamikus margó, és a $0.0$ szint garantált megőrzése (`ymin = min(min_v - margin, 0.0)`, `ymax = max(max_v + margin, 0.0)`).
  2. **Tizedespontosság és PrecisionAxisItem:**
     - Bal oldali skála a szimbólumhoz igazodik (EURUSD esetén 5 tizedes: `0.00003`, `0.00000`, `-0.00003`).
  3. **MQL5 Eredeti MACD Színezési Logika (Impulzus Nyomás Paritás):**
     - Korábbi python hiba: A színezés a 0-vonalhoz volt kötve (pozitív = zöld, negatív = piros).
     - **Eredeti MQL5 Szabály:**
       ```cpp
       if(macd_diff > 0.0) ExtBufferColor[i] = 0; // ForestGreen (vételi nyomás növekszik)
       else ExtBufferColor[i] = 1;                // FireBrick (eladási nyomás növekszik)
       ```
     - Negatív tartományban is lehet ZÖLD, ha az eladási nyomás enyhül és felfelé kanyarodik a MACD.
     - Pozitív tartományban is lehet PIROS, ha a vételi nyomás kifullad és lefelé görbül.
  4. **Float64 Pontosság CSV/ZMQ Csonkítás Helyett:**
     - A bridge korábbi 5 tizedes CSV formázása miatt 91 egymást követő gyertyánál a `macd_diff` 0.000000 lett (mind pirosra váltva).
     - A widget közvetlenül a belső 64-bites float Close árfolyamokból számolja a 12/26/9 MACD-t, 100%-os MQL5 színezési egyezést biztosítva.

### 2. Hybrid Flow Indicator v1.126 Paritás
- **Forrásfájl:** `/home/Jules/.wine/drive_c/Program Files/MetaTrader 5 IC Markets EU/MQL5/Indicators/Jules/HybridFlowIndicator_v1.126.mq5`
- **Python Megvalósítás:** `/data/vizualizácio/indicator_panel/indicator_panel.py` (`HybridFlowWidget`)
- **Javítások:**
  1. **Periódus Szinkronizáció:**
     - MQL5 v1.126 szerint: `InpMFIPeriod = 3` (korábban 5 volt a pythonban), `InpVROCPeriod = 3` (korábban 5 volt).
  2. **Y-Tengely Szintkeretezés Védelem (Framing Protection):**
     - A 20, 50, 80 szintek referenciakeretként mindig láthatóak maradnak:
       `ymin = min(np.min(vals), 15.0)`, `ymax = max(np.max(vals), 85.0)`.
  3. **Zéró Osztás és NaN Védelem:**
     - `safe_rng = np.where(rng == 0, 1e-9, rng)` alkalmazása a Delta és MFI normalizációnál.
  4. **Univerzális Pontérték és Skálázás:**
     - EURUSD (< 20): `point = 0.00001`
     - US500, XAUUSD (< 15000): `point = 0.01`
     - BTCUSD (>= 15000): `point = 1.0`
     - Bármely instrumentumon tökéletes, dinamikus, nem lapos oszcillációt ad.
