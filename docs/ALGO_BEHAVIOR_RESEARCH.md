# Algo Viselkedés & Kereskedési Kutatási Napló (`BTCUSD`)

## 1. Kötelező Tudományos, Statisztikai és Gépi Tanulási Eszköztár
Minden jövőbeli élő mérés, részeredmény és visszateszt kiértékeléséhez az alábbi szabványos Python könyvtárakat használjuk ([statistical_analyzer.py](file:///data/LGBM_copilot/src/statistical_analyzer.py)):

| Könyvtár | Fő terület | Mire használjuk a projektben? |
| :--- | :--- | :--- |
| **Pandas** | Adatmanipuláció és alapstatisztika | `grid55_analytics.csv` és logok tisztítása, átlag, medián, szórás, rezsim-szegmentálás. |
| **NumPy** | Numerikus számítások | Tömbműveletek, lineáris algebra, kinematikai számítások ($v$, $\sigma$). |
| **SciPy** (`scipy.stats`) | Matematikai statisztika | Shapiro-Wilk normalitás, Mann-Whitney U, Welch $t$-próba, Spearman/Pearson korrelációk. |
| **Statsmodels** | Ökonometria és statisztikai modellezés | Részletes OLS lineáris regresszió ($R^2$, $t$-statisztika, $p$-értékek), idősor-elemzés. |
| **Pingouin** | Felhasználóbarát statisztika | Olvasható nem-paraméteres/paraméteres próbák és hatásméretek (`RBC`, `CLES`). |
| **Scikit-learn** | Gépi tanulás és prediktív elemzés | Logisztikus regresszió, `RandomForestClassifier` feature fontosság, `PCA` állapottér-vizsgálat. |

---

## 2. Fejlesztési Fázisok és Kísérleti Eredmények (Eddigi Történet)

### 1. Fázis: Tiszta LightGBM (OOS Teszt)
- **Eredmény**: `38.4%` iránytalálat, **`-$0.65` nettó eredmény**.
- **Következtetés**: Önmagában a múltbeli OHLC-alapú LGBM nem tudja lekövetni a valós idejű likviditási rángatásokat.

### 2. Fázis: LGBM + TRA-TCN GPU Fúzió (OOS Teszt)
- **Eredmény**: `42.8%` iránytalálat, `67.1%` win rate, **`+$8.20` nettó** (`$6` spread levonása után).
- **Következtetés**: A neurális szekvencia-modell + LGBM fúzió szignifikánsan jobb, de az 1M gyertyák között zajló szubmásodperces rángatásoknál az 1M TCN is vak maradhat.

### 3. Fázis: Nettó Kosár-Cél + Kétgyűrűs Védelem (`smc_live_trader.py`)
- **Probléma**: A rendszer korábban csak pozíciókat nyitott/kergetett anélkül, hogy a teljes nettó kosár profitját nézte volna, és szabad területet hagyott az éles pozíciókon túl.
- **Megoldás**: Nettó kosár profit-aratás (`TotPL >= +$0.75`, majd RTT-pufferrel `+$0.95`), No-Orphan Hedge védelem, és 2 gyűrűs külső pending háló.

### 4. Fázis: Kereszttudományi Megoldáskeresés (GitHub / Szakirodalom) & Valós Késleltetés-Kompenzáció
- **Alkalmazott elméletek**:
  1. **Avellaneda-Stoikov Market Making (Inventory Skew)**: $r(s, q) = s - q \cdot \gamma \cdot \sigma^2$ — a nyitott készlet ($q = \text{BUY} - \text{SELL}$) alapján tolja el a foglalási árat.
  2. **Pursuit-Evasion Time-to-Go ($T_{go}$) Csali-Elrántás**: A tick-szintű sebesség ($v$) és a valós idejű oda-vissza késleltetés ($\tau_{RTT}$) szorzata előtt elrántja (`MODIFY`) a csalit, vagy csőbehúzásnál ellenkező irányba üt (`CSŐBEHÚZÁS`).
  3. **Ismeretlen és változó RTT mérése** (`avellaneda_bait_engine.py`): A `MODIFY` kiküldése és a `HUD` visszaigazolás közti időt `ema_rtt`-vel méri; biztonsági ablak: $\tau_{safe} = \min(1.0, \text{ema\_rtt} + 0.25\text{s})$.
  4. **Kaotikus jitter & Egyedi Pending Törlés (`CANCEL`)**: A gépies ujjlenyomat elkerülésére `80–170 ms` kiértékelés, `0.55–2.10s` rendszertelen reaktív mozgatás és egyedi `CANCEL|<ticket>` (max `200$` távolságplafonnal).
  5. **Lassú-csorgás védő & Dinamikus Profit Lock**: `min(0.85, max(0.48, |v| * tau_safe * lot + 0.16))` egyedi profit-zárási küszöb, hogy `0.70–0.96s` késleltetés mellett se zárjon mínuszba.

---

## 3. Statisztikailag Igazolt Összefüggések az Algo Viselkedéséből (`2026-11-27`)
A `209` `as_bait` megfigyelés (`18:01–19:12`) elemzése (`Pandas`, `SciPy`, `NumPy OLS`, `Scikit-learn`):

1. **Késleltetés és sebesség profil**:
   - Mért $\tau_{safe}$: átlag **`0.710s`**, 95%-os percentilis **`0.823s`**, max **`0.960s`**.
   - Mért ársebesség ($|v|$): medián **`9.70 $/s`**, 90%-os percentilis **`21.50 $/s`**, max **`36.20–48.70 $/s`**.
   - `+$0.25`-ös fix profit-lock túl kicsi volt (a `0.83s` RTT alatti csúszás elérte a `$0.20–0.40`-t); a **`+$0.48+`** dinamikus küszöb mellett az összes `16` zárás `+$0.50 .. +$0.69` között teljesült.
2. **Nyitott pozíciószám (`open_pos`) hatása ($p < 10^{-8}$)**:
   - Spearman korreláció a `TotPL`-lel: **$\rho = -0.5294$ ($p = 2.02 \times 10^{-16}$)**.
   - Többváltozós OLS regresszió ($R^2 = 0.3556$): **$\beta = -0.3471$/pozíció** ($t = -6.02, p = 7.94 \times 10^{-9}$) — minden felesleges nyitott pozíció átlagosan `-$0.35`-tel terheli a lebegőt.
3. **Készlet-aszimmetria (`|BUY - SELL|`) hatása ($p < 10^{-7}$)**:
   - Kiegyensúlyozott állapot (`|BUY - SELL| <= 1`, $n = 88$): átlag `TotPL = -$1.34`.
   - Aszimmetrikus állapot (`|BUY - SELL| >= 2`, $n = 120$): átlag `TotPL = -$2.71`.
   - **Mann-Whitney $U = 7598.0, p = 6.50 \times 10^{-8}$ | Welch $t = +6.50, p = 6.41 \times 10^{-10}$**.
   - A következő 16 mp-es Equity-változással ($\Delta EQ_{next}$) is szignifikáns negatív korrelációt mutat: $\rho = -0.1512, p = 0.0293$.
4. **Túlzott `CANCEL` miatti 0-pending üresjárat**:
   - A `18:56:11`-es körben `120 CANCEL` miatt az idő **`53.4%`**-ában `0` pending volt kint (`PendTot` medián = `0.0`).
   - **Beépített javítás**: `CANCEL` csak akkor engedélyezett, ha az adott oldalon legalább `2` pending van (`same_side_cnt >= 2`), és `|BUY - SELL| >= 2` esetén blokkoljuk a túlsúlyos oldal újabb pendingjeit.

---

## 4. ICT Kereskedhető Időszakok (Killzone-ok Magyar Idő Szerint, CET/CEST)
Forrás: `/data/tech_chart_elemzo/ict-knowledge-library/concepts/10-killzones/killzone-times-table.md` és `11-silver-bullet/silver-bullet-overview.md` (`NY idő + 6 óra = Magyar idő`):

| Időszak | NY Idő | Magyar Idő (CET/CEST) | Piaci / Bróker-Algó Rezsim |
| :--- | :--- | :--- | :--- |
| **London Open Killzone** | `02:00 – 05:00` | **`08:00 – 11:00`** | **Kereskedhető** (Intézményi likviditás, `London SB: 09:00–10:00`) |
| *London Lunch (átmenet)* | *05:00 – 07:00* | *`11:00 – 13:00`* | *Kockázatos / Konszolidáció (Bróker-algó aktívabb)* |
| **NY Open / AM Killzone** | `07:00 – 11:00` | **`13:00 – 17:00`** | **Legjobb kereskedhető** (`Forex: 13–16h`, `Indices: 14:30–17h`, **`NY AM SB: 16:00–17:00`**) |
| **NY PM Killzone** | `13:30 – 16:00` | **`19:30 – 22:00`** | **Kereskedhető** (`NY PM SB: 20:00–21:00`) |
| *Késő este & Ázsia (munka után)* | *16:00 – 02:00* | *`22:00 – 08:00`* | **Magas bróker-algó kockázat** (lakossági sáv, vékony likviditás) |

## 5. Két Üzemmód (`--mode rl` és `--mode sl`)
- **`rl` mód**: Autonóm 3-karú Bandit RL + Killzone-tudatos végrehajtás (`PendingOnly + TP $0.30 + PairPrune $0.10` a Killzone-okban, védekező pajzs kívül).
- **`sl` mód (Felügyelt / Emberi Beavatkozás-Tanuló)**: A robot dolgozik a pendingekkel, közben figyeli a felhasználó MT5-ös kézi beavatkozásait (külső pending lerakás, áthelyezés, zárás), és azonnali szakértői mintaként (`learn_from_human`) beépíti az online RL súlyaiba.

## 6. Session Zárás (`2026-11-28 00:01`) — Összesített Eredmények, Őszinte Audit & Következő Irány

### A) Elkészült Komponensek és Tudástár
1. **Statisztikai & Tudományos ML RAG (`/data/stats_ml`)**:
   - Klónozott repók: `pandas`, `numpy`, `scipy`, `statsmodels`, `pingouin`, `scikit-learn`.
   - 100%-osan vektorizált RAG DB: `/data/stats_ml/_vectorized/stats_rag.db` (`62,034` chunk, `568.5 MB`, `all-MiniLM-L6-v2`) + [stats_vectorize.py](file:///data/LGBM_copilot/tools/stats_vectorize.py) + bekötve a [server.py](file:///data/LGBM_copilot/mcp/server/server.py)-be (`db='stats'`).
   - Szabványos elemző: [statistical_analyzer.py](file:///data/LGBM_copilot/src/statistical_analyzer.py).
2. **4 éves CSV (`M1_BTCUSD_20220103_20261030.csv`, `2,499,631` bár) Összehasonlítás & Csatorna-mérés**:
   - `2026-10` (~`$60k` szinten): `1M` HL medián `$42.7` (`p95` kanóc `$39`), `15M` HL medián `$163.6` (`p95` kanóc `$150–161`), `1H` HL medián `$328.9` (`p95` kanóc `$293–335`).
   - Azonos esti napszak (`18:00–22:59`) összevetésben a mai 1M eloszlás nem tér el a `2026-10`-től (`KS p = 0.838`, `MWU p = 0.327`), kivéve `18:00`-kor (`MWU p = 0.015`, `acf1 = -0.139`).
3. **1 Éves (`525,600` bár) Szimulátor ([broker_algo_sim.py](file:///data/LGBM_copilot/src/broker_algo_sim.py), [robot_1year_benchmark.py](file:///data/LGBM_copilot/src/robot_1year_benchmark.py))**:
   - **Ellenséges Bróker-Algóval (`adv = 1.0`)**: 18 variánsból egyetlen szűk páros-tisztító maradt nullszaldó felett (`V6_PairPrune_Only_Max6`: `+$3.77`, `38` trade), a többi `-$33` és `-$44,466` között zárt.
   - **Ellenséges Algó Nélkül (`adv = 0.0`)**: **`NoAdv_PendingOnly_TP0.30`** **`+$3,700.84`** (`Max DD 0.17%`, `PF = 1.139`, `Sharpe = 7.18`, `67,518` trade), míg `TP $0.15` (`-$528.91`) és a vak `Instant` belépés veszteséges.
   - **Időfüggő ICT Killzone teszt (`adv = 0.0` Killzone-ban, `1.0` kívül)**: `KZ_Only_Pending_TP0.30` **`-$1,152.22`** (`1.46%` DD) vs 24h `-$5,116.67` (`5.18%` DD) — 4,5× jobb, de Killzone végén le kell zárni a nyitottakat, hogy ne maradjanak benn éjszaka.
4. **Két Üzemmódú (`RL` + `SL`) Copilot & GPU NN ([nn_policy_gpu.py](file:///data/LGBM_copilot/src/nn_policy_gpu.py), [train_nn_rl_gpu.py](file:///data/LGBM_copilot/src/train_nn_rl_gpu.py), [online_regime_rl.py](file:///data/LGBM_copilot/src/online_regime_rl.py))**:
   - PyTorch Residual MLP Actor-Critic (`78,020` paraméter, `Quadro P4000`, `25` epoch, `Train=788,400`, `OOS=262,800`) elmentve: `/data/LGBM_copilot/models/nn_actor_critic_killzone.pt`.
   - `smc_live_trader.py` leállítva (`SMC_LIVE_TRADER_STOPPED`).

### B) Következő Session Feladatai (Szigorú Audit & Copilot Cél)
1. **Szimulátor felülvizsgálat (`broker_algo_sim.py`)**:
   - `M1` gyertyán belüli kitöltési sorrend (optimista/pesszimista tick-út), valós spread+csúszás kalibráció, és Killzone-zárási szabály (`KZ` végén pozíciózárás) ellenőrzése.
2. **NN & RL tanítás felülvizsgálat (`train_nn_rl_gpu.py`, `online_regime_rl.py`)**:
   - Fontos őszinte megjegyzés: a `25` epochos `OOS_Acc = 99.94%` jelenleg egy **szabályalapú tanító címkét (`y_arm`)** tanult vissza, **nem** valódi jövőbeli profit-optimalizáló RL (PPO / Policy Gradient) volt! A következő sessionben valódi környezeti jutalom-optimalizálásra (vagy `SL` emberi címkékre) kell átállítani.
3. **Végleges Célmeghatározás — RL + SL Copilot**:
   - A robot nem önálló „pénznyomda”, hanem **RL + SL Copilot**: az RL adja az alapot (Killzone-tudatos pending/kockázatkezelés), az `SL` pedig élőben tanul a felhasználó kézi MT5 beavatkozásaiból.
- Az újraindított futás után `statistical_analyzer.py` futtatása (`Statsmodels` + `Pingouin` hatásméretekkel): csökkent-e a `ZeroPend` arány `< 10%`-ra, és javult-e az Equity görbe a `|BUY - SELL| <= 1` szigorítással?
- A bróker algó reakcióidejének vizsgálata: `CSALI ELRÁNTÁS` és `REAKTÍV MOZGATÁS` után milyen valószínűséggel fordul meg az ár 5–15 másodpercen belül?
