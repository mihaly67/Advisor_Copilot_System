# Smart Money Concepts (SMC) Intézményi Kereskedési Tankönyv és Rendszerkézikönyv

---

## I. BEVEZETÉS: AZ INTÉZMÉNYI PIACMECHANIZMUS FILOZÓFIÁJA

### 1.0. Kezdő Alapozó: Ha még sosem láttál SMC chartot (0-tól az alapokig)

Ha eddig csak sima gyertyákat, RSI-t vagy mozgóátlagokat láttál, az SMC chart elsőre soknak tűnhet. Pedig valójában **csak 3 egyszerű kérdésre ad választ**, hogy ne vaktában kattints a BUY vagy SELL gombra:

1. **Olcsó vagy drága most az ár?** *(Mint a piacon: olcsón veszünk, drágán adunk el.)*
   * Nézd meg a szürke pontozott **`50% EQ`** vonalat!
   * Ha az ár **alatta** van → **Diszkont (olcsó) zóna** → inkább **Vételt (LONG)** keresünk.
   * Ha az ár **felette** van → **Prémium (drága) zóna** → inkább **Eladást (SHORT)** keresünk.
2. **Hol vannak a többiek stop-lossai? (A "Mágnes")**
   * A nagybankok nem tudnak úgy venni, hogy nincs eladó a másik oldalon. Ezért az árfolyam szinte mindig elmegy oda, ahol a legtöbb stop-loss gyűlt össze (**`BSL`** = csúcsok felett, **`SSL`** = mélypontok alatt), **kiüti őket** (ez a **`🧹 SWEEP`**), és utána indul meg a valódi irányba!
3. **Milyen alakzatot nézzek a charton? (3 másodperces szín- és alakdekóder)**
   * **<span style="color:#00E676;">■</span> Zöld doboz (`Bika OB` / `FVG` / `Swap`)** = **Vételi zóna (támasz)**. Ha az ár beleesik, innen gyakran felpattan.
   * **<span style="color:#FF1744;">■</span> Piros doboz (`Medve OB` / `FVG` / `Swap`)** = **Eladási zóna (ellenállás)**. Ha az ár felmegy ide, innen gyakran lefordul.
   * **<span style="color:#FFD700;">■</span> Arany doboz (`OTE`)** = **A legjobb kedvezményes belépő sáv** (61.8%–70.5% visszahúzás).
   * **Nyilak (`▲` / `▼`)**:
     * <span style="color:#FFA500;">**▲▼ Narancs (`BOS`)**</span> = A jelenlegi trend folytatódik.
     * <span style="color:#00E5FF;">**▲▼ Cián (`CHoCH`)**</span> = **Irányváltás!** Megtört a korábbi trend.
     * <span style="color:#FF1744;">**▼**</span> / <span style="color:#00E676;">**▲ Piros/Zöld (`🧹 SWEEP`)**</span> = **Stop-vadászat!** Leszúrt a stopokért, majd visszarántott.
     * <span style="color:#FFD700;">**▲▼ Arany (`🦄 UNICORN`)**</span> = **A++ szuper jelzés**, amikor több erős zóna pontosan fedi egymást.
   * **Körök (`●`)**: Mindig egy zóna vagy esemény **kezdő gyertyáját** vagy egy **likviditási szintet** jelölnek (pl. <span style="color:#FF7043;">●</span> `BSL`, <span style="color:#26C6DA;">●</span> `SSL`, <span style="color:#FFEA00;">●</span> `⚡ DISP`, <span style="color:#80D8FF;">●</span> `Asia H/L`, <span style="color:#FFD700;">●</span> `👑 Horizont`).

> **Aranyszabály kezdőknek:** Soha ne azért vegyél, mert az ár éppen "sokat esett" vagy "sokat emelkedett". Várd meg, hogy: **(1)** söpörjön ki egy szintet (`🧹 SWEEP`), **(2)** mutasson irányváltást (`CHoCH`), és **(3)** térjen vissza egy zöld/piros dobozba (`OB` / `FVG` / `OTE`)!

### 1.1. Lakossági (Retail) tévhitek vs. Intézményi valóság
A lakossági kereskedők évtizedek óta matematikai származtatott indikátorokat (RSI, MACD, Stochastic, mozgóátlag kereszteződések) használnak. Ezen indikátorok alapvető gyengesége, hogy **késleltetettek** (lagging): a múltbeli árak átlagolásából táplálkoznak, és nem képesek előre jelezni, hogy a piaci likviditás hol koncentrálódik.

A **Smart Money Concepts (SMC)** — amely Michael J. Huddleston (Inner Circle Trader - ICT) intézményi koncepcióin és a modern banki megbízási áramlás (Order Flow) elemzésén alapul — szakít ezzel a szemlélettel. A piacot úgy vizsgálja, ahogyan az valójában működik:
1. **A piac nem véletlenszerű:** Az árfolyamot algoritmusok (Interbank Price Delivery Engine - IPDA) mozgatják egyik likviditási szintről a másikra.
2. **A bankoknak likviditásra van szükségük:** A nagy intézmények (központi bankok, hedge fundok, likviditásszolgáltatók) milliárdos tételeket kötnek. Nem vehetnek vagy adhatnak el bármikor, mert hatalmas méretük elmozdítaná a piacot. Nekik **ellenoldali likviditásra** (ellentétes irányú stop megbízásokra) van szükségük ahhoz, hogy pozícióba léphessenek.
3. **Likviditás-vadászat (Liquidity Sweeps):** A piac gyakran azért töri át az egyértelmű csúcsokat vagy mélypontokat, hogy aktiválja a lakossági kereskedők stop-loss megbízásait (amelyek eladási vagy vételi likviditássá válnak), majd amint ez megtörtént, az ár agresszívan megfordul az ellenkező irányba.

### 1.2. Elméleti és Gyakorlati Használat: Mit, Hogyan és Miért? (Tömör Tankönyv)

A chartelemző modul **4 pillérből** álló, felülről lefelé haladó (Top-Down) döntési láncot ad a kezedbe. Soha ne egyetlen jelből (pl. egyetlen FVG-ből) köss, hanem olvasd össze a 4 lépést:

#### A) MIT nézünk a charton? (A 4 Lépéses Olvasási Sorrend)
1. **Hol van az ár? (Premium vs. Discount — <span style="color:#90A4AE;">╌</span> 50% EQ):**
   * Az <span style="color:#90A4AE;">**50% EQ**</span> vonal felett a piac **Prémium (drága)** zónában van → itt **csak Eladási (SHORT)** lehetőséget keresünk.
   * Az <span style="color:#90A4AE;">**50% EQ**</span> vonal alatt a piac **Diszkont (olcsó)** zónában van → itt **csak Vételi (LONG)** lehetőséget keresünk.
2. **Merre van a mágnes? (Likviditás — <span style="color:#FF1744;">●</span> BSL / <span style="color:#00E5FF;">●</span> SSL / <span style="color:#80D8FF;">●╌</span> Ázsia / PDH-PDL):**
   * Az árfolyam mindig **külső likviditást** (csúcsok feletti és aljak alatti stopokat) keres, majd **belső egyensúlytalanságot** (FVG / OB) tölt vissza.
3. **Megtörtént-e a csapda? (Söprés & Szerkezet — 🧹 SWEEP + <span style="color:#00E5FF;">━▲</span> CHoCH / <span style="color:#FFA500;">━▼</span> BOS):**
   * Amíg nincs **🧹 SWEEP** (likviditás-kisöprés) vagy **<span style="color:#00E5FF;">CHoCH</span>** (karakterváltás), a piac még csak gyűjti a stopokat — ilyenkor belépni korai!
4. **Hol a pontos belépő? (PD-Array Mátrix — OB / FVG / Swap / <span style="color:#FFD700;">■</span> OTE / <span style="color:#FFD700;">🦄</span> Unicorn):**
   * A söprés és karakterváltás után visszatesztel az ár a legközelebbi **<span style="color:#00E676;">■●</span> Bika OB** / **<span style="color:#FF1744;">■●</span> Medve OB** dobozba, az **<span style="color:#FFD700;">■</span> OTE (61.8–70.5%)** sávba vagy egy **<span style="color:#FFD700;">🦄</span> Unicorn** zónába.

#### B) HOGYAN használjuk a gyakorlatban? (Konkrét Példák)

* **1. Példa — Vételi Fordulat ("Sweep + CHoCH + OB/OTE"):**
  1. **Helyzet (15M / 5M):** Az arany (XAUUSD) esik, és leszúr az **<span style="color:#00E5FF;">●</span> SSL** vagy az **<span style="color:#80D8FF;">●╌</span> Asia Low** szint alá (pl. `3565.00`), aktiválva a vevők stopjait, majd a gyertya kanóccal visszaránt (`🧹 SWEEP SSL`).
  2. **Megerősítés (1M):** Megjelenik egy erős zöld impulzusgyertya (<span style="color:#FFEA00;">**● ⚡ DISP**</span>), amely áttöri az utolsó eső csúcsot: kirajzolódik a cián **<span style="color:#00E5FF;">━▲ CHoCH (BULL)</span>** nyíl, és mögötte nyitva marad egy **<span style="color:#00C853;">■●</span> Bika FVG** vagy **<span style="color:#00E676;">■●</span> Bika OB**.
  3. **Belépés & Kockázat:** Amikor az ár visszakorrigál az **<span style="color:#FFD700;">■</span> OTE (61.8–70.5%)** sávba vagy a **<span style="color:#00E676;">■●</span> Bika OB** tetejére (pl. `3566.20`), **LONG (BUY)** belépés!
  4. **SL & TP:** Stop Loss a söpört kanóc / OB alja alá (`3564.50`), Take Profit a szemközti **<span style="color:#FF1744;">■●</span> Medve OB** vagy **<span style="color:#FF1744;">●</span> BSL / Makro Ellenállás** szintre (`3572.00`).

* **2. Példa — Trendfolytató Belépés ("Displacement + FVG C.E. 50%"):**
  1. **Helyzet:** Erős eső trendben (<span style="color:#FFA500;">**━▼ BOS (BEAR)**</span>) a banki algoritmus egy <span style="color:#FFEA00;">**● ⚡ DISP**</span> gyertyával leüti az árat `3572.00`-ról `3566.00`-ra, és nyit egy **<span style="color:#D50000;">■●</span> Medve FVG** rést `3569.00 – 3570.50` között.
  2. **Belépés:** Nem kergetjük az esést alul! Megvárjuk, míg az ár visszahúz a **Prémium zónába**, pontosan az FVG felezővonaláig (**<span style="color:#90A4AE;">╌</span> C.E. 50% @ `3569.75`**), ahol az algoritmus kiegyenlíti a megbízásokat. Itt nyitunk **SHORT (SELL)** pozíciót.
  3. **SL & TP:** Stop Loss az FVG / felette lévő **<span style="color:#FF1744;">■●</span> Medve OB** teteje fölé, célár az új mélypont (`3565.00`).

* **3. Példa — Reggeli "Judas Swing" Csapda (08:00–10:00 CET):**
  1. **Helyzet:** London nyitáskor az ár hirtelen áttöri felfelé az éjszakai **<span style="color:#80D8FF;">●╌</span> Asia High** vonalat. A lakossági kereskedők kitörésre vesznek (`BUY`), de 5–10 perc múlva megjelenik a **<span style="color:#FF1744;">▼</span> 🧹 SWEEP (BSL)** és egy lefelé mutató **<span style="color:#00E5FF;">━▼ CHoCH</span>**.
  2. **Tanulság & Kötés:** Ez volt a hamis kitörés (Judas Swing)! A bróker begyűjtötte a vételi stopokat, és a nap valódi iránya lefelé indul a szemközti **<span style="color:#80D8FF;">●╌</span> Asia Low** irányába.

#### C) MIÉRT működik, és mikor TILOS kereskedni?
* **Miért pont itt fordul az ár?** Mert vékony vagy manipulált piacon (pl. ünnepnapokon vagy Killzone nyitáskor) a Market Maker algoritmusnak az a célja, hogy oda vigye az árat, ahol a legtöbb stop-loss van (BSL/SSL), ott feltöltse a saját könyvét, majd az **50% EQ** és **FVG C.E.** szinteken keresztül elvigye a szemközti likviditásig.
* **Mikor TILOS kötni? (Tiltólista):**
  1. **Az 50% EQ közepén (Senki Földje):** Ha az ár pontosan az egyensúlyi vonalon áll, nincs jó Risk/Reward arány.
  2. **Söprés és Szerkezettörés nélkül:** Ne állj bele egy zuhanó késbe csak azért, mert ott van egy Bika OB — várd meg legalább a <span style="color:#00E5FF;">CHoCH</span>-ot!
  3. **London Lunch (11:00–13:00 CET) / Off-Hours oldalazás:** Alacsony volumenű fűrészelésben az algoritmus csak a két szél közötti stopokat szedegeti ki.

#### D) Mekkora visszatekintési időt válassz? (ICT Idősík ↔ Horizont Szisztéma & A Robot Logikája)

Gyakori kérdés: *„Miért látok más dobozt vagy söprést `6ó` és `1n` beállításkor, és honnan tudja a robot, melyik az igazi?”*

Az ICT/SMC módszertanban **NEM tetszőleges percszámot** nézünk egyetlen idősíkon, hanem az **idősíkhoz rendelt gyertyaszámot (Multi-Timeframe Hierarchia)**. A `smc_live_trader.py` kereskedő robot is pontosan így működik:
* **Végrehajtás (Belépő, OB, FVG, Sweep, CHoCH):** Mindig az aktuális idősík utolsó **~100–180 gyertyáján** fut (`AUTO` módban pontosan ezt használja a chart is!). Ha `1m` charton `1n` (1440 gyertya) visszatekintést kapcsolsz, egy 18 órával ezelőtti M1 csúcs eltolja az 50% EQ és OTE sávot!
* **Makro Célpontok (TP, Mennyezet/Padló):** Mindig magasabb idősíkon (**H1 gyertyákon**, `1 nap → 3 nap → 1 hét` lépcsőben) keresi a likviditást.

**Gyakorlati választótábla (Idősík ↔ Ajánlott Visszatekintés):**

| Chart Idősík | Ajánlott Visszatekintés | Gyertyaszám | Mire való? |
| :--- | :--- | :---: | :--- |
| **`1m` / `2m`** | **`AUTO`** vagy **`60p` – `120p`** | ~120–180 | Gyors skalp, pontos belépő (`CHoCH`, `Sweep`, `30p` extrém szűk fókuszhoz) |
| **`3m` / `5m`** | **`AUTO`** vagy **`6ó`** | ~70–120 | Napon belüli fő szerkezet, `London / NY` és `Ázsiai Sáv` elemzése |
| **`15m` / `30m`** | **`AUTO`** vagy **`1n` (24h)** | ~70–100 | Napi irány (`Daily Bias`), `PDH/PDL` és közepes `OB/FVG` zónák |
| **`1H`** | **`AUTO`** vagy **`3n` – `1h`** | ~70–168 | Heti swing csúcsok/aljak, fő `Makro` célárak (Take Profit zónák) |

> **Ökölszabály:** Alapértelmezésben tartsd **`AUTO`** módban (ez 1:1-ben megegyezik a robot belső gondolkodásával). A manuális `30p / 60p / 120p / 6ó / 1n / 3n / 1h` gombokat akkor használd, ha kifejezetten **egy adott időszeletet** (pl. csak az utolsó 30–60 percet vékony piacon, vagy a teljes 3 napot) szeretnél izoláltan megvizsgálni!

---

## II. KIMERÍTŐ RÖVIDÍTÉSJEGYZÉK & FOGALOMTÁR (ALPHABETICAL GLOSSARY)

| Rövidítés | Angol megnevezés | Magyar jelentés | Funkció / Szerep a kereskedésben |
| :--- | :--- | :--- | :--- |
| **OB** | Order Block | Intézményi Megbízási Tömb | Az utolsó ellenirányú gyertya egy heves kitörés előtt; későbbi erős támasz vagy ellenállás. |
| **Bull OB** | Bullish Order Block | Vételi Order Block | Utolsó eső gyertya emelkedő kitörés előtt (<span style="color:#00E676;">■●</span> Zöld doboz + korong); ide visszatérve vételi támasz. |
| **Bear OB** | Bearish Order Block | Eladási Order Block | Utolsó emelkedő gyertya zuhanás előtt (<span style="color:#FF1744;">■●</span> Piros doboz + korong); ide visszatérve eladási ellenállás. |
| **FVG** | Fair Value Gap | Tisztességes Érték Rés (Imbalance) | 3 gyertyás egyoldalú mozgás, ahol kitöltetlen ár-rés maradt (<span style="color:#00C853;">■</span>/<span style="color:#D50000;">■</span> zöld/piros pontozott doboz + korong); mágnesként vonzza az árat. |
| **BOS** | Break of Structure | Piaci Szerkezet Kitörése | A meglévő trend csúcsának vagy mélypontjának áttörése gyertyazárással (<span style="color:#FFA500;">━▼</span> Narancssárga vonal és nyíl); trendfolytatást jelez. |
| **CHoCH** | Change of Character | Piaci Karakterváltás | Az ellenirányú szerkezeti szint áttörése (<span style="color:#00E5FF;">━▲</span> Ciánkék vonal és nyíl); korai trendfordulót jelez. |
| **HH** | Higher High | Magasabb Csúcs | Emelkedő trendben kialakuló új lokális csúcspont. |
| **HL** | Higher Low | Magasabb Mélypont | Emelkedő trendben kialakuló korrekciós mélypont, amely magasabb az előzőnél. |
| **LH** | Lower High | Alacsonyabb Csúcs | Csökkenő trendben kialakuló korrekciós csúcspont, amely alacsonyabb az előzőnél. |
| **LL** | Lower Low | Alacsonyabb Mélypont | Csökkenő trendben kialakuló új lokális mélypont. |
| **EQH** | Equal Highs | Azonos Csúcsok | Dupla vagy tripla csúcs; felette hatalmas eladási stop-likviditás (Buy Stops) fekszik. |
| **EQL** | Equal Lows | Azonos Mélypontok | Dupla vagy tripla alj; alatta hatalmas vételi stop-likviditás (Sell Stops) fekszik. |
| **EQ** | Equilibrium | Egyensúlyi Szint (50%) | A lokális ármozgás matematikai felezőpontja. |
| **OTE** | Optimal Trade Entry | Optimális Kereskedési Belépő | 61.8% – 70.5% Fibonacci visszateszt zóna az Equilibriumon túl (Arany sáv). |
| **PDH / PDL** | Previous Day High / Low | Előző Napi Csúcs és Mélypont | Intraday kereskedés kulcsfontosságú külső likviditási határai. |
| **PWH / PWL** | Previous Week High / Low | Előző Heti Csúcs és Mélypont | Heti makro likviditási szintek. |
| **Mitigation** | Mitigáció (Enyhítés / Kitöltés)| Order Block vagy FVG tesztelése | Amikor az árfolyam eléri és átszúrja az OB-t vagy FVG-t, az intézményi megbízások teljesülnek, a doboz lezárul. |
| **C.E.** | Consequent Encroachment | FVG 50% Kiegyenlítési Szint | A Fair Value Gap pontos matematikai felezővonala; a banki algoritmusok elsődleges kiegyenlítési célára. |
| **IFVG** | Inversion Fair Value Gap | Polaritást Váltó FVG (Swap Zóna) | Olyan korábbi FVG, amit az ár gyertyazárással áttört, így támaszból ellenállássá (vagy fordítva) alakult. |
| **BB** | Breaker Block | Törésblokk (Kiemelt Swap Zóna) | Sikertelen swing vagy stop-vadászat (Sweep) után áttört fordulóponti gyertya; a legmagasabb valószínűségű PD-Array. |
| **Rebalance** | Rebalance (Kiegyenlítés) | Piaci Egyensúly Helyreállítása | Amikor az algoritmus az egyoldalú elmozdulást visszateszteli az 50% C.E. szintig, majd folytatja az eredeti irányt. |
| **Sweep** | Liquidity Sweep / Raid | Likviditássöprés | Egy csúcs vagy mélypont hirtelen kanócos átszúrása, majd azonnali visszahúzódás. |
| **Unicorn** | Unicorn Setup (A++ Model) | Szuper-Konfluens Intézményi Belépő | Breaker Block és Fair Value Gap (FVG) egybeesése egy likviditássöprés után; a legmagasabb valószínűségű setup. |
| **Killzone** | ICT Killzone | Banki Likviditási Időablak | Olyan meghatározott órák (London, NY Open/Close), amikor a központi bankok algoritmusai (IPDA) likviditást injektálnak. |
| **Asian Range** | Asian Range | Ázsiai Konszolidációs Sáv | Éjszakai (00:00–06:00 CET) ársáv; az Asia High és Asia Low szintek a reggeli londoni stop-vadászat (Judas Swing) célpontjai. |
| **Displacement** | Displacement | Intézményi Impulzus Lökés | Olyan kiugróan nagy méretű gyertya (>2.0x ATR), amely valódi banki tőkebeáramlást bizonyít és FVG-t nyit maga után. |
| **Judas Swing** | Judas Swing | Hamis Londoni Kitörés | A London Open első 30-90 percében az ázsiai sáv ellenkező irányú átszúrása, majd azonnali, agresszív megfordulás. |
| **Premium** | Premium Zone | Prémium (Drága) Zóna | Az 50% EQ feletti ártartomány; kizárólag itt érdemes short (eladási) pozíciókat keresni. |
| **Discount** | Discount Zone | Diszkont (Olcsó) Zóna | Az 50% EQ alatti ártartomány; kizárólag itt érdemes long (vételi) pozíciókat keresni. |

---

## III. A GRAFIKON MEGJELENÍTETT VIZUÁLIS ELEMEK, PONTOK ÉS VONALAK

A TradingView Standalone grafikonunkon az SMC réteg szigorúan determinisztikus, a `smart-money-concepts` szakkönyvtár szabályai alapján számított elemeket rajzol ki. Nincsenek felesleges végtelenített vonalak vagy zavaró indikátorok; minden elemnek precíz feladata van:

| Vizuális elem | Szín / Szimbólum | Jelentés &amp; Teendő |
| :--- | :--- | :--- |
| **Bika OB** | <span style="color:#00E676;"><b>■ ●</b></span> Zöld teli doboz + zöld korong | Intézményi vételi támasz (a korong a kezdő gyertyát jelöli) |
| **Medve OB** | <span style="color:#FF1744;"><b>■ ●</b></span> Piros teli doboz + piros korong | Intézményi eladási ellenállás (a korong a kezdő gyertyát jelöli) |
| **Bika / Medve FVG** | <span style="color:#00C853;"><b>■ ●</b></span> Zöld / <span style="color:#D50000;"><b>■ ●</b></span> Piros pontozott doboz + korong | Kitöltetlen árrés (imbalance), mágnesként vonzza az árat |
| **C.E. (50% Felező)** | <span style="color:#90A4AE;"><b>╌</b></span> Pontozott felezővonal | FVG matematikai 50%-os egyensúlyi kiegyenlítési szintje |
| **🔄 Swap Támasz (Bull)** | <span style="color:#00E676;"><b>■ ●</b></span> Zöld szaggatott doboz + korong | Áttört Bear FVG vagy Bullish Breaker Block (támasz) |
| **🔄 Swap Ell. (Bear)** | <span style="color:#FF1744;"><b>■ ●</b></span> Piros szaggatott doboz + korong | Áttört Bull FVG vagy Bearish Breaker Block (ellenállás) |
| **🦄 UNICORN (A++)** | <span style="color:#FFD700;"><b>■ ▲/▼</b></span> Arany keretes doboz + arany nyíl | Breaker + FVG szuper-konfluencia (legmagasabb találati arány) |
| **Ázsiai Sáv (Asia H/L)** | <span style="color:#80D8FF;"><b>● ╌</b></span> Világoskék korong + pontozott vonal | Éjszakai (00:00–06:00) likviditási határok (`Asia High` / `Asia Low`) |
| **⚡ Displacement** | <span style="color:#FFEA00;"><b>●</b></span> Sárga korong (`⚡ DISP`) | Átlagon felüli (>2× ATR) intézményi tőkeinjekciós impulzusgyertya |
| **👑 Horizont Csúcs/Alja** | <span style="color:#FFD700;"><b>● ╌</b></span> Arany korong + pontozott vonal | A választott visszatekintési időablak abszolút csúcsa és alja |
| **BOS Kitörés** | <span style="color:#FFA500;"><b>━ ▼/▲</b></span> Narancs szaggatott vonal + nyíl | Trendfolytató struktúratörés (új csúcs/alj) |
| **CHoCH Fordulat** | <span style="color:#00E5FF;"><b>━ ▼/▲</b></span> Cián szaggatott vonal + nyíl | Korai trendforduló jelzés |
| **ZigZag Szál** | <span style="color:#78909C;"><b>〰</b></span> Áttetsző szürkéskék vonal | Swing csúcsok és völgyek láncolata |
| **Equilibrium (50%)** | <span style="color:#90A4AE;"><b>╌</b></span> Szürke pontozott vonal | A helyi ársáv 50%-os egyensúlyi szintje |
| **OTE Golden Pocket** | <span style="color:#FFD700;"><b>■</b></span> Arany szaggatott doboz | Optimális belépési sáv (61.8% – 70.5% Fibonacci) |
| **Likviditás (BSL / EQH)** | <span style="color:#FF7043;"><b>● ╌</b></span> Narancspiros korong + szaggatott vonal | Vételi stop-likviditási pool (EQH / korábbi csúcsok felett) |
| **Likviditás (SSL / EQL)** | <span style="color:#26C6DA;"><b>● ╌</b></span> Ciánkék korong + szaggatott vonal | Eladási stop-likviditási pool (EQL / korábbi mélypontok alatt) |
| **🧹 SWEEP (Söprés)** | <span style="color:#FF1744;"><b>▼ ━</b></span> / <span style="color:#00E676;"><b>▲ ━</b></span> Piros/Zöld nyíl + vonal | Kanócos likviditássöprés (Turtle Soup fordulat) |
| **🎯 Makro / H1 OB** | <span style="color:#FF5252;"><b>▼ ╌</b></span> / <span style="color:#00E676;"><b>▲ ╌</b></span> Piros/Zöld vonal, doboz + nyíl | Magasabb idősíkos célárak, ellenállások és támaszok |
| **⚖️ BPR (Balanced Price Range)** | <span style="color:#00E5FF;"><b>■ ●</b></span> Cián szaggatott doboz + korong | Két ellentétes FVG átfedése; extrém erős mágnes/forduló zóna |
| **RB (Rejection Block)** | <span style="color:#69F0AE;"><b>● ╌</b></span> / <span style="color:#FF8A80;"><b>● ╌</b></span> Világoszöld/Korall korong + vonal | Hosszú kanócos visszautasítási szint (`RB (Test)`) |
| **VI (Volume Imbalance)** | <span style="color:#B9F6CA;"><b>■</b></span> / <span style="color:#FF80AB;"><b>■</b></span> Halványzöld/Rózsaszín pontozott doboz | Két egymást követő gyertyatest közötti nyitás-zárás rés |
| **TDO (True Day Open)** | <span style="color:#E040FB;"><b>╌</b></span> Lila pontozott vonal | Napi intézményi nyitóár (00:00 NY idő szerint) |
| **PDH / PDL** | <span style="color:#ECEFF1;"><b>╌</b></span> Pontozott fehér vonalak | Előző kereskedési napi csúcs és mélypont |
| **Bid / Poz. / Pend. / S-R** | <span style="color:#4169E1;"><b>╌</b></span> Kék | <span style="color:#228B22;"><b>━╌</b></span> Zöld / <span style="color:#B22222;"><b>━╌</b></span> Piros | Élő Bid ár, nyitott MT5 pozíciók (`E`), pendingek (`PG/PS`) és S/R szintek |

### 3.1. Order Blockok (Bika & Medve OB)
* **Kinézet:** Áttetsző téglalap a grafikonon, a kezdő gyertyánál egy koronggal (<span style="color:#00E676;">●</span> vagy <span style="color:#FF1744;">●</span>) és felirattal: `OB (vol%)`.
* **Bika OB (<span style="color:#00E676;">■ ●</span> Zöld `#00E676`):**
  * Akkor jön létre, amikor egy mélyponton az intézmények nagy tételben vásárolnak. Az utolsó eső gyertya testét és kanócát fedi le.
  * **Kereskedési szabály:** Amikor az árfolyam később visszaesik ebbe a zöld dobozba, az intézmények védik a pozíciójukat → **Vételi zóna**.
* **Medve OB (<span style="color:#FF1744;">■ ●</span> Piros `#FF1744`):**
  * Akkor jön létre, amikor egy csúcsponton az intézmények eladnak. Az utolsó emelkedő gyertya tartományát fedi le.
  * **Kereskedési szabály:** Amikor az árfolyam felemelkedik ebbe a piros dobozba → **Eladási zóna**.
* **Mitigáció:** A doboz jobb széle pontosan addig nyúlik, amíg egy későbbi gyertya bele nem szúr. Ha áttöri, az OB megszűnik (mitigálva lett).

### 3.2. Fair Value Gap (FVG)
* **Kinézet:** Zöld (<span style="color:#00C853;">■ ●</span>) vagy Piros (<span style="color:#D50000;">■ ●</span>) pontozott szegélyű áttetsző téglalap a kezdő gyertyánál koronggal, `Bika FVG` / `Medve FVG` felirattal.
* **Képződése:** Három egymást követő gyertya esetén az 1. gyertya High értéke nem éri el a 3. gyertya Low értékét (felfelé FVG), vagy az 1. gyertya Low értéke magasabb a 3. gyertya High értékénél (lefelé FVG).
* **Funkció:** A piac a hatékonyságra törekszik. Ha rés marad, az árfolyamot szinte kötelezően visszahúzza, hogy a kimaradt megbízások teljesülhessenek. Kiváló célár (Take Profit) vagy visszateszt belépési pont.

### 3.3. Break of Structure (BOS)
* **Kinézet:** Narancssárga (`#FFA500`) vízszintes szaggatott vonalszakasz és egy narancssárga kitörési nyíl `BOS` felirattal.
* **Szabály:** Emelkedő trendben egy korábbi csúcs (Higher High), csökkenő trendben egy korábbi mélypont (Lower Low) áttörése gyertyatesttel.
* **Üzenet:** A meglévő trend él és dinamikus, a piac folytatja az utat az adott irányba.

### 3.4. Change of Character (CHoCH)
* **Kinézet:** Ciánkék (`#00E5FF`) vízszintes szaggatott vonalszakasz és ciánkék nyíl `CHoCH` felirattal.
* **Szabály:** Emelkedő trendben a piac letöri az utolsó emelkedést indító mélypontot (Higher Low), vagy csökkenő trendben áttöri az utolsó esést indító csúcsot (Lower High).
* **Üzenet:** **TRENDFORDULÓ!** A vevők vagy eladók elvesztették a kontrollt. Ez az első komoly figyelmeztetés pozíciózárásra vagy megfordulásra.

### 3.5. Swing ZigZag Vonallánc
* **Kinézet:** Vékony, áttetsző szürkéskék vonal a csúcsok és völgyek között.
* **Célja:** Egyetlen pillantással láthatóvá teszi a piaci struktúra geometriáját, kiszűrve a belső gyertyazajt.

### 3.6. Equilibrium és OTE (Optimal Trade Entry)
* **Equilibrium (50% szint):** A helyi High és Low pontos közepe.
* **OTE Zóna (61.8% – 70.5%):** Arany szaggatott doboz. A piac ritkán fordul pontosan az 50%-nál; az intézményi algoritmusok leggyakrabban a 61.8% és 70.5% közötti mély korrekciós zónába húzzák vissza az árat a megbízások felhalmozásához.

### 3.7. Likviditási Szintek (BSL & SSL)
* **Buy-Side Liquidity (BSL - Narancssárga szaggatott vonal):** A korábbi csúcsok és Equal Highs (EQH) felett fekvő vételi stop-likviditás. A bankok ide hajtják fel az árat eladási megbízások felvételéhez.
* **Sell-Side Liquidity (SSL - Ciánkék szaggatott vonal):** A korábbi mélypontok és Equal Lows (EQL) alatt fekvő eladási stop-likviditás. A bankok ide nyomják le az árat vételi megbízások felvételéhez.

### 3.8. 🧹 SWEEP (Likviditási Söprés & Turtle Soup)
* **Kinézet:** Piros fentről mutató nyíl (`🧹 SWEEP BSL`) a csúcs átszúrásakor, vagy zöld lentről mutató nyíl (`🧹 SWEEP SSL`) a mélypont átszúrásakor, kiegészítve a szintet a söprő kanóccal összekötő vonallal.
* **Jelentése:** Az árfolyam szándékosan átszúrta a kulcsszintet, begyűjtötte a lakossági stopokat, de a gyertya teste visszazárt a sávba. **Azonnali és agresszív trendfordulót jelez a szemközti likviditási szint felé!**

### 3.9. Previous Day High & Low (PDH / PDL)
* **Kinézet:** Finom pontozott sárgásfehér szintvonalak a teljes grafikonon.
* **Szerepe:** Az előző kereskedési nap legmagasabb és legalacsonyabb ára. Az intézményi napon belüli kereskedés legfontosabb külső határai.

### 3.10. Kiegyenlítési Szint: Consequent Encroachment (C.E. 50%)
* **Kinézet:** Pontozott felezővonal az FVG dobozok belsejében (`CE` szint).
* **Matematikai definíció:**
  $$CE = \frac{\text{FVG Top} + \text{FVG Bottom}}{2}$$
* **Intézményi funkció:** Az algoritmusok (IPDA) nem feltétlenül töltik ki az FVG 100%-át. A kiegyenlítéshez (Rebalance) az 50%-os felezőpont elérése már elegendő ("fair price"). Ha az árfolyam eléri a C.E. vonalat és kanóccal visszapattan róla, az a legerősebb folytatólagos jelzés!

### 3.11. Swap Zónák: Inversion FVG (IFVG) & Breaker Blocks (BB)
* **Kinézet:** 
  * **Bullish Swap Támasz (Smaragdzöld `#00E676` szaggatott doboz + `🔄 SWAP (Támasz)`):** Vételi zóna.
  * **Bearish Swap Ellenállás (Korallvörös `#FF1744` szaggatott doboz + `🔄 SWAP (Ell.)`):** Eladási zóna.
* **Inversion FVG (IFVG):**
  * Ha egy korábbi Bullish FVG-t az árfolyam hevesen lefelé áttör (gyertyatesttel zár alatta), a szint nem vész el: ellenállássá válik!
  * Amikor az árfolyam alulról visszateszteli ezt az áttört zónát, eladási (short) megbízást nyitunk.
* **Breaker Block (BB):**
  * A legmagasabb valószínűségű intézményi fordulós sablon: egy Stop Run / Sweep után az árfolyam áttöri az ellenoldali swing pontot.
  * A sweep és a kitörés közötti swing gyertya válik Breaker Blockká, ami Support ↔ Resistance polaritást váltva védi az új irányt.

### 3.12. Az UNICORN Modell: Az A++ Kategóriájú Intézményi Belépő
* **Kinézet:** Arany szegélyű zöld vagy piros szaggatott téglalap, a kitörésnél `🦄 UNICORN (A++)` jelvénnyel.
* **Intézményi háttere:** A legtöbb veszteséget az okozza, ha a kereskedő egyetlen elszigetelt jelet lát (pl. csak FVG, vagy csak egy gyenge OB). Az UNICORN a legritkább, de legbiztosabb jelzés:
  1. A piac kisöpri a likviditást (Sweep).
  2. Létrejön a piaci karakterváltás és a **Breaker Block**.
  3. A kitörés olyan heves, hogy egy **Fair Value Gap (FVG) pontosan a Breaker Block belsejébe simul**.
* **Kereskedési szabály:** Amikor az árfolyam visszatér ebbe az átfedő zónába, a Breaker és az FVG egymás erejét többszörözi meg → **Azonnali pozíciónyitás limit megbízással**, Stop Loss közvetlenül a Breaker érvénytelenségi szintje mögé!

### 3.13. "Time & Price": Ázsiai Sáv (Asian Range) és a Judas Swing Csapda
* **Kinézet:** Két vízszintes égszínkék (`#80D8FF`) pontozott vonal: `Asia High` és `Asia Low`.
* **Mi az ázsiai sáv?** Az éjszakai (00:00 – 06:00 CET) alacsony likviditású konszolidáció. A lakossági kereskedők stopjai pontosan az ázsiai csúcs felett és mélypont alatt gyűlnek össze.
* **A Judas Swing mechanizmusa:** Amikor 08:00-kor kinyit a londoni banki kereskedés, az árfolyam szinte azonnal hevesen megindul az ázsiai csúcs vagy mélypont felé, átszúrja azt (hamis kitörés), aktiválja a stopokat, majd **azonnal 180 fokos fordulatot vesz a nap valódi iránya felé**. Ha látod a kék pontozott ázsiai határokat, soha többé nem ugrasz be a reggeli hamis kitöréseknek!

### 3.14. Intézményi Időablakok (Killzones: London Open, NY Open, London Close)
* **Kinézet:** A bal felső fejlécben élő színes jelvény (pl. `⏰ LONDON OPEN KZ`, `⏰ NY OPEN KZ`, `⏰ OFF-HOURS`).
* **Órarend (CET / Magyar idő szerint):**
  * **08:00 – 11:00 CET:** London Open Killzone (A nap legfontosabb manipulációs és főtrend-indító ablaka).
  * **11:00 – 13:00 CET:** London Lunch (Konszolidációs holtidő, kereskedés kerülendő).
  * **13:00 – 16:00 CET:** New York Open Killzone (Forex és Arany US makrohírek és fő trend folytatás).
  * **14:30 – 17:00 CET:** New York Index AM Killzone (US100 / NAS100 és US30 robbanásszerű mozgása).
  * **16:00 – 17:00 CET:** London Close (Európai bankok profitrealizálási órája, gyakori ellenirányú korrekciók).

### 3.15. Displacement: A Valódi Banki Tőkebeáramlás Védjegye
* **Kinézet:** Sárga <span style="color:#FFEA00;">**●**</span> `⚡ DISP` marker a gyertya felett vagy alatt.
* **Jelentése:** Olyan gyertya, amelynek a teste legalább a helyi átlag kétszerese (> 2.0x ATR), és FVG-t nyit. Ez bizonyítja, hogy nem kisbefektetők vánszorognak a piacon, hanem egy központi banki algoritmus lépett be tőkével.

### 3.16. ⚖️ BPR (Balanced Price Range — Kiegyensúlyozott Ártartomány)
* **Kinézet:** Ciánkék (<span style="color:#00E5FF;">**■ ●**</span>) szaggatott doboz, `⚖️ BPR` felirattal.
* **Mi ez egyszerűen?** Akkor jön létre, amikor az ár először hevesen elindul egyik irányba (nyit egy FVG-t), majd szinte azonnal ugyanakkora erővel visszafordul (nyit egy ellenkező irányú FVG-t). Ahol a két rés fedi egymást, ott egy **duplán kiegyensúlyozott zóna** keletkezik.
* **Hogyan használd?** Ha az ár visszatér ebbe a cián dobozba, az új irány felé nagyon éles visszapattanás várható.

### 3.17. Rejection Block (RB — Kanóc-Visszautasítási Szint)
* **Kinézet:** Világoszöld (<span style="color:#69F0AE;">**● ╌**</span>) vagy korall (<span style="color:#FF8A80;">**● ╌**</span>) szaggatott vonal és korong, `RB (Test)` felirattal.
* **Mi ez egyszerűen?** Amikor egy fordulóponton a gyertyák hosszú kanócot hagynak, a kanóc töve (ahol a gyertyatest véget ér) jelzi, hogy a nagy szereplők ott határozottan visszautasították a további mozgást.
* **Hogyan használd?** Ha az ár újra megközelíti ezt a szaggatott vonalat, gyakran pontosan erről fordul meg anélkül, hogy elérné a kanóc legvégét.

### 3.18. Volume Imbalance (VI — Gyertyatest-Rés)
* **Kinézet:** Halványzöld (<span style="color:#B9F6CA;">**■**</span>) vagy rózsaszín (<span style="color:#FF80AB;">**■**</span>) pontozott kis doboz.
* **Mi ez egyszerűen?** Két egymást követő gyertya teste között rés marad (az egyik záróára és a következő nyitóára között ugrás van, csak a kanócok érnek össze).
* **Hogyan használd?** Finom mikro-mágnesként működik: a piac szereti visszatölteni ezt a kis rést, mielőtt továbbindul.

### 3.19. True Day Open (TDO — Valódi Napi Nyitóár)
* **Kinézet:** Lila (<span style="color:#E040FB;">**╌**</span>) pontozott vízszintes vonal.
* **Mi ez egyszerűen?** A New York-i éjféli (00:00 EST / 06:00 CET) nyitóár. Az intézményi algoritmusok ehhez a vonalhoz viszonyítanak:
  * **Bullish napon** a nagy szereplők szeretnek a `TDO` **alatt** (olcsón) vásárolni, mielőtt felfelé viszik az árat.
  * **Bearish napon** szeretnek a `TDO` **felett** (drágán) eladni, mielőtt lefelé nyomják a piacot.

---

## IV. A GRAFIKON KEZELŐFELÜLETE ÉS NAVIGÁCIÓ

A grafikon felső vezérlősávja és bal felső lebegő információs panelje minden szükséges eszközt kézre állít:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ [1m][2m][3m][5m][15m][30m][1H]  [🌐 SMC: BE]  [🎚️ NORMÁL]  [⏱️ AUTO]  [🏷️ Árak: BE]  [📖 Útmutató]          │
├──────────────────────┬─────────────────────────────────────────────────────────────────────────────────────────┤
│ 🌐 SMC [BTCUSD • 1M] │                                                                                         │
│ ● BEARISH            │                                                                                         │
│ ⏰ NY OPEN ⏱️ AUTO   │                                                                                         │
│ 📊 Sáv / 50% EQ / OTE│         [GYERTYÁK, ORDER BLOCKOK, FVG-K, SWEEP/CHoCH NYILAK,                           │
│ 🎯 Makro: ▲ / ▼      │          MT5 POZÍCIÓK (E), PENDINGEK (PG/PS) ÉS ÉLŐ BID VONAL...]                      │
│ ──────────────────── │                                                                                         │
│ Jelmagyarázat:       │                                                                                         │
│ ▲▼━ BOS | CHoCH      │                                                                                         │
│ ▲▼■ 🦄 Unicorn (A++) │                                                                                         │
│ ▼━ ▲━ 🧹 Sweep       │                                                                                         │
│ ■● Bika / Medve OB   │                                                                                         │
│ ●╌ BSL / SSL / RB... │                                                                                         │
└──────────────────────┴─────────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.1. Idősík Választó Gombok (`1m` ... `1H`)
* **1M & 2M (Mikro Időzítés):** Itt látod a legfrissebb gyertyákat nagy felbontásban. A belépőket mindig itt érdemes megerősíteni (pl. 1M CHoCH nyíl).
* **3M & 5M (Napközbeni Helyi Mozgás):** A legfontosabb scalper idősík. Megmutatja az aktuális 2-3 órás konszolidációs sávot és a friss Order Blockokat.
* **15M, 30M & 1H (Makro Irány):** Megmutatja a nap fő trendjét (Daily/HTF Bias) és a nagyobb intézményi zónákat.
* **Automatikus Zoom:** Idősíkváltáskor a grafikon nem ugrik el a semmibe; a rendszer azonnal az utolsó gyertyákra fókuszál (`setVisibleLogicalRange`).

### 4.2. Gombok Funkciói & Testreszabhatóság
* **`[ 🌐 SMC: BE / KI ]` (<kbd>S</kbd>):** Egyetlen kattintással ki- és bekapcsolja az összes SMC rajzot és a bal oldali függőleges jelmagyarázatot.
* **`[ 🎚️ ALAP / NORMÁL / SZŰRT / TELJES ]` (<kbd>D</kbd> | Jobb klikk: közvetlen menü):**
  * **ALAP:** Csak a legközelebbi aktív Bika/Medve OB, 1 FVG és 1-1 fő támasz/ellenállás.
  * **NORMÁL:** Kiegyensúlyozott napi kereskedési nézet.
  * **SZŰRT:** Csak erős (≥55%) intézményi OB-k és szignifikáns FVG-k.
  * **TELJES:** Minden mikro fraktál és belső struktúra.
* **`[ ⏱️ AUTO / 30p / 60p / 120p / 6ó / 1n / 3n / 1h / MAX ]` (<kbd>H</kbd> | Jobb klikk: közvetlen menü):**
  * Meghatározza a visszakeresési horizontot — közvetlenül átméretezi a helyi Fibo/OTE sávot, az OB-kat, FVG-ket és a makro csúcs/alj horgonyokat.
* **`[ 🏷️ Árak: BE / KI ]` (<kbd>P</kbd>):** Ki- és bekapcsolja a szinteken és dobozokon megjelenő numerikus árcímkéket.
* **`[ 📖 Útmutató ]`:** Megnyitja ezt a teljes, részletes tankönyvet közvetlenül a grafikon mellett, egy kényelmes, görgethető ablakban!
* **További gyorsbillentyűk:**
  * `End`: Azonnal visszaugrik a valós idejű legfrissebb gyertyához.
  * `R`: Alaphelyzetbe állítja a zoomot és a gyertyatávolságot (Reset).

### 4.3. A Bal Oldali Függőleges Jelmagyarázat (HUD) Felépítése
* **Pozíció:** `top: 34px; left: 8px; width: 262px;` — közvetlenül a bal szélen, függőleges oszlopban helyezkedik el, így a grafikon középső és jobb oldali része szabadon marad!
* **Felépítése:**
  1. **Fejléc:** Instrumentum, idősík és a trend iránya (`BULLISH` = zöld, `BEARISH` = piros, `NEUTRAL` = sárga), Killzone és Horizont jelvény.
  2. **Ársáv és OTE koordináták:** Pontos árak a helyi High, Low, Equilibrium, OTE és Makro határokra.
  3. **Strukturális jelzések:** Mutatja a legutolsó BOS/CHoCH kitörést, Sweep-et, Swap és Unicorn zónát.
  4. **Függőleges Jelmagyarázat:** A grafikonon használt minden nyíl (<span style="color:#FFA500;">▲▼</span> <span style="color:#00E5FF;">▲▼</span> <span style="color:#FFD700;">▲▼</span> <span style="color:#FF1744;">▼</span> <span style="color:#00E676;">▲</span>), korong (<span style="color:#00E676;">●</span> <span style="color:#FF7043;">●</span> <span style="color:#26C6DA;">●</span> <span style="color:#FFEA00;">●</span> <span style="color:#FFD700;">●</span> <span style="color:#80D8FF;">●</span>), doboz (<span style="color:#00E676;">■</span> <span style="color:#FF1744;">■</span> <span style="color:#FFD700;">■</span> <span style="color:#00E5FF;">■</span>) és vonal (<span style="color:#90A4AE;">╌</span> <span style="color:#E040FB;">╌</span> <span style="color:#4169E1;">╌</span>) pontos színkódos összefoglalója.

---

## V. AUTOMATIKUS FRISSÜLÉSI CIKLUSOK (CANDLE CLOSE & TIMER)

A rendszer garantálja, hogy soha ne nézz elavult szinteket:
1. **Azonnali Gyertyazárási Esemény (`New Bar`):**
   Amikor az MT5-ből érkező tick percváltást vagy új bár megnyitását jelzi, a háttérben futó aggregátor azonnal véglegesíti az előző gyertyát, és **80 milliszekundumon belül** lefut a mikroszintű kalkuláció. Az Order Blockok, FVG-k és a doboz számai azonnal frissülnek.
2. **30 Másodperces Garantált Időzítő (`Periodic Timer`):**
   Még akkor is, ha a piacon kevés a mozgás, egy belső 30 másodperces óra folyamatosan újraértékeli az aktuális ársávot és az OTE határokat.

---

## VI. GYAKORLATI SCALPER STRATÉGIA (STEP-BY-STEP PLAYBOOK)

### A. Vételi (Long) Belépési Recept
1. **Irány (5M / 15M):** A helyi piac emelkedő jellegű (`BULLISH`), alatta zöld Bika OB (<span style="color:#00E676;">■ ●</span>) vagy nyitott FVG található.
2. **Visszatesztelés:** Az árfolyam korrigál lefelé, belép az 50% alatti **Diszkont Zónába**, és eléri az arany OTE sávot (61.8% – 70.5%) vagy a zöld Bika OB dobozát.
3. **Megerősítés (1M):** Válts át 1M-re! Várd meg, amíg a lefelé tartó mikromozgást egy felfelé mutató ciánkék <span style="color:#00E5FF;">**⚡ CHoCH (BULL)**</span> nyíl töri meg.
4. **Belépés:** Nyiss `BUY` pozíciót közvetlenül a CHoCH gyertya zárásakor!
5. **Stop Loss (SL):** A zöld Bika OB alja alá 2-3 ponttal (soha ne közvetlenül a vonalra, hogy a kanócos teszt ne üsse ki!).
6. **Take Profit (TP):** A legközelebbi piros Medve OB (<span style="color:#FF1744;">■ ●</span>), a legfelső Equal Highs (EQH) szint, vagy a helyi High.

### B. Eladási (Short) Belépési Recept
1. **Irány (5M / 15M):** A helyi piac csökkenő jellegű (`BEARISH`), felette piros Medve OB (<span style="color:#FF1744;">■ ●</span>) vagy nyitott FVG található.
2. **Visszatesztelés:** Az árfolyam felfelé korrigál, belép az 50% feletti **Prémium Zónába**, és megérinti a piros Medve OB-t vagy az OTE sávot.
3. **Megerősítés (1M):** Válts át 1M-re! Várd meg a lefelé mutató ciánkék <span style="color:#00E5FF;">**⚡ CHoCH (BEAR)**</span> kitörési nyilat.
4. **Belépés:** Nyiss `SELL` pozíciót a CHoCH gyertya zárásakor!
5. **Stop Loss (SL):** A piros Medve OB teteje fölé 2-3 ponttal.
6. **Take Profit (TP):** A legközelebbi zöld Bika OB (<span style="color:#00E676;">■ ●</span>), az Equal Lows (EQL) likviditási szint, vagy a helyi Low.

### C. Kötés Előtti 5 Pontos Önellenőrző Checklist (Kezdőknek Kötelező!)
Mielőtt rákattintasz a **BUY** vagy **SELL** gombra, fuss végig ezen az 5 kérdésen:
1. **Zóna rendben?** Vételnél a `50% EQ` vonal **alatt** (Diszkont), eladásnál a `50% EQ` **felett** (Prémium) vagyok?
2. **Volt-e csapda (`🧹 SWEEP`)?** Láttam már egy piros vagy zöld Sweep nyilat egy korábbi csúcs/alj felett/alatt? *(Ha nem, lehet, hogy még csak most jön a stop-vadászat!)*
3. **Volt-e szerkezetváltás (`CHoCH` / `BOS`)?** Megjelent már a cián `CHoCH` nyíl az új irányba?
4. **Van-e támasz/ellenállás mögöttem?** Egy zöld `Bika OB / FVG / OTE` (vagy arany `🦄 Unicorn`) doboz széléről szállok be?
5. **Hol a célár (`🎯 Makro` / szemközti likviditás)?** Van elég tér a következő szemközti dobozig vagy `BSL/SSL` szintig, hogy megérje a kockázatot?

### D. Lépésről Lépésre Példatár (4 Valósághű Szituáció)

* **1. Eset — Az "Unicorn (A++)" Szuper-Belépő (Arany Doboz + Arany Nyíl):**
  * *Mit látsz a charton?* Az árfolyam leszúr egy mélypont alá (`🧹 SWEEP SSL` zöld nyíl), majd hirtelen nagy erővel (`⚡ DISP` sárga kör) felfelé tör, és megjelenik egy **arany keretes doboz** <span style="color:#FFD700;">**🦄 UNICORN (A++)**</span> felirattal.
  * *Mit csinálsz?* Nem kergeted az árat a csúcson! Megvárod, amíg 1–3 perc múlva visszacsorog az arany doboz tetejére/közepére, ott nyitsz **BUY**-t, a Stop Losst pedig az arany doboz alja alá teszed.

* **2. Eset — A "Dupla Mágnes" (`⚖️ BPR` Cián Doboz):**
  * *Mit látsz a charton?* Az ár először gyorsan felszúrt, majd azonnal visszaesett, és az elemző kirajzolt egy cián szaggatott **`⚖️ BPR`** dobozt.
  * *Mit csinálsz?* Ha az ár alulról visszateszteli ezt a cián dobozt (és egybeesik a Prémium zónával), az ideális **SELL** belépési hely.

* **3. Eset — A "Kanóc-Visszautasítás" (`RB (Test)`):**
  * *Mit látsz a charton?* A gyertyák korábban hagytak egy hosszú alsó kanócot, amelynek a tövében ott fut a világoszöld szaggatott `RB (Test)` vonal.
  * *Mit csinálsz?* Ha az ár visszaesik idáig és nem tud gyertyatesttel alázárni, az megerősíti, hogy a vevők védik a szintet.

* **4. Eset — Mikor NE köss? ("Senki Földje" Csapda):**
  * *Mit látsz a charton?* `⏰ OFF-HOURS` jelvény (éjszaka vagy `11:00–13:00` ebédidő), az ár pontosan a szürke `50% EQ` vonalon táncol, és se `SWEEP`, se `CHoCH` nem volt az elmúlt 20 percben.
  * *Mit csinálsz?* **Semmit!** Megtartod a tőkédet, és megvárod a következő Killzone-t vagy tiszta Sweep + CHoCH jelet.

---

## VII. GYAKRAN ISMÉTELT KÉRDÉSEK (GYIK)

* **K: Miért tűnt el egy zöld vagy piros doboz a grafikonról?**
  * V: Mert az árfolyam teljesen áttörte azt. Ekkor a benne lévő intézményi megbízások teljesültek (mitigáció történt), így a szint érvényét vesztette, és a rendszer eltávolította, hogy ne zavarja a látképet.
* **K: Miért nincsenek végtelenített vízszintes vonalak a teljes képernyőn?**
  * V: Az intézményi kereskedésben a szinteknek élettartama van. A korábbi végtelen vonalak ("sínek") összemosták a napokkal ezelőtti elavult szinteket a friss mozgással. A zárt dobozok és szakaszok tisztán csak a releváns zónákat mutatják.
* **K: Hogyan befolyásolja az SMC réteg az automatikus kereskedést (Direct Market Execution)?**
  * V: Az SMC réteg egy teljesen független, tiszta vizuális és elemző modul. Semmilyen módon nem lassítja vagy akadályozza az MT5 EA és a ZMQ bridge közötti villámgyors piaci végrehajtást.

---

## VIII. ICT MÉLYÍTŐ TANKÖNYV — A PIAC BELSŐ MOTORJA (PO3, IRL↔ERL, PD-ARRAY, MAKRÓK)

Ez a fejezet az `ict-knowledge-library` intézményi tananyagát fordítja le gyakorlati, magyar nyelvű rendszerre. Ha ezt az 5 modellt megérted, összeáll a teljes kép arról, **miért** mozog úgy az árfolyam, ahogy a charton látod.

### 8.1. Power of Three (PO3 / AMD) — A 3 Fázisú Piacmozgás
Minden nap, minden 4 órás gyertya és minden főbb kereskedési session (London, New York) szinte mindig ugyanezen a 3 fázison megy keresztül:

```
   [A] Accumulation        [M] Manipulation (Csapda!)       [D] Distribution (Valódi Trend)
   Oldalazás, stopok       Hamis kitörés az ellenkező       A nagybankok elindítják az árat
   gyűjtése a sáv két      irányba (Sweep / Judas Swing),   a valódi cél felé, közben FVG-t
   szélén (pl. Ázsia).     hogy kiüssék a stopokat!         és CHoCH-ot hagyva maguk után.

       ┌─────────┐                ▲ (BSL Sweep!)
   ────┤  Sáv    ├────            │  ╲
       └─────────┘               ╱    ╲  <-- Itt lép be a tájékozott kereskedő!
                                ╱      ╲
                                        ╲__________▼ (Valódi esés / TP)
```

* **Tanulság kezdőknek:** Ha épp most tört ki az ár az oldalazásból (`[A]`) egy nagy kanóccal (`[M]`), **ne ugorj bele a kitörés irányába**, mert nagy eséllyel az a **Manipuláció**! Várd meg a **`🧹 SWEEP`** + **`CHoCH`** jelet az ellenkező irányba — az indítja a **`[D]` (Distribution)** szakaszt, ahol a valódi pénz van.

### 8.2. A Piac Kétütemű Motorja: IRL ↔ ERL (Belső ↔ Külső Likviditás)
Az árfolyam soha nem céltalanul kóborol; két dolog között ingázik (mint egy pingponglabda):
* **ERL (External Range Liquidity — Külső Likviditás):** A sáv szélein lévő stop-csoportok (`BSL`, `SSL`, `PDH`, `PDL`, `Asia High/Low`).
* **IRL (Internal Range Liquidity — Belső Likviditás):** A sáv belsejében maradt egyensúlytalanságok (`FVG`, `Order Block`, `BPR`, `OTE`).

**Az örök szabály:**
1. Ha az ár épp kisöpört egy **külső szintet (`ERL` — pl. `🧹 SWEEP BSL`)**, a következő célja szinte mindig egy **belső doboz (`IRL` — pl. a legközelebbi `FVG` vagy `OB`)**!
2. Ha az ár megérintett és visszapattant egy **belső dobozról (`IRL`)**, a következő célja a szemközti **külső likviditás (`ERL` — `BSL`/`SSL` vagy `🎯 Makro`)**!

### 8.3. PD-Array Hierarchia — Melyik Zónát Éri El Először az Ár?
Amikor az ár az **`50% EQ`** egyensúlyi vonaltól elindul kifele (Prémiumba felfelé vagy Diszkontba lefelé), az ICT szerint meghatározott **távolsági sorrendben** találkozik az intézményi zónákkal:

| Sorrend | Zóna típusa (EQ → Szél felé) | Mit jelent a gyakorlatban? |
| :---: | :--- | :--- |
| **1.** | **Swap / Mitigation Block** | Legközelebb van az 50%-hoz — az első tesztelt fordulós zóna |
| **2.** | **Breaker Block (`🦄 Unicorn` magja)** | **Elsőbbségi szabály:** ha van aktív Breaker/Unicorn, az gyakran megfogja az árat még az OB előtt! |
| **3.** | **FVG / BPR / VI** | Kitöltetlen árrések — mágnesként vonzzák az árat (`C.E. 50%`-ig vagy teljes zárásig) |
| **4.** | **Order Block (`Bika / Medve OB`)** | A fő intézményi védelmi tömb |
| **5.** | **Rejection Block (`RB`)** | A kanóc töve, közvetlenül a csúcs/alj előtt |
| **6.** | **Külső Csúcs / Alj (`BSL / SSL`)** | A legkülső stop-pool ("a pálya vége") |

> **Gyakorlati tipp:** Egy **friss (még nem tesztelt)** zóna mindig erősebb, mint egy már többször megszúrt zóna. Ha egy **H1-es zóna** (`🎯 H1 OB`) fedi az **1M/5M-es zónát**, az dupla biztonság (HTF Konfluencia)!

### 8.4. Programozott Időablakok: ICT Makrók (`⚡`) és Silver Bullet (`🔫`)
A bal felső HUD-ban néha megjelenik az **`⚡ MACRO`** vagy **`🔫 SILVER BULLET`** jelvény. Ezek nem véletlenek — a banki algoritmusok pontos órarend szerint kapcsolnak magasabb sebességbe:

* **ICT Makró ablakok (20 perces gyorsított sávok, kerek órák körül `:50–:10`):**
  * **NY 00:50–01:10** *(CET 06:50–07:10)* — Korai London előtti mozgás
  * **NY 02:50–03:10** *(CET 08:50–09:10)* — **London Open Makró** (klasszikus Judas Swing időablak!)
  * **NY 09:50–10:10** *(CET 15:50–16:10)* — **NY Délelőtti Makró** (US tőzsdenyitás utáni nagy lökés)
  * **NY 13:50–14:10** *(CET 19:50–20:10)* — NY Délutáni első makró
  * **NY 14:50–15:10** *(CET 20:50–21:10)* — NY Zárás előtti makró
* **Silver Bullet (`🔫`):** Speciális 1 órás ablakok (**London 03:00–04:00 NY**, **NY AM 10:00–11:00 NY**, **NY PM 14:00–15:00 NY**), amikor egy tiszta **`SWEEP` + `FVG`** belépő különösen nagy eséllyel fut ki gyorsan a célárig.

### 8.5. LRLR vs. HRLR — Tiszta Pálya vagy Akadálypálya?
Mielőtt célárat (Take Profit) választasz, nézd meg, mi van az ár és a célár között:
* **LRLR (Low Resistance Liquidity Run — Tiszta pálya):** Az ár és a célár között szinte csak tiszta `FVG` vagy sima egyoldalú esés/emelkedés van, kevés régi csúccsal/aljjal. → **Gyors, sima kifutás várható**, bátran tartható a teljes TP-ig!
* **HRLR (High Resistance Liquidity Run — Akadálypálya):** Az ár és a célár között több régi swing csúcs/alj, több ellentétes `OB` és `RB` sorakozik egymás hegyén-hátán. → **Lassú, rángatós mozgás várható**, érdemes közelebbi célárat választani vagy gyorsabban részlegesen zárni (`CLP BUY` / `CLP SELL`)!

---

## IX. HÍD A KLASSZIKUS TECHNIKAI ELEMZÉS ÉS AZ SMC KÖZÖTT

Sokan hallottak már a **Dupla Csúcsról**, a **Váll-Fej-Vállról**, a **Trendvonalakról** vagy a **Fibonacci visszahúzásról**. Az SMC nem tagadja meg ezeket — hanem megmutatja, **mi történik valójában a színfalak mögött**, amikor ezek az alakzatok kialakulnak:

| Klasszikus alakzat | Mit lát a lakossági kereskedő? | Mit lát az SMC / ICT kereskedő? | Mi a helyes reakció? |
| :--- | :--- | :--- | :--- |
| **Dupla Csúcs (`M-Head`) / Dupla Alj (`W-Bottom`)** | "Erős ellenállás/támasz, itt fordulni fog!" | **`EQH` / `EQL` Likviditási Mágnes!** Felette/alatta tömeges stop-lossok gyűltek össze. | Ne köss vakon a 2. csúcson! Várd meg, amíg felszúr fölé (**`🧹 SWEEP BSL`**), majd utána **`CHoCH`**-ra köss! |
| **Váll-Fej-Váll (`Head & Shoulders`)** | "A jobb vállnál lépek be." | A "Fej" valójában egy **`BSL Sweep`** (stop-vadászat), a "Nyakvonal" áttörése a **`CHoCH`**, a "Jobb váll" pedig a visszateszt egy **`Medve OB` / `FVG`**-be! | Pontosan a jobb váll **`OB`/`FVG`** dobozában lépj be, nem a nyakvonal áttörésekor! |
| **Trendvonal (`Trendline`)** | "Már 3-szor megpattant róla, most is meg fog." | **Trendline Liquidity:** minden érintés alá újabb stopok kerülnek. A piac végül átszúrja az összeset. | Ha 3+ érintéses trendvonalat látsz, számíts rá, hogy a bankok **ki fogják ütni**, mielőtt elindulnak. |
| **Háromszög (`Triangle`)** | "Kitörésre veszek!" | **Konszolidáció (`[A]` Accumulation):** az első kitörés gyakran csak hamis **`Manipuláció [M]`**. | Várd meg az első kitörés visszatesztjét (vagy ha visszazár, a fordított irányú **`CHoCH`**-ot)! |
| **Fibonacci (38.2%–78.6%)** | "Általános korrekciós szintek." | **`50% EQ`** (határ) és **`61.8%–70.5% OTE`** (arany doboz). | Csak az `OTE` arany sávot használd, és csak akkor, ha van benne **`OB`** vagy **`FVG`** is (Konfluencia)! |

---

## X. KOCKÁZATKEZELÉS ÉS A MERKAVA CONTROL PANEL HASZNÁLATA

A legjobb chartelemzés sem ér semmit fegyelmezett pozíciókezelés nélkül. Így használd együtt a **TV Chartot** és a **Merkava Control Panelt**:

1. **Belépés előtt:**
   * Állíts be **Virtual TP / SL** értékeket (`$`), hogy egy váratlan hír se tudjon nagy mínuszt okozni.
   * Ha pending orderekkel dolgozol és az ár elindult nélküled:
     * **`CPS`** (*Close Pending Short*): egy kattintással törli az összes SELL pending ordert, ha már nem aktuális a short irány.
     * **`CPL`** (*Close Pending Long*): egy kattintással törli az összes BUY pending ordert, ha felfelé már lekésted vagy fordult a struktúra.
2. **Nyitott pozíciók kezelése menet közben:**
   * **HRLR (akadálypályás) piacon vagy célzóna (`🎯 Makro` / `OB`) elérésekor:** Használd a **`CLP BUY`** vagy **`CLP SELL`** gombokat! Ezek csak a **nyereséges** long vagy short pozíciókat zárják be azonnal, így zsebre teheted a profitot az ellenállás/támasz előtt.
   * **Ha a szerkezet ellened fordult (`CHoCH` az ellenkező irányba):** Ne várd meg, míg a teljes számlát elviszi! A **`CLL BUY`** / **`CLL SELL`** gombokkal célzottan csak a veszteséges oldalt tudod levágni, míg a jó irányú pozícióid futhatnak tovább.
   * **Vészfék (`CEASE`):** Hirtelen makrohír vagy áramkimaradás/káosz esetén azonnal zár minden pozíciót és töröl minden pendinget.

---

## XI. ÖNELLENŐRZŐ TUDÁSPRÓBA (10 KÉRDÉS MEGOLDÁSOKKAL)

Teszteld magad, mielőtt éles számlán kötsz! (A helyes válaszok a kérdések alatt találhatók.)

1. **Az ár az `50% EQ` vonal felett van (Prémium zóna). Milyen irányú kötést keresel?**
2. **Látsz egy dupla csúcsot (`EQH`) és közvetlenül felette egy narancspiros `BSL` vonalat. Érdemes pontosan a vonalon eladni, mielőtt az ár elérte?**
3. **Mi a különbség a narancs `BOS` és a cián `CHoCH` nyíl között?**
4. **Az ár leszúrt az `Asia Low` alá, majd hosszú kanóccal visszazárt és megjelent a zöld `🧹 SWEEP SSL` nyíl. Mire utal ez?**
5. **Mit jelent az arany keretes `🦄 UNICORN (A++)` doboz?**
6. **Miért érdemes `HRLR` (akadálypályás) piacon előbb profitot realizálni (`CLP`), mint `LRLR` piacon?**
7. **Ha `1m` charton nézelődsz, alaphelyzetben milyen időhorizont-beállítás ajánlott (`⏱️`)?**
8. **Mit jelöl a lila pontozott `TDO` vonal, és hol keresel vételt egy emelkedő napon hozzá képest?**
9. **Mi történik egy zöld `Bika OB` dobozzal, ha az ár gyertyatesttel teljesen áttöri lefelé?**
10. **Mikor TILOS kötni a charton akkor is, ha látsz egy `OB` vagy `FVG` dobozt?**

### Megoldások
1. **Eladást (SHORT)** — a Prémium zóna drága, ott adunk el; vételt csak Diszkont (`50% EQ` alatt) zónában keresünk.
2. **Nem!** Az `EQH / BSL` egy stop-mágnes: a bankok először szinte mindig átszúrják (`🧹 SWEEP`), és csak utána fordulnak le.
3. A **`BOS`** a meglévő trend folytatását jelzi, a **`CHoCH`** pedig az első karakterváltást / trendfordulót.
4. **Judas Swing / Stop-vadászat történt:** a bróker kisöpörte a reggeli eladási stopokat, nagy eséllyel **emelkedés (LONG)** indul.
5. Egy **`Breaker Block`** és egy **`FVG`** pontos átfedését egy `Sweep` után — ez a legerősebb konfluenciás belépő zóna.
6. Mert `HRLR` piacon sok régi csúcs/alj/OB áll az ár útjában, amelyek megakaszthatják vagy visszafordíthatják a mozgást a TP előtt.
7. **`AUTO`** (kb. 120–180 gyertya), mert ez illeszkedik az M1 végrehajtási szerkezethez és a robot belső logikájához.
8. A **True Day Open** (napi nyitóár). Emelkedő napon a `TDO` **alatt** (olcsón) érdemes vételt keresni.
9. **Mitigálódik / érvényét veszti** (vagy ellenállásként — *Breaker/Swap* zónaként — fordul át), ezért eltűnik mint vételi támasz.
10. Ha `⏰ OFF-HOURS` / ebédidő van, ha az ár pontosan az `50% EQ` közepén áll, vagy ha még nem volt sem `SWEEP`, sem `CHoCH` megerősítés.
