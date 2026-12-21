# 🎛️ BTCUSD RL + SL Copilot Vezérlő Panel — Használati Útmutató

> **Fájl:** `/data/LGBM_copilot/src/copilot_panel.py` (PyQt6)  
> **Élő konfig (Hot-Reload):** `/data/LGBM_copilot/state/copilot_config.json` (minden módosítás ~2 mp alatt, újraindítás nélkül érvénybe lép a futó `smc_live_trader.py`-ban).

---

## 0. Fő START / STOP Kapcsoló (legfelső gomb)
- **`⏸️ ÁLLAPOT: STOP (KIKAPCSOLVA)`** *(alapértelmezett)*: A háttérben futó robot figyeli a piacot és az MT5-öt, de **egyetlen kereskedési vagy módosítási parancsot sem küld** az EA-nak.
- **`▶️ ÁLLAPOT: AKTÍV (BEKAPCSOLVA)`**: Engedélyezi az aktív kereskedést, pending-kezelést és profitzárást a beállított paraméterekkel.

---

## 1. AI Modell & Idősáv Kapcsolók
| Kapcsoló | Mit jelent? | Mikor használd? |
| :--- | :--- | :--- |
| **`🛡️ Adv100 (100% Ellenséges)`** | A `nn_actor_critic_adv100.pt` PPO modellt használja. Védekezőbb, távolabbi pendingekkel (`40$` + volatilitás-tágítás) és gyorsabb kosár-aratással (`+$0.50`). | Amikor érzed, hogy a bróker-algó rángatja/vadássza a közeli megbízásokat, vagy Killzone-on kívül. |
| **`🌊 Adv0 (Tiszta Piac)`** | A `nn_actor_critic_adv0.pt` PPO modellt használja. Szorosabb (`32$` + `8$` lépés) pending-hálót és nagyobb kosárcélt (`+$2.50`) enged. | Nyugodt, tiszta likviditású intézményi mozgásnál. |
| **`⏰ Killzone Only`** | Csak az ICT Killzone sávokban (`08–11h`, `13–17h`, `19:30–22h` CET) kezeli aktívan az új belépéseket. | Alapértelmezett biztonságos üzemmód. |
| **`🌐 24h (No-Killzone)`** | Éjjel-nappal engedi a működést időkorlát nélkül. | Ha éjszaka / ázsiai sávban is aktívan szeretnéd futtatni. |
| **`👁️ SL Tanulás AKTÍV`** | **Supervised Learning (emberből tanulás):** figyeli a te kézi MT5 lépéseidet (pending lerakás, áthúzás, törlés), és azonnal beépíti az aktív AI modell súlyaiba (`Adv100` vagy `Adv0`). | Ha kézzel is belenyúlsz az MT5-be, hogy a Copilot tanulja a stílusodat. Kikapcsolva csak megfigyelő marad. |
| **`🧠 RL Online Súlyfrissítés AKTÍV`** | A robot minden 15 mp-es ciklusban értékeli a saját lépései eredményét (`ΔEquity`), és folyamatosan (`constant` tanulási rátával) finomítja a súlyokat. | Érdemes bekapcsolva tartani, hogy röptében alkalmazkodjon a piac váltásaihoz. |

---

## 2. Belépési Mód Kapcsoló
- **`📌 Csak Pending`**: Soha nem üt be azonnal piacra (`MARKET`), kizárólag `BUY_LIMIT` / `SELL_LIMIT` várakozó megbízásokkal dolgozik. *(Legkisebb csúszás és spread-kockázat.)*
- **`⚡ Instant + Pending` (`hybrid`)**: A csartelemző (`SMCEngine`: `SSL_SWEEP` / `BSL_SWEEP`) vagy egyensúlyhiány alapján adhat azonnali belépést is, és közben tartja kint a pending gyűrűket is.
- **`🎯 Csak Instant`**: Nem rak ki pending-hálót, kizárólag azonnali piaci belépésekkel dolgozik.

---

## 3. TP / SL / Lot / Pending Geometria Paraméterek
| Mező | Jelentése | Ajánlott / Optuna érték |
| :--- | :--- | :--- |
| **`Egyedi TP ($/0.01, 0=KI)`** | Ekkora dollár-nyereségnél lezár egyetlen pozíciót `0.01` lotra vetítve. **`0.00` = kikapcsolva** (csak `>= $2.00` extrém futót zár külön). | **`0.00`** *(Optuna bizonyította: a kis korai skalp rontja a kosarat!)* |
| **`Egyedi SL ($/0.01, 0=KI)`** | Ha egy pozíció vesztesége eléri ezt a dollár-értéket, lezárja. **`0.00` = kikapcsolva.** | **`0.00`** *(ha hagyod visszafordulni)* |
| **`Kosár TP ($)`** | Ha legalább `2` nyitott pozíció van, és az **összesített lebegő nyereség** eléri ezt az összeget, mindent lezár és elkönyveli a profitot. | **`$0.50`** (`Adv100`) / **`$2.50`** (`Adv0`) |
| **`Páros Tisztítás ($)`** | Ha legalább `3` pozíció nyitott, összeadja a **legjobb nyerőt + legrosszabb vesztőst**. Ha együtt legalább ennyit hoznak, mindkettőt lezárja (`0.00` = KI). | **`$0.15`** (`Adv100`) / **`$0.00`** (`Adv0`) |
| **`Kosár Reset (0=KI)`** | Vész-kilépő: ha az össz lebegő veszteség eléri ezt a negatív értéket (pl. `-25.0`), mindent lezár. **`0.00` = TELJESEN KIKAPCSOLVA.** | **`0.00`** *(ha nem akarod, hogy mínuszban lezárja a felépített kosarat)* |
| **`Max Nyitott Pozíció`** | Ennél több egyidejű nyitott pozíciót nem engedélyez a robot. | **`4`** (`Adv100`) / **`7`** (`Adv0`) |
| **`Lot Min / Lot Max`** | A legkisebb és legnagyobb köthető lotméret (kiegyenlítésnél növeli `Lot Min`-ről `Lot Max` felé). | **`0.01` – `0.02`** |
| **`Pending Gyűrűk (db)`** | Hány várakozó megbízás legyen kint **oldalanként** (`BUY` és `SELL` oldalon külön). | **`2`** |
| **`Alap Távolság ($)`** | Az első gyűrű távolsága az aktuális piaci ártól (`$60k`-s BTCUSD-re skálázva, árfolyammal együtt arányosan nő/csökken). | **`40.0$`** (`Adv100`) / **`32.0$`** (`Adv0`) |
| **`Gyűrű Lépésköz ($)`** | A 2., 3., 4. gyűrű egymástól való távolsága. | **`20.0$`** (`Adv100`) / **`8.0$`** (`Adv0`) |
| **`Volatilitás Szorzó`** | Ha a piac gyorsul/rángat, ennyire tágítja ki automatikusan a pendingek távolságát (`0.0` = fix, `0.6` = +60%-os tágulás viharban). | **`0.60`** (`Adv100`) / **`0.00`** (`Adv0`) |

---

## 4. Alsó Gombok
- **`⚡ Optuna Adv100 Preset`**: Egy kattintással betölti az ellenséges algó ellen legjobb Optuna beállításokat (`Adv100`, `Kosár TP $0.50`, `Pair Prune $0.15`, `2` gyűrű `40$/20$`, `vol_mult=0.6`, `Reset=0`).
- **`🌱 Optuna Adv0 Preset`**: Betölti a tiszta piaci Optuna beállításokat (`Adv0`, `Kosár TP $2.50`, `2` gyűrű `32$/8$`, `Reset=0`).
- **`💾 Alkalmaz (Élő Hot-Reload)`**: Elmenti a módosított számokat és kapcsolókat; a futó robot 2 másodpercen belül átáll rájuk újraindítás nélkül.

---

## 5. Emberi Kosárfelügyelet & `Tactical Duelist` Kosármenet-RL (2026-12-09)
- **`🔒 Auto Kosárzárás: BE / KI`** (`auto_basket_close`): Kikapcsolva (`KI`) sem a `KOSÁR TP`, sem a `TREND TRAILING`, sem a `HARVEST_BASKET` nem zárja le automatikusan a nyereséges kosarat — te tartod kézben a szüretet. *(A biztonsági `-$10` vészfék `ARENA_SL_RESET` ettől függetlenül védve marad!)*
- **`✂️ Korai Vágás: BE / KI`** (`abandon_early_enabled`): Kikapcsolva (`KI`) teljesen letiltja az egyedi `ABANDON_EARLY` vágásokat. Bekapcsolva is tiltva van aktív tőkegyógyulás (`d_tot_pl > +0.03`) közben.
- **`💰 Kosár Zárás Most`** (`manual_close_seq`): Azonnali kézi kosárzárás + szakértői tanítóminta mind a makró `OnlineRegimeAndRL`-nek, mind a `TacticalDuelistBrain` Kosármenet-RL pufferének (`HUMAN_CLOSE`).
- **Élő `EpRL` telemetria a monitorban**: `EpRL:<frissítések> (Rep:<lépések>, KL:<távolság>, Ent:<entrópia>, RB:<rollback>)` mutatja, mennyit tanult élőben a Duelist szétesés nélkül.
