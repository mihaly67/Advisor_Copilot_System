# KÖVETKEZŐ SESSION INDÍTÁSI ÚTMUTATÓ (START HERE)
**Dátum:** 2026. november 19. (Piacnyitás)  
**Cél:** Az előző session-ben módosított és elmentett rendszer azonnali, zökkenőmentes éles piaci tesztelése és verifikációja.

---

## 🚀 1. LÉPÉS: Rendszerindítás (Pre-Flight Check)

1. **MetaTrader 5 Terminál ellenőrzése:**
   * Nyisd meg / ellenőrizd az MT5-öt: **US500 M1** grafikon legyen aktív.
   * Az Expert Advisor (`Merkava_v6_Bridge` / `FireControl`) legyen felcsatolva az M1 chartra.
   * Győződj meg róla, hogy a beállításokban `InpDomBridgePort = 5556` és az Algo Trading engedélyezve van.

2. **Központi Állomás (Scalper Station) elindítása:**
   Futtasd a terminálból:
   ```bash
   /data/LGBM_copilot/scalper_station.sh
   # Vagy az Asztalról: Scalper_Station.desktop
   ```
   * A Launcher felületén ellenőrizd, hogy mind a 6 modul zöld állapotban fut-e:
     * `Bridge (5556 -> 5557)`: 🟢 ZÖLD (tick számláló pörög)
     * `Scalper Advisor`: 🟢 ZÖLD (M1 tickek érkeznek)
     * `HMM Rich Viz Panel`: 🟢 ZÖLD (Kördiagram és Tab 5 aktív)
     * `Trading Panel`: 🟢 ZÖLD (Egyenleg, fedezet szinkronban)
     * `TV Chart Standalone`: 🟢 ZÖLD (Gyertyák és M1 szintek rajzolódnak)

---

## 🎯 2. LÉPÉS: A Javított Funkciók Élő Piaci Ellenőrzése

### A. HMM Rich Viz Panel — Tab 5 Paraméterek ellenőrzése:
1. Kattints a HMM Rich Viz Panel ablakában a **`📊 Paraméterek`** fülre.
2. **Mit kell látnod az első al-fülön (`⚙️ Paraméterek & Küszöbök`):**
   * **Score Képlet:** `score = 0.40·LL + 0.35·Trans + 0.25·Osc` élő értékekkel kiírva.
   * **Küszöbök:** `WARN = 0.256 | CRIT = 0.550 | Komponens = 0.154 | Csapda = 0.300` színes ASCII progress barral.
   * **Kalibráció:** `p_change = 0.090 → nagyon stabil` mátrix jelölővel.
   * **KL/S/H Szintek:** $KL_w=1.78, KL_c=2.68$, $S_w=0.54, S_c=1.08$, $H_w=0.70$.
   * **Állapot:** Aktuális rezsim, konfidencia és alternatív (csapda) állapot valószínűsége.
3. **Elvárás:** Egyetlen szöveges panel sem ragadhat be `várakozás adatra...` állapotba; minden mező élőben, tickenként frissül!

### B. Scalper Advisor — Bal Oszlop HMM szinkron ellenőrzése:
1. Nézd meg a Scalper Advisor bal oldali oszlopát:
   * **HMM Rezsim:** `HMM: MILD_BEAR` / `BULL` / `NEUTRAL` dinamikus háttérszínnel.
   * **Folyamatdinamika ($dq/dt$):** $\Uparrow B$ Felépülő, $\Downarrow D$ Felbomló, vagy $\triangle T$ Megtört rezsim (csapda).
   * **Markov Horizontok:** Fő (Conf 99%), 5m, 10m, 15m horizontok valószínűségi sávjai.
   * **Ajánlott taktika:** Élő szöveges javaslat (pl. *„Erős letörési trend — Eladási nyomás követése ajánlott”* vagy *„Rezsim felbomlás alatt — Szűkítsd a stopokat”*).
2. **Elvárás:** Az M1 gyertya zárásokkor és nagyobb mozgásoknál a horizontok és a folyamat-sebesség késlekedés nélkül kövesse a valós piacot!

---

## 🛡️ 3. LÉPÉS: Szinergia, Vétó és Megbízás Tesztelés

1. **L0 Vétó Réteg reakciójának figyelése:**
   * Hirtelen hírreakció, anomália ugrás vagy spread tágulás esetén a felső sáv azonnal pirosra vált:  
     `🔴 VÉTÓ: HMM Anomália / Kritikus KL Eltérés`
   * Amikor a piac normalizálódik, vissza kell állnia zöldre:  
     `🟢 VÉTÓ: PIAC KERESKEDHETŐ`
2. **5M + 3M Arany Szinergia detektálása:**
   * Amikor a 3m és 5m idősávok iránya egybeesik (mindkettő Short vagy Long), megjelenik-e a kiemelt aranyszínű kártya a célárakkal ($PT$), stop loss-szal ($SL$) és maximális tartási idővel.
3. **Pozíciókövetés és Pozíció Őr (Mini-teszt):**
   * Nyiss egy minimális (0.01 lot) manuális kötést a Kereskedő Panelről vagy MT5-ből.
   * Ellenőrizd:
     * Az Advisor fejlécében a kitettség azonnal kiírja: `1 db BUY/SELL @ ár | PnL: $...`
     * A Pozíció Őr zöldről sárgára vált és kiírja a lebegő PnL-t és a védelmi szintet.
     * Pozíció lezárásakor a státusz visszatér a tiszta zöld állapotba.

---

## 📁 4. LÉPÉS: Releváns Fájlok és Hivatkozások

* **Rendszer Dokumentáció:** [SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md](file:///data/LGBM_copilot/state/SYSTEM_ARCHITECTURE_AND_REPAIR_INSTRUCTIONS.md)
* **Session Részletes Terv:** [session_20261118_full_architecture_and_tomorrow_test_plan.md](file:///data/LGBM_copilot/state/session_20261118_full_architecture_and_tomorrow_test_plan.md)
* **HMM Panel Forráskód:** [hmm_viz_widgets.py](file:///data/LGBM_copilot/src/hmm_viz_widgets.py) és [hmm_viz_panel.py](file:///data/LGBM_copilot/src/hmm_viz_panel.py)
* **Advisor Forráskód:** [advisor_window.py](file:///data/LGBM_copilot/src/advisor_window.py) és [engine.py](file:///data/LGBM_copilot/src/advisor/engine.py)
* **Optuna Modellek:** `/data/LGBM_copilot/models/tra_tcn_rag_{1m,2m,3m,5m,10m}_US500.pt`
