# KÖVETKEZŐ SESSION INDÍTÁSI ÚTMUTATÓ ÉS KONTEXTUS
**Fájl:** `/data/LGBM_copilot/state/NEXT_SESSION_STARTUP_CONTEXT.md`  
**Cél:** Azonnali, 100%-os kontextusba helyezés a következő session kezdetén az XAUUSD újratanításához.

---

## 1. Mivel indítsd a következő sessiont a chatben?

Másold be közvetlenül ezt az egyetlen sort:
> **"Folytassuk az XAUUSD újratanítását az új CSV-vel a NEXT_SESSION_STARTUP_CONTEXT.md alapján!"**

---

## 2. A Modellkészítő Ágens Feladatai (Checklist)

Amikor az ágens elindul, az alábbi lépéseket hajtja végre zéró késleltetéssel:

### 1. Lépés: Új CSV Fogadása & Ellenőrzése
- Hely: `/data/LGBM_copilot/data/raw/XAUUSD/` (vagy a felhasználó által megadott forrás útvonal).
- Ellenőrizni a fejlécet: `Timestamp,Open,High,Low,Close,TickVolume,Volume` vagy Tick CSV esetén `Timestamp,Bid,Ask,Volume,Flags`.

### 2. Lépés: Tiszta MTF Gyertyák Generálása (`data/processed/XAUUSD/`)
- Legenerálni az 1m, 2m, 3m, 5m, 10m és 15m gyertyákat.
- Szigorú OOS leválasztás: a legutolsó 5 nap adata `_kulon_vizsga` fájlba kerül (zéró adatszivárgás!).
- Symlinkek létrehozása:
  ```bash
  ln -s /data/LGBM_copilot/data/processed/XAUUSD/bars_1m_full_XAUUSD.csv /data/LGBM_copilot/data/processed/XAUUSD/dollar_bars_full_XAUUSD.csv
  ln -s /data/LGBM_copilot/data/processed/XAUUSD/bars_1m_kulon_vizsga_XAUUSD.csv /data/LGBM_copilot/data/processed/XAUUSD/dollar_bars_kulon_vizsga_XAUUSD.csv
  ```

### 3. Lépés: HMM Újratanítás
- Parancs:
  ```bash
  python3 /data/LGBM_copilot/src/train_rabiner_hmm.py --symbol XAUUSD
  ```
- Ellenőrizni: 6 állapot, Log-Likelihood ~ -195, Anomália küszöb ~ -293.

### 4. Lépés: 4-Fejes MTF TRA-TCN Optuna Tanítás
- Parancs:
  ```bash
  python3 /data/LGBM_copilot/src/optuna_hmm_tra_optimizer.py --instrument XAUUSD
  ```
- Ellenőrizni: 5 idősík (1m, 2m, 3m, 5m, 10m), NVIDIA Quadro P4000 GPU-n.

### 5. Lépés: 4-Szintű Rendszer-Regisztráció
- Parancs:
  ```bash
  python3 /data/LGBM_copilot/src/register_instrument_model_system.py --symbol XAUUSD
  ```
- Ez archivál a `backup_models/XAUUSD_optuna_verified/` mappába, és automatikusan bejegyzi a tudástárakba (CortexDB, MegaMemory KG, YantrikDB).

---

## 3. Fontos Architektúra Emlékeztető
- **NINCS eltérő módszertan:** Ugyanaz a 4-fejes Sinkhorn HMM-TRA-TCN MoE modell kell, mint az US500 és EURUSD esetén.
- **NINCS Dollar Bar az 1m-en:** Tiszta MT5 M1 gyertyák futnak minden szinten.
- **MQL5 Paritás védelme:** Az Indikátor Panel és a HMM figyelő módosításaihoz nem nyúlunk, azok már élesek és paritásban vannak.
