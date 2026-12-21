# 🚀 KÖVETKEZŐ SESSION MASTER TERV: BTCUSD 3. GENERÁCIÓS TANÍTÁS ÉS TELJES INTEGRÁCIÓ
**Dátum:** 2026-11-21 23:50 CET  
**Cél:** A BTCUSD felzárkóztatása a 3. generációs architektúrához (US500, XAUUSD, EURUSD szabvány szerint).  
**Státusz:** ELŐKÉSZÍTVE, GYÁRTÓSOR MEGÍRVA, ADATOK ELLENŐRIZVE  

---

## 1. MIÉRT VAN SZÜKSÉG A TANÍTÁSRA? (AUDIT EREDMÉNYEK)

A 2026. november 21-i éjjeli állapotfelmérés kimutatta a kritikus eltérést a BTCUSD és a másik 3 instrumentum között:

| Mutató | US500 (3. Gen) | XAUUSD (3. Gen) | EURUSD (3. Gen) | BTCUSD (Jelenlegi állapot) |
| :--- | :--- | :--- | :--- | :--- |
| **HMM Verzió** | 2026-11-20 (Új) | 2026-11-20 (Új) | 2026-11-20 (Új) | **2026-11-13 (Elavult 2. Gen)** |
| **HMM Transmat Átlók** | `max_diag = 0.80` | `max_diag = 0.80` | `max_diag = 0.80` | **`max_diag = 0.9668` (Veszélyes!)** |
| **Várható Tartózkodási Idő** | **4.3 – 5.0 bár (~22p)** | **4.5 – 5.0 bár (~22p)** | **4.3 – 5.0 bár (~22p)** | **30.16 BÁR (~2.5 ÓRA BERAGADÁS!)** |
| **Multi-EM Konvergencia** | 5-start EM | 5-start EM | 5-start EM | 1-start EM |
| **TRA-TCN Feature Set** | 10 Zero-Lag Micro | 10 Zero-Lag Micro | 10 Zero-Lag Micro | Vegyes korábbi feature-ök |
| **Router Architektúra** | 3-fejes Sinkhorn Router | 3-fejes Sinkhorn Router | 3-fejes Sinkhorn Router | Régebbi TRA súlyozás |

**Konklúzió:** A BTCUSD jelenlegi HMM modellje túl merev (30 bárig nem vált rezsimet), és a neurális háló sem kapta még meg az egységesített 10 Zero-Lag mikromutatót. **A teljes 3. generációs tanítás elengedhetetlen és kötelező.**

---

## 2. ELŐKÉSZÍTETT FORRÁSOK ÉS ADATBÁZISOK

Minden szükséges forrásfájl a helyén van és ellenőrzött:
1. **Adatbázisok (`/data/dev/projects/z-ai-copilot/Master_csv/processed/`):**
   * `bars_1m_full_BTCUSD.csv` (98 MB)
   * `bars_2m_full_BTCUSD.csv` (44 MB)
   * `bars_3m_full_BTCUSD.csv` (33 MB)
   * `bars_5m_full_BTCUSD.csv` (20 MB)
   * `bars_10m_full_BTCUSD.csv` (10 MB)
2. **Elkészített MTF Gyártósor:**
   * `/data/LGBM_copilot/src/train_production_btcusd_ensemble.py` (Szintaktikailag lefordítva, hibátlan).

---

## 3. PONTOS VÉGREHAJTÁSI LÉPÉSEK A KÖVETKEZŐ SESSIONRE

A következő sessionben pontosan az alábbi 5 parancsot kell egymás után lefuttatni:

### 1. Lépés: 3. Generációs Reszponzív HMM Tanítás
Futtatandó parancs:
```bash
python3 /data/LGBM_copilot/src/train_rabiner_hmm.py --symbol BTCUSD
```
* **Mit csinál:** 60,000 db M5 báron lefut az 5-start EM optimalizáció. Alkalmazza a `make_responsive_transmat(max_diag=0.80)` inercia-fékezést.
* **Kimenet:** `/data/LGBM_copilot/models/hmm/BTCUSD_hmm_v1.pkl` és `models/BTCUSD_hmm_v1.pkl`.
* **Várható futási idő:** ~30-45 másodperc.
* **Elvárt eredmény:** Átlók $\le 0.80$, várható tartózkodási idő: **4.5 – 5.0 bár**.

### 2. Lépés: 5-Idősíkos MTF TRA-TCN Gyártósor
Futtatandó parancs:
```bash
python3 -u /data/LGBM_copilot/src/train_production_btcusd_ensemble.py
```
* **Mit csinál:** Betanítja a 10 Zero-Lag Micro-Feature-re épülő `HMMGuidedTRATCN` modelleket mind az 5 idősíkon (`1m`, `2m`, `3m`, `5m`, `10m`) 3-fejes Sinkhorn routinggal.
* **Kimenet:**
  * `models/tra_tcn_rag_{tf}_BTCUSD.pt`
  * `models/tra_tcn_scaler_rag_{tf}_BTCUSD.pkl`
  * Biztonsági mentés: `/data/LGBM_copilot/backup_models/BTCUSD_high_winrate_models/`
* **Várható futási idő:** ~3-5 perc (Quadro P4000 GPU-n).
* **Elvárt metrikák:** OOS Win Rate: 51–55%, Profit Factor: 1.15–1.25.

### 3. Lépés: 4-Szintű Rendszer-Regisztráció
Futtatandó parancs:
```bash
python3 /data/LGBM_copilot/src/register_instrument_model_system.py --symbol BTCUSD
```
* **Mit csinál:**
  1. Fizikai archívum: `/data/LGBM_copilot/backup_models/BTCUSD_optuna_verified/`
  2. CortexDB: `doc_verified_models_btcusd_optuna_tra_tcn_ensemble`
  3. MegaMemory Tudásgráf (`knowledge_graph.db`): `btcusd-optuna-verified-model-ensemble`
  4. YantrikDB (`yantrikdb_cognitive`): `BTCUSD_Optuna_TRA_TCN_Ensemble`

### 4. Lépés: Online GPU Verifikáció
Futtatandó parancs:
```bash
python3 -c "
from scalper_v6_online_bridge import MultiTimeframeTRATCN
m = MultiTimeframeTRATCN(symbol='BTCUSD')
print('=== BTCUSD ONLINE VERIFIKÁCIÓ ===')
print('Ready:', m.is_ready)
print('Device:', m.device)
print('Models loaded:', list(m.models.keys()))
"
```
* **Elvárt eredmény:** `Ready: True`, `Device: cuda:0`, `Models loaded: ['1m', '2m', '3m', '5m', '10m']`.

### 5. Lépés: Kereskedelmi Panel & Chart Élesítés
* A Trading Panel automatikusan érzékeli a BTCUSD árat (`price > 15000`).
* Kripto specifikum: A magas volatilitás miatt a Bracket mód engedélyezett (`AUTO` vagy $10–$50 távolság), a `TRAP BOTH` és a Strategy Grid azonnal használható.
* A TV Chart 2 tizedesjegyre áll be (pl. `84325.50`).
