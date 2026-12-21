# Átfogó Kvantitatív és Neurális Architektúra Tervek (XAUUSD M1 Scalper)

**Dátum:** 2026. november 11.  
**Rendszer:** Jules XAUUSD Scalper Advisor & Copilot  
**Hardver:** HP Z440 Workstation (Intel Xeon E5-2673 v3/v4, NVIDIA Quadro P4000 8GB, Quadro P2000)  
**Konzulens AI:** Z.ai (Zhipu AI GLM-4-Plus)

---

## 1. A 10 Kulcsfontosságú Irányi Derivált (SHAP-alapú Feature Tér)

A korábbi v6-os LightGBM modellek (`XAUUSD_v6_long_5min_shap.txt` és `XAUUSD_v6_short_5min_shap.txt`) döntési fáinak elemzése alapján a 40 indikátorból az alábbi 10 derivált adja a fa-hasítási nyereség (Split Gain) több mint 85%-át:

| # | Feature Név | Képlet / Definíció | Pénzügyi Szerep |
|---|---|---|---|
| 1 | `ema_cross` | $\frac{\text{EMA}_{10} - \text{EMA}_{30}}{\text{ATR}_{14}}$ | Gyors és lassú trend elválási sebesség |
| 2 | `ema_s_60` | $\frac{\text{EMA}_{60}[t] - \text{EMA}_{60}[t-5]}{\text{ATR}_{14}[t]}$ | 60-as makro-EMA dőlésszöge (fő irány) |
| 3 | `ema_s_30` | $\frac{\text{EMA}_{30}[t] - \text{EMA}_{30}[t-3]}{\text{ATR}_{14}[t]}$ | 30-as közepes EMA dőlésszöge |
| 4 | `ema_d_5` | $\frac{\text{Close} - \text{EMA}_5}{\text{ATR}_{14}}$ | Ár pillanatnyi kifeszítettsége a gyors átlagtól |
| 5 | `ret_5` | $\ln\left(\frac{C_t}{C_{t-5}}\right) \times 100$ | 5 perces tiszta stacionárius log-hozam |
| 6 | `dir_x_mom` | $\text{ret}_5 \times \text{sign}(\text{ema\_s\_60})$ | Irány $\times$ Momentum interakció (anti-flip szűrő) |
| 7 | `mom_persistence` | $\text{ret}_1[t] \times \text{ret}_1[t-1] \times \text{ret}_1[t-2]$ | Momentum gyorsulás / kifulladás mérő |
| 8 | `rv_60` | $\sqrt{\frac{1}{60}\sum_{i=1}^{60} r_i^2}$ | 60 perces realizált volatilitás normalizáló |
| 9 | `micro_trend` | $\frac{\text{Close}_t - \text{Open}_{t-2}}{\text{ATR}_{14}}$ | Gyertyatest mikro-haladási dőlésszög |
| 10 | `atr_pct` | $\frac{\text{ATR}_{14}}{\text{Close}_t} \times 100$ | Relatív piaci volatilitás skála |

---

## 2. Architektúra Tervek

### A Terv: Temporal Routing Adaptor (TRA) — Microsoft Qlib
* **Forráskód:** `qlib-main/examples/benchmarks/TRA`
* **Működése:**
  * Bemenet: A 10 stacionárius derivált 20 gyertyás csúszóablaka.
  * Makro ág: `ema_s_60` és `ema_cross` reprezentáció.
  * Mikro ág: `ret_5`, `micro_trend` és `atr_pct` impulzusok.
  * **Routing Réteg (Gated Router):** Egy látens szoftveres kapcsoló, amely a piaci rezsim (BULL, BEAR, RANGE) alapján dinamikusan súlyozza át a hálózat kimeneti rétegeit. Erős trendben lezárja a kontra-trend ágat.

### B Terv: LightGBM + Neurális Stacking Hibrid
* **Alapmodell (1. szint):** Optunával hangolt LightGBM klasszifikátor a 10 tiszta deriválton (megtanulja az éles döntési küszöböket, pl. `ema_cross > 0.47`).
* **Meta-modell (2. szint):** PyTorch MLP / LSTM kapuzó réteg, amely a LightGBM valószínűségeit összefésüli a pozíció állapottal és az ATR volatilitással.
* **Hard Directional Gate:** Ha a Fa és az NN iránya eltér, kötelezően `HOLD` (kizárja a téves belépéseket).

### C Terv: Quant-Predator v2 Sequence PPO
* **Forráskód:** `/data/ml/quant-predator-v2/engine/policy.py`
* **Működése:** 24 bar ablak $\rightarrow$ LSTM(128) + LayerNorm $\rightarrow$ Számla állapot (131 dimenzió) $\rightarrow$ PPO Actor-Critic.
* **Tanítási követelmény:** 2.5 millió lépéses párhuzamos Gym környezet, ~80–120 perc a P4000 GPU-n.

---

## 3. Matematikai Iránystabilitási Garancia (Z.ai Képletek)

1. **Trend Erősség Súlyozás:**
   $$\text{Trend\_Strength} = \frac{|\text{EMA\_D\_5} - \text{EMA\_S\_60}|}{\text{ATR\_PCT}}$$
2. **Irány-konzisztencia korlát (Hard Macro Filter):**
   $$\text{if } \text{predicted\_direction} \neq \text{macro\_direction} \text{ and } \text{Trend\_Strength} > 0.70 \implies \text{Force Macro Direction}$$
3. **Előjel-helyes Normalizáció:**
   $$\text{Dir\_x\_mom\_normalized} = \text{Dir\_x\_mom} \times \text{sign}(\text{EMA\_D\_5} - \text{EMA\_S\_60})$$

