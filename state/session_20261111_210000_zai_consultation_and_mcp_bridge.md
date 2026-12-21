# Session: zai_consultation_and_mcp_bridge
*Időbélyeg: 2026-11-11T21:00:00*

## MCP HÍD ÉS Z.AI KAPCSOLATFELVÉTEL
- Híd szerver: `/data/mcp_server/zai_mcp_bridge.py` (MCP 2.x stdio)
- Globális konfig: `/home/Jules/.gemini/config/mcp_config.json`
- Hitelesített API: `https://api.z.ai/api/paas/v4`
- Valós tesztelt modellek: `glm-4.7`, `glm-4-plus`
- Összes valós tokenfogyasztás a konzultáció alatt: 11,643 token

## KVANTITATÍV DÖNTÉSEK ÉS KONSZENZUS
1. Kiválasztott modell agy: Microsoft Qlib (`qlib-main`) TRA (Temporal Routing Adaptor) + Dilatált Kauzális TCN
2. 10 tömörített SHAP feature a LightGBM v6 fa struktúrákból:
   `[ema_cross, ema_s_60, ema_s_30, ema_d_5, ret_5, dir_x_mom, mom_persistence, rv_60, micro_trend, atr_pct]`
3. Iránytévesztés / Ellentrend kizárása:
   - Primary címkézés: Makró szűrés (EMA_60 > EMA_200 és Slope_H1 > 0 esetén kizárólag Long (+1) vagy Noise (0), soha nem Short)
   - Tréning veszteség: Smooth Directional Penalty + Gradiens clipping
   - Inferencia / OOS vizsga: Determinisztikus Hard Directional Gate (P(Short)=0 bika trendben)
   - Elvárt metrika: Counter-Trend Trades = 0 (0.0%)

## VIZSGASABLON ÉS OOS STANDARD
- Szabvány doc: `/data/LGBM_copilot/mcp/qwen_analysis/VIZ_STANDARD_OOS.md`
- Minta: `/data/dev/projects/z-ai-copilot/docs/viz_v5.html`
- OOS script: `/data/dev/projects/z-ai-copilot/src/oos_vizsga.py`
- Formátum: 1200x1600 Plotly inline, dark theme, 3 subplot

