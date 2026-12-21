# Session: full_system_blueprint
*Időbélyeg: 2026-11-11T21:15:00*

## TELJES RENDSZER ÁTTEKINTÉS ÉS Z.AI KÉZIKÖNYV
- Z.ai átfogó konzultáció lefutva: Request ID `202611120407571a9936904c994873` (4,757 token)
- Rendszerkönyvtárak feltérképezve és szinkronizálva: Brain, LGBM_copilot, mcp_server, dev/projects/z-ai-copilot, ml, vizualizácio
- Memóriahierarchia beillesztve:
  * YantrikDB (Rust, potion-base-2M, decay, konfliktuskezelés)
  * CortexDB (gRPC :47821 SQLite)
  * Aktív memória (active_memory.json, qwen_memory.json)
  * Tudástér v1.0 (L0 döntési fák, L1 sablonok, L2 referenciák, FAISS GPU)
  * Candle GLM4 és Qdrant
- Adatfolyam és Modell konszenzus:
  * Nyers M1 / Dollár bar -> CUSUM + TBM makró trend szűrővel
  * 10 SHAP feature
  * Qlib TRA + Kauzális TCN modell
  * Smooth Directional Penalty loss
  * Hard Directional Invariant (0.0% ellentrend belépés)
  * OOS vizsga a viz_v5.html (1200x1600 inline Plotly) formátumban

