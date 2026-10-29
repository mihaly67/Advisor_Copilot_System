#!/usr/bin/env python3
"""XAUUSD 2min küszöbanalízis — flip logikával, teljes 2.5 hónap.
Megtalálja azt a valószínűségi küszöbértéket, ami felett a 2min predikció
már nem zaj (hit rate > 52%, noise rate < 20%).

Hit rate definíció: ha P(Long) > küszöb, a következő 120s-ban emelkedett-e az ár?
Ha P(Short) > küszöb, a következő 120s-ban csökkent-e az ár?
"""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from instrument_config import MODEL_DIR, CHART_DIR, INSTRUMENT as INST
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Flip szinek (a felhasznalo a flip verziot kedvelte)
PLC='#B22222'  # P(Long) -> piros (flip)
PSC='#228B22'  # P(Short) -> zold (flip)
NC='#FF8C00'   # P(Noise) -> narancs
BG='rgb(17,17,17)'; GC='#283442'; TC='#f2f5fa'
HORIZON_SEC = 120  # 2min

def analyze(preds_path):
    print(f"📊 Betöltés: {preds_path.name}")
    cols = ['price','open','high','low','p_long_2min','p_short_2min','p_noise_2min',
            'signal_2min','long_thr_2min','short_thr_2min','noise_level']
    df = pd.read_csv(preds_path, index_col=0, parse_dates=True, usecols=['ts']+cols)
    n_bars = len(df)
    print(f"  {n_bars:,} bár | {df.index[0]} → {df.index[-1]}")
    price = df['price'].values; high = df['high'].values; low = df['low'].values
    pL = df['p_long_2min'].values; pS = df['p_short_2min'].values
    pN = df['p_noise_2min'].values
    atr_pct = df['noise_level'].values  # ATR / price
    thr_L_old = float(df['long_thr_2min'].iloc[0]); thr_S_old = float(df['short_thr_2min'].iloc[0])
    print(f"  Régi küszöb: thr_L={thr_L_old:.4f} thr_S={thr_S_old:.4f}")
    print(f"  P(Long) range: [{pL.min():.4f}, {pL.max():.4f}] mean={pL.mean():.4f}")
    print(f"  P(Short) range: [{pS.min():.4f}, {pS.max():.4f}] mean={pS.mean():.4f}")
    print(f"  ATR_pct range: [{atr_pct.min():.6f}, {atr_pct.max():.6f}] mean={atr_pct.mean():.6f}")

    # Forward return 120s horizonon (idő-alapú keresés)
    ts_ns = df.index.asi8.astype(np.int64)
    target = ts_ns + HORIZON_SEC * 1_000_000_000
    j = np.searchsorted(ts_ns, target)
    valid = j < len(df)
    idx_fwd = j[valid]; idx_now = np.where(valid)[0]
    fwd_ret = np.full(n_bars, np.nan)
    fwd_ret[valid] = (price[idx_fwd] - price[idx_now]) / price[idx_now]
    print(f"  Forward return {HORIZON_SEC}s: {valid.sum():,}/{n_bars:,} érvényes")

    # TBM-aligned labels: PT=0.5×ATR, SL=0.3×ATR
    # Long TP: fwd_ret > 0.5*atr_pct; Long SL: fwd_ret < -0.3*atr_pct
    # Short TP: fwd_ret < -0.5*atr_pct; Short SL: fwd_ret > 0.3*atr_pct
    l_tp = fwd_ret > 0.5 * atr_pct
    s_tp = fwd_ret < -0.5 * atr_pct
    base_L = l_tp[valid].mean()  # base rate
    base_S = s_tp[valid].mean()
    print(f"  Base rate: Long TP={base_L:.1%} Short TP={base_S:.1%}")

    # Kalibráció: bin P(Long) 0.02-es binnekre → tényleges TP rate
    bin_edges = np.arange(0.25, 0.66, 0.02)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    cal_L = []; cal_S = []; cal_nL = []; cal_nS = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mL = (pL >= lo) & (pL < hi) & valid
        mS = (pS >= lo) & (pS < hi) & valid
        cal_L.append(l_tp[mL].mean() if mL.sum() > 0 else np.nan)
        cal_S.append(s_tp[mS].mean() if mS.sum() > 0 else np.nan)
        cal_nL.append(int(mL.sum())); cal_nS.append(int(mS.sum()))
    cal = dict(centers=bin_centers.round(4).tolist(),
               cal_L=[round(x,4) if not np.isnan(x) else None for x in cal_L],
               cal_S=[round(x,4) if not np.isnan(x) else None for x in cal_S],
               nL=cal_nL, nS=cal_nS)

    # Küszöb sweep: 0.30 → 0.65, 0.01 lépés
    thresholds = np.round(np.arange(0.30, 0.651, 0.01), 2)
    rows = []
    for thr in thresholds:
        lm = (pL > thr) & valid; sm = (pS > thr) & valid
        nL = lm.sum(); nS = sm.sum()
        hrL = l_tp[lm].sum() / nL if nL > 0 else 0.0
        hrS = s_tp[sm].sum() / nS if nS > 0 else 0.0
        nrL = (pN[lm] > 0.5).sum() / nL if nL > 0 else 0.0
        nrS = (pN[sm] > 0.5).sum() / nS if nS > 0 else 0.0
        rows.append(dict(thr=float(thr), nL=int(nL), nS=int(nS),
                         hrL=float(hrL), hrS=float(hrS), nrL=float(nrL), nrS=float(nrS)))
    res = pd.DataFrame(rows)
    # Optimális: legkisebb thr ahol hit_rate > base_rate + 0.03 (3% edge) mindkét oldalon
    edge = 0.03
    good = res[(res['hrL'] > base_L + edge) & (res['hrS'] > base_S + edge) & (res['nL'] > 100) & (res['nS'] > 100)]
    if len(good) > 0:
        opt = good.iloc[0]
    else:
        # Fallback: legnagyobb (hrL-base_L) + (hrS-base_S) ahol n > 100
        cand = res[(res['nL'] > 100) & (res['nS'] > 100)].copy()
        cand['edge_sum'] = (cand['hrL'] - base_L) + (cand['hrS'] - base_S)
        opt = cand.loc[cand['edge_sum'].idxmax()]
    opt_thr = opt['thr']; opt_hrL = opt['hrL']; opt_hrS = opt['hrS']
    print(f"\n  🎯 Optimális küszöb: {opt_thr:.2f} (edge={edge:.0%})")
    print(f"     Long:  TP_rate={opt_hrL:.1%} (base={base_L:.1%}) signal={int(opt['nL']):,}")
    print(f"     Short: TP_rate={opt_hrS:.1%} (base={base_S:.1%}) signal={int(opt['nS']):,}")
    print(f"\n  {'Thr':>5} | {'L_TP':>5} {'L_base':>6} {'L_n':>7} {'L_noise':>7} | {'S_TP':>5} {'S_base':>6} {'S_n':>7} {'S_noise':>7}")
    print(f"  {'-'*5}-+-{'-'*30}-+-{'-'*30}")
    for _, r in res[::3].iterrows():
        print(f"  {r['thr']:>5.2f} | {r['hrL']:>4.1%} {base_L:>5.1%} {r['nL']:>7,} {r['nrL']:>6.1%} | {r['hrS']:>4.1%} {base_S:>5.1%} {r['nS']:>7,} {r['nrS']:>6.1%}")
    return res, opt_thr, opt_hrL, opt_hrS, thr_L_old, thr_S_old, cal, base_L, base_S, n_bars
def make_chart(res, opt_thr, opt_hrL, opt_hrS, thr_L_old, thr_S_old, cal, base_L, base_S, n_bars, out_path):
    """4-panel: kalibráció / TP rate / noise / signal count vs threshold (FLIP)."""
    thr = res['thr'].tolist()
    hrL = res['hrL'].round(4).tolist(); hrS = res['hrS'].round(4).tolist()
    nrL = res['nrL'].round(4).tolist(); nrS = res['nrS'].round(4).tolist()
    nL = res['nL'].tolist(); nS = res['nS'].tolist()
    cc = cal['centers']; cL = cal['cal_L']; cS = cal['cal_S']
    j = json.dumps; js = '<script>\n'
    js += f'var thr={j(thr)},hrL={j(hrL)},hrS={j(hrS)},nrL={j(nrL)},nrS={j(nrS)},nL={j(nL)},nS={j(nS)};\n'
    js += f'var cc={j(cc)},cL={j(cL)},cS={j(cS)};\n'
    js += f'var optThr={opt_thr},baseL={base_L:.4f},baseS={base_S:.4f},thrL_old={thr_L_old:.4f},thrS_old={thr_S_old:.4f};\n'
    js += '(function(){\nvar data=[];\n'
    # P1: Kalibráció (flip: Long=piros, Short=zold) — predikált prob vs tényleges TP
    js += f'data.push({{x:cc,y:cL,type:"scatter",mode:"lines+markers",line:{{color:"{PLC}",width:2}},marker:{{size:5}},name:"Long kalib (FLIP)",xaxis:"x",yaxis:"y"}});\n'
    js += f'data.push({{x:cc,y:cS,type:"scatter",mode:"lines+markers",line:{{color:"{PSC}",width:2}},marker:{{size:5}},name:"Short kalib (FLIP)",xaxis:"x",yaxis:"y"}});\n'
    # P2: TP rate vs küszöb
    js += f'data.push({{x:thr,y:hrL,type:"scatter",mode:"lines+markers",line:{{color:"{PLC}",width:2}},marker:{{size:4}},name:"Long TP",xaxis:"x2",yaxis:"y2"}});\n'
    js += f'data.push({{x:thr,y:hrS,type:"scatter",mode:"lines+markers",line:{{color:"{PSC}",width:2}},marker:{{size:4}},name:"Short TP",xaxis:"x2",yaxis:"y2"}});\n'
    # P3: Noise rate
    js += f'data.push({{x:thr,y:nrL,type:"scatter",mode:"lines",line:{{color:"{PLC}",width:1,dash:"dot"}},name:"Long noise",xaxis:"x3",yaxis:"y3"}});\n'
    js += f'data.push({{x:thr,y:nrS,type:"scatter",mode:"lines",line:{{color:"{PSC}",width:1,dash:"dot"}},name:"Short noise",xaxis:"x3",yaxis:"y3"}});\n'
    # P4: Signal count
    js += f'data.push({{x:thr,y:nL,type:"bar",marker:{{color:"{PLC}",opacity:0.5}},name:"Long db",xaxis:"x4",yaxis:"y4"}});\n'
    js += f'data.push({{x:thr,y:nS,type:"bar",marker:{{color:"{PSC}",opacity:0.5}},name:"Short db",xaxis:"x4",yaxis:"y4"}});\n'
    # Shapes: diagonál + base rate + optimális
    sh = '['
    sh += '{type:"line",xref:"x",yref:"y",x0:0.26,x1:0.64,y0:0.26,y1:0.64,line:{color:"rgba(255,255,255,0.12)",width:1,dash:"dash"}},'
    sh += f'{{type:"line",xref:"x",yref:"y",x0:0.26,x1:0.64,y0:{base_L:.4f},y1:{base_L:.4f},line:{{color:"rgba(255,140,0,0.4)",width:1,dash:"dash"}}}},'
    sh += f'{{type:"line",xref:"x2",yref:"y2",x0:0.30,x1:0.65,y0:{base_L:.4f},y1:{base_L:.4f},line:{{color:"rgba(255,140,0,0.4)",width:1,dash:"dash"}}}},'
    sh += f'{{type:"line",xref:"x2",yref:"paper",x0:{opt_thr},x1:{opt_thr},y0:0.0,y1:0.57,line:{{color:"#00d2ff",width:2,dash:"dot"}}}}'
    sh += ']'
    js += f'var shapes={sh};\n'
    title = f"{INST} v6 2min küszöbanalízis (FLIP) — opt: {opt_thr:.2f}"
    js += f'var layout={{showlegend:true,legend:{{x:0.01,y:0.99,bgcolor:"rgba(20,20,40,0.85)",font:{{color:"{TC}",size:9}}}},'
    js += f'xaxis:{{title:"P(Long)/P(Short) valószínűség",gridcolor:"{GC}",range:[0.25,0.66]}},'
    js += f'yaxis:{{domain:[0.72,1.0],title:"Tényleges TP rate",range:[0.2,0.7],gridcolor:"{GC}"}},'
    js += f'xaxis2:{{anchor:"y2",title:"Küszöb",gridcolor:"{GC}",range:[0.30,0.65]}},'
    js += f'yaxis2:{{domain:[0.46,0.68],title:"TP rate (>küszöb)",range:[0.3,0.7],gridcolor:"{GC}"}},'
    js += f'xaxis3:{{anchor:"y3",gridcolor:"{GC}",range:[0.30,0.65]}},'
    js += f'yaxis3:{{domain:[0.24,0.42],title:"Noise rate",range:[0,0.5],gridcolor:"{GC}"}},'
    js += f'xaxis4:{{anchor:"y4",title:"Küszöb",gridcolor:"{GC}",range:[0.30,0.65]}},'
    js += f'yaxis4:{{domain:[0.0,0.20],title:"Signal count",type:"log",gridcolor:"{GC}"}},'
    js += f'shapes:shapes,'
    js += f'annotations:[{{font:{{size:16}},showarrow:false,text:"{title}",x:0.5,xanchor:"center",xref:"paper",y:1.06,yanchor:"bottom",yref:"paper"}},'
    js += f'{{font:{{size:11,color:"#00d2ff"}},showarrow:false,text:"opt: {opt_thr:.2f} | L_TP={opt_hrL:.1%} (base {base_L:.1%}) | S_TP={opt_hrS:.1%} (base {base_S:.1%})",x:0.5,xanchor:"center",xref:"paper",y:1.02,yanchor:"bottom",yref:"paper"}},'
    js += f'{{font:{{size:10,color:"#888"}},showarrow:false,text:"régi: thr_L={thr_L_old:.3f} thr_S={thr_S_old:.3f} | {n_bars:,} bár | 2.5 hónap",x:0.5,xanchor:"center",xref:"paper",y:0.99,yanchor:"bottom",yref:"paper"}}],'
    js += f'plot_bgcolor:"{BG}",paper_bgcolor:"{BG}",font:{{color:"{TC}"}},'
    js += 'margin:{l:55,r:80,t:70,b:45},height:900,hovermode:"x unified"};\n'
    js += 'Plotly.newPlot("chart",data,layout,{responsive:true,displayModeBar:true,displaylogo:false});\n})();\n</script>'
    info = f"{INST} v6 2min FLIP küszöb | {n_bars:,} bár | opt={opt_thr:.2f} | L_TP={opt_hrL:.1%} S_TP={opt_hrS:.1%}"
    html = f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title><script src="https://cdn.plot.ly/plotly-3.7.0.min.js"></script><style>body{{margin:0;padding:0;background:{BG};color:{TC};font-family:monospace}}#chart{{width:100%;height:calc(100vh - 36px)}}#info{{padding:6px 16px;background:#111;border-top:1px solid #333;font-size:11px;color:#00d2ff;text-align:center}}</style></head><body><div id="chart"></div><div id="info">{info}</div>{js}</body></html>'
    with open(out_path, 'w') as f: f.write(html)
    print(f"\n  ✅ Chart: {out_path.name} ({len(html)//1024}KB)")

if __name__ == '__main__':
    files = sorted(MODEL_DIR.glob(f'{INST}_v6_preds_*.csv'))
    if not files:
        print(f"❌ Nincs {INST} v6 preds CSV"); raise SystemExit(1)
    res, opt_thr, opt_hrL, opt_hrS, thr_L_old, thr_S_old, cal, base_L, base_S, n_bars = analyze(files[-1])
    out = CHART_DIR / f'{INST}_v6_2min_threshold_flip_analysis.html'
    make_chart(res, opt_thr, opt_hrL, opt_hrS, thr_L_old, thr_S_old, cal, base_L, base_S, n_bars, out)
    print(f"\n🎉 Kész! {out}")
