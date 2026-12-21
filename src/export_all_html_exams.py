#!/usr/bin/env python3
"""
export_all_html_exams.py — Generálja az összes idősík (1m, 2m, 3m, 5m) önálló HTML vizsgáját
=============================================================================================
Kimenetek a /data/dev/projects/z-ai-copilot/docs/ mappába:
1. viz_tra_tcn_exam.html       (Fő MTF Hub & 2M fókusz)
2. viz_tra_tcn_exam_1m.html    (1 perces dedikált vizsga)
3. viz_tra_tcn_exam_2m.html    (2 perces dedikált vizsga)
4. viz_tra_tcn_exam_3m.html    (3 perces dedikált vizsga)
5. viz_tra_tcn_exam_5m.html    (5 perces dedikált vizsga)
Minden HTML fájl tartalmaz egy felső navigációs sávot a többi idősík azonnali eléréséhez.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.append("/data/LGBM_copilot/src")
from models.tra_tcn_brain import DirectionalTRA_TCN
from build_honest_oos_exam import (
    compute_enhanced_features,
    compute_atr,
    ExamDataset,
    CONFIGS,
    DATA_DIR,
    MODEL_SAVE_DIR
)

DOCS_DIR = "/data/dev/projects/z-ai-copilot/docs"
os.makedirs(DOCS_DIR, exist_ok=True)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def evaluate_timeframe(tf: str, cfg: dict) -> dict:
    print(f"📊 [{tf.upper()}] OOS kiértékelése betöltött modellel...")
    model_path = f"{MODEL_SAVE_DIR}/tra_tcn_rag_{tf}.pt"
    scaler_path = f"{MODEL_SAVE_DIR}/tra_tcn_scaler_rag_{tf}.pkl"
    oos_path = cfg["oos_file"]

    ckpt = torch.load(model_path, map_location=device)
    scaler = joblib.load(scaler_path)
    feats = ckpt.get("features", cfg["features"])

    oos_df = pd.read_csv(oos_path)
    feat_oos = compute_enhanced_features(oos_df)
    X_oos_raw = feat_oos[feats].values

    model = DirectionalTRA_TCN(
        num_features=len(feats),
        tcn_channels=(cfg["tcn_ch1"], cfg["tcn_ch1"], cfg["tcn_ch2"], cfg["tcn_ch2"]),
        kernel_size=3,
        num_states=cfg["num_states"],
        hidden_size=cfg["hidden_size"],
        dropout=cfg["dropout"]
    ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    X_oos_scaled = np.clip(scaler.transform(X_oos_raw), -5.0, 5.0)
    dummy_labels = np.zeros(len(X_oos_scaled), dtype=np.int64)
    oos_ds = ExamDataset(X_oos_scaled, dummy_labels, seq_len=10)
    oos_loader = DataLoader(oos_ds, batch_size=512, shuffle=False)

    oos_probs = []
    with torch.no_grad():
        for bx, _ in oos_loader:
            bx = bx.to(device)
            _, probs, _ = model(bx, apply_hard_gate=False)
            oos_probs.append(probs.cpu().numpy())

    oos_probs = np.vstack(oos_probs)
    n_samples = len(oos_probs)

    eval_df = oos_df.iloc[9 : 9 + n_samples].copy().reset_index(drop=True)
    eval_df["p_hold"] = oos_probs[:, 0]
    eval_df["p_long"] = oos_probs[:, 1]
    eval_df["p_short"] = oos_probs[:, 2]

    # Bar-by-bar kereskedési szimuláció
    c = eval_df["Close"].values
    h = eval_df["High"].values
    l = eval_df["Low"].values
    atr = compute_atr(eval_df, period=14)

    th = cfg["threshold"]
    max_b = cfg["max_bars"]
    pt_m = cfg["pt_mult"]
    sl_m = cfg["sl_mult"]

    trades = []
    in_trade = False
    trade_end_bar = -1

    p_l = eval_df["p_long"].values
    p_s = eval_df["p_short"].values

    for i in range(len(eval_df) - max_b):
        if in_trade and i <= trade_end_bar:
            continue

        direction = None
        if p_l[i] >= th and p_l[i] > p_s[i]:
            direction = 1  # Long
        elif p_s[i] >= th and p_s[i] > p_l[i]:
            direction = -1 # Short

        if direction is not None:
            curr_atr = atr[i]
            if curr_atr <= 0 or np.isnan(curr_atr):
                curr_atr = 1.0

            entry_price = c[i]
            entry_time = eval_df["Start_Timestamp"].iloc[i] if "Start_Timestamp" in eval_df else i
            pt_price = entry_price + (direction * pt_m * curr_atr)
            sl_price = entry_price - (direction * sl_m * curr_atr)

            outcome = "TIMEOUT"
            exit_bar = i + max_b
            exit_price = c[i + max_b]
            pnl_atr = (direction * (exit_price - entry_price)) / curr_atr

            for f in range(1, max_b + 1):
                idx = i + f
                bar_h = h[idx]
                bar_l = l[idx]

                if direction == 1:
                    hit_tp = bar_h >= pt_price
                    hit_sl = bar_l <= sl_price
                    if hit_sl:
                        outcome = "SL"
                        exit_bar = idx
                        exit_price = sl_price
                        pnl_atr = -sl_m
                        break
                    elif hit_tp:
                        outcome = "TP"
                        exit_bar = idx
                        exit_price = pt_price
                        pnl_atr = pt_m
                        break
                else:
                    hit_tp = bar_l <= pt_price
                    hit_sl = bar_h >= sl_price
                    if hit_sl:
                        outcome = "SL"
                        exit_bar = idx
                        exit_price = sl_price
                        pnl_atr = -sl_m
                        break
                    elif hit_tp:
                        outcome = "TP"
                        exit_bar = idx
                        exit_price = pt_price
                        pnl_atr = pt_m
                        break

            in_trade = True
            trade_end_bar = exit_bar

            trades.append({
                "entry_idx": i,
                "exit_idx": exit_bar,
                "direction": direction,
                "entry_time": str(entry_time),
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "pt_price": float(pt_price),
                "sl_price": float(sl_price),
                "outcome": outcome,
                "pnl_atr": float(pnl_atr),
                "p_long": float(p_l[i]),
                "p_short": float(p_s[i]),
                "atr": float(curr_atr)
            })

    trades_df = pd.DataFrame(trades)
    if len(trades_df) > 0:
        trades_df["cum_pnl"] = trades_df["pnl_atr"].cumsum()
        wins = (trades_df["outcome"] == "TP").sum()
        losses = (trades_df["outcome"] == "SL").sum()
        timeouts = (trades_df["outcome"] == "TIMEOUT").sum()
        decided = wins + losses
        winrate = (wins / decided * 100) if decided > 0 else 0.0

        gross_profit = trades_df[trades_df["pnl_atr"] > 0]["pnl_atr"].sum()
        gross_loss = abs(trades_df[trades_df["pnl_atr"] < 0]["pnl_atr"].sum())
        profit_factor = (gross_profit / max(gross_loss, 1e-4)) if gross_loss > 0 else 99.0
        net_pnl = trades_df["pnl_atr"].sum()

        cum = trades_df["cum_pnl"].values
        peak = np.maximum.accumulate(cum)
        dd = peak - cum
        max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
    else:
        wins, losses, timeouts, winrate, profit_factor, net_pnl, max_dd = 0, 0, 0, 0.0, 0.0, 0.0, 0.0

    return {
        "tf": tf,
        "eval_df": eval_df,
        "trades": trades,
        "metrics": {
            "total_trades": len(trades_df),
            "wins": int(wins),
            "losses": int(losses),
            "timeouts": int(timeouts),
            "winrate": round(winrate, 2),
            "profit_factor": round(profit_factor, 2),
            "net_pnl_atr": round(net_pnl, 2),
            "max_dd_atr": round(max_dd, 2),
            "threshold": th,
            "max_bars": max_b,
            "pt_mult": pt_m,
            "sl_mult": sl_m,
            "features": feats
        }
    }


def generate_single_html(current_tf: str, all_results: dict, output_file: str, is_hub: bool = False):
    p_res = all_results[current_tf]
    eval_df = p_res["eval_df"]
    trades = p_res["trades"]
    m = p_res["metrics"]

    n_plot = min(len(eval_df), 1200)
    plot_df = eval_df.iloc[-n_plot:].copy().reset_index(drop=True)
    idx_start = eval_df.index[-n_plot]
    sub_trades = [t for t in trades if t["entry_idx"] >= idx_start]

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.22, 0.23],
        subplot_titles=(
            f"Z.ai TRA-TCN Nyílt OOS Vizsga [{current_tf.upper()}] — Valódi Árfolyam & Kereskedési Jelek",
            f"Nyers Neurális Valószínűségek [P_long neon zöld, P_short neon piros | Küszöb: {m['threshold']}]",
            f"Kumulatív Nyereség Görbe (OOS ATR PnL) [{current_tf.upper()}]"
        )
    )

    x_vals = plot_df["Start_Timestamp"] if "Start_Timestamp" in plot_df else np.arange(len(plot_df))

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=x_vals,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="Árfolyam",
            increasing_line_color="#00E676",
            decreasing_line_color="#FF1744"
        ),
        row=1, col=1
    )

    long_entries_x, long_entries_y = [], []
    short_entries_x, short_entries_y = [], []
    tp_hits_x, tp_hits_y = [], []
    sl_hits_x, sl_hits_y = [], []

    for t in sub_trades:
        local_entry_idx = t["entry_idx"] - idx_start
        local_exit_idx = t["exit_idx"] - idx_start

        if 0 <= local_entry_idx < len(plot_df):
            if t["direction"] == 1:
                long_entries_x.append(x_vals.iloc[local_entry_idx])
                long_entries_y.append(t["entry_price"])
            else:
                short_entries_x.append(x_vals.iloc[local_entry_idx])
                short_entries_y.append(t["entry_price"])

        if 0 <= local_exit_idx < len(plot_df):
            if t["outcome"] == "TP":
                tp_hits_x.append(x_vals.iloc[local_exit_idx])
                tp_hits_y.append(t["exit_price"])
            elif t["outcome"] == "SL":
                sl_hits_x.append(x_vals.iloc[local_exit_idx])
                sl_hits_y.append(t["exit_price"])

    if long_entries_x:
        fig.add_trace(
            go.Scatter(
                x=long_entries_x, y=long_entries_y,
                mode="markers",
                marker=dict(symbol="triangle-up", size=11, color="#00E676", line=dict(width=1, color="white")),
                name="Long Belépés"
            ),
            row=1, col=1
        )
    if short_entries_x:
        fig.add_trace(
            go.Scatter(
                x=short_entries_x, y=short_entries_y,
                mode="markers",
                marker=dict(symbol="triangle-down", size=11, color="#FF1744", line=dict(width=1, color="white")),
                name="Short Belépés"
            ),
            row=1, col=1
        )
    if tp_hits_x:
        fig.add_trace(
            go.Scatter(
                x=tp_hits_x, y=tp_hits_y,
                mode="markers",
                marker=dict(symbol="circle", size=8, color="#00E5FF", line=dict(width=1, color="white")),
                name="Take Profit (+PT)"
            ),
            row=1, col=1
        )
    if sl_hits_x:
        fig.add_trace(
            go.Scatter(
                x=sl_hits_x, y=sl_hits_y,
                mode="markers",
                marker=dict(symbol="x", size=8, color="#FF9100", line=dict(width=1.5, color="#FF9100")),
                name="Stop Loss (-SL)"
            ),
            row=1, col=1
        )

    # 2. Szubplot: Valószínűségek
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=plot_df["p_long"],
            mode="lines", line=dict(color="#00E676", width=1.5),
            name="P(Long)"
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=plot_df["p_short"],
            mode="lines", line=dict(color="#FF1744", width=1.5),
            name="P(Short)"
        ),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals, y=[m["threshold"]] * len(plot_df),
            mode="lines", line=dict(color="#FFD600", width=1, dash="dash"),
            name="Küszöb"
        ),
        row=2, col=1
    )

    # 3. Szubplot: Kumulatív PnL görbe
    cum_x, cum_y = [], []
    run_sum = 0.0
    for t in sub_trades:
        local_exit_idx = t["exit_idx"] - idx_start
        if 0 <= local_exit_idx < len(plot_df):
            run_sum += t["pnl_atr"]
            cum_x.append(x_vals.iloc[local_exit_idx])
            cum_y.append(run_sum)

    if cum_x:
        fig.add_trace(
            go.Scatter(
                x=cum_x, y=cum_y,
                mode="lines+markers",
                line=dict(color="#00E5FF", width=2),
                fill="tozeroy",
                fillcolor="rgba(0, 229, 255, 0.12)",
                name="Kumulatív ATR"
            ),
            row=3, col=1
        )

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0c0e14",
        paper_bgcolor="#0c0e14",
        height=1100,
        font=dict(color="#d1d4dc", family="monospace"),
        xaxis=dict(gridcolor="#1f2430", rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#1f2430", title="Árfolyam (USD)"),
        xaxis2=dict(gridcolor="#1f2430"),
        yaxis2=dict(gridcolor="#1f2430", range=[0.0, 1.0], title="Valószínűség"),
        xaxis3=dict(gridcolor="#1f2430", title="Időbélyeg"),
        yaxis3=dict(gridcolor="#1f2430", title="Kumulatív ATR"),
        margin=dict(l=60, r=40, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    plot_div = fig.to_html(full_html=False, include_plotlyjs="cdn")

    # Navigációs gombok
    nav_buttons = f"""
    <div class="nav-bar">
        <a href="viz_tra_tcn_exam.html" class="nav-btn {'active' if is_hub else ''}">🌟 MTF Fő Hub</a>
        <a href="viz_tra_tcn_exam_1m.html" class="nav-btn {'active' if current_tf == '1m' and not is_hub else ''}">⚡ 1M Scalp</a>
        <a href="viz_tra_tcn_exam_2m.html" class="nav-btn {'active' if current_tf == '2m' and not is_hub else ''}">🎯 2M Core</a>
        <a href="viz_tra_tcn_exam_3m.html" class="nav-btn {'active' if current_tf == '3m' and not is_hub else ''}">📈 3M Swing</a>
        <a href="viz_tra_tcn_exam_5m.html" class="nav-btn {'active' if current_tf == '5m' and not is_hub else ''}">💎 5M Trend</a>
    </div>
    """

    # MTF Összehasonlító táblázat
    table_rows = ""
    for tf_key, r in all_results.items():
        met = r["metrics"]
        is_curr = (tf_key == current_tf)
        row_bg = "background: rgba(0, 229, 255, 0.08);" if is_curr else ""
        table_rows += f"""
        <tr style="{row_bg}">
            <td style="font-weight:bold; color:{'#00E5FF' if is_curr else '#f0f3fa'};">
                <a href="viz_tra_tcn_exam_{tf_key}.html" style="color: inherit; text-decoration: underline;">{tf_key.upper()} {'👈 (Aktív)' if is_curr else ''}</a>
            </td>
            <td>{met['max_bars']} bár ({met['max_bars'] * (int(tf_key[:-1]) if tf_key != '1m' else 1)} perc)</td>
            <td style="color:#FFD600;">PT={met['pt_mult']}x / SL={met['sl_mult']}x</td>
            <td>{met['threshold']}</td>
            <td style="font-weight:bold;">{met['total_trades']:,} db</td>
            <td style="color:#00E676; font-weight:bold;">{met['winrate']}%</td>
            <td style="color:#00E5FF; font-weight:bold;">{met['profit_factor']}x</td>
            <td style="color:{'#00E676' if met['net_pnl_atr'] > 0 else '#FF1744'}; font-weight:bold;">{met['net_pnl_atr']:+.1f} ATR</td>
            <td style="color:#FF1744;">{met['max_dd_atr']:.1f} ATR</td>
            <td><span class="badge">{len(met['features'])} RAG feature</span></td>
        </tr>
        """

    feature_badges = " ".join([f"<span class='f-badge'>{f}</span>" for f in m["features"]])

    full_html = f"""<!DOCTYPE html>
<html lang="hu">
<head>
    <meta charset="utf-8">
    <title>Z.ai TRA-TCN OOS Vizsga [{current_tf.upper()}]</title>
    <style>
        body {{
            background-color: #08090d;
            color: #d1d4dc;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            margin: 0;
            padding: 20px;
        }}
        .nav-bar {{
            display: flex;
            gap: 10px;
            margin-bottom: 16px;
        }}
        .nav-btn {{
            background-color: #131722;
            color: #d1d4dc;
            text-decoration: none;
            padding: 8px 16px;
            border-radius: 6px;
            border: 1px solid #2a2e39;
            font-size: 13px;
            font-weight: 600;
            transition: all 0.2s;
        }}
        .nav-btn:hover {{
            background-color: #1e222d;
            border-color: #00E5FF;
            color: #ffffff;
        }}
        .nav-btn.active {{
            background-color: #00E5FF;
            color: #08090d;
            border-color: #00E5FF;
            font-weight: 700;
        }}
        .header {{
            background: linear-gradient(135deg, #131722 0%, #1e222d 100%);
            border: 1px solid #2a2e39;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .title-block h1 {{
            margin: 0 0 6px 0;
            font-size: 22px;
            color: #f0f3fa;
            letter-spacing: 0.5px;
        }}
        .title-block p {{
            margin: 0;
            font-size: 13px;
            color: #787b86;
        }}
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 12px;
            margin-bottom: 20px;
        }}
        .kpi-card {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 8px;
            padding: 14px 16px;
            text-align: center;
        }}
        .kpi-title {{
            font-size: 11px;
            text-transform: uppercase;
            color: #787b86;
            margin-bottom: 6px;
            letter-spacing: 0.8px;
        }}
        .kpi-value {{
            font-size: 24px;
            font-weight: 700;
            font-family: monospace;
        }}
        .table-container {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 10px;
            padding: 16px;
            margin-top: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}
        th, td {{
            padding: 10px 14px;
            text-align: left;
            border-bottom: 1px solid #20242e;
        }}
        th {{
            color: #787b86;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 11px;
        }}
        .badge {{
            background-color: rgba(0, 229, 255, 0.15);
            color: #00E5FF;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
        }}
        .f-badge {{
            display: inline-block;
            background-color: #1e222d;
            border: 1px solid #2a2e39;
            color: #29b6f6;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-family: monospace;
            margin: 3px;
        }}
        .chart-box {{
            background-color: #131722;
            border: 1px solid #2a2e39;
            border-radius: 10px;
            padding: 10px;
            overflow: hidden;
        }}
    </style>
</head>
<body>

    {nav_buttons}

    <div class="header">
        <div class="title-block">
            <h1>Z.ai & Gemini TRA+TCN — [{current_tf.upper()}] Szigorú Out-Of-Sample (OOS) Vizsga</h1>
            <p>Teljesen nyers neurális predikciók | Zéró Hard-Gate csalás | Valódi aszimmetrikus hozam/kockázat szimuláció</p>
        </div>
        <div>
            <span class="badge" style="font-size: 13px; padding: 6px 12px;">✅ AUDITÁLT OOS PROTOKOLL</span>
        </div>
    </div>

    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-title">OOS Kötésszám ({current_tf.upper()})</div>
            <div class="kpi-value" style="color: #ffffff;">{m['total_trades']:,} db</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Winrate</div>
            <div class="kpi-value" style="color: #00E676;">{m['winrate']}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Profit Factor</div>
            <div class="kpi-value" style="color: #00E5FF;">{m['profit_factor']}x</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Nettó Hozam</div>
            <div class="kpi-value" style="color: {'#00E676' if m['net_pnl_atr'] > 0 else '#FF1744'};">{m['net_pnl_atr']:+.1f} ATR</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Max Drawdown</div>
            <div class="kpi-value" style="color: #FF1744;">{m['max_dd_atr']:.1f} ATR</div>
        </div>
    </div>

    <div class="chart-box">
        {plot_div}
    </div>

    <div class="table-container">
        <h3 style="margin: 0 0 12px 0; font-size: 15px; color: #f0f3fa;">📊 Teljes MTF OOS Összehasonlítás (Kattints az idősíkra a részletes vizsgához)</h3>
        <table>
            <thead>
                <tr>
                    <th>Idősík</th>
                    <th>Horizont</th>
                    <th>Hozam / Kockázat (PT/SL)</th>
                    <th>Küszöb</th>
                    <th>Kötésszám</th>
                    <th>Winrate</th>
                    <th>Profit Factor</th>
                    <th>Nettó PnL (ATR)</th>
                    <th>Max Drawdown</th>
                    <th>Feature Pool</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
    </div>

    <div class="table-container">
        <h3 style="margin: 0 0 10px 0; font-size: 15px; color: #f0f3fa;">🧠 A Modell Által Használt RAG Feature-ök ({current_tf.upper()} specifikus):</h3>
        <div>
            {feature_badges}
        </div>
    </div>

</body>
</html>
"""

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(full_html)
    print(f"  ✅ Elmentve: {output_file}")


def main():
    print("=" * 80)
    print("🚀 MINDEN IDŐSÍK (1M, 2M, 3M, 5M) DEDIKÁLT HTML VIZSGÁJÁNAK GENERÁLÁSA")
    print("=" * 80)

    all_results = {}
    for tf in ["1m", "2m", "3m", "5m"]:
        res = evaluate_timeframe(tf, CONFIGS[tf])
        all_results[tf] = res

    print("\n🎨 HTML Fájlok összeállítása és mentése...")
    # 1. Egyéni idősíkok
    for tf in ["1m", "2m", "3m", "5m"]:
        out_f = f"{DOCS_DIR}/viz_tra_tcn_exam_{tf}.html"
        generate_single_html(tf, all_results, out_f, is_hub=False)

    # 2. Fő Hub (viz_tra_tcn_exam.html)
    hub_file = f"{DOCS_DIR}/viz_tra_tcn_exam.html"
    generate_single_html("2m", all_results, hub_file, is_hub=True)

    print("\n" + "=" * 80)
    print("🎉 MINDEN HTML VIZSGA ELKÉSZÜLT!")
    print("=" * 80)


if __name__ == "__main__":
    main()
