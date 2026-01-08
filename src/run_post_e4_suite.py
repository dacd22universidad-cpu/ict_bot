from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# PDF (ReportLab)
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

# -----------------------------
# Paths
# -----------------------------
DATA_RAW = Path("data_raw")
RESULTS = Path("results")
LOGS = RESULTS / "logs"
PLOTS = RESULTS / "plots"
REPORTS = RESULTS / "reports"
LOGS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

E4_PATH = LOGS / "phase_e4_results.csv"
M5_PATH = DATA_RAW / "EURUSD_M5.csv"

# -----------------------------
# Config
# -----------------------------
PAIR = "EURUSD"
NY_TZ = "America/New_York"
NY_END = "11:00"

PIP_SIZE = 0.0001

# B) Grid de RR a evaluar
RR_GRID = [1.0, 1.5, 2.0, 2.5]

# B) RR dinámico (regla simple y auditable)
# (podés cambiar thresholds después)
def dynamic_rr(stop_pips: float) -> float:
    if stop_pips <= 8:
        return 2.5
    if stop_pips <= 15:
        return 2.0
    if stop_pips <= 25:
        return 1.5
    return 1.2

# Política si TP y SL ocurren en la misma vela
AMBIGUOUS_POLICY = "pessimistic"  # "optimistic" o "pessimistic"

# -----------------------------
# Loaders
# -----------------------------
def load_e4() -> pd.DataFrame:
    if not E4_PATH.exists():
        raise FileNotFoundError(f"No existe {E4_PATH}. Primero corré Phase E4.")

    df = pd.read_csv(E4_PATH)
    df.columns = [c.strip() for c in df.columns]

    # types
    for c in ["entry_price","stop_price","tp_price","stop_pips","tp_pips","pips","R","duration_min"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["entry_time_utc","exit_time_utc","ts_utc"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")

    must = ["trade_id","direction","result","entry_time_utc","exit_time_utc","entry_price","stop_price","stop_pips","ny_date","ny_time"]
    missing = [c for c in must if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {E4_PATH.name}: {missing}\nColumns: {df.columns.tolist()}")

    df = df.dropna(subset=["trade_id","direction","entry_time_utc","entry_price","stop_price","stop_pips","ny_date","ny_time"]).copy()
    df["direction"] = df["direction"].astype(str).str.lower().str.strip()
    return df


def load_m5() -> pd.DataFrame:
    if not M5_PATH.exists():
        raise FileNotFoundError(f"No existe {M5_PATH}")

    m5 = pd.read_csv(M5_PATH)
    m5.columns = [c.strip() for c in m5.columns]

    if "ts" not in m5.columns:
        raise ValueError(f"{M5_PATH.name} no tiene columna 'ts'. Columns: {m5.columns.tolist()}")

    m5["ts"] = pd.to_datetime(m5["ts"], utc=True, errors="coerce")
    m5 = m5.dropna(subset=["ts"]).copy()

    for c in ["open","high","low","close"]:
        if c not in m5.columns:
            raise ValueError(f"{M5_PATH.name} no tiene '{c}'. Columns: {m5.columns.tolist()}")
        m5[c] = pd.to_numeric(m5[c], errors="coerce")

    m5 = m5.dropna(subset=["open","high","low","close"]).copy()
    m5 = m5.sort_values("ts").drop_duplicates("ts").set_index("ts")

    ny = m5.index.tz_convert(NY_TZ)
    m5["ny_date"] = ny.strftime("%Y-%m-%d")
    m5["ny_time"] = ny.strftime("%H:%M")
    return m5


def ny_end_utc(ny_date_str: str) -> pd.Timestamp:
    return pd.Timestamp(f"{ny_date_str} {NY_END}", tz=NY_TZ).tz_convert("UTC")


# -----------------------------
# Core simulation (M5 OHLC)
# -----------------------------
def simulate_trade_to_rr(m5: pd.DataFrame, row: pd.Series, rr: float) -> dict:
    direction = str(row["direction"]).lower().strip()
    if direction not in ("bull","bear"):
        return {"result_rr": "discard", "exit_reason_rr": "bad_direction", "R_rr": np.nan, "pips_rr": np.nan}

    entry_t = row["entry_time_utc"]
    entry = float(row["entry_price"])
    sl = float(row["stop_price"])
    stop_pips = float(row["stop_pips"])
    if stop_pips <= 0:
        return {"result_rr": "discard", "exit_reason_rr": "bad_stop_pips", "R_rr": np.nan, "pips_rr": np.nan}

    # target TP en precio
    risk_price = stop_pips * PIP_SIZE
    if direction == "bull":
        tp = entry + rr * risk_price
    else:
        tp = entry - rr * risk_price

    end_utc = ny_end_utc(str(row["ny_date"]))

    # localizar entry bar
    if entry_t not in m5.index:
        pos = m5.index.searchsorted(entry_t)
        if pos >= len(m5.index):
            return {"result_rr": "timeout", "exit_reason_rr": "no_future_bars", "R_rr": 0.0, "pips_rr": 0.0}
        entry_bar_ts = m5.index[pos]
    else:
        entry_bar_ts = entry_t

    start_pos = m5.index.get_loc(entry_bar_ts) + 1
    end_pos = m5.index.searchsorted(end_utc, side="left")

    if start_pos >= len(m5.index) or start_pos >= end_pos:
        return {"result_rr": "timeout", "exit_reason_rr": "no_bars_in_window", "R_rr": 0.0, "pips_rr": 0.0}

    window = m5.iloc[start_pos:end_pos]

    for ts, bar in window.iterrows():
        hi = float(bar["high"])
        lo = float(bar["low"])

        if direction == "bull":
            hit_tp = hi >= tp
            hit_sl = lo <= sl
            if hit_tp and hit_sl:
                if AMBIGUOUS_POLICY == "optimistic":
                    pips = (tp - entry) / PIP_SIZE
                    return {"result_rr": "win", "exit_reason_rr": "tp_and_sl_same_bar_tp_first", "R_rr": pips/stop_pips, "pips_rr": pips}
                pips = (sl - entry) / PIP_SIZE
                return {"result_rr": "loss", "exit_reason_rr": "tp_and_sl_same_bar_sl_first", "R_rr": pips/stop_pips, "pips_rr": pips}
            if hit_sl:
                pips = (sl - entry) / PIP_SIZE
                return {"result_rr": "loss", "exit_reason_rr": "sl_hit", "R_rr": pips/stop_pips, "pips_rr": pips}
            if hit_tp:
                pips = (tp - entry) / PIP_SIZE
                return {"result_rr": "win", "exit_reason_rr": "tp_hit", "R_rr": pips/stop_pips, "pips_rr": pips}

        else:
            hit_tp = lo <= tp
            hit_sl = hi >= sl
            if hit_tp and hit_sl:
                if AMBIGUOUS_POLICY == "optimistic":
                    pips = (entry - tp) / PIP_SIZE
                    return {"result_rr": "win", "exit_reason_rr": "tp_and_sl_same_bar_tp_first", "R_rr": pips/stop_pips, "pips_rr": pips}
                pips = (entry - sl) / PIP_SIZE
                return {"result_rr": "loss", "exit_reason_rr": "tp_and_sl_same_bar_sl_first", "R_rr": pips/stop_pips, "pips_rr": pips}
            if hit_sl:
                pips = (entry - sl) / PIP_SIZE
                return {"result_rr": "loss", "exit_reason_rr": "sl_hit", "R_rr": pips/stop_pips, "pips_rr": pips}
            if hit_tp:
                pips = (entry - tp) / PIP_SIZE
                return {"result_rr": "win", "exit_reason_rr": "tp_hit", "R_rr": pips/stop_pips, "pips_rr": pips}

    # timeout (no toca SL/TP antes de NY_END)
    return {"result_rr": "timeout", "exit_reason_rr": "timeout_at_ny_end", "R_rr": 0.0, "pips_rr": 0.0}


# -----------------------------
# A) Timeouts deep: ¿hubiera tocado TP con 1R / 1.5R?
# -----------------------------
def analyze_timeouts(df_e4: pd.DataFrame, m5: pd.DataFrame) -> pd.DataFrame:
    to = df_e4[df_e4["result"] == "timeout"].copy()
    if len(to) == 0:
        out = pd.DataFrame({"note": ["no_timeouts"]})
        out.to_csv(LOGS / "timeouts_alt_tp_summary.csv", index=False)
        return out

    rows = []
    for _, r in to.iterrows():
        rec = {"trade_id": r["trade_id"], "direction": r["direction"], "stop_pips": float(r["stop_pips"]), "ny_date": r["ny_date"], "ny_time": r["ny_time"]}
        for rr in [1.0, 1.5]:
            sim = simulate_trade_to_rr(m5, r, rr)
            rec[f"hit_tp_{rr:g}R"] = (sim["result_rr"] == "win")
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(LOGS / "timeouts_alt_tp_audit.csv", index=False)

    summary = pd.DataFrame({
        "timeouts": [len(out)],
        "would_win_1R_%": [out["hit_tp_1R"].mean() * 100.0],
        "would_win_1p5R_%": [out["hit_tp_1.5R"].mean() * 100.0],
    })
    summary.to_csv(LOGS / "timeouts_alt_tp_summary.csv", index=False)
    return summary


# -----------------------------
# B) Optimización RR: grid + dinámico
# -----------------------------
def optimize_rr(df_e4: pd.DataFrame, m5: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rr in RR_GRID:
        rr_res = []
        for _, r in df_e4.iterrows():
            sim = simulate_trade_to_rr(m5, r, rr)
            rr_res.append(sim["R_rr"])
        rr_res = pd.Series(rr_res, dtype="float64")
        rows.append({
            "tp_rule": f"{rr:g}R",
            "trades": int(rr_res.notna().sum()),
            "R_sum": float(rr_res.sum()),
            "R_mean": float(rr_res.mean()),
            "R_std": float(rr_res.std(ddof=1)),
            "pos_%": float((rr_res > 0).mean() * 100.0),
            "neg_%": float((rr_res < 0).mean() * 100.0),
            "zero_%": float((rr_res == 0).mean() * 100.0),
        })

    # dinámico
    dyn_res = []
    dyn_rrs = []
    for _, r in df_e4.iterrows():
        rr = dynamic_rr(float(r["stop_pips"]))
        dyn_rrs.append(rr)
        sim = simulate_trade_to_rr(m5, r, rr)
        dyn_res.append(sim["R_rr"])

    dyn_res = pd.Series(dyn_res, dtype="float64")
    rows.append({
        "tp_rule": "DYNAMIC_RR(stop_pips_bins)",
        "trades": int(dyn_res.notna().sum()),
        "R_sum": float(dyn_res.sum()),
        "R_mean": float(dyn_res.mean()),
        "R_std": float(dyn_res.std(ddof=1)),
        "pos_%": float((dyn_res > 0).mean() * 100.0),
        "neg_%": float((dyn_res < 0).mean() * 100.0),
        "zero_%": float((dyn_res == 0).mean() * 100.0),
    })

    out = pd.DataFrame(rows).sort_values("R_mean", ascending=False)
    out.to_csv(LOGS / "rr_optimization_summary.csv", index=False)

    # auditoría de rr dinámico por trade
    dyn_audit = df_e4[["trade_id","stop_pips","ny_date","ny_time","direction"]].copy()
    dyn_audit["rr_dynamic"] = dyn_rrs
    dyn_audit["R_dynamic"] = dyn_res.values
    dyn_audit.to_csv(LOGS / "rr_dynamic_audit.csv", index=False)

    return out


# -----------------------------
# C) Filtrar por horario NY rentable
# -----------------------------
def hourly_profitability(df_e4: pd.DataFrame) -> pd.DataFrame:
    # bucket por hora (07/08/09/10)
    hh = df_e4["ny_time"].astype(str).str.slice(0,2)
    out = df_e4.copy()
    out["ny_hour"] = hh

    g = out.groupby("ny_hour")
    res = pd.DataFrame({
        "trades": g.size(),
        "R_sum": g["R"].sum(),
        "R_mean": g["R"].mean(),
        "win_%": g["result"].apply(lambda s: (s=="win").mean()*100.0),
        "loss_%": g["result"].apply(lambda s: (s=="loss").mean()*100.0),
        "timeout_%": g["result"].apply(lambda s: (s=="timeout").mean()*100.0),
    }).reset_index()

    res["profitable"] = res["R_sum"] > 0
    res = res.sort_values("ny_hour")

    res.to_csv(LOGS / "ny_hour_profitability.csv", index=False)

    # además: por franja de 30 minutos (07:00, 07:30, ...)
    out["ny_hhmm"] = out["ny_time"].astype(str).str.slice(0,5)
    out["ny_bucket_30m"] = out["ny_hhmm"].str.slice(0,2) + ":" + out["ny_hhmm"].str.slice(3,5).apply(lambda mm: "00" if int(mm)<30 else "30")
    g2 = out.groupby("ny_bucket_30m")
    res2 = pd.DataFrame({
        "trades": g2.size(),
        "R_sum": g2["R"].sum(),
        "R_mean": g2["R"].mean(),
        "win_%": g2["result"].apply(lambda s: (s=="win").mean()*100.0),
        "loss_%": g2["result"].apply(lambda s: (s=="loss").mean()*100.0),
        "timeout_%": g2["result"].apply(lambda s: (s=="timeout").mean()*100.0),
    }).reset_index()
    res2["profitable"] = res2["R_sum"] > 0
    res2 = res2.sort_values("ny_bucket_30m")
    res2.to_csv(LOGS / "ny_30m_profitability.csv", index=False)

    return res


# -----------------------------
# D) Informe final (CSV + conclusiones operativas) en PDF
# -----------------------------
def make_charts(df_e4: pd.DataFrame, rr_summary: pd.DataFrame) -> dict[str, Path]:
    paths = {}

    # 1) Equity curve (R acumulado, orden cronológico por entry_time_utc)
    eq = df_e4.sort_values("entry_time_utc").copy()
    eq["R_clean"] = pd.to_numeric(eq["R"], errors="coerce").fillna(0.0)
    eq["equity_R"] = eq["R_clean"].cumsum()

    plt.figure()
    plt.plot(eq["equity_R"].values)
    plt.title("Equity curve (R acumulado) - Phase E4")
    plt.xlabel("Trade # (orden cronológico)")
    plt.ylabel("R acumulado")
    p = PLOTS / "e4_equity_curve.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    paths["equity"] = p

    # 2) Distribución R
    plt.figure()
    r = pd.to_numeric(df_e4["R"], errors="coerce").dropna()
    plt.hist(r.values, bins=30)
    plt.title("Distribución de R - Phase E4")
    plt.xlabel("R")
    plt.ylabel("Frecuencia")
    p = PLOTS / "e4_R_hist.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    paths["rhist"] = p

    # 3) Resultados por hora NY (R_mean)
    hh = df_e4["ny_time"].astype(str).str.slice(0,2)
    tmp = df_e4.copy()
    tmp["ny_hour"] = hh
    g = tmp.groupby("ny_hour")["R"].mean().sort_index()

    plt.figure()
    plt.bar(g.index.astype(str), g.values)
    plt.title("R promedio por hora NY")
    plt.xlabel("Hora NY")
    plt.ylabel("R promedio")
    p = PLOTS / "e4_R_by_hour.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    paths["r_hour"] = p

    # 4) RR optimization (R_mean)
    plt.figure()
    plt.bar(rr_summary["tp_rule"].astype(str), rr_summary["R_mean"].values)
    plt.title("Optimización RR: R promedio")
    plt.xlabel("Regla TP")
    plt.ylabel("R promedio")
    plt.xticks(rotation=25, ha="right")
    p = PLOTS / "rr_optimization_rmean.png"
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    paths["rr_opt"] = p

    return paths


def write_pdf(df_e4: pd.DataFrame, timeout_summary: pd.DataFrame, rr_summary: pd.DataFrame, hour_prof: pd.DataFrame, chart_paths: dict[str, Path]) -> Path:
    pdf_path = REPORTS / "Informe_PostE4_A_B_C_D.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=A4)
    w, h = A4

    def heading(text, y):
        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, y, text)

    def para(lines, y, size=10):
        c.setFont("Helvetica", size)
        dy = 14
        for line in lines:
            c.drawString(40, y, line)
            y -= dy
        return y

    # Portada
    heading("Informe Post-E4: A) Timeouts  B) Optimización RR  C) Horario NY  D) Conclusiones", h-60)
    y = h-90
    base = {
        "trades": len(df_e4),
        "wins": int((df_e4["result"]=="win").sum()),
        "losses": int((df_e4["result"]=="loss").sum()),
        "timeouts": int((df_e4["result"]=="timeout").sum()),
        "avgR": float(pd.to_numeric(df_e4["R"], errors="coerce").mean()),
        "sumR": float(pd.to_numeric(df_e4["R"], errors="coerce").sum()),
    }
    y = para([
        f"Dataset: {PAIR} | Ventana NY 07:00-11:00 | Ejecución: M5 OHLC",
        f"Trades: {base['trades']} | Wins: {base['wins']} | Losses: {base['losses']} | Timeouts: {base['timeouts']}",
        f"Suma R (E4): {base['sumR']:.4f} | Promedio R: {base['avgR']:.4f}",
        f"Política ambigüedad intrabar: {AMBIGUOUS_POLICY}",
        "",
        "Archivos CSV generados en results/logs/:",
        "- timeouts_alt_tp_audit.csv / timeouts_alt_tp_summary.csv",
        "- rr_optimization_summary.csv / rr_dynamic_audit.csv",
        "- ny_hour_profitability.csv / ny_30m_profitability.csv",
    ], y)

    c.showPage()

    # Sección A
    heading("A) Análisis profundo de TIMEOUTS (TP 1R vs 1.5R)", h-60)
    y = h-90
    if "note" in timeout_summary.columns:
        y = para(["No hay timeouts en E4 (caso raro)."], y)
    else:
        r0 = timeout_summary.iloc[0].to_dict()
        y = para([
            f"Timeouts totales: {int(r0['timeouts'])}",
            f"Timeouts que habrían sido WIN con TP=1R:   {r0['would_win_1R_%']:.2f}%",
            f"Timeouts que habrían sido WIN con TP=1.5R: {r0['would_win_1p5R_%']:.2f}%",
            "",
            "Interpretación operativa:",
            "- Si el porcentaje es alto, el problema principal es un TP demasiado ambicioso para la ventana NY.",
            "- Esto guía reglas de gestión: TP menor, parciales, BE tras +1R, o ampliar ventana/holding.",
        ], y)
    c.showPage()

    # Sección B
    heading("B) Optimización de RR (grid + dinámico)", h-60)
    y = h-90
    top = rr_summary.sort_values("R_mean", ascending=False).head(5)
    y = para(["Top 5 reglas por R_mean:"], y)
    for _, r in top.iterrows():
        y = para([f"- {r['tp_rule']}: R_mean={r['R_mean']:.4f} | R_sum={r['R_sum']:.2f} | zero%={r['zero_%']:.2f}"], y)
    y = para([
        "",
        "Lectura:",
        "- R_mean mayor sugiere mejor expectativa por trade con esa regla de TP.",
        "- zero% es proxy de timeouts (R=0 en este modelo).",
        "- La regla dinámica intenta reducir timeouts cuando el SL es grande.",
    ], y)
    c.showPage()

    # Sección C
    heading("C) Rentabilidad por horario NY", h-60)
    y = h-90
    y = para(["Por hora (R_sum y R_mean):"], y)
    for _, r in hour_prof.iterrows():
        y = para([f"- {r['ny_hour']}h: trades={int(r['trades'])} | R_sum={r['R_sum']:.2f} | R_mean={r['R_mean']:.4f} | profitable={bool(r['profitable'])}"], y)

    y = para([
        "",
        "Uso práctico:",
        "- Si una hora es consistentemente negativa, se filtra la ejecución a las horas rentables.",
        "- Alternativamente, se usa como feature de ML (sin filtrar a mano).",
    ], y)
    c.showPage()

    # Charts
    heading("Gráficos clave", h-60)
    y = h-90

    def draw_img(path: Path, title: str):
        nonlocal y
        c.setFont("Helvetica-Bold", 12)
        c.drawString(40, y, title)
        y -= 18
        img = ImageReader(str(path))
        iw, ih = img.getSize()
        max_w = w - 80
        scale = max_w / iw
        draw_h = ih * scale
        c.drawImage(img, 40, y - draw_h, width=max_w, height=draw_h, preserveAspectRatio=True, mask="auto")
        y -= (draw_h + 18)
        if y < 120:
            c.showPage()
            y = h - 80

    draw_img(chart_paths["equity"], "Equity curve (R acumulado)")
    draw_img(chart_paths["rhist"], "Histograma de R")
    draw_img(chart_paths["r_hour"], "R promedio por hora NY")
    draw_img(chart_paths["rr_opt"], "RR optimization (R_mean)")

    c.showPage()

    # Conclusiones operativas
    heading("Conclusiones operativas (acción inmediata)", h-60)
    y = h-90
    y = para([
        "1) El driver principal a atacar es TIMEOUT: muchos trades no alcanzan TP dentro de la ventana.",
        "2) Si A muestra alto 'would_win_1R/1.5R', probá bajar RR o usar parciales/BE tras +1R.",
        "3) Usá C para recortar horas negativas o para priorizar horas con mejor expectativa.",
        "4) Usá B para seleccionar la regla TP más estable (mejor R_mean y menor zero%).",
        "",
        "Outputs guardados:",
        "- CSVs en results/logs/",
        "- Gráficos en results/plots/",
        "- Este PDF en results/reports/",
    ], y)

    c.save()
    return pdf_path


# -----------------------------
# Runner
# -----------------------------
def main() -> None:
    df = load_e4()
    m5 = load_m5()

    # A
    timeout_summary = analyze_timeouts(df, m5)

    # B
    rr_summary = optimize_rr(df, m5)

    # C
    hour_prof = hourly_profitability(df)

    # D
    chart_paths = make_charts(df, rr_summary)
    pdf = write_pdf(df, timeout_summary, rr_summary, hour_prof, chart_paths)

    print("\nOK - Suite Post-E4 terminada")
    print("CSVs en results/logs/:")
    print("- timeouts_alt_tp_audit.csv")
    print("- timeouts_alt_tp_summary.csv")
    print("- rr_optimization_summary.csv")
    print("- rr_dynamic_audit.csv")
    print("- ny_hour_profitability.csv")
    print("- ny_30m_profitability.csv")
    print("PDF:", pdf)


if __name__ == "__main__":
    main()
