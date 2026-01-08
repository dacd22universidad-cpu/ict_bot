from __future__ import annotations

from pathlib import Path
import pandas as pd

# -----------------------------
# Config
# -----------------------------
RESULTS = Path("results")
LOGS_DIR = RESULTS / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

IN_TRADES = LOGS_DIR / "phase_e2_trades.csv"
OUT_TRADES = LOGS_DIR / "phase_e3a_trades.csv"   # E3A = TP por R-multiple

TP_RR = 2.0  # 2R por defecto (modificable)


# -----------------------------
# Helpers
# -----------------------------
def _to_float(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def run_phase_e3a_tp_rr() -> None:
    if not IN_TRADES.exists():
        raise FileNotFoundError(f"No existe {IN_TRADES}. Primero corré E2 (stop loss).")

    df = pd.read_csv(IN_TRADES)
    df.columns = [c.strip() for c in df.columns]

    # Validaciones mínimas
    required_cols = ["trade_id", "direction", "entry_price", "stop_price", "stop_pips"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {IN_TRADES.name}: {missing}. Columns: {df.columns.tolist()}")

    # Tipos
    df["direction"] = df["direction"].astype(str).str.lower().str.strip()
    df["entry_price"] = _to_float(df["entry_price"])
    df["stop_price"] = _to_float(df["stop_price"])
    df["stop_pips"] = _to_float(df["stop_pips"])

    # Filtrar filas inválidas (por seguridad)
    valid = df["entry_price"].notna() & df["stop_price"].notna() & df["stop_pips"].notna() & (df["stop_pips"] > 0)
    bad = df[~valid].copy()
    df = df[valid].copy()

    # R en precio (para EURUSD: 1 pip = 0.0001)
    pip_size = 0.0001
    df["risk_price"] = df["stop_pips"] * pip_size

    # TP por dirección:
    # bull: tp = entry + TP_RR * risk_price
    # bear: tp = entry - TP_RR * risk_price
    df["tp_rule"] = f"RR_{TP_RR:g}R"
    df["tp_rr"] = TP_RR

    df["tp_price"] = pd.NA
    df.loc[df["direction"] == "bull", "tp_price"] = df.loc[df["direction"] == "bull", "entry_price"] + (TP_RR * df.loc[df["direction"] == "bull", "risk_price"])
    df.loc[df["direction"] == "bear", "tp_price"] = df.loc[df["direction"] == "bear", "entry_price"] - (TP_RR * df.loc[df["direction"] == "bear", "risk_price"])

    df["tp_price"] = _to_float(df["tp_price"])

    # TP pips (de control)
    df["tp_pips"] = (TP_RR * df["stop_pips"]).round(1)

    # Estado
    # (E4 será el que simule fill y resultado; acá solo dejamos listo TP)
    df["status"] = "PENDING_E3A"
    df["notes"] = df.get("notes", "").astype(str) + f" | E3A: TP={TP_RR:g}R"

    # Guardar
    df.to_csv(OUT_TRADES, index=False)

    # Resumen
    print("\nResumen Phase E3A (Take Profit por RR)")
    print(f"- Input trades (E2):      {len(pd.read_csv(IN_TRADES)):,}")
    print(f"- Trades válidos:          {len(df):,}")
    print(f"- Trades descartados:      {len(bad):,}")
    if len(bad) > 0:
        print("  (descartes por NaN/stop_pips<=0 en entry/stop/stop_pips)")
    print(f"- TP rule:                 {TP_RR:g}R")
    print(f"- TP_price NaN:            {int(df['tp_price'].isna().sum())}")
    print(f"Saved: {OUT_TRADES}")
    print("Phase E3A complete: TP agregado (sin simulación).")


if __name__ == "__main__":
    run_phase_e3a_tp_rr()
