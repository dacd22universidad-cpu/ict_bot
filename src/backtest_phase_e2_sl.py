from __future__ import annotations

from pathlib import Path
import pandas as pd

# -----------------------------
# Config
# -----------------------------
DATA_RAW = Path("data_raw")
RESULTS = Path("results")
LOGS_DIR = RESULTS / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

PAIR = "EURUSD"

# EURUSD pip size
PIP_SIZE = 0.0001

# Input/Output
TRADES_IN = LOGS_DIR / "phase_e1_trades.csv"
TRADES_OUT = LOGS_DIR / "phase_e2_trades.csv"


# -----------------------------
# Utils
# -----------------------------
def load_m5(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "ts" not in df.columns:
        raise ValueError(f"Falta columna 'ts' en {path.name}. Columns: {df.columns.tolist()}")

    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).copy()

    for c in ["open", "high", "low", "close"]:
        if c not in df.columns:
            raise ValueError(f"Falta columna '{c}' en {path.name}. Columns: {df.columns.tolist()}")
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    df = df.sort_values("ts").drop_duplicates("ts")
    return df


def require_cols(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas {missing} en {name}. Columns: {df.columns.tolist()}")


# -----------------------------
# Phase E2: Stop Loss por vela de Displacement (setup candle)
# -----------------------------
def run_phase_e2_sl() -> None:
    if not TRADES_IN.exists():
        raise FileNotFoundError(f"No existe {TRADES_IN}. Primero corré Phase E1.")

    # Load inputs
    t = pd.read_csv(TRADES_IN)
    t.columns = [c.strip() for c in t.columns]
    require_cols(t, ["trade_id", "setup_id", "ts_utc", "direction", "entry_time_utc", "entry_price"], TRADES_IN.name)

    t["ts_utc"] = pd.to_datetime(t["ts_utc"], utc=True, errors="coerce")
    t["entry_time_utc"] = pd.to_datetime(t["entry_time_utc"], utc=True, errors="coerce")
    t["entry_price"] = pd.to_numeric(t["entry_price"], errors="coerce")

    before = len(t)
    t = t.dropna(subset=["trade_id", "setup_id", "ts_utc", "direction", "entry_time_utc", "entry_price"]).copy()

    # Load M5
    m5 = load_m5(DATA_RAW / f"{PAIR}_M5.csv")

    # Merge: trades -> setup candle OHLC (en ts_utc del setup)
    m5_setup = m5.rename(columns={"ts": "ts_utc"})[["ts_utc", "open", "high", "low", "close"]]
    x = t.merge(m5_setup, on="ts_utc", how="left", suffixes=("", "_setup"))

    match_rate = x["open"].notna().mean() * 100.0

    # SL rule (displacement candle):
    # bull -> stop = low (setup candle)
    # bear -> stop = high (setup candle)
    x["stop_price"] = pd.NA
    x.loc[x["direction"].astype(str).str.lower().eq("bull"), "stop_price"] = x["low"]
    x.loc[x["direction"].astype(str).str.lower().eq("bear"), "stop_price"] = x["high"]
    x["stop_price"] = pd.to_numeric(x["stop_price"], errors="coerce")

    # Validaciones SL
    x["sl_ok"] = True

    # 1) Debe existir OHLC setup
    x.loc[x["open"].isna(), "sl_ok"] = False

    # 2) stop_price no NaN
    x.loc[x["stop_price"].isna(), "sl_ok"] = False

    # 3) Debe estar del lado correcto respecto a entry
    is_bull = x["direction"].astype(str).str.lower().eq("bull")
    is_bear = x["direction"].astype(str).str.lower().eq("bear")

    x.loc[is_bull & ~(x["stop_price"] < x["entry_price"]), "sl_ok"] = False
    x.loc[is_bear & ~(x["stop_price"] > x["entry_price"]), "sl_ok"] = False

    # Stop distance en pips
    x["stop_pips"] = ((x["entry_price"] - x["stop_price"]).abs() / PIP_SIZE).astype(float)

    # Estado / notas
    if "status" not in x.columns:
        x["status"] = "PENDING_E2"

    # Marcamos descartes
    x.loc[~x["sl_ok"], "status"] = "DISCARDED_E2_SL"

    # Notas: mantener las previas + agregar
    if "notes" not in x.columns:
        x["notes"] = ""

    x["notes"] = x["notes"].astype(str)
    x["notes"] = x["notes"] + " | E2: SL=displacement_candle(" + x["direction"].astype(str) + ")"

    # Output
    kept = x[x["sl_ok"]].copy()
    disc = x[~x["sl_ok"]].copy()

    # Guardamos TODO (kept + discarded) para auditoría
    # (así no perdés trazabilidad)
    x.to_csv(TRADES_OUT, index=False)

    # Resumen
    print("\nResumen Phase E2 (Stop Loss por Displacement candle)")
    print(f"- Trades input (E1):            {before:,}")
    print(f"- Trades válidos tras limpieza: {len(t):,}")
    print(f"- Match trades->setup M5:       {match_rate:.2f} %")
    print(f"- SL OK:                        {len(kept):,}")
    print(f"- SL descartados:               {len(disc):,}")
    if len(kept) > 0:
        print("- stop_pips (desc):")
        print(kept["stop_pips"].describe().to_string())
    print(f"Saved: {TRADES_OUT}")
    print("Phase E2 complete: SL agregado (con trazabilidad de descartes).")


if __name__ == "__main__":
    run_phase_e2_sl()
