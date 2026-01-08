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

SETUPS_IN = LOGS_DIR / "phase_c_setups.csv"
TRADES_OUT = LOGS_DIR / "phase_e1_trades.csv"

# Entrada E1 v1:
# entry = open de la vela M5 siguiente al setup (ts_utc + 5m)
ENTRY_SHIFT_MINUTES = 5


# -----------------------------
# Utils
# -----------------------------
def load_m5(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "ts" not in df.columns:
        raise ValueError(f"Falta columna 'ts' en {path.name}. Columns: {df.columns.tolist()}")

    # ts ya viene UTC con +00:00 en tu pipeline, pero lo normalizamos igual
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).copy()

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas {missing} en {path.name}. Columns: {df.columns.tolist()}")

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=required).copy()
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df


def load_setups(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Corré Phase C1/D primero.")

    s = pd.read_csv(path)
    s.columns = [c.strip() for c in s.columns]

    required = ["setup_id", "ts_utc", "ny_date", "ny_time", "direction"]
    missing = [c for c in required if c not in s.columns]
    if missing:
        raise ValueError(f"Faltan columnas {missing} en {path.name}. Columns: {s.columns.tolist()}")

    s["ts_utc"] = pd.to_datetime(s["ts_utc"], utc=True, errors="coerce")
    s = s.dropna(subset=["ts_utc"]).copy()

    # Solo bull/bear (si hubiese algo raro)
    s["direction"] = s["direction"].astype(str).str.lower().str.strip()
    s = s[s["direction"].isin(["bull", "bear"])].copy()

    s = s.sort_values("ts_utc").reset_index(drop=True)
    return s


# -----------------------------
# Phase E1
# -----------------------------
def run_phase_e1_entries() -> None:
    # Cargar inputs
    setups = load_setups(SETUPS_IN)
    m5 = load_m5(DATA_RAW / f"{PAIR}_M5.csv")

    # Timestamp de entrada: ts_utc + 5m
    setups["entry_ts_utc"] = setups["ts_utc"] + pd.Timedelta(minutes=ENTRY_SHIFT_MINUTES)

    # Merge exacto contra M5 (debe matchear 100% si está todo bien)
    x = setups.merge(
        m5[["ts", "open", "high", "low", "close"]].rename(columns={"ts": "entry_ts_utc", "open": "entry_price"}),
        on="entry_ts_utc",
        how="left",
    )

    match_rate = x["entry_price"].notna().mean() * 100.0

    # Construir trades E1 (PENDIENTES de E2)
    trades = pd.DataFrame({
        "trade_id": [f"E1_{i+1:07d}" for i in range(len(x))],
        "setup_id": x["setup_id"].astype(str),
        "ts_utc": x["ts_utc"].astype(str),
        "ny_date": x["ny_date"].astype(str),
        "ny_time": x["ny_time"].astype(str),
        "direction": x["direction"].astype(str),
        "entry_time_utc": x["entry_ts_utc"].astype(str),
        "entry_price": pd.to_numeric(x["entry_price"], errors="coerce"),
        "entry_rule": f"next_m5_open(+{ENTRY_SHIFT_MINUTES}m)",
        "status": "PENDING_E2",
        "notes": "E1 only: entry generated, no SL/TP yet",
    })

    # Filas sin precio de entrada (si existiera algún gap raro)
    missing_entries = trades["entry_price"].isna().sum()

    TRADES_OUT.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(TRADES_OUT, index=False)

    # Resumen
    print("\nResumen Phase E1 (Entradas)")
    print(f"- Input setups (phase_c_setups): {len(setups):,}")
    print(f"- M5 rows:                      {len(m5):,}")
    print(f"- Entry rule:                   next M5 open (+{ENTRY_SHIFT_MINUTES}m)")
    print(f"- Match setups->entry M5:       {match_rate:.2f} %")
    print(f"- Trades generados:             {len(trades):,}")
    print(f"- Entradas faltantes (NaN):     {missing_entries:,}")
    print(f"Saved: {TRADES_OUT}")

    # Guardia: si no es 100%, avisar fuerte (pero igual deja el CSV para inspección)
    if match_rate < 100.0:
        print("\nWARNING: match_rate < 100%. Hay timestamps de entrada que no matchean una vela M5.")
        print("Siguiente paso recomendado: inspeccionar filas con entry_price NaN.")


if __name__ == "__main__":
    run_phase_e1_entries()
