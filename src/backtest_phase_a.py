from __future__ import annotations

from metrics import CSVLogger, SetupRow

import pandas as pd
from dataclasses import dataclass
from pathlib import Path

# -----------------------------
# Config
# -----------------------------
DATA_RAW = Path("data_raw")
RESULTS = Path("results")
LOGS_DIR = RESULTS / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

PAIR = "EURUSD"

NY_TZ = "America/New_York"
UTC_TZ = "UTC"

NY_START = "07:00"
NY_END = "11:00"

# Displacement detector (M5) - parámetros iniciales
DISP_LOOKBACK = 20          # velas para baseline (mediana del rango)
DISP_MULT = 2.5             # rango > DISP_MULT * mediana(rango)
CLOSE_EXTREME_PCT = 0.20    # cierre dentro del 20% superior/inferior del rango

# -----------------------------
# Utils: I/O + time handling
# -----------------------------
def load_ohlc_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # IMPORTANT: nuestros CSV de barras tienen 'ts'
    ts_col_candidates = ["ts", "Date", "Datetime", "DateTime", "Time", "Timestamp", "Gmt time", "Date/Time"]
    ts_col = next((c for c in ts_col_candidates if c in df.columns), None)
    if ts_col is None:
        raise ValueError(f"No timestamp column found in {path.name}. Columns: {df.columns.tolist()}")

    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.dropna(subset=[ts_col]).copy()
    df = df.rename(columns={ts_col: "ts"})

    # Normalizar OHLC
    ohlc_map = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "open":
            ohlc_map[c] = "open"
        elif cl == "high":
            ohlc_map[c] = "high"
        elif cl == "low":
            ohlc_map[c] = "low"
        elif cl == "close":
            ohlc_map[c] = "close"
        elif "vol" in cl:
            ohlc_map[c] = "volume"
    df = df.rename(columns=ohlc_map)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path.name}. Columns: {df.columns.tolist()}")

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).copy()

    # ts a UTC tz-aware
    if df["ts"].dt.tz is None:
        df["ts"] = df["ts"].dt.tz_localize(UTC_TZ)
    else:
        df["ts"] = df["ts"].dt.tz_convert(UTC_TZ)

    df = df.sort_values("ts").drop_duplicates("ts").set_index("ts")
    return df


def add_ny_session_cols(df: pd.DataFrame) -> pd.DataFrame:
    ny = df.index.tz_convert(NY_TZ)
    out = df.copy()
    out["ny_date"] = ny.strftime("%Y-%m-%d")
    out["ny_time"] = ny.strftime("%H:%M")
    return out


def filter_ny_window(df: pd.DataFrame, start: str = "07:00", end: str = "11:00") -> pd.DataFrame:
    return df[(df["ny_time"] >= start) & (df["ny_time"] < end)].copy()

# -----------------------------
# Displacement detector (M5)
# -----------------------------
@dataclass
class DispEvent:
    ts: pd.Timestamp
    direction: str  # "bull" | "bear"
    rng: float
    baseline: float


def detect_displacement(m5_ny: pd.DataFrame) -> pd.DataFrame:
    """
    Devuelve un DataFrame con eventos de displacement sobre m5_ny (ya filtrado 07:00–11:00 NY).
    Regla inicial (simple):
      - rango = high-low
      - baseline = mediana rolling del rango (lookback)
      - displacement si rango > DISP_MULT * baseline
      - y cierre cerca del extremo (para evitar velas de mecha sin desplazamiento real)
    """
    df = m5_ny.copy()

    # rango
    df["rng"] = df["high"] - df["low"]

    # baseline robusta: mediana rolling
    df["rng_med"] = df["rng"].rolling(DISP_LOOKBACK, min_periods=DISP_LOOKBACK).median()

    # evitar división por cero
    df = df[df["rng_med"] > 0].copy()

    # condición rango grande
    cond_big = df["rng"] > (DISP_MULT * df["rng_med"])

    # cierre cerca del extremo
    # bull: close cerca del high; bear: close cerca del low
    # close>= high - pct*rng  (bull)
    # close<= low  + pct*rng  (bear)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    rng = df["rng"]

    cond_close_bull = close >= (high - (CLOSE_EXTREME_PCT * rng))
    cond_close_bear = close <= (low + (CLOSE_EXTREME_PCT * rng))

    # dirección por cuerpo
    cond_bull = (df["close"] > df["open"]) & cond_close_bull
    cond_bear = (df["close"] < df["open"]) & cond_close_bear

    df["disp_bull"] = cond_big & cond_bull
    df["disp_bear"] = cond_big & cond_bear
    df["displacement"] = df["disp_bull"] | df["disp_bear"]

    # armar eventos
    events = df[df["displacement"]].copy()
    if len(events) == 0:
        return events

    events["direction"] = events["disp_bull"].map(lambda x: "bull" if x else "bear")
    # si no es bull, es bear
    events.loc[events["disp_bear"], "direction"] = "bear"

    return events[["open", "high", "low", "close", "rng", "rng_med", "ny_date", "ny_time", "direction"]]


# -----------------------------
# Main backtest loop (Phase A)
# -----------------------------
def run_backtest() -> None:
    logger = CSVLogger(LOGS_DIR)

    # Cargar datos (UTC)
    m5 = load_ohlc_csv(DATA_RAW / f"{PAIR}_M5.csv")
    _ = load_ohlc_csv(DATA_RAW / f"{PAIR}_M15.csv")
    _ = load_ohlc_csv(DATA_RAW / f"{PAIR}_H1.csv")
    _ = load_ohlc_csv(DATA_RAW / f"{PAIR}_H4.csv")

    # Agregar columnas NY y filtrar ventana
    m5 = add_ny_session_cols(m5)
    m5_ny = filter_ny_window(m5, NY_START, NY_END)

    # Detectar displacement en ventana NY
    events = detect_displacement(m5_ny)

    print("Resumen Phase A (Displacement M5)")
    print(f"- M5 total bars: {len(m5):,}")
    print(f"- M5 NY window bars: {len(m5_ny):,}  (NY {NY_START}-{NY_END})")
    print(f"- Displacement events: {len(events):,}")
    if len(m5_ny) > 0:
        print(f"- Rango UTC: {m5.index.min()} -> {m5.index.max()}")

    # Loguear setups
    # setup_id estable: DISP_YYYYMMDD_HHMM_<idx>
    for idx, (ts, row) in enumerate(events.iterrows(), start=1):
        setup_id = f"DISP_{row['ny_date'].replace('-','')}_{row['ny_time'].replace(':','')}_{idx:06d}"

        logger.log_setup(
            SetupRow(
                setup_id=setup_id,
                ts_utc=str(ts),
                ny_date=row["ny_date"],
                ny_time=row["ny_time"],
                session="NY",
                range_type="none",
                sweep_side="none",
                sweep=False,
                displacement=True,
                bos_m15=False,
                bos_m5=False,
                fvg=False,
                fvg_size_pips=0.0,
                fvg_mitigated=False,
                bias_h4="neutral",
                direction=row["direction"],
                discard_code="OK",
                notes=f"disp: rng={row['rng']:.6f} | med{DISP_LOOKBACK}={row['rng_med']:.6f} | mult={DISP_MULT}"
            )
        )

    setups_out, trades_out = logger.flush()
    print(f"Saved: {setups_out}")
    print(f"Saved: {trades_out}")
    print("Phase A complete: logged displacement setups (no trades).")


if __name__ == "__main__":
    run_backtest()
