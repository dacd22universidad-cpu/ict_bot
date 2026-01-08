from __future__ import annotations

from pathlib import Path
import pandas as pd

from metrics import CSVLogger, SetupRow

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

LOOKBACK = 20  # BOS simple: rompe high/low de las últimas N velas


# -----------------------------
# Utils
# -----------------------------
def load_ohlc_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Acepta 'ts' (nuestro), o variantes comunes
    ts_col_candidates = ["ts", "Date", "Datetime", "DateTime", "Time", "Timestamp", "Gmt time", "Date/Time"]
    ts_col = next((c for c in ts_col_candidates if c in df.columns), None)
    if ts_col is None:
        raise ValueError(f"No timestamp column found in {path.name}. Columns: {df.columns.tolist()}")

    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    df = df.dropna(subset=[ts_col]).copy()
    df = df.rename(columns={ts_col: "ts"})

    # Normaliza OHLC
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
    df = df.rename(columns=ohlc_map)

    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path.name}. Columns: {df.columns.tolist()}")

    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).copy()

    df = df.sort_values("ts").drop_duplicates("ts").set_index("ts")
    return df


def add_ny_cols(df: pd.DataFrame) -> pd.DataFrame:
    ny = df.index.tz_convert(NY_TZ)
    out = df.copy()
    out["ny_date"] = ny.strftime("%Y-%m-%d")
    out["ny_time"] = ny.strftime("%H:%M")
    return out


def filter_ny_window(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["ny_time"] >= start) & (df["ny_time"] < end)].copy()


def compute_bos_m5(m5: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """
    BOS simple:
      - bos_up: close > rolling_max(high, lookback) de velas previas
      - bos_dn: close < rolling_min(low,  lookback) de velas previas
    Nota: se usa shift(1) para que el umbral sea "histórico" (sin incluir la vela actual).
    """
    out = m5.copy()

    prev_high = out["high"].rolling(lookback).max().shift(1)
    prev_low = out["low"].rolling(lookback).min().shift(1)

    out["bos_up"] = out["close"] > prev_high
    out["bos_dn"] = out["close"] < prev_low

    out["bos_dir"] = "none"
    out.loc[out["bos_up"] & ~out["bos_dn"], "bos_dir"] = "bull"
    out.loc[out["bos_dn"] & ~out["bos_up"], "bos_dir"] = "bear"

    return out


def ensure_ny_cols_from_ts_utc(s: pd.DataFrame) -> pd.DataFrame:
    """
    Blindaje: si el CSV no trae ny_date/ny_time, los reconstruye desde ts_utc (UTC -> NY).
    """
    s = s.copy()
    if "ts_utc" not in s.columns:
        raise ValueError(f"Input no tiene 'ts_utc'. Columns: {s.columns.tolist()}")

    s["ts_utc"] = pd.to_datetime(s["ts_utc"], utc=True, errors="coerce")
    s = s.dropna(subset=["ts_utc"]).copy()

    if ("ny_date" not in s.columns) or ("ny_time" not in s.columns):
        ny = s["ts_utc"].dt.tz_convert(NY_TZ)
        if "ny_date" not in s.columns:
            s["ny_date"] = ny.dt.strftime("%Y-%m-%d")
        if "ny_time" not in s.columns:
            s["ny_time"] = ny.dt.strftime("%H:%M")

    return s


# -----------------------------
# Phase B
# -----------------------------
def run_phase_b_bos_m5() -> None:
    logger = CSVLogger(LOGS_DIR)

    # Inputs
    setups_path = LOGS_DIR / "phase_a_setups.csv"
    if not setups_path.exists():
        raise FileNotFoundError(f"No existe {setups_path}. Primero corré Phase A.")

    # M5
    m5 = load_ohlc_csv(DATA_RAW / f"{PAIR}_M5.csv")
    m5 = add_ny_cols(m5)
    m5 = filter_ny_window(m5, NY_START, NY_END)
    m5 = compute_bos_m5(m5, LOOKBACK)

    # Cargar setups Phase A (robusto)
    s = pd.read_csv(setups_path)
    s.columns = [c.strip() for c in s.columns]
    s = ensure_ny_cols_from_ts_utc(s)

    # Merge setups -> m5 para evaluar BOS en el timestamp del setup
    m5_min = (
        m5.reset_index()
          .rename(columns={"ts": "ts_m5"})
          [["ts_m5", "bos_up", "bos_dn", "bos_dir", "open", "high", "low", "close"]]
    )

    x = s.merge(
        m5_min,
        left_on="ts_utc",
        right_on="ts_m5",
        how="left",
    )

    match_rate = x["open"].notna().mean() * 100.0

    # Regla Phase B:
    # - si Phase A direction es bull => necesitamos bos_dir == bull
    # - si Phase A direction es bear => necesitamos bos_dir == bear
    # (si direction es none, lo descartamos)
    x["pass_b"] = False
    x.loc[(x["direction"] == "bull") & (x["bos_dir"] == "bull"), "pass_b"] = True
    x.loc[(x["direction"] == "bear") & (x["bos_dir"] == "bear"), "pass_b"] = True

    passed = x[x["pass_b"]].copy()

    for _, r in passed.iterrows():
        logger.log_setup(
            SetupRow(
                setup_id=str(r["setup_id"]),
                ts_utc=str(r["ts_utc"]),
                ny_date=str(r["ny_date"]),
                ny_time=str(r["ny_time"]),
                session=str(r.get("session", "NY")),
                range_type=str(r.get("range_type", "none")),
                sweep_side=str(r.get("sweep_side", "none")),
                sweep=bool(r.get("sweep", False)),
                displacement=bool(r.get("displacement", True)),
                bos_m15=False,
                bos_m5=(str(r.get("bos_dir", "none")) in ("bull", "bear")),
                fvg=bool(r.get("fvg", False)),
                fvg_size_pips=float(r.get("fvg_size_pips", 0.0) or 0.0),
                fvg_mitigated=bool(r.get("fvg_mitigated", False)),
                bias_h4=str(r.get("bias_h4", "neutral")),
                direction=str(r.get("direction", "none")),
                discard_code="OK",
                notes=f"phase_b_bos_m5 lookback={LOOKBACK} | bos_dir={r.get('bos_dir')}",
            )
        )

    setups_out, trades_out = logger.flush()

    # Resumen
    print("\nResumen Phase B (BOS M5 simple)")
    print(f"- Phase A setups input: {len(s):,}")
    print(f"- M5 NY window bars:    {len(m5):,}  (NY {NY_START}-{NY_END})")
    print(f"- Match setups->M5:     {match_rate:.2f} %")
    print(f"- Passed Phase B:       {len(passed):,}")
    print(f"Saved: {setups_out}")
    print(f"Saved: {trades_out}")
    print("Phase B complete: logged BOS M5-filtered setups (no trades).")


if __name__ == "__main__":
    run_phase_b_bos_m5()