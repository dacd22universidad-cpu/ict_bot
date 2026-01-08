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

NY_TZ = "America/New_York"
NY_START = "07:00"
NY_END = "11:00"

LOOKBACK_M5 = 20
LOOKBACK_M15 = 20


# -----------------------------
# Utils
# -----------------------------
def load_ohlc_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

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


def compute_bos(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """
    BOS simple:
      bos_up = close > max(high) lookback previas
      bos_dn = close < min(low)  lookback previas
    """
    out = df.copy()
    prev_high = out["high"].rolling(lookback).max().shift(1)
    prev_low = out["low"].rolling(lookback).min().shift(1)

    out["bos_up"] = out["close"] > prev_high
    out["bos_dn"] = out["close"] < prev_low

    out["bos_dir"] = "none"
    out.loc[out["bos_up"] & ~out["bos_dn"], "bos_dir"] = "bull"
    out.loc[out["bos_dn"] & ~out["bos_up"], "bos_dir"] = "bear"
    return out


# -----------------------------
# Phase C1: BOS M15 aligned
# -----------------------------
def run_phase_c_bos_m15() -> None:
    setups_path = LOGS_DIR / "phase_a_setups.csv"
    if not setups_path.exists():
        raise FileNotFoundError(f"No existe {setups_path}. Primero corré Phase A.")

    # Load Phase A setups
    s = pd.read_csv(setups_path)
    s.columns = [c.strip() for c in s.columns]
    if "ts_utc" not in s.columns:
        raise ValueError(f"phase_a_setups.csv no tiene 'ts_utc'. Columns: {s.columns.tolist()}")
    if "direction" not in s.columns:
        raise ValueError(f"phase_a_setups.csv no tiene 'direction'. Columns: {s.columns.tolist()}")

    s["ts_utc"] = pd.to_datetime(s["ts_utc"], utc=True, errors="coerce")
    s = s.dropna(subset=["ts_utc"]).copy()

    # Load M5 and M15
    m5 = load_ohlc_csv(DATA_RAW / f"{PAIR}_M5.csv")
    m15 = load_ohlc_csv(DATA_RAW / f"{PAIR}_M15.csv")

    # Add NY cols + filter window on M5 (porque los setups fueron NY 07-11)
    m5 = add_ny_cols(m5)
    m5 = filter_ny_window(m5, NY_START, NY_END)

    # Compute BOS
    m5 = compute_bos(m5, LOOKBACK_M5)
    m15 = compute_bos(m15, LOOKBACK_M15)

    # Prepare tables for merge
    m5_min = (
        m5.reset_index()
          .rename(columns={"ts": "ts_m5"})
          [["ts_m5", "bos_dir", "bos_up", "bos_dn"]]
          .rename(columns={"bos_dir": "bos_dir_m5"})
    )

    m15_min = (
        m15.reset_index()
           .rename(columns={"ts": "ts_m15"})
           [["ts_m15", "bos_dir", "bos_up", "bos_dn"]]
           .rename(columns={"bos_dir": "bos_dir_m15"})
    )

    # Merge setups -> M5 exact timestamp (debería ser 100% si Phase A fue consistente)
    x = s.merge(m5_min, left_on="ts_utc", right_on="ts_m5", how="left")

    match_m5 = x["ts_m5"].notna().mean() * 100.0

    # Map setup timestamp to the corresponding M15 candle:
    # usamos "floor 15min" y merge exacto con ts_m15
    x["ts_m15_key"] = x["ts_utc"].dt.floor("15min")
    x = x.merge(m15_min, left_on="ts_m15_key", right_on="ts_m15", how="left")

    match_m15 = x["ts_m15"].notna().mean() * 100.0

    # Pass rules
    # 1) direction debe ser bull/bear (no 'none')
    # 2) BOS M5 debe coincidir con direction
    # 3) BOS M15 debe coincidir con direction (alineación TF mayor)
    x["pass_c"] = False
    x.loc[
        (x["direction"].isin(["bull", "bear"])) &
        (x["bos_dir_m5"] == x["direction"]) &
        (x["bos_dir_m15"] == x["direction"]),
        "pass_c"
    ] = True

    passed = x[x["pass_c"]].copy()

    # Output con el MISMO esquema base + campos extra útiles
    out = passed.copy()
    out["bos_m5"] = True
    out["bos_m15"] = True
    out["discard_code"] = "OK"
    out["notes"] = (
        "phase_c_bos_m15_aligned"
        + f" | lb_m5={LOOKBACK_M5}"
        + f" | lb_m15={LOOKBACK_M15}"
        + " | bos_m5=" + out["bos_dir_m5"].astype(str)
        + " | bos_m15=" + out["bos_dir_m15"].astype(str)
    )

    # Guardar
    out_path = LOGS_DIR / "phase_c_setups.csv"
    out.to_csv(out_path, index=False)

    # Resumen
    print("\nResumen Phase C1 (BOS M15 alineado con BOS M5)")
    print(f"- Phase A setups input:  {len(s):,}")
    print(f"- M5 NY window bars:     {len(m5):,} (NY {NY_START}-{NY_END})")
    print(f"- Match setups->M5:      {match_m5:.2f} %")
    print(f"- Match setups->M15:     {match_m15:.2f} % (merge por floor 15min)")
    print(f"- Passed Phase C1:       {len(passed):,}")
    print(f"Saved: {out_path}")
    print("Phase C1 complete: BOS M5 + BOS M15 aligned (no trades).")


if __name__ == "__main__":
    run_phase_c_bos_m15()
