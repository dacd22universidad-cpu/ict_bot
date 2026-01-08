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

NY_START = "07:00"
NY_END = "11:00"

# Buscar FVG en las próximas N velas M5 después del BOS
FVG_LOOKAHEAD_BARS = 6

# Pips (EURUSD = 0.0001)
PIP = 0.0001


# -----------------------------
# Utils
# -----------------------------
def load_m5(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "ts" not in df.columns:
        raise ValueError(f"{path.name} no tiene columna 'ts'. Columns: {df.columns.tolist()}")

    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).copy()

    for c in ["open", "high", "low", "close"]:
        if c not in df.columns:
            raise ValueError(f"{path.name} no tiene '{c}'. Columns: {df.columns.tolist()}")
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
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


def compute_fvg_flags(m5: pd.DataFrame) -> pd.DataFrame:
    """
    FVG M5 simple:
      bull_fvg[i] = low[i] > high[i-2]
      bear_fvg[i] = high[i] < low[i-2]
    También guardamos bounds:
      bull: bottom = high[i-2], top = low[i]
      bear: top = low[i-2], bottom = high[i]
    """
    out = m5.copy()
    high_2 = out["high"].shift(2)
    low_2 = out["low"].shift(2)

    out["bull_fvg"] = out["low"] > high_2
    out["bear_fvg"] = out["high"] < low_2

    out["fvg_top"] = pd.NA
    out["fvg_bottom"] = pd.NA
    out["fvg_size"] = pd.NA

    # Bull
    bull = out["bull_fvg"].fillna(False)
    out.loc[bull, "fvg_bottom"] = high_2[bull]
    out.loc[bull, "fvg_top"] = out.loc[bull, "low"]
    out.loc[bull, "fvg_size"] = out.loc[bull, "fvg_top"] - out.loc[bull, "fvg_bottom"]

    # Bear
    bear = out["bear_fvg"].fillna(False)
    out.loc[bear, "fvg_top"] = low_2[bear]
    out.loc[bear, "fvg_bottom"] = out.loc[bear, "high"]
    out.loc[bear, "fvg_size"] = out.loc[bear, "fvg_top"] - out.loc[bear, "fvg_bottom"]

    return out


def find_next_fvg(m5: pd.DataFrame, ts0: pd.Timestamp, direction: str, lookahead: int) -> dict | None:
    """
    Busca en (ts0 + 1 bar) ... (ts0 + lookahead bars) la primera FVG en la dirección.
    """
    if ts0 not in m5.index:
        return None

    pos = m5.index.get_loc(ts0)
    start = pos + 1
    end = min(pos + 1 + lookahead, len(m5))

    if start >= len(m5):
        return None

    w = m5.iloc[start:end].copy()

    if direction == "bull":
        hits = w[w["bull_fvg"].fillna(False)]
    elif direction == "bear":
        hits = w[w["bear_fvg"].fillna(False)]
    else:
        return None

    if hits.empty:
        return None

    ts_fvg = hits.index[0]
    row = hits.iloc[0]
    size = float(row["fvg_size"]) if pd.notna(row["fvg_size"]) else None

    return {
        "ts_fvg": ts_fvg,
        "fvg_top": float(row["fvg_top"]) if pd.notna(row["fvg_top"]) else None,
        "fvg_bottom": float(row["fvg_bottom"]) if pd.notna(row["fvg_bottom"]) else None,
        "fvg_size": size,
        "fvg_size_pips": (size / PIP) if size is not None else None,
    }


# -----------------------------
# Phase D
# -----------------------------
def run_phase_d_fvg_m5() -> None:
    logger = CSVLogger(LOGS_DIR)

    in_path = LOGS_DIR / "phase_c_setups.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"No existe {in_path}. Primero corré Phase C1.")

    c = pd.read_csv(in_path)
    c.columns = [x.strip() for x in c.columns]

    if "ts_utc" not in c.columns:
        raise ValueError(f"{in_path.name} no tiene ts_utc. Columns: {c.columns.tolist()}")

    c["ts_utc"] = pd.to_datetime(c["ts_utc"], utc=True, errors="coerce")
    c = c.dropna(subset=["ts_utc"]).copy()

    # M5
    m5 = load_m5(DATA_RAW / f"{PAIR}_M5.csv")
    m5 = add_ny_cols(m5)
    m5 = filter_ny_window(m5, NY_START, NY_END)
    m5 = compute_fvg_flags(m5)

    # match rate (sanity)
    match_rate = c["ts_utc"].isin(m5.index).mean() * 100.0

    passed = 0

    for _, r in c.iterrows():
        ts0 = r["ts_utc"]
        direction = str(r.get("direction", "none"))

        fvg = find_next_fvg(m5, ts0, direction, FVG_LOOKAHEAD_BARS)
        if fvg is None:
            continue

        passed += 1

        notes = (
            f"phase_d_fvg_m5 lookahead={FVG_LOOKAHEAD_BARS} | "
            f"ts_fvg={fvg['ts_fvg']} | "
            f"fvg_top={fvg['fvg_top']:.6f} | fvg_bottom={fvg['fvg_bottom']:.6f} | "
            f"fvg_pips={fvg['fvg_size_pips']:.1f}"
        )

        # Mantener lo que ya venía y marcar FVG True
        logger.log_setup(
            SetupRow(
                setup_id=str(r["setup_id"]),
                ts_utc=str(ts0),
                ny_date=str(r.get("ny_date", "")),
                ny_time=str(r.get("ny_time", "")),
                session=str(r.get("session", "NY")),
                range_type=str(r.get("range_type", "none")),
                sweep_side=str(r.get("sweep_side", "none")),
                sweep=bool(r.get("sweep", False)),
                displacement=bool(r.get("displacement", True)),
                bos_m15=True,   # en C1 ya estaba alineado
                bos_m5=True,
                fvg=True,
                fvg_size_pips=float(fvg["fvg_size_pips"] or 0.0),
                fvg_mitigated=False,  # todavía no chequeamos mitigación (lo hacemos después)
                bias_h4=str(r.get("bias_h4", "neutral")),
                direction=str(r.get("direction", "none")),
                discard_code="OK",
                notes=notes,
            )
        )

    setups_out, trades_out = logger.flush()

    print("\nResumen Phase D (FVG M5 posterior al BOS)")
    print(f"- Phase C setups input:  {len(c):,}")
    print(f"- M5 NY window bars:     {len(m5):,} (NY {NY_START}-{NY_END})")
    print(f"- Match C->M5:           {match_rate:.2f} %")
    print(f"- Passed Phase D (FVG):  {passed:,}")
    print(f"Saved: {setups_out}")
    print(f"Saved: {trades_out}")
    print("Phase D complete: logged setups with FVG after BOS (no trades).")


if __name__ == "__main__":
    run_phase_d_fvg_m5()
