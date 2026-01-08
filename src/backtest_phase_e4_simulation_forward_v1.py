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

# Input (salida de E3A)
TRADES_IN = LOGS_DIR / "phase_e3a_trades.csv"
# Si querés forward con RR15 windowA, descomentá:
# TRADES_IN = LOGS_DIR / "phase_e3_rr15_windowA_trades.csv"

# Output (E4 forward, NO pisa el baseline)
TRADES_OUT = LOGS_DIR / "forward_v1_results.csv"

# Out-of-sample (ajustá a tu rango deseado)
# Si los dejás None, usa TODO.
START_DATE = "2024-11-01"   # "YYYY-MM-DD" o None
END_DATE   = "2025-12-31"   # "YYYY-MM-DD" o None  (inclusive)

# Sesión NY (ventana operable)
NY_TZ = "America/New_York"
NY_START = "07:30"
NY_END   = "10:59"

# Excluir minutos “malos” dentro de la ventana (opcional)
EXCLUDE_NY_RANGES = [
    ("08:30", "08:59"),  # comentá esta línea si NO querés excluir nada
]

# Regla cuando TP y SL se tocan en la misma vela (intra-bar desconocido)
AMBIGUOUS_POLICY = "pessimistic"  # "pessimistic" o "optimistic"

# Pip size para EURUSD
PIP_SIZE = 0.0001


# -----------------------------
# Utils
# -----------------------------
def load_m5() -> pd.DataFrame:
    path = DATA_RAW / f"{PAIR}_M5.csv"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Falta el M5.")

    m5 = pd.read_csv(path)
    m5.columns = [c.strip() for c in m5.columns]
    if "ts" not in m5.columns:
        raise ValueError(f"{path.name} no tiene columna 'ts'. Columns={m5.columns.tolist()}")

    m5["ts"] = pd.to_datetime(m5["ts"], utc=True, errors="coerce")
    m5 = m5.dropna(subset=["ts"]).copy()

    for c in ["open", "high", "low", "close"]:
        if c not in m5.columns:
            raise ValueError(f"{path.name} no tiene '{c}'. Columns={m5.columns.tolist()}")
        m5[c] = pd.to_numeric(m5[c], errors="coerce")

    m5 = m5.dropna(subset=["open", "high", "low", "close"]).copy()
    m5 = m5.sort_values("ts").drop_duplicates("ts").set_index("ts")

    # Enriquecemos con NY date/time
    ny = m5.index.tz_convert(NY_TZ)
    m5["ny_date"] = ny.strftime("%Y-%m-%d")
    m5["ny_time"] = ny.strftime("%H:%M")
    return m5


def load_trades() -> pd.DataFrame:
    if not TRADES_IN.exists():
        raise FileNotFoundError(f"No existe {TRADES_IN}. Primero corré E3A.")

    df = pd.read_csv(TRADES_IN)
    df.columns = [c.strip() for c in df.columns]

    needed = [
        "trade_id", "setup_id", "ts_utc", "ny_date", "ny_time", "direction",
        "entry_time_utc", "entry_price", "stop_price", "stop_pips", "tp_price", "tp_pips"
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {TRADES_IN.name}: {missing}. Columns={df.columns.tolist()}")

    df["entry_time_utc"] = pd.to_datetime(df["entry_time_utc"], utc=True, errors="coerce")
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")

    for c in ["entry_price", "stop_price", "tp_price", "stop_pips", "tp_pips"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["entry_time_utc", "entry_price", "stop_price", "tp_price", "stop_pips"]).copy()
    return df


def _parse_date(s: str | None) -> pd.Timestamp | None:
    if not s:
        return None
    return pd.Timestamp(s).normalize()


def filter_out_of_sample(trades: pd.DataFrame) -> pd.DataFrame:
    s = _parse_date(START_DATE)
    e = _parse_date(END_DATE)
    if s is None and e is None:
        return trades

    ny_date = pd.to_datetime(trades["ny_date"], errors="coerce")
    ok = pd.Series(True, index=trades.index)

    if s is not None:
        ok &= (ny_date >= s)
    if e is not None:
        ok &= (ny_date <= e)

    return trades.loc[ok].copy()


def _in_excluded_ranges(ny_time_hhmm: str) -> bool:
    if not EXCLUDE_NY_RANGES:
        return False
    t = pd.Timestamp(f"2000-01-01 {ny_time_hhmm}")
    for a, b in EXCLUDE_NY_RANGES:
        ta = pd.Timestamp(f"2000-01-01 {a}")
        tb = pd.Timestamp(f"2000-01-01 {b}")
        if ta <= t <= tb:
            return True
    return False


def ny_window_utc_for_day(ny_date_str: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Devuelve (start_utc, end_utc) para la ventana NY [NY_START..NY_END]
    """
    start_ny = pd.Timestamp(f"{ny_date_str} {NY_START}", tz=NY_TZ)
    end_ny = pd.Timestamp(f"{ny_date_str} {NY_END}", tz=NY_TZ)
    return start_ny.tz_convert("UTC"), end_ny.tz_convert("UTC")


def simulate_one_trade(m5: pd.DataFrame, row: pd.Series) -> dict:
    direction = str(row["direction"]).lower().strip()
    if direction not in ("bull", "bear"):
        return {
            "result": "discard",
            "exit_reason": "bad_direction",
            "exit_time_utc": pd.NaT,
            "exit_price": pd.NA,
            "pips": pd.NA,
            "R": pd.NA,
            "duration_min": pd.NA,
            "MAE_pips": pd.NA,
            "MFE_pips": pd.NA,
            "ambiguous": False,
        }

    entry_t = row["entry_time_utc"]
    entry = float(row["entry_price"])
    sl = float(row["stop_price"])
    tp = float(row["tp_price"])
    stop_pips = float(row["stop_pips"])

    if stop_pips <= 0:
        return {
            "result": "discard",
            "exit_reason": "bad_stop_pips",
            "exit_time_utc": pd.NaT,
            "exit_price": pd.NA,
            "pips": pd.NA,
            "R": pd.NA,
            "duration_min": pd.NA,
            "MAE_pips": pd.NA,
            "MFE_pips": pd.NA,
            "ambiguous": False,
        }

    ny_date = str(row["ny_date"])
    start_utc, end_utc = ny_window_utc_for_day(ny_date)

    # IMPORTANTE (corrección):
    # NO descartamos trades si entry cae fuera de la ventana.
    # En forward real puede haber desfasajes; igual simulamos desde la primera vela >= entry
    # y cerramos por timeout al final de la ventana.
    # (Esto elimina discards masivos por "entry_outside_ny_window".)

    # Ubicar la vela de entrada (o la primera >= entry_t)
    if entry_t not in m5.index:
        pos = m5.index.searchsorted(entry_t)
        if pos >= len(m5.index):
            return {
                "result": "timeout",
                "exit_reason": "no_future_bars",
                "exit_time_utc": pd.NaT,
                "exit_price": pd.NA,
                "pips": 0.0,
                "R": 0.0,
                "duration_min": 0.0,
                "MAE_pips": 0.0,
                "MFE_pips": 0.0,
                "ambiguous": False,
            }
        entry_bar_ts = m5.index[pos]
    else:
        entry_bar_ts = entry_t

    start_pos = m5.index.get_loc(entry_bar_ts)
    iter_start = start_pos + 1

    # Cortamos al final de la ventana NY (incluye velas <= end_utc)
    iter_end = m5.index.searchsorted(end_utc, side="right")
    iter_end = min(iter_end, len(m5.index))

    if iter_start >= len(m5.index) or iter_start >= iter_end:
        # Timeout: sin velas posteriores dentro de la ventana
        last_ts = m5.index[min(start_pos, len(m5.index) - 1)]
        last_close = float(m5.loc[last_ts, "close"])
        return {
            "result": "timeout",
            "exit_reason": "no_bars_in_window",
            "exit_time_utc": last_ts,
            "exit_price": last_close,
            "pips": 0.0,
            "R": 0.0,
            "duration_min": 0.0,
            "MAE_pips": 0.0,
            "MFE_pips": 0.0,
            "ambiguous": False,
        }

    window = m5.iloc[iter_start:iter_end].copy()

    # Excluir rangos internos (08:30–08:59 etc.)
    if EXCLUDE_NY_RANGES:
        mask = ~window["ny_time"].astype(str).apply(_in_excluded_ranges)
        window = window.loc[mask]

        if window.empty:
            # Si excluimos todo, timeout en el último close <= end_utc (si existe)
            # buscamos la última vela <= end_utc
            end_pos = m5.index.searchsorted(end_utc, side="right") - 1
            end_pos = max(0, min(end_pos, len(m5.index) - 1))
            last_ts = m5.index[end_pos]
            last_close = float(m5.loc[last_ts, "close"])
            return {
                "result": "timeout",
                "exit_reason": "all_bars_excluded",
                "exit_time_utc": last_ts,
                "exit_price": last_close,
                "pips": 0.0,
                "R": 0.0,
                "duration_min": float((last_ts - entry_t).total_seconds() / 60.0) if pd.notna(entry_t) else 0.0,
                "MAE_pips": 0.0,
                "MFE_pips": 0.0,
                "ambiguous": False,
            }

    mfe = 0.0
    mae = 0.0
    ambiguous = False
    exit_time = None
    exit_price = None
    exit_reason = None
    result = None

    for ts, bar in window.iterrows():
        hi = float(bar["high"])
        lo = float(bar["low"])

        if direction == "bull":
            mfe = max(mfe, (hi - entry) / PIP_SIZE)
            mae = max(mae, (entry - lo) / PIP_SIZE)

            hit_tp = hi >= tp
            hit_sl = lo <= sl

            if hit_tp and hit_sl:
                ambiguous = True
                if AMBIGUOUS_POLICY == "optimistic":
                    result, exit_reason, exit_price = "win", "tp_and_sl_same_bar_tp_first", tp
                else:
                    result, exit_reason, exit_price = "loss", "tp_and_sl_same_bar_sl_first", sl
                exit_time = ts
                break

            if hit_sl:
                result, exit_reason, exit_price = "loss", "sl_hit", sl
                exit_time = ts
                break

            if hit_tp:
                result, exit_reason, exit_price = "win", "tp_hit", tp
                exit_time = ts
                break

        else:  # bear
            mfe = max(mfe, (entry - lo) / PIP_SIZE)
            mae = max(mae, (hi - entry) / PIP_SIZE)

            hit_tp = lo <= tp
            hit_sl = hi >= sl

            if hit_tp and hit_sl:
                ambiguous = True
                if AMBIGUOUS_POLICY == "optimistic":
                    result, exit_reason, exit_price = "win", "tp_and_sl_same_bar_tp_first", tp
                else:
                    result, exit_reason, exit_price = "loss", "tp_and_sl_same_bar_sl_first", sl
                exit_time = ts
                break

            if hit_sl:
                result, exit_reason, exit_price = "loss", "sl_hit", sl
                exit_time = ts
                break

            if hit_tp:
                result, exit_reason, exit_price = "win", "tp_hit", tp
                exit_time = ts
                break

    if exit_time is None:
        # Timeout: cerramos en el close de la última vela de la ventana usable
        last_ts = window.index[-1]
        last_close = float(window.iloc[-1]["close"])
        exit_time = last_ts
        exit_price = last_close
        exit_reason = "timeout_at_ny_end"
        result = "timeout"

    # Pips signed favorables al trade
    if direction == "bull":
        pips = (float(exit_price) - entry) / PIP_SIZE
    else:
        pips = (entry - float(exit_price)) / PIP_SIZE

    R = pips / stop_pips
    duration_min = (pd.Timestamp(exit_time) - pd.Timestamp(entry_t)).total_seconds() / 60.0

    return {
        "result": result,
        "exit_reason": exit_reason,
        "exit_time_utc": pd.Timestamp(exit_time),
        "exit_price": float(exit_price),
        "pips": float(pips),
        "R": float(R),
        "duration_min": float(duration_min),
        "MAE_pips": float(mae),
        "MFE_pips": float(mfe),
        "ambiguous": bool(ambiguous),
    }


# -----------------------------
# Main
# -----------------------------
def run_phase_e4() -> None:
    m5 = load_m5()
    trades = load_trades()
    trades = filter_out_of_sample(trades)

    out_rows = []
    for _, r in trades.iterrows():
        sim = simulate_one_trade(m5, r)
        out = r.to_dict()
        out.update(sim)
        out_rows.append(out)

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(TRADES_OUT, index=False)

    total = len(out_df)
    wins = int((out_df["result"] == "win").sum())
    losses = int((out_df["result"] == "loss").sum())
    timeouts = int((out_df["result"] == "timeout").sum())
    discards = int((out_df["result"] == "discard").sum())

    winrate = (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0
    avg_R = pd.to_numeric(out_df["R"], errors="coerce").mean()

    print("\nResumen Phase E4 FORWARD (Simulación M5)")
    print(f"- Trades input (filtrado): {len(trades):,}")
    print(f"- Trades output:           {total:,}")
    print(f"- Wins / Losses:           {wins:,} / {losses:,}  | winrate={winrate:.2f}%")
    print(f"- Timeouts / Discards:     {timeouts:,} / {discards:,}")
    print(f"- Avg R (incl timeouts):   {avg_R:.4f}")
    print(f"- Ambiguous bars:          {int(out_df['ambiguous'].sum()):,}  (policy={AMBIGUOUS_POLICY})")
    print(f"Saved: {TRADES_OUT}")


if __name__ == "__main__":
    run_phase_e4()
