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

# Output (E4)
TRADES_OUT = LOGS_DIR / "phase_e4_results.csv"

# Sesión NY (para "timeout" al final de la ventana del día)
NY_TZ = "America/New_York"
NY_START = "07:00"
NY_END = "11:00"

# Regla cuando TP y SL se tocan en la misma vela (intra-bar desconocido)
# "pessimistic" = asume peor caso (SL primero)
# "optimistic"  = asume mejor caso (TP primero)
AMBIGUOUS_POLICY = "pessimistic"

# Pip size para EURUSD (5 dígitos -> pip 0.0001)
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

    ny = m5.index.tz_convert(NY_TZ)
    m5["ny_date"] = ny.strftime("%Y-%m-%d")
    m5["ny_time"] = ny.strftime("%H:%M")
    return m5


def load_trades() -> pd.DataFrame:
    if not TRADES_IN.exists():
        raise FileNotFoundError(f"No existe {TRADES_IN}. Primero corré E3A.")

    df = pd.read_csv(TRADES_IN)
    df.columns = [c.strip() for c in df.columns]

    needed = ["trade_id", "setup_id", "ts_utc", "ny_date", "ny_time", "direction",
              "entry_time_utc", "entry_price", "stop_price", "stop_pips", "tp_price", "tp_pips"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en {TRADES_IN.name}: {missing}. Columns={df.columns.tolist()}")

    df["entry_time_utc"] = pd.to_datetime(df["entry_time_utc"], utc=True, errors="coerce")
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["entry_time_utc", "entry_price", "stop_price", "tp_price", "stop_pips"]).copy()

    # Normaliza numéricos
    for c in ["entry_price", "stop_price", "tp_price", "stop_pips", "tp_pips"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["entry_price", "stop_price", "tp_price", "stop_pips"]).copy()
    return df


def ny_end_utc_for_day(ny_date_str: str) -> pd.Timestamp:
    # ny_date_str: "YYYY-MM-DD"
    # Construye timestamp NY_END en NY y lo convierte a UTC
    ny_ts = pd.Timestamp(f"{ny_date_str} {NY_END}", tz=NY_TZ)
    return ny_ts.tz_convert("UTC")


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

    # Ventana de simulación: desde la vela siguiente a entry_time_utc hasta NY_END del mismo ny_date del setup
    ny_date = str(row["ny_date"])
    end_utc = ny_end_utc_for_day(ny_date)

    # Si por algún motivo entry cae fuera del índice M5 exacto, intentamos localizar por nearest forward
    if entry_t not in m5.index:
        # Busca la primera vela >= entry_t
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

    # Empezamos a chequear desde la vela siguiente a entry_bar_ts
    start_pos = m5.index.get_loc(entry_bar_ts)
    iter_start = start_pos + 1

    # Cortamos al final de NY_END (inclusive la última vela cuyo timestamp < end_utc)
    end_pos = m5.index.searchsorted(end_utc, side="left")  # primeras >= end_utc
    iter_end = end_pos  # slice [iter_start:iter_end]

    if iter_start >= len(m5.index) or iter_start >= iter_end:
        # no hay velas para simular
        return {
            "result": "timeout",
            "exit_reason": "no_bars_in_window",
            "exit_time_utc": m5.index[min(start_pos, len(m5.index) - 1)],
            "exit_price": float(m5.iloc[min(start_pos, len(m5) - 1)]["close"]),
            "pips": 0.0,
            "R": 0.0,
            "duration_min": 0.0,
            "MAE_pips": 0.0,
            "MFE_pips": 0.0,
            "ambiguous": False,
        }

    window = m5.iloc[iter_start:iter_end]

    # MFE/MAE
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
            # Excursiones (pips)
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
        # Timeout: cerramos en el close de la última vela disponible en la ventana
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
    duration_min = (pd.Timestamp(exit_time).to_pydatetime() - pd.Timestamp(entry_t).to_pydatetime()).total_seconds() / 60.0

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

    out_rows = []
    for _, r in trades.iterrows():
        sim = simulate_one_trade(m5, r)
        out = r.to_dict()

        # agrega campos E4
        out.update(sim)
        out_rows.append(out)

    out_df = pd.DataFrame(out_rows)

    # Guardar
    out_df.to_csv(TRADES_OUT, index=False)

    # Resumen
    total = len(out_df)
    wins = (out_df["result"] == "win").sum()
    losses = (out_df["result"] == "loss").sum()
    timeouts = (out_df["result"] == "timeout").sum()
    discards = (out_df["result"] == "discard").sum()

    winrate = (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0
    avg_R = pd.to_numeric(out_df["R"], errors="coerce").mean()

    print("\nResumen Phase E4 (Simulación M5)")
    print(f"- Trades input:          {len(trades):,}")
    print(f"- Trades output:         {total:,}")
    print(f"- Wins / Losses:         {wins:,} / {losses:,}  | winrate={winrate:.2f}%")
    print(f"- Timeouts / Discards:   {timeouts:,} / {discards:,}")
    print(f"- Avg R (incl timeouts): {avg_R:.4f}")
    print(f"- Ambiguous bars:        {int(out_df['ambiguous'].sum()):,}  (policy={AMBIGUOUS_POLICY})")
    print(f"Saved: {TRADES_OUT}")


if __name__ == "__main__":
    run_phase_e4()
