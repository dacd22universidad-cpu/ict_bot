from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


# -----------------------------
# Config (ajustable)
# -----------------------------
DATA_RAW = Path("data_raw")
RESULTS = Path("results")
LOGS = RESULTS / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

PAIR = "EURUSD"
M5_PATH = DATA_RAW / f"{PAIR}_M5.csv"

TRADES_IN = LOGS / "phase_e3a_trades.csv"          # input (E3A: entry+SL+TP)
TRADES_OUT = LOGS / "phase_f1_results.csv"         # output (sim con BE+timeout)

# BE (Break Even)
USE_BE = True
BE_TRIGGER_PIPS = 5.0      # cuando el trade va +5 pips, movemos el SL a BE
BE_OFFSET_PIPS = 0.0       # BE puro (0). Si querés cubrir spread, poné 0.2 por ej.

# TIMEOUT (cierre por tiempo)
USE_TIMEOUT = True
TIMEOUT_MIN = 120          # si no toca TP/SL en 120 min -> timeout

# Política de ambigüedad intrabar: si en una vela toca TP y SL, ¿qué asumimos?
# "pessimistic" = peor caso (SL primero)
AMBIGUOUS_POLICY = "pessimistic"  # o "optimistic"


# -----------------------------
# Utils
# -----------------------------
def _find_ts_col(df: pd.DataFrame) -> str:
    cands = ["ts", "Date", "Datetime", "DateTime", "Time", "Timestamp", "Gmt time", "Date/Time"]
    for c in cands:
        if c in df.columns:
            return c
    raise ValueError(f"No timestamp column found. Columns={df.columns.tolist()}")


def load_m5(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    ts_col = _find_ts_col(df)
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    df = df.dropna(subset=[ts_col]).copy()
    df = df.rename(columns={ts_col: "ts"})

    # normaliza OHLC
    ren = {}
    for c in df.columns:
        cl = c.lower()
        if cl == "open": ren[c] = "open"
        if cl == "high": ren[c] = "high"
        if cl == "low":  ren[c] = "low"
        if cl == "close":ren[c] = "close"
    df = df.rename(columns=ren)

    req = ["open", "high", "low", "close"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"Missing OHLC {miss}. Columns={df.columns.tolist()}")

    for c in req:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=req).copy()

    df = df.sort_values("ts").drop_duplicates("ts").set_index("ts")
    return df


def pip_size_for_pair(pair: str) -> float:
    # EURUSD -> 0.0001
    # Si luego usás JPY pairs: 0.01
    if pair.upper().endswith("JPY"):
        return 0.01
    return 0.0001


def hit_tp_sl_in_bar(direction: str, high: float, low: float, tp: float, sl: float) -> tuple[bool, bool]:
    # Para bull: TP si high>=tp, SL si low<=sl
    # Para bear: TP si low<=tp, SL si high>=sl
    d = direction.lower()
    if d == "bull":
        return (high >= tp), (low <= sl)
    else:
        return (low <= tp), (high >= sl)


@dataclass
class SimResult:
    result: str              # win/loss/timeout/be
    exit_reason: str         # tp_hit/sl_hit/timeout/be_hit
    exit_time_utc: str
    duration_min: float
    pips: float
    R: float
    be_triggered: bool
    be_time_utc: str | None
    ambiguous: int


def simulate_trade(m5: pd.DataFrame, trade: pd.Series, pip: float) -> SimResult:
    direction = str(trade["direction"]).lower()
    entry_time = pd.to_datetime(trade["entry_time_utc"], utc=True, errors="coerce")
    if pd.isna(entry_time):
        raise ValueError("entry_time_utc inválido")

    entry = float(trade["entry_price"])
    sl0 = float(trade["stop_price"])
    tp0 = float(trade["tp_price"])

    stop_pips = abs(entry - sl0) / pip
    if stop_pips <= 0:
        stop_pips = float(trade.get("stop_pips", 0.0) or 0.0)
    if stop_pips <= 0:
        # última defensa: evitar división por 0
        stop_pips = 1e-9

    # recorte temporal
    start = entry_time
    end = entry_time + pd.Timedelta(minutes=TIMEOUT_MIN) if USE_TIMEOUT else m5.index.max()

    bars = m5.loc[(m5.index >= start) & (m5.index <= end)].copy()
    if bars.empty:
        # no hay datos, devolvemos timeout inmediato
        return SimResult(
            result="timeout",
            exit_reason="timeout_no_bars",
            exit_time_utc=str(entry_time),
            duration_min=0.0,
            pips=0.0,
            R=0.0,
            be_triggered=False,
            be_time_utc=None,
            ambiguous=0,
        )

    sl = sl0
    tp = tp0

    be_triggered = False
    be_time = None
    ambiguous = 0

    for ts, row in bars.iterrows():
        high = float(row["high"])
        low = float(row["low"])

        # 1) BE trigger (si todavía no se activó)
        if USE_BE and (not be_triggered):
            if direction == "bull":
                be_level = entry + (BE_TRIGGER_PIPS * pip)
                if high >= be_level:
                    sl = entry + (BE_OFFSET_PIPS * pip)
                    be_triggered = True
                    be_time = ts
            else:
                be_level = entry - (BE_TRIGGER_PIPS * pip)
                if low <= be_level:
                    sl = entry - (BE_OFFSET_PIPS * pip)
                    be_triggered = True
                    be_time = ts

        # 2) check TP/SL en la vela
        tp_hit, sl_hit = hit_tp_sl_in_bar(direction, high, low, tp, sl)

        if tp_hit and sl_hit:
            ambiguous += 1
            if AMBIGUOUS_POLICY == "pessimistic":
                # asumimos peor caso: SL primero
                sl_hit, tp_hit = True, False
            else:
                tp_hit, sl_hit = True, False

        if sl_hit:
            # ¿es BE?
            if be_triggered and abs(sl - entry) <= (pip * 1e-6) or (be_triggered and abs(sl - (entry + (BE_OFFSET_PIPS * pip) if direction=="bull" else entry - (BE_OFFSET_PIPS * pip))) <= pip*1e-6):
                # salida BE ~ 0
                exit_px = sl
                pips = (exit_px - entry) / pip if direction == "bull" else (entry - exit_px) / pip
                R = pips / stop_pips
                dur = (ts - entry_time).total_seconds() / 60.0
                return SimResult("be", "be_hit", str(ts), dur, float(pips), float(R), True, str(be_time) if be_time is not None else None, ambiguous)

            # loss normal
            exit_px = sl
            pips = (exit_px - entry) / pip if direction == "bull" else (entry - exit_px) / pip
            R = pips / stop_pips
            dur = (ts - entry_time).total_seconds() / 60.0
            return SimResult("loss", "sl_hit", str(ts), dur, float(pips), float(R), be_triggered, str(be_time) if be_time is not None else None, ambiguous)

        if tp_hit:
            exit_px = tp
            pips = (exit_px - entry) / pip if direction == "bull" else (entry - exit_px) / pip
            R = pips / stop_pips
            dur = (ts - entry_time).total_seconds() / 60.0
            return SimResult("win", "tp_hit", str(ts), dur, float(pips), float(R), be_triggered, str(be_time) if be_time is not None else None, ambiguous)

    # si llega acá: timeout
    ts = bars.index.max()
    dur = (ts - entry_time).total_seconds() / 60.0
    return SimResult(
        result="timeout",
        exit_reason="timeout",
        exit_time_utc=str(ts),
        duration_min=float(dur),
        pips=0.0,
        R=0.0,
        be_triggered=be_triggered,
        be_time_utc=str(be_time) if be_time is not None else None,
        ambiguous=int(ambiguous),
    )


def main() -> None:
    if not TRADES_IN.exists():
        raise FileNotFoundError(f"No existe {TRADES_IN}. Asegurate de tener phase_e3a_trades.csv en results/logs.")

    if not M5_PATH.exists():
        raise FileNotFoundError(f"No existe {M5_PATH}. Asegurate de tener data_raw/{PAIR}_M5.csv")

    m5 = load_m5(M5_PATH)
    pip = pip_size_for_pair(PAIR)

    df = pd.read_csv(TRADES_IN)
    df.columns = [c.strip() for c in df.columns]

    req = ["trade_id", "direction", "entry_time_utc", "entry_price", "stop_price", "tp_price", "ny_date", "ny_time"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"Faltan columnas {miss} en {TRADES_IN.name}. Columns={df.columns.tolist()}")

    out_rows = []
    for _, r in df.iterrows():
        sim = simulate_trade(m5, r, pip)
        row = r.to_dict()
        row.update({
            "f1_result": sim.result,
            "f1_exit_reason": sim.exit_reason,
            "f1_exit_time_utc": sim.exit_time_utc,
            "f1_duration_min": sim.duration_min,
            "f1_pips": sim.pips,
            "f1_R": sim.R,
            "f1_be_triggered": sim.be_triggered,
            "f1_be_time_utc": sim.be_time_utc,
            "f1_ambiguous": sim.ambiguous,
            "f1_be_trigger_pips": BE_TRIGGER_PIPS if USE_BE else 0.0,
            "f1_be_offset_pips": BE_OFFSET_PIPS if USE_BE else 0.0,
            "f1_timeout_min": TIMEOUT_MIN if USE_TIMEOUT else 0,
            "f1_policy": AMBIGUOUS_POLICY,
        })
        out_rows.append(row)

    out = pd.DataFrame(out_rows)
    out.to_csv(TRADES_OUT, index=False)

    vc = out["f1_result"].value_counts()
    wins = int(vc.get("win", 0))
    loss = int(vc.get("loss", 0))
    be = int(vc.get("be", 0))
    tout = int(vc.get("timeout", 0))
    n = len(out)
    winrate = wins / max(1, (wins + loss + be)) * 100.0

    print("\nResumen F1 (BE + timeout)")
    print(f"- Input trades: {n:,}")
    print(f"- wins/loss/be/timeout: {wins} / {loss} / {be} / {tout} | winrate(excl timeout)={winrate:.2f}%")
    print(f"- Avg R (incl timeouts): {pd.to_numeric(out['f1_R'], errors='coerce').mean():.4f}")
    print(f"Saved: {TRADES_OUT}")


if __name__ == "__main__":
    main()
