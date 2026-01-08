from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

# -----------------------------
# Config
# -----------------------------
RESULTS_E4 = Path("results/logs/phase_e4_results.csv")
M5_PATH = Path("data_raw/EURUSD_M5.csv")

# Si tu columna timestamp en M5 no se llama 'ts', agregala acá
TS_CANDIDATES = ["ts", "Date", "Datetime", "DateTime", "Time", "Timestamp", "Gmt time", "Date/Time"]

# Para probar TP alternativo 1:1.5
ALT_RR = 1.5

# -----------------------------
# Helpers
# -----------------------------
def _find_ts_col(cols) -> str:
    cols = [c.strip() for c in cols]
    for c in TS_CANDIDATES:
        if c in cols:
            return c
    raise ValueError(f"No encontré columna timestamp en M5. Columnas: {cols}")

def load_m5(path: Path) -> pd.DataFrame:
    m5 = pd.read_csv(path)
    m5.columns = [c.strip() for c in m5.columns]
    ts_col = _find_ts_col(m5.columns)

    m5[ts_col] = pd.to_datetime(m5[ts_col], utc=True, errors="coerce")
    m5 = m5.dropna(subset=[ts_col]).copy()
    m5 = m5.rename(columns={ts_col: "ts"})

    # Normaliza OHLC
    lower_map = {c: c.lower() for c in m5.columns}
    # Si vinieran raras, esto igual deja open/high/low/close
    for c in list(m5.columns):
        cl = c.lower()
        if cl in ("open", "high", "low", "close"):
            m5 = m5.rename(columns={c: cl})

    req = ["open", "high", "low", "close"]
    for c in req:
        if c not in m5.columns:
            raise ValueError(f"Falta columna '{c}' en M5. Columnas: {m5.columns.tolist()}")
        m5[c] = pd.to_numeric(m5[c], errors="coerce")

    m5 = m5.dropna(subset=req).copy()
    m5 = m5.sort_values("ts").drop_duplicates("ts").set_index("ts")
    return m5

def infer_pip_value(df: pd.DataFrame) -> float:
    """
    Infiero pip_value desde tp_price/tp_pips o stop_price/stop_pips.
    (EURUSD debería dar ~0.0001)
    """
    candidates = []

    if {"tp_price", "entry_price", "tp_pips"}.issubset(df.columns):
        tmp = df[(df["tp_pips"].notna()) & (df["tp_pips"] > 0)].copy()
        if len(tmp) > 0:
            pv = (tmp["tp_price"] - tmp["entry_price"]).abs() / tmp["tp_pips"]
            candidates.append(pv.median())

    if {"stop_price", "entry_price", "stop_pips"}.issubset(df.columns):
        tmp = df[(df["stop_pips"].notna()) & (df["stop_pips"] > 0)].copy()
        if len(tmp) > 0:
            pv = (tmp["entry_price"] - tmp["stop_price"]).abs() / tmp["stop_pips"]
            candidates.append(pv.median())

    if not candidates:
        # fallback EURUSD típico
        return 0.0001

    # mediana de medianas
    return float(np.median(candidates))

def ensure_cols(df: pd.DataFrame, must: list[str]) -> None:
    missing = [c for c in must if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en phase_e4_results.csv: {missing}\nColumnas actuales: {df.columns.tolist()}")

def print_block(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def pct(x: float) -> str:
    return f"{x*100:.2f}%"

# -----------------------------
# Main
# -----------------------------
def main() -> None:
    if not RESULTS_E4.exists():
        raise FileNotFoundError(f"No existe {RESULTS_E4}")

    df = pd.read_csv(RESULTS_E4)
    df.columns = [c.strip() for c in df.columns]

    # Normaliza tipos
    num_cols = ["entry_price", "stop_price", "tp_price", "stop_pips", "tp_pips", "pips", "R", "duration_min"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Parse datetimes si están
    for c in ["entry_time_utc", "exit_time_utc", "ts_utc"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")

    ensure_cols(df, ["trade_id", "direction", "result", "stop_pips", "tp_pips", "duration_min"])

    # Resumen base
    print_block("Resumen Phase E4")
    print("rows:", len(df))
    print(df["result"].value_counts(dropna=False).to_string())

    # 1) Ganadores: cuántos pips consiguieron en el TP
    wins = df[df["result"] == "win"].copy()
    losses = df[df["result"] == "loss"].copy()
    timeouts = df[df["result"] == "timeout"].copy()

    print_block("WIN: pips alcanzados en TP (tp_pips)")
    if len(wins) == 0:
        print("No hay wins.")
    else:
        print(wins["tp_pips"].describe().to_string())
        print("\nTop 10 TP pips (mayores):")
        print(wins.sort_values("tp_pips", ascending=False)[["trade_id", "direction", "tp_pips", "duration_min"]].head(10).to_string(index=False))
        print("\nTop 10 TP pips (menores):")
        print(wins.sort_values("tp_pips", ascending=True)[["trade_id", "direction", "tp_pips", "duration_min"]].head(10).to_string(index=False))

    # 2) Perdedores: cuántos pips tenían de SL (stop_pips)
    print_block("LOSS: pips del SL (stop_pips)")
    if len(losses) == 0:
        print("No hay losses.")
    else:
        print(losses["stop_pips"].describe().to_string())
        print("\nTop 10 SL pips (mayores):")
        print(losses.sort_values("stop_pips", ascending=False)[["trade_id", "direction", "stop_pips", "duration_min"]].head(10).to_string(index=False))
        print("\nTop 10 SL pips (menores):")
        print(losses.sort_values("stop_pips", ascending=True)[["trade_id", "direction", "stop_pips", "duration_min"]].head(10).to_string(index=False))

    # 3) Timeouts: cuántos pips tenían de SL y TP
    print_block("TIMEOUT: pips SL y TP (stop_pips / tp_pips)")
    if len(timeouts) == 0:
        print("No hay timeouts.")
    else:
        print("stop_pips:")
        print(timeouts["stop_pips"].describe().to_string())
        print("\ntp_pips:")
        print(timeouts["tp_pips"].describe().to_string())

        print("\nTop 10 timeouts por duración (min):")
        print(timeouts.sort_values("duration_min", ascending=False)[["trade_id", "direction", "stop_pips", "tp_pips", "duration_min"]].head(10).to_string(index=False))

    # 4) Duración: minutos/horas por trade, y los que quedaron sin cerrar
    print_block("Duración por resultado (duration_min)")
    print(df.groupby("result")["duration_min"].describe().to_string())

    print_block("Duración en horas (stats) por resultado")
    tmp = df.copy()
    tmp["duration_h"] = tmp["duration_min"] / 60.0
    print(tmp.groupby("result")["duration_h"].describe().to_string())

    # 5) Chequeo: si los TIMEOUT con TP 1:1.5 hubieran cerrado
    # Requiere: M5 + entry_time_utc + exit_time_utc
    print_block(f"TIMEOUT: ¿con TP alternativo {ALT_RR}R hubieran cerrado?")
    required_for_alt = {"entry_time_utc", "exit_time_utc", "entry_price", "stop_pips"}
    has_alt = required_for_alt.issubset(df.columns)

    if not has_alt:
        print("No puedo testear TP alternativo porque faltan columnas en phase_e4_results.csv.")
        print("Necesito estas columnas:", sorted(list(required_for_alt)))
        print("Columnas actuales:", df.columns.tolist())
        return

    if len(timeouts) == 0:
        print("No hay timeouts para testear.")
        return

    if not M5_PATH.exists():
        print(f"No puedo testear TP alternativo porque falta el archivo M5: {M5_PATH}")
        return

    m5 = load_m5(M5_PATH)
    pip_value = infer_pip_value(df)
    print(f"pip_value inferido: {pip_value:.8f} (EURUSD típico ~0.00010000)")

    # Construimos objetivo alternativo 1.5R a partir del stop_pips
    # target_pips = stop_pips * ALT_RR
    to = timeouts.copy()
    to["target_pips_alt"] = to["stop_pips"] * ALT_RR

    def _would_hit_tp_alt(row) -> bool | float:
        et = row["entry_time_utc"]
        xt = row["exit_time_utc"]
        if pd.isna(et) or pd.isna(xt):
            return False

        # slice del path desde entry hasta exit (inclusive)
        # si el exit_time cae entre velas, igualmente la simulación tuya ya eligió un bar; acá usamos el rango
        seg = m5.loc[(m5.index >= et) & (m5.index <= xt)]
        if len(seg) == 0:
            return False

        entry = float(row["entry_price"])
        target_pips = float(row["target_pips_alt"])
        if row["direction"] == "bull":
            tp_alt = entry + target_pips * pip_value
            # si cualquier high >= tp_alt
            return bool((seg["high"] >= tp_alt).any())
        else:
            tp_alt = entry - target_pips * pip_value
            # si cualquier low <= tp_alt
            return bool((seg["low"] <= tp_alt).any())

    to["hit_tp_alt_1p5R"] = to.apply(_would_hit_tp_alt, axis=1)

    hit_rate = to["hit_tp_alt_1p5R"].mean()
    print(f"Timeouts: {len(to)}")
    print(f"De esos, hubieran pegado TP {ALT_RR}R antes del timeout: {int(to['hit_tp_alt_1p5R'].sum())} ({pct(hit_rate)})")

    print("\nEjemplos (primeros 15):")
    cols_show = ["trade_id", "direction", "stop_pips", "tp_pips", "target_pips_alt", "duration_min", "hit_tp_alt_1p5R"]
    print(to[cols_show].head(15).to_string(index=False))

    # Export para inspección
    out_path = Path("results/plots/phase_e4_timeouts_alt_tp_audit.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    to[cols_show + ["entry_time_utc", "exit_time_utc", "entry_price"]].to_csv(out_path, index=False)
    print(f"\nAudit guardado: {out_path}")

if __name__ == "__main__":
    main()
