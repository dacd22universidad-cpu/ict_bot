from __future__ import annotations

from pathlib import Path
import pandas as pd

DATA_RAW = Path("data_raw")

# Usar el archivo FIXED (ya corregido)
TICKS_FILE = DATA_RAW / "EURUSD_TICKS_FIXED.csv"
PAIR = "EURUSD"

UTC_TZ = "UTC"

# Timeframes a generar (Pandas recomienda 'h' en vez de 'H')
TF_RULES: dict[str, str] = {
    "M1":  "1min",
    "M3":  "3min",
    "M5":  "5min",
    "M15": "15min",
    "M30": "30min",
    "H1":  "1h",
    "H4":  "4h",
}

# Formato típico JForex: 2020.01.01 17:01:12.821
JFOREX_FMT = "%Y.%m.%d %H:%M:%S.%f"

def build_bars_from_ticks() -> None:
    if not TICKS_FILE.exists():
        raise FileNotFoundError(TICKS_FILE)

    # Leer un preview para validar columnas
    preview = pd.read_csv(TICKS_FILE, nrows=50)
    preview.columns = [c.strip() for c in preview.columns]

    required = {"Time", "Bid"}
    missing = required - set(preview.columns)
    if missing:
        raise ValueError(f"Faltan columnas {missing}. Columnas actuales: {preview.columns.tolist()}")

    time_col = "Time"
    bid_col = "Bid"

    print("OK columnas detectadas:")
    print(f" - time_col = {time_col}")
    print(f" - bid_col  = {bid_col}")
    print(f" - archivo  = {TICKS_FILE}")

    chunksize = 2_000_000
    reader = pd.read_csv(TICKS_FILE, chunksize=chunksize)

    # Acumuladores por timeframe (guardamos velas por chunk y luego concatenamos)
    agg: dict[str, list[pd.DataFrame]] = {tf: [] for tf in TF_RULES.keys()}

    total_valid_ticks = 0
    min_ts = None
    max_ts = None

    for chunk_i, chunk in enumerate(reader, start=1):
        chunk.columns = [c.strip() for c in chunk.columns]

        # Parse time (naive) -> UTC
        ts = pd.to_datetime(chunk[time_col], format=JFOREX_FMT, errors="coerce")
        chunk = chunk.assign(ts=ts).dropna(subset=["ts"]).copy()

        # Localizamos como UTC (porque elegiste UTC como base)
        # Nota: el CSV FIXED no trae tz. Lo tratamos como "reloj exportado" y lo fijamos en UTC.
        # Si más adelante querés interpretarlo como NY y convertir a UTC, lo cambiamos.
        chunk["ts"] = chunk["ts"].dt.tz_localize(UTC_TZ)

        # BID numérico
        chunk[bid_col] = pd.to_numeric(chunk[bid_col], errors="coerce")
        chunk = chunk.dropna(subset=[bid_col]).copy()

        if chunk.empty:
            print(f"Chunk {chunk_i}: vacío (sin ticks válidos)")
            continue

        chunk = chunk.sort_values("ts").set_index("ts")

        # Serie precio base = BID
        price = chunk[bid_col].rename("price")

        # stats de rango
        cmin = price.index.min()
        cmax = price.index.max()
        min_ts = cmin if (min_ts is None or cmin < min_ts) else min_ts
        max_ts = cmax if (max_ts is None or cmax > max_ts) else max_ts

        # Resample por timeframe
        for tf, rule in TF_RULES.items():
            ohlc = price.resample(rule).ohlc().dropna()
            ohlc.columns = ["open", "high", "low", "close"]
            ohlc = ohlc.reset_index()  # ts en columna
            agg[tf].append(ohlc)

        total_valid_ticks += len(price)
        print(f"Chunk {chunk_i}: ticks_valid={len(price):,} | total={total_valid_ticks:,}")

    if total_valid_ticks == 0:
        raise RuntimeError("No quedaron ticks válidos. Revisar formato del CSV FIXED.")

    print("Resumen ticks:")
    print(f" - total_valid_ticks = {total_valid_ticks:,}")
    print(f" - rango UTC: {min_ts} -> {max_ts}")

    # Guardamos CSVs finales
    for tf, parts in agg.items():
        if not parts:
            print(f"[WARN] {tf}: no se generó nada.")
            continue

        df = pd.concat(parts, ignore_index=True)

        # IMPORTANTE:
        # Un resample por chunks puede duplicar velas (porque el corte de chunks parte un mismo minuto/hora).
        # Nos quedamos con una sola vela por timestamp. (Como están repetidas, la última es indistinta)
        df = df.drop_duplicates(subset=["ts"], keep="last").sort_values("ts")

        out = DATA_RAW / f"{PAIR}_{tf}.csv"
        df.to_csv(out, index=False)
        print(f"SAVED {out} | bars={len(df):,}")

    print("DONE: ticks -> bars (UTC + BID)")

if __name__ == "__main__":
    build_bars_from_ticks()
