from pathlib import Path
import pandas as pd

TICKS = Path("data_raw/EURUSD_TICKS.csv")

def main():
    if not TICKS.exists():
        raise FileNotFoundError(TICKS)

    # Leer pocas filas para ver estructura
    df = pd.read_csv(TICKS, nrows=50)
    print("Columns:", df.columns.tolist())
    print(df.head(5).to_string(index=False))

    # Intentar detectar columna tiempo
    cols = [c.strip() for c in df.columns]
    df.columns = cols

    time_candidates = ["Time", "Timestamp", "Date", "Datetime", "DateTime", "Gmt time", "Date/Time", "time", "timestamp"]
    tcol = next((c for c in time_candidates if c in df.columns), None)
    if tcol is None:
        print("No encuentro columna de tiempo en las primeras 50 filas.")
        return

    # Leer un chunk más grande para estimar rangos
    chunk = pd.read_csv(TICKS, usecols=[tcol], nrows=200000)
    chunk[tcol] = pd.to_datetime(chunk[tcol], errors="coerce")
    chunk = chunk.dropna(subset=[tcol])

    print("Sample rows:", len(chunk))
    print("Sample time min:", chunk[tcol].min())
    print("Sample time max:", chunk[tcol].max())

if __name__ == "__main__":
    main()
