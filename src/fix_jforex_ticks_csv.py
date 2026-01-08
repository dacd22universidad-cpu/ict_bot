from __future__ import annotations

from pathlib import Path

DATA_RAW = Path("data_raw")

IN_FILE  = DATA_RAW / "EURUSD_TICKS.csv"
OUT_FILE = DATA_RAW / "EURUSD_TICKS_FIXED.csv"

def fix_line(parts: list[str]) -> tuple[str, str, str, str, str] | None:
    """
    Esperado (mal formateado) por coma decimal:
    time, 1,1216, 1,12106, 0,0937, 0,75
    => 9 tokens

    Lo reconstruimos a:
    time, ask, bid, askVolume, bidVolume  (5 columnas)
    con decimal punto.
    """
    # Limpieza básica
    parts = [p.strip() for p in parts if p is not None]

    if len(parts) < 9:
        return None

    time = parts[0]

    # Reconstrucción decimal (coma -> punto)
    ask = f"{parts[1]}.{parts[2]}"
    bid = f"{parts[3]}.{parts[4]}"
    askv = f"{parts[5]}.{parts[6]}"
    bidv = f"{parts[7]}.{parts[8]}"

    return time, ask, bid, askv, bidv

def main() -> None:
    if not IN_FILE.exists():
        raise FileNotFoundError(IN_FILE)

    # Leemos como texto crudo (sin pandas)
    with IN_FILE.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline().rstrip("\n")
        first_data_pos = f.tell()

        # Rewind a primera data para contar rápido algunas líneas
        f.seek(first_data_pos)
        sample_lines = [f.readline().rstrip("\n") for _ in range(5)]

    print("HEADER:", header)
    print("SAMPLE RAW LINES:")
    for ln in sample_lines:
        print(" -", ln)

    # Procesamiento completo
    total = 0
    fixed = 0
    bad = 0

    with IN_FILE.open("r", encoding="utf-8", errors="replace") as fin, \
         OUT_FILE.open("w", encoding="utf-8", newline="") as fout:

        # Escribimos header limpio fijo (5 cols)
        fout.write("Time,Ask,Bid,AskVolume,BidVolume\n")

        # Saltar header original
        _ = fin.readline()

        for line in fin:
            line = line.strip()
            if not line:
                continue

            total += 1
            parts = line.split(",")

            row = fix_line(parts)
            if row is None:
                bad += 1
                continue

            time, ask, bid, askv, bidv = row
            fout.write(f"{time},{ask},{bid},{askv},{bidv}\n")
            fixed += 1

            if fixed % 5_000_000 == 0:
                print(f"PROGRESS: fixed={fixed:,} / total_lines={total:,} | bad={bad:,}")

    print("\nDONE")
    print(f"IN : {IN_FILE}")
    print(f"OUT: {OUT_FILE}")
    print(f"total_lines={total:,} | fixed={fixed:,} | bad={bad:,}")

if __name__ == "__main__":
    main()
