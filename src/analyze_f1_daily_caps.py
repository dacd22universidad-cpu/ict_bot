from __future__ import annotations

from pathlib import Path
import pandas as pd

RESULTS = Path("results")
LOGS = RESULTS / "logs"

INP = LOGS / "phase_f1_results.csv"
OUT_SUMMARY = LOGS / "f1_daily_caps_summary.csv"
OUT_TRADES_10 = LOGS / "phase_f1_cap10_trades.csv"
OUT_TRADES_15 = LOGS / "phase_f1_cap15_trades.csv"

CAPS = [10, 15]

def apply_cap(df: pd.DataFrame, cap_pips: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Orden por día NY y por entry time
    x = df.copy()
    x["entry_time_utc"] = pd.to_datetime(x["entry_time_utc"], utc=True, errors="coerce")
    x = x.dropna(subset=["entry_time_utc"]).sort_values(["ny_date", "entry_time_utc"]).copy()

    rows = []
    daily = []
    for ny_date, g in x.groupby("ny_date", sort=True):
        cum = 0.0
        taken = 0
        for _, r in g.iterrows():
            # si ya alcanzamos el cap, no tomamos más trades
            if cum >= cap_pips:
                continue
            p = float(r.get("f1_pips", 0.0) or 0.0)
            rows.append(r.to_dict())
            cum += p
            taken += 1
        daily.append({"ny_date": ny_date, "cap_pips": cap_pips, "trades_taken": taken, "pips_after_cap": cum})

    df_taken = pd.DataFrame(rows)
    df_daily = pd.DataFrame(daily)
    return df_taken, df_daily


def main():
    if not INP.exists():
        raise FileNotFoundError(f"No existe {INP}. Primero corré backtest_phase_f1_be_timeout.py")

    df = pd.read_csv(INP)
    df.columns = [c.strip() for c in df.columns]

    # resumen base
    base = {
        "scenario": "F1_BE_TIMEOUT_raw",
        "days": df["ny_date"].nunique(),
        "trades": len(df),
        "total_pips": pd.to_numeric(df["f1_pips"], errors="coerce").fillna(0).sum(),
        "avg_pips_per_day": pd.to_numeric(df["f1_pips"], errors="coerce").fillna(0).sum() / max(1, df["ny_date"].nunique()),
        "wins": int((df["f1_result"] == "win").sum()),
        "losses": int((df["f1_result"] == "loss").sum()),
        "be": int((df["f1_result"] == "be").sum()),
        "timeouts": int((df["f1_result"] == "timeout").sum()),
    }

    summary_rows = [base]

    for cap in CAPS:
        taken, daily = apply_cap(df, cap)

        total = pd.to_numeric(daily["pips_after_cap"], errors="coerce").fillna(0).sum()
        days = len(daily)
        trades = len(taken)

        row = {
            "scenario": f"F1_cap_{cap}",
            "days": days,
            "trades": trades,
            "total_pips_after_cap": total,
            "avg_pips_per_day": total / max(1, days),
            "wins": int((taken["f1_result"] == "win").sum()) if not taken.empty else 0,
            "losses": int((taken["f1_result"] == "loss").sum()) if not taken.empty else 0,
            "be": int((taken["f1_result"] == "be").sum()) if not taken.empty else 0,
            "timeouts": int((taken["f1_result"] == "timeout").sum()) if not taken.empty else 0,
        }
        summary_rows.append(row)

        if cap == 10:
            taken.to_csv(OUT_TRADES_10, index=False)
        if cap == 15:
            taken.to_csv(OUT_TRADES_15, index=False)

    out = pd.DataFrame(summary_rows)
    out.to_csv(OUT_SUMMARY, index=False)

    print("OK - Caps diarios evaluados")
    print(f"Saved: {OUT_SUMMARY}")
    print(f"Saved: {OUT_TRADES_10}")
    print(f"Saved: {OUT_TRADES_15}")


if __name__ == "__main__":
    main()
