from pathlib import Path
import pandas as pd

LOGS = Path("results") / "logs"
OUT = LOGS / "strategy_freeze_v1.csv"

# Ajustá si cambiás algo:
row = {
    "version": "v1",
    "pair": "EURUSD",
    "timeframe": "M5",
    "pipeline": "A(displacement) -> B(BOS M5) -> C1(BOS M15 aligned) -> D(FVG) -> E1(entry next M5 open) -> E2(SL displacement) -> E3A(TP RR) -> E4(sim) -> F1(BE+timeout) -> cap(daily)",
    "RR_base": "RR1 (recomendado por datos)",
    "window_ny": "WindowA 07:30-09:30 (según tu definición previa)",
    "BE": "trigger 5 pips, offset 0 pips",
    "timeout": "120 min",
    "ambiguous_policy": "pessimistic",
    "daily_cap_options": "10 vs 15",
    "next_step": "forward demo con cap fijo y BE activo",
}

df = pd.DataFrame([row])
df.to_csv(OUT, index=False)
print(f"Saved: {OUT}")
