"""
LOGGING Y MÉTRICAS – FASE A (PRO)

Objetivo:
- Auditar por qué se detecta o descarta un setup
- Medir performance de trades sin sesgos
- Permitir optimización posterior sin rehacer el dataset

========================
A) SETUPS (incluye descartados)
========================
Campos:
- setup_id           : string único (ej: YYYYMMDD_HHMM_direction_seq)
- ts_utc             : timestamp UTC (barra donde se completa el setup)
- ny_date            : YYYY-MM-DD (NY)
- ny_time            : HH:MM (NY)
- session            : "NY"
- range_type         : "asia" / "london" / "none"
- sweep_side         : "high" / "low" / "none"
- sweep              : True/False
- displacement       : True/False
- bos_m15            : True/False
- bos_m5             : True/False
- fvg                : True/False
- fvg_size_pips      : float
- fvg_mitigated      : True/False
- bias_h4            : "bull" / "bear" / "neutral"
- direction          : "long" / "short" / "none"
- discard_code       : código estandarizado (ver lista abajo)
- notes              : campo libre corto (opcional)

discard_code (estándar):
- OK                         (setup válido)
- INVALID_SESSION
- NO_RANGE
- NO_SWEEP
- NO_DISPLACEMENT
- NO_BOS_M15
- NO_BOS_M5
- NO_FVG
- FVG_ALREADY_MITIGATED
- NO_BIAS
- TOO_LATE

========================
B) TRADES (solo ejecutados, paper)
========================
Campos:
- trade_id           : string único
- setup_id           : FK al setup
- entry_time_utc     : timestamp UTC
- exit_time_utc      : timestamp UTC
- direction          : long/short
- entry_type         : "limit"
- entry_price        : float
- stop_price         : float
- tp_price           : float
- rr                 : float (baseline 2.0)
- exit_price         : float
- exit_reason        : "tp" / "sl" / "timeout" / "open"
- spread_pips        : float (si no se puede estimar, dejar NaN)
- fees_included      : True/False (baseline False)

Performance:
- outcome            : "win" / "loss"
- pips               : float
- R                  : float
- MAE_pips           : float
- MFE_pips           : float
- duration_bars      : int

========================
C) MÉTRICAS AGREGADAS
========================
Clásicas:
- winrate
- expectancy
- profit_factor
- max_drawdown

Robustez:
- avg_R
- R_std
- sharpe_like = mean(R) / std(R)
- max_win_streak
- max_loss_streak

Notas:
- “motivo de descarte” no debe ser texto libre: usar discard_code
- Guardar UTC como verdad y NY solo como columnas auxiliares
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any
import pandas as pd


# =========================
# A) SETUPS
# =========================
@dataclass
class SetupRow:
    setup_id: str
    ts_utc: str
    ny_date: str
    ny_time: str
    session: str
    range_type: str
    sweep_side: str
    sweep: bool
    displacement: bool
    bos_m15: bool
    bos_m5: bool
    fvg: bool
    fvg_size_pips: float
    fvg_mitigated: bool
    bias_h4: str
    direction: str
    discard_code: str
    notes: str = ""


# =========================
# B) TRADES
# =========================
@dataclass
class TradeRow:
    trade_id: str
    setup_id: str
    entry_time_utc: str
    exit_time_utc: str
    direction: str
    entry_type: str
    entry_price: float
    stop_price: float
    tp_price: float
    rr: float
    exit_price: float
    exit_reason: str
    spread_pips: float
    fees_included: bool
    outcome: str
    pips: float
    R: float
    MAE_pips: float
    MFE_pips: float
    duration_bars: int


class CSVLogger:
    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self._setups: List[Dict[str, Any]] = []
        self._trades: List[Dict[str, Any]] = []

    def log_setup(self, row: SetupRow) -> None:
        self._setups.append(asdict(row))

    def log_trade(self, row: TradeRow) -> None:
        self._trades.append(asdict(row))

    def flush(self) -> tuple[Path, Path]:
        setups_path = self.out_dir / "phase_a_setups.csv"
        trades_path = self.out_dir / "phase_a_trades.csv"

        pd.DataFrame(self._setups).to_csv(setups_path, index=False)
        pd.DataFrame(self._trades).to_csv(trades_path, index=False)

        return setups_path, trades_path
