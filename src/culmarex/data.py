"""Data layer: load the Culmarex macro-micro dataset.

The dataset (`data/base_matrix.csv`) holds, for every model variable, an annual
series from 2000 to 2030. Columns 2000-2024 are observed/derived history;
columns 2025-2030 hold the exogenous macro path (sector size, prices, national
wage, interest rates, IBEX) that drives the firm-level forecast.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HISTORY_END = 2024
FORECAST_END = 2030

# Exogenous drivers projected outside the firm model (come from the
# Spanish Input-Output table + macro projections in the original workbook).
EXOGENOUS = [
    "Precio de Ventas",
    "Tamaño de mercado",
    "Precio Medio de Compras Ponderado",
    "Salario Nacional",
    "Tipo de Interés a c/p",
    "Tipo interés a l/p",
    "IBEX 35",
]

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "base_matrix.csv"


@dataclass
class Dataset:
    """Wide annual panel indexed by variable name, columns are years (int)."""

    frame: pd.DataFrame

    @property
    def years(self) -> list[int]:
        return list(self.frame.columns)

    def series(self, variable: str) -> pd.Series:
        return self.frame.loc[variable]

    def history(self, variable: str) -> pd.Series:
        s = self.frame.loc[variable]
        return s[[y for y in s.index if y <= HISTORY_END]]


def load(path: str | Path = DATA_PATH) -> Dataset:
    df = pd.read_csv(path)
    df = df.set_index("variable")
    df.columns = [int(c) for c in df.columns]
    return Dataset(frame=df)
