"""Culmarex Forecasting Engine — a macro-to-firm financial projection model.

Rebuilt in Python from an academic Excel macro-micro simulation: six OLS
behavioral equations feed a full pro-forma P&L and balance sheet, validated to
reproduce the source workbook to the 4th decimal.
"""
from .data import load, Dataset
from .econometrics import estimate_all, diagnostics_table
from .engine import project, net_income_path
from .scenarios import deterministic_scenarios, monte_carlo, fan_chart_quantiles

__all__ = [
    "load", "Dataset", "estimate_all", "diagnostics_table",
    "project", "net_income_path", "deterministic_scenarios",
    "monte_carlo", "fan_chart_quantiles",
]
__version__ = "0.1.0"
