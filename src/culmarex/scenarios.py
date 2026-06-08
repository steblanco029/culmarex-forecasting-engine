"""Scenarios and risk analysis.

The original workbook produced three deterministic scenarios (BAU / optimistic /
pessimistic) plus elasticity bands driven by the sector market-size growth.
Here we keep those *and* add what a spreadsheet cannot do cleanly: a Monte Carlo
that perturbs the market-size growth each year and produces a full predictive
distribution (fan chart) for net income.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset
from .engine import project, net_income_path


def deterministic_scenarios(ds: Dataset) -> pd.DataFrame:
    """Net-income paths for BAU and ±elasticity scenarios."""
    levers = {
        "Pésimo (-0.9)": -0.9 + 1,   # multiplier applied to market-size growth
        "Pesimista (-0.5)": -0.5 + 1,
        "BAU": 1.0,
        "Optimista (+0.5)": 0.5 + 1,
        "Óptimo (+0.9)": 0.9 + 1,
    }
    out = {}
    for label, mult in levers.items():
        # Hold the model structure fixed (faithful) and move only the demand
        # lever, so the bands isolate sensitivity to sector market size.
        frame = project(ds, market_size_multiplier=mult, faithful=True)
        out[label] = net_income_path(frame)
    return pd.DataFrame(out)


def monte_carlo(ds: Dataset, *, n: int = 10000, sigma_demand: float = 0.40,
                sigma_growth: float = 0.02, seed: int = 42) -> pd.DataFrame:
    """Simulate net income 2025-2030 under random shocks.

    Each draw perturbs (a) the sector market-size growth multiplier and (b) the
    annual asset-growth rate -- the model's dominant driver -- then runs the
    deterministic engine. Returns a DataFrame of shape (n, years).
    """
    rng = np.random.default_rng(seed)
    years = list(range(2025, 2031))
    draws = np.empty((n, len(years)))
    for i in range(n):
        mult = float(1 + rng.normal(0, sigma_demand))
        g = float(0.05 + rng.normal(0, sigma_growth))
        frame = project(ds, market_size_multiplier=mult, asset_growth=g, faithful=True)
        draws[i] = net_income_path(frame).values
    return pd.DataFrame(draws, columns=years)


def fan_chart_quantiles(mc: pd.DataFrame,
                        qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> pd.DataFrame:
    return mc.quantile(list(qs)).T
