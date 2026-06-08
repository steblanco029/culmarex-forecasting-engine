"""Econometrics: estimate the firm's six behavioral equations by OLS.

The original workbook estimated these equations by hand with Excel's LINEST
(building X'X inverse manually). Here we re-estimate them with `statsmodels`,
which (a) reproduces the original coefficients to machine precision and
(b) hands us proper inference for free: standard errors, t-stats, p-values,
R-squared and residual diagnostics.

Each equation maps macro/firm drivers onto a behavioral ratio that the
projection engine then turns into a full set of accounts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .data import Dataset


@dataclass
class Equation:
    name: str
    params: pd.Series          # named coefficients (incl. const where used)
    rsquared: float
    tvalues: pd.Series
    pvalues: pd.Series
    resid: pd.Series           # in-sample residuals, indexed by year
    fitted: pd.Series

    def summary_row(self) -> dict:
        return {
            "equation": self.name,
            "R2": round(self.rsquared, 4),
            "n": int(self.resid.shape[0]),
        }


def _ols(name: str, y: pd.Series, X: pd.DataFrame, add_const: bool = True) -> Equation:
    Xd = sm.add_constant(X) if add_const else X.copy()
    model = sm.OLS(y.values, Xd.values).fit()
    names = list(Xd.columns)
    params = pd.Series(model.params, index=names)
    return Equation(
        name=name,
        params=params,
        rsquared=model.rsquared,
        tvalues=pd.Series(model.tvalues, index=names),
        pvalues=pd.Series(model.pvalues, index=names),
        resid=pd.Series(model.resid, index=y.index),
        fitted=pd.Series(model.fittedvalues, index=y.index),
    )


def estimate_all(ds: Dataset) -> dict[str, Equation]:
    """Estimate the six behavioral equations on 2000-2024 history."""
    h = ds.history
    eqs: dict[str, Equation] = {}

    # 1) Market share ~ trend + productive assets + other opex
    y = h("Cuota de Mercado")
    X = pd.DataFrame({
        "trend": h("TENDENCIA"),
        "productive_assets": h("Activos Productivos"),
        "other_opex": h("Otros Gastos para la explotación"),
    })
    eqs["market_share"] = _ols("Cuota de Mercado", y, X)

    # 2) Purchase ratio (first differences) ~ d.ln(assets) + d(other opex)
    ratio = h("Ratio de Compras")
    dy = ratio.diff().dropna()
    assets = h("Activos Productivos")
    opex = h("Otros Gastos para la explotación")
    X = pd.DataFrame({
        "dln_assets": np.log(assets).diff(),
        "d_opex": opex.diff(),
    }).loc[dy.index]
    eqs["purchase_ratio"] = _ols("Ratio de Compras (Δ)", dy, X)

    # 3) Productivity ~ productive assets + other opex
    y = h("Productividad")
    X = pd.DataFrame({
        "productive_assets": h("Activos Productivos"),
        "other_opex": h("Otros Gastos para la explotación"),
    })
    eqs["productivity"] = _ols("Productividad", y, X)

    # 4) Wage growth ~ national wage growth + productivity growth (no const)
    y = h("Variación Salario Medio")
    X = pd.DataFrame({
        "natl_wage_growth": h("Variación Salario Nacional"),
        "productivity_growth": h("Variación Productividad"),
    })
    eqs["wage_growth"] = _ols("Variación Salario Medio", y, X, add_const=False)

    # 5) Return on assets ~ short rate + IBEX return
    y = h("Rentabilidad Histórica de mis activos").dropna()
    X = pd.DataFrame({
        "short_rate": h("Tipo de Interés a c/p"),
        "ibex_return": h("%Variación IBEX35"),
    }).loc[y.index]
    eqs["return_on_assets"] = _ols("Rentabilidad de Activos", y, X)

    # 6) Cost of debt ~ long rate
    y = h("Coste Medio de la Deuda")
    X = pd.DataFrame({"long_rate": h("Tipo interés a l/p")}).loc[y.index]
    eqs["cost_of_debt"] = _ols("Coste de la Deuda", y, X)

    return eqs


def diagnostics_table(eqs: dict[str, Equation]) -> pd.DataFrame:
    return pd.DataFrame([e.summary_row() for e in eqs.values()]).set_index("equation")
