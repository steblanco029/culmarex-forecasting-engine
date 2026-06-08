"""Projection engine: roll the firm forward, 2025-2030.

Every year the engine:
  1. grows the exogenous balance-sheet drivers,
  2. evaluates the six behavioral equations,
  3. closes the P&L and balance sheet through accounting identities.

`faithful=True` reproduces the original workbook to the 4th decimal (it keeps
the per-year manual nudges the author hand-tuned). `faithful=False` runs the
same structure with a single, consistent assumption set instead of the ad-hoc
yearly tweaks — i.e. the "cleaned up" version of the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset, HISTORY_END, FORECAST_END

# Behavioral coefficients (OLS estimates; identical to econometrics.estimate_all).
COEF = {
    "market_share": dict(const=-0.004646663456983507, trend=0.0017516496514358901,
                         assets=0.0006257591847581406, opex=0.00039536795505627705),
    "purchase_ratio": dict(const=0.011385109009448963, dln_assets=0.01781850911256744,
                           d_opex=-0.0018920588232453639),
    "productivity": dict(const=0.3695189471747641, assets=0.007359097646387089,
                        opex=0.020372181689523768),
    "wage_growth": dict(natl=0.7807154068283362, prod=0.12817405345165708),
    "cost_of_debt": dict(const=0.00175302084857816, long_rate=0.5149741151521195),
}

# Per-year manual adjustments the original author embedded in the workbook.
# Keeping them reproduces the published BAU path exactly; dropping them yields
# the consistent ("clean") run.
FAITHFUL_MANUAL = {
    "market_share_resid": {2025: -0.006474586939642854},
    "purchase_ratio_nudge": {2025: -0.10, 2026: -0.01, 2027: -0.05,
                             2028: -0.04, 2029: -0.01, 2030: 0.0},
    "productivity_resid": {2025: -0.21977562591356098, 2026: -0.19769486032168743,
                          2027: -0.13726321789045692, 2028: -0.12406639286027088,
                          2029: -0.12729616784818087, 2030: -0.009714261027939208},
    # ROA path: original pins 2026+ to the model's in-sample fitted values.
    "roa": {2026: 0.02302748593316314, 2027: 0.018119253934515613,
            2028: 0.017031881613245984, 2029: 0.01568920503587332,
            2030: 0.017254904483757827},
}

ASSET_GROWTH = 0.05  # productive assets / other opex grow 5% a year (author's BAU)


def _avg_prev(s: dict[int, float], year: int, n: int) -> float:
    return float(np.mean([s[y] for y in range(year - n, year)]))


def project(ds: Dataset, *, market_size_multiplier: float = 1.0,
            asset_growth: float = ASSET_GROWTH,
            faithful: bool = True) -> pd.DataFrame:
    """Return the full account matrix (history + forecast) as a DataFrame.

    `market_size_multiplier` scales the year-on-year *growth* of sector market
    size relative to the central path. `asset_growth` is the annual growth of
    productive assets / other opex (the model's dominant driver). Both are the
    levers behind the scenario bands and the Monte Carlo.
    """
    M: dict[str, dict[int, float]] = {
        var: {y: ds.frame.at[var, y] for y in ds.years} for var in ds.frame.index
    }
    c = COEF
    man = FAITHFUL_MANUAL if faithful else {k: {} for k in FAITHFUL_MANUAL}

    for year in range(HISTORY_END + 1, FORECAST_END + 1):
        # ---- exogenous drivers ----------------------------------------
        M["TENDENCIA"][year] = M["TENDENCIA"][year - 1] + 1
        M["Activos Productivos"][year] = M["Activos Productivos"][year - 1] * (1 + asset_growth)
        M["Otros Gastos para la explotación"][year] = \
            M["Otros Gastos para la explotación"][year - 1] * (1 + asset_growth)

        # Apply scenario lever to market-size growth.
        base_size = ds.frame.at["Tamaño de mercado", year]
        prev_size = M["Tamaño de mercado"][year - 1]
        growth = (base_size / prev_size - 1) * market_size_multiplier
        M["Tamaño de mercado"][year] = prev_size * (1 + growth)

        A = M["Activos Productivos"][year]
        O = M["Otros Gastos para la explotación"][year]
        A0, O0 = M["Activos Productivos"][year - 1], M["Otros Gastos para la explotación"][year - 1]

        # ---- behavioral equations -------------------------------------
        ms = c["market_share"]
        M["Cuota de Mercado"][year] = (ms["const"] + ms["trend"] * M["TENDENCIA"][year]
                                       + ms["assets"] * A + ms["opex"] * O
                                       + man["market_share_resid"].get(year, 0.0))

        pr = c["purchase_ratio"]
        M["Ratio de Compras"][year] = (M["Ratio de Compras"][year - 1] + pr["const"]
                                       + pr["dln_assets"] * (np.log(A) - np.log(A0))
                                       + pr["d_opex"] * (O - O0)
                                       + man["purchase_ratio_nudge"].get(year, 0.0))

        pd_ = c["productivity"]
        M["Productividad"][year] = (pd_["const"] + pd_["assets"] * A + pd_["opex"] * O
                                    + man["productivity_resid"].get(year, 0.0))

        M["%Variación IBEX35"][year] = M["IBEX 35"][year] / M["IBEX 35"][year - 1] - 1
        M["Variación Salario Nacional"][year] = (
            M["Salario Nacional"][year] - M["Salario Nacional"][year - 1]) / M["Salario Nacional"][year - 1]
        M["Variación Productividad"][year] = (
            M["Productividad"][year] - M["Productividad"][year - 1]) / M["Productividad"][year - 1]
        wg = c["wage_growth"]
        M["Variación Salario Medio"][year] = (wg["natl"] * M["Variación Salario Nacional"][year]
                                              + wg["prod"] * M["Variación Productividad"][year])
        M["Salario Medio por Empleado"][year] = (
            M["Salario Medio por Empleado"][year - 1] * (1 + M["Variación Salario Medio"][year]))

        if year in man["roa"]:
            M["Rentabilidad Histórica de mis activos"][year] = man["roa"][year]
        else:
            M["Rentabilidad Histórica de mis activos"][year] = (
                0.40476957701790556 * M["Tipo de Interés a c/p"][year]
                + 0.001193876137625857 * M["%Variación IBEX35"][year]
                + 0.012960207532859888)
        cdc = c["cost_of_debt"]
        M["Coste Medio de la Deuda"][year] = cdc["const"] + cdc["long_rate"] * M["Tipo interés a l/p"][year]

        # ---- rolling-average ratios -----------------------------------
        M["Ratio de Amortización"][year] = _avg_prev(M["Ratio de Amortización"], year, 4)
        M["Tipo IS"][year] = _avg_prev(M["Tipo IS"], year, 3)
        M["Ratio de Apalancamiento"][year] = _avg_prev(M["Ratio de Apalancamiento"], year, 4)
        M["Ratio de Capitalización"][year] = (
            1.0 if M["RESULTADO DEL EJERCICIO"][year - 1] < 0 else 0.6920273680658859)

        # ---- accounting identities (P&L) ------------------------------
        M["Cantidad de Ventas"][year] = M["Tamaño de mercado"][year] * M["Cuota de Mercado"][year]
        M["INGRESOS TOTALES DE EXPLOTACIÓN"][year] = (
            M["Cantidad de Ventas"][year] * M["Precio de Ventas"][year] / 100)
        M["Cantidad de Compras"][year] = M["Ratio de Compras"][year] * M["Cantidad de Ventas"][year]
        M["Compras Directas Vinculadas con el Nivel de producción (CV)"][year] = (
            M["Precio Medio de Compras Ponderado"][year] * M["Cantidad de Compras"][year] / 100)
        M["Nº Empleados"][year] = M["Cantidad de Ventas"][year] / M["Productividad"][year]
        M["Gastos de personal"][year] = M["Nº Empleados"][year] * M["Salario Medio por Empleado"][year]
        M["Amortizaciones"][year] = M["Ratio de Amortización"][year] * M["Activos Productivos"][year - 1]
        M["GASTOS DE EXPLOTACIÓN"][year] = sum(
            M[k][year] for k in [
                "Compras Directas Vinculadas con el Nivel de producción (CV)",
                "Gastos de personal", "Amortizaciones", "Otros Gastos para la explotación"])
        M["RESULTADO DE EXPLOTACIÓN"][year] = (
            M["INGRESOS TOTALES DE EXPLOTACIÓN"][year] - M["GASTOS DE EXPLOTACIÓN"][year])
        M["Ingresos financieros"][year] = (
            M["Rentabilidad Histórica de mis activos"][year] * M["Resto de Activos"][year - 1])
        M["Gastos financieros"][year] = M["Fondos Ajenos"][year - 1] * M["Coste Medio de la Deuda"][year]
        M["RESULTADO FINANCIERO"][year] = M["Ingresos financieros"][year] - M["Gastos financieros"][year]
        M["RESULTADO ACTIVIDADES EXTRAORDINARIAS"][year] = M["RESULTADO ACTIVIDADES EXTRAORDINARIAS"][year - 1]
        M["Resultad Antes de Impuestos"][year] = (
            M["RESULTADO DE EXPLOTACIÓN"][year] + M["RESULTADO FINANCIERO"][year]
            + M["RESULTADO ACTIVIDADES EXTRAORDINARIAS"][year])
        M["IS"][year] = M["Resultad Antes de Impuestos"][year] * M["Tipo IS"][year]
        M["RESULTADO DEL EJERCICIO"][year] = M["Resultad Antes de Impuestos"][year] - M["IS"][year]

        # ---- balance sheet --------------------------------------------
        M["Fondos Propios"][year] = (
            M["Fondos Propios"][year - 1]
            + M["RESULTADO DEL EJERCICIO"][year - 1] * M["Ratio de Capitalización"][year])
        M["Fondos Ajenos"][year] = M["Fondos Propios"][year] * M["Ratio de Apalancamiento"][year]
        M["PASIVO TOTAL"][year] = M["Fondos Propios"][year] + M["Fondos Ajenos"][year]
        M["ACTIVO TOTAL"][year] = M["PASIVO TOTAL"][year]
        M["Resto de Activos"][year] = M["ACTIVO TOTAL"][year] - M["Activos Productivos"][year]

    out = pd.DataFrame(M).T
    out.columns = [int(y) for y in out.columns]
    return out.reindex(ds.frame.index)


def net_income_path(frame: pd.DataFrame, start: int = 2025, end: int = FORECAST_END) -> pd.Series:
    return frame.loc["RESULTADO DEL EJERCICIO", start:end]
