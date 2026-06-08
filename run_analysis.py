"""End-to-end analysis: validate against the source workbook, report the
econometrics, build scenarios and a Monte Carlo, and export charts.

Run:  python run_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.culmarex import (load, estimate_all, diagnostics_table, project,
                          net_income_path, deterministic_scenarios,
                          monte_carlo, fan_chart_quantiles)

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

# --- palette / style -------------------------------------------------------
INK = "#0B132B"; ACCENT = "#1C6E8C"; GOLD = "#C9A227"; MUTED = "#8896AB"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.edgecolor": "#CBD2DB", "axes.linewidth": 0.8,
    "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": "#EEF1F5",
    "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight",
})

EXCEL_BAU = [22.1529, 19.2402, 16.8410, 24.3159, 27.6532, 38.0434]


def main() -> None:
    ds = load()

    # 1) VALIDATION ---------------------------------------------------------
    frame = project(ds, faithful=True)
    ni = net_income_path(frame).round(4).tolist()
    max_err = max(abs(a - b) for a, b in zip(ni, EXCEL_BAU))
    print("=" * 64)
    print("VALIDATION vs source workbook (net income 2025-2030, EUR mm)")
    print(f"  engine : {ni}")
    print(f"  excel  : {EXCEL_BAU}")
    print(f"  max abs error: {max_err:.2e}  ->  {'PASS' if max_err < 1e-3 else 'FAIL'}")
    print("=" * 64)

    # 2) ECONOMETRICS -------------------------------------------------------
    eqs = estimate_all(ds)
    print("\nBehavioral equations (OLS, 2000-2024):")
    print(diagnostics_table(eqs).to_string())
    print("\nMarket-share equation — coefficients / t-stats / p-values:")
    ms = eqs["market_share"]
    print(pd.DataFrame({"coef": ms.params, "t": ms.tvalues, "p": ms.pvalues}).round(4).to_string())

    # 3) SCENARIOS ----------------------------------------------------------
    scen = deterministic_scenarios(ds)
    scen.to_csv(OUT / "scenarios.csv")
    print("\nScenario net-income paths (EUR mm):")
    print(scen.round(2).to_string())

    # 4) MONTE CARLO --------------------------------------------------------
    mc = monte_carlo(ds, n=8000)
    q = fan_chart_quantiles(mc)
    print("\nMonte Carlo net income 2030 (EUR mm):")
    print(f"  median {mc[2030].median():.1f} | P5 {mc[2030].quantile(.05):.1f}"
          f" | P95 {mc[2030].quantile(.95):.1f}"
          f" | P(loss) {(mc[2030] < 0).mean():.1%}")

    _chart_history_forecast(ds, scen)
    _chart_equation_fits(eqs)
    _chart_fan(q, mc)
    _chart_pnl_bridge(ds, frame)
    print(f"\nCharts written to {OUT}/")


def _hist_ni(ds):
    s = ds.frame.loc["RESULTADO DEL EJERCICIO"]
    return s[[y for y in s.index if y <= 2024]]


def _chart_history_forecast(ds, scen):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    h = _hist_ni(ds)
    ax.plot(h.index, h.values, color=INK, lw=2.2, label="Histórico (2000-2024)")
    lo, hi = scen.min(axis=1), scen.max(axis=1)
    inner_lo = scen[["Pesimista (-0.5)", "Optimista (+0.5)"]].min(axis=1)
    inner_hi = scen[["Pesimista (-0.5)", "Optimista (+0.5)"]].max(axis=1)
    ax.fill_between(scen.index, lo, hi, color=ACCENT, alpha=0.12, label="Banda de escenarios")
    ax.fill_between(scen.index, inner_lo, inner_hi, color=ACCENT, alpha=0.20)
    ax.plot(scen.index, scen["BAU"], color=GOLD, lw=2.6, marker="o", ms=4,
            label="BAU (previsión)")
    ax.axvline(2024.5, color=MUTED, ls="--", lw=1)
    ax.set_title("Culmarex — Resultado del ejercicio: histórico y previsión 2025-2030")
    ax.set_ylabel("EUR millones"); ax.legend(frameon=False, loc="upper left")
    ax.margins(x=0.01)
    fig.savefig(OUT / "01_history_forecast.png"); plt.close(fig)


def _chart_equation_fits(eqs):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (key, eq) in zip(axes.ravel(), eqs.items()):
        ax.plot(eq.fitted.index, (eq.fitted + eq.resid).values, color=INK, lw=1.8, label="Real")
        ax.plot(eq.fitted.index, eq.fitted.values, color=GOLD, lw=1.8, ls="--", label="Ajustado")
        ax.set_title(f"{eq.name}  (R²={eq.rsquared:.2f})", fontsize=10.5)
        ax.tick_params(labelsize=8)
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Ecuaciones de comportamiento — ajuste MCO (2000-2024)",
                 fontweight="bold", color=INK, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "02_equation_fits.png"); plt.close(fig)


def _chart_fan(q, mc):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    yrs = q.index
    ax.fill_between(yrs, q[0.05], q[0.95], color=ACCENT, alpha=0.15, label="P5-P95")
    ax.fill_between(yrs, q[0.25], q[0.75], color=ACCENT, alpha=0.30, label="P25-P75")
    ax.plot(yrs, q[0.5], color=INK, lw=2.4, marker="o", ms=4, label="Mediana")
    ax.axhline(0, color="#B3261E", lw=1, ls=":")
    ax.set_title("Distribución de la previsión — 8.000 simulaciones Monte Carlo")
    ax.set_ylabel("Resultado del ejercicio (EUR mm)")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "03_monte_carlo_fan.png"); plt.close(fig)


def _chart_pnl_bridge(ds, frame):
    rows = ["INGRESOS TOTALES DE EXPLOTACIÓN",
            "Compras Directas Vinculadas con el Nivel de producción (CV)",
            "Gastos de personal", "Amortizaciones", "Otros Gastos para la explotación",
            "RESULTADO FINANCIERO", "IS"]
    y = 2030
    ingresos = frame.at[rows[0], y]
    steps = [("Ingresos", ingresos)]
    for r in rows[1:5]:
        steps.append((r.split(" ")[0].title(), -frame.at[r, y]))
    steps.append(("Rdo. fin.", frame.at["RESULTADO FINANCIERO", y]))
    steps.append(("Impuestos", -frame.at["IS", y]))
    labels = [s[0] for s in steps] + ["Rdo. neto"]
    vals = [s[1] for s in steps]
    cum = np.cumsum([0] + vals)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, v in enumerate(vals):
        ax.bar(i, v, bottom=cum[i], color=ACCENT if v >= 0 else "#B3261E", width=0.62)
    ax.bar(len(vals), frame.at["RESULTADO DEL EJERCICIO", y], color=GOLD, width=0.62)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_title(f"Puente de resultados {y} (BAU) — de ingresos a resultado neto")
    ax.set_ylabel("EUR millones")
    fig.savefig(OUT / "04_pnl_bridge.png"); plt.close(fig)


if __name__ == "__main__":
    main()
