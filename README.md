# Culmarex Forecasting Engine

A macro-to-firm financial projection model, rebuilt in Python from an academic Excel macro-micro simulation. Six econometric behavioral equations feed a full pro-forma P&L and balance sheet to forecast the net income of Culmarex S.A.U. (a Spanish aquaculture producer) through 2030 (with scenario bands and a Monte Carlo risk distribution).

> **Validation:** the Python engine reproduces the original workbook's forecast path to the 4th decimal (max absolute error `0.00e+00` on net income 2025-2030). See `run_analysis.py`.

---

## Why this project

This started as a business-simulation coursework model in Excel: a Spanish national Input-Output table, 25 years of company accounts, and a hand-built forecasting workbook. Excel made it work but hid the logic behind 600+ cells and
a few hand-tuned fudge factors. I rebuilt it as a documented, tested Python package for various reasons: Re-estimate the econometrics properly with `statsmodels` (recovering the
original coefficients to machine precision and getting real inference such as standard errors, t-stats, p-values, R² the spreadsheet never reported).Also to make the projection engine auditable (every accounting identity and behavioral equation is a few lines of readable Python). And finally, I wanted to add what a spreadsheet does poorly, a Monte Carlo that turns the point: forecast into a full predictive distribution, plus clean scenario bands.

## What the model does

The forecast flows from the macro economy down to the firm:


Spanish Input-Output table ─► sector market size, prices, national wage, macro rates, IBEX ─┐
                           ▼
   6 OLS behavioral equations (estimated on 2000-2024)
   market share, purchase ratio, productivity, wage growth
   return on assets, cost of debt
                           ▼
   accounting identities ─► pro-forma P&L + balance sheet (2025-2030)
                           ▼
   scenarios (demand & asset-growth levers) + Monte Carlo
```

## Results at a glance

| Output | Value |
|---|---|
| BAU net income 2030 | **€38.0 mm** |
| Monte Carlo median 2030 (8k paths) | €37.8 mm |
| P5 – P95 band 2030 | €34.3 – €40.6 mm |
| Market-share equation fit | R² = 0.94 |

![Forecast](outputs/01_history_forecast.png)
![Equation fits](outputs/02_equation_fits.png)

## Interactive demo

An interactive [Streamlit](https://streamlit.io) dashboard lets you move the asset-growth and demand assumptions and watch the forecast, the OLS diagnostics and the Monte Carlo distribution update live.

```bash
streamlit run app.py
```

Deploy it free on [Streamlit Community Cloud](https://share.streamlit.io) to get
a public link.

## Quickstart

```bash
pip install -r requirements.txt
python run_analysis.py        # validate, estimate, project, simulate, export charts
```

```python
from src.culmarex import load, project, net_income_path, monte_carlo

ds = load()
frame = project(ds, asset_growth=0.06, market_size_multiplier=1.1)
print(net_income_path(frame))          # net income 2025-2030
mc = monte_carlo(ds, n=10000)          # predictive distribution
```

## Repository layout

```
src/culmarex/
  data.py          load the 2000-2030 annual panel
  econometrics.py  estimate the six behavioral equations (statsmodels)
  engine.py        forward projection: equations + accounting identities
  scenarios.py     deterministic scenarios + Monte Carlo
app.py             interactive Streamlit dashboard
run_analysis.py    end-to-end pipeline (validation + charts)
data/              the cleaned input panel (CSV)
outputs/           generated charts and scenario table
```

## Honest limitations

A model is only as good as its candour about where it is weak: Only the market-share equation fits well (R² = 0.94). Productivity, the purchase ratio and especially the cost-of-debt equation have low explanatory power, also the forecast leans heavily on the trend and on the asset-growth
assumption.

The original workbook embedded per-year manual adjustments to keep the path well-behaved. The engine keeps them in `faithful=True` mode (to reproduce the source exactly) and exposes the levers so they can be replaced with consistent assumptions.
The forecast sits well above the firm's historical earnings, driven by the 5%-a-year asset-growth assumption. That assumption is the single most important thing to stress-test, which is exactly what the demo's sliders are for.

## Tech

Python · pandas · NumPy · statsmodels · matplotlib · Streamlit · Altair

---

*Built by Stephanie Blanco. Data: Spanish National Accounts Input-Output table
(2024 revision) and Culmarex S.A.U. financial statements, 2000-2024.*
