"""Interactive dashboard for the Culmarex Forecasting Engine.

Run locally:      streamlit run app.py
Deploy for free:  push to GitHub -> share.streamlit.io -> point at app.py
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.culmarex import load, estimate_all, project, net_income_path, monte_carlo

st.set_page_config(page_title="Culmarex Forecasting Engine", layout="wide",
                   page_icon="🐟")

INK, ACCENT, GOLD = "#0B132B", "#1C6E8C", "#C9A227"


@st.cache_data
def _load():
    return load()


@st.cache_data
def _equations():
    return estimate_all(_load())


ds = _load()

st.title("Culmarex Forecasting Engine")
st.caption("A macro-to-firm financial projection model — six OLS behavioral "
           "equations feeding a full pro-forma P&L and balance sheet, rebuilt "
           "in Python from an academic Excel macro-micro simulation.")

with st.sidebar:
    st.header("Assumptions")
    growth = st.slider("Annual asset growth", 0.0, 0.12, 0.05, 0.005,
                       help="Productive assets / other opex — the dominant driver.")
    demand = st.slider("Sector demand multiplier", 0.0, 2.0, 1.0, 0.05,
                       help="Scales sector market-size growth vs the central path.")
    run_mc = st.checkbox("Run Monte Carlo (8k paths)", value=True)
    st.divider()
    st.caption("Built by Stephanie Blanco · validated to reproduce the source "
               "workbook to the 4th decimal.")

frame = project(ds, market_size_multiplier=demand, asset_growth=growth, faithful=True)
ni = net_income_path(frame)
hist = ds.frame.loc["RESULTADO DEL EJERCICIO", 2000:2024]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Net income 2030 (EUR mm)", f"{ni[2030]:.1f}")
c2.metric("Revenue 2030 (EUR mm)", f"{frame.at['INGRESOS TOTALES DE EXPLOTACIÓN', 2030]:.0f}")
c3.metric("Employees 2030", f"{frame.at['Nº Empleados', 2030]:.0f}")
c4.metric("Leverage 2030 (D/E)", f"{frame.at['Ratio de Apalancamiento', 2030]:.2f}")

# --- forecast chart --------------------------------------------------------
df = pd.concat([
    hist.rename("value").reset_index().assign(kind="History"),
    ni.rename("value").reset_index().assign(kind="Forecast"),
])
df.columns = ["year", "value", "kind"]
chart = (alt.Chart(df).mark_line(point=True)
         .encode(x=alt.X("year:O", title=None),
                 y=alt.Y("value:Q", title="Net income (EUR mm)"),
                 color=alt.Color("kind:N",
                                 scale=alt.Scale(domain=["History", "Forecast"],
                                                 range=[INK, GOLD]),
                                 legend=alt.Legend(title=None)))
         .properties(height=320))
st.altair_chart(chart, use_container_width=True)

# --- econometrics ----------------------------------------------------------
with st.expander("Behavioral equations (OLS diagnostics)"):
    eqs = _equations()
    rows = []
    for eq in eqs.values():
        for name in eq.params.index:
            rows.append({"equation": eq.name, "term": name,
                         "coef": round(eq.params[name], 5),
                         "t": round(eq.tvalues[name], 2),
                         "p": round(eq.pvalues[name], 3),
                         "R2": round(eq.rsquared, 3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# --- Monte Carlo -----------------------------------------------------------
if run_mc:
    st.subheader("Risk: Monte Carlo distribution")
    mc = monte_carlo(ds, n=8000)
    q = mc.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T.reset_index()
    q.columns = ["year", "p5", "p25", "p50", "p75", "p95"]
    band = (alt.Chart(q).mark_area(opacity=0.25, color=ACCENT)
            .encode(x="year:O", y="p5:Q", y2="p95:Q"))
    band2 = (alt.Chart(q).mark_area(opacity=0.4, color=ACCENT)
             .encode(x="year:O", y="p25:Q", y2="p75:Q"))
    median = (alt.Chart(q).mark_line(point=True, color=INK)
              .encode(x="year:O", y=alt.Y("p50:Q", title="Net income (EUR mm)")))
    st.altair_chart((band + band2 + median).properties(height=320),
                    use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Median 2030", f"{mc[2030].median():.1f}")
    m2.metric("P5 – P95 2030", f"{mc[2030].quantile(.05):.1f} – {mc[2030].quantile(.95):.1f}")
    m3.metric("P(loss) 2030", f"{(mc[2030] < 0).mean():.1%}")
