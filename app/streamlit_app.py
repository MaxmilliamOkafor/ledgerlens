"""LedgerLens what-if simulator — move inputs, watch the score and reasons update.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ledgerlens.data import FEATURES  # noqa: E402
from ledgerlens.explain import Explainer  # noqa: E402
from ledgerlens.train import train  # noqa: E402

st.set_page_config(page_title="LedgerLens", page_icon="🏦", layout="wide")
st.title("🏦 LedgerLens — Explainable Credit-Risk")
st.caption("Calibrated probability of default with a SHAP reason for every decision.")


@st.cache_resource
def load_model():
    m = train()
    return m, Explainer(m.raw)


model, explainer = load_model()

with st.sidebar:
    st.header("Applicant")
    limit = st.slider("Credit limit", 20_000, 500_000, 120_000, 5_000)
    age = st.slider("Age", 21, 70, 35)
    sex = st.selectbox("Group (SEX)", [1, 2])
    education = st.selectbox("Education", [1, 2, 3, 4], index=1)
    marriage = st.selectbox("Marriage", [1, 2, 3])
    pay_0 = st.slider("Months delinquent (recent)", -2, 8, 0)
    pay_2 = st.slider("Months delinquent (-2)", -2, 8, 0)
    pay_3 = st.slider("Months delinquent (-3)", -2, 8, 0)
    utilisation = st.slider("Utilisation (bill / limit)", 0.0, 2.0, 0.4, 0.05)

bill = utilisation * limit
row = pd.DataFrame(
    [
        {
            "LIMIT_BAL": limit,
            "AGE": age,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "BILL_AMT1": bill,
            "PAY_AMT1": bill * 0.1,
            "UTILISATION": utilisation,
        }
    ]
)[FEATURES]

pd_prob = float(model.calibrated.predict_proba(row)[:, 1][0])
decision = "approve" if pd_prob < 0.15 else "review" if pd_prob < 0.45 else "decline"
color = {"approve": "green", "review": "orange", "decline": "red"}[decision]

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Probability of default", f"{pd_prob:.1%}")
    st.markdown(f"### Decision: :{color}[{decision.upper()}]")
    st.caption(
        f"Model: AUC {model.metrics['auc']} · KS {model.metrics['ks']} · "
        f"Brier {model.metrics['brier']}"
    )

with c2:
    st.subheader("Why — top SHAP drivers")
    drivers = explainer.explain(row, top_k=6)
    ddf = pd.DataFrame(
        [
            {
                "feature": d.feature,
                "shap_value": d.shap_value,
                "effect": d.direction.replace("_", " "),
            }
            for d in drivers
        ]
    )
    chart = (
        alt.Chart(ddf)
        .mark_bar()
        .encode(
            x=alt.X("shap_value:Q", title="SHAP contribution to log-odds"),
            y=alt.Y("feature:N", sort="-x"),
            color=alt.Color(
                "shap_value:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                legend=None,
            ),
            tooltip=["feature", "shap_value", "effect"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)

st.info(
    "This is a research demo on synthetic data. See the Model Card for "
    "intended use, limitations, and the fairness audit."
)
