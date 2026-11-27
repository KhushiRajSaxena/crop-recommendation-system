"""Crop Recommendation System. Run with: streamlit run streamlit_app.py"""

import pandas as pd
import streamlit as st

from model import COLORS, SOIL, features, load, train, weather_columns, zones

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌾")


@st.cache_resource
def setup():
    df = load()
    model, metrics = train(df)
    return df, model, metrics, zones(df)


df, model, metrics, zone_table = setup()

st.title("🌾 Crop Recommendation System")
st.caption(
    "Suggests crops from a soil test and the local climate, using a Random Forest trained on "
    f"{metrics['rows']:,} field samples covering {metrics['crops']} crops."
)

with st.form("inputs"):
    st.subheader("Soil test")
    med = df[SOIL].median()
    c1, c2, c3 = st.columns(3)
    ph = c1.number_input("pH", 3.0, 10.0, float(round(med["Ph"], 1)), 0.1)
    n = c2.number_input("Nitrogen, N (%)", 0.0, 1.0, float(round(med["N"], 3)), 0.01, format="%.3f")
    p = c3.number_input("Phosphorus, P (ppm)", 0.0, 800.0, float(round(med["P"], 1)), 1.0)
    k = c1.number_input("Potassium, K (ppm)", 0.0, 2500.0, float(round(med["K"])), 10.0)
    zn = c2.number_input("Zinc, Zn (ppm)", 0.0, 50.0, float(round(med["Zn"], 1)), 0.1)
    s = c3.number_input("Sulphur, S (ppm)", 0.0, 120.0, float(round(med["S"], 1)), 0.5)
    color = st.selectbox("Soil colour", COLORS, index=COLORS.index("red"))

    st.subheader("Climate")
    zone_name = st.selectbox("Climate zone (from the areas in the dataset)", zone_table["name"])
    submitted = st.form_submit_button("Recommend crops", type="primary")

if submitted:
    zone = zone_table.loc[zone_table["name"] == zone_name].iloc[0]
    row = {"Ph": ph, "N": n, "P": p, "K": k, "Zn": zn, "S": s, "color": color}
    row.update({c: zone[c] for c in weather_columns(df)})
    proba = model.predict_proba(features(pd.DataFrame([row])))[0]
    ranked = sorted(zip(model.classes_, proba), key=lambda t: t[1], reverse=True)[:3]

    st.subheader("Recommended crops")
    for i, (crop, pr) in enumerate(ranked):
        st.progress(float(pr), text=f"{'🥇🥈🥉'[i]} **{crop}** · {pr:.0%} confidence")
    if ranked[0][0] == "Fallow":
        st.info("“Fallow” means similar fields in the data were left unplanted that season.")

with st.expander("How good is this model?"):
    st.markdown(
        f"""
- Measured with 5-fold cross-validation on the full dataset.
- **Top-1 accuracy: {metrics['top1']:.0%}** (guessing the most common crop gets {metrics['baseline']:.0%}).
- **Top-3 accuracy: {metrics['top3']:.0%}**: the crop actually grown is among the three suggestions this often.
- Crops are unevenly represented (Teff, Maize and Wheat dominate), so rare crops are harder to predict.
- Soil colours were cleaned from ~45 free-text spellings into {len(COLORS)} groups.

This is a portfolio project, not agronomic advice.
"""
    )
