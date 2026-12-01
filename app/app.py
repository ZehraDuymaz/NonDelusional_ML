import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT / "src"))

from data import load_data

MODELS = ROOT / "results" / "models"

model = joblib.load(
    MODELS / "best_model.joblib"
)

meta = json.loads(
    (MODELS / "best_model.json").read_text()
)

threshold = meta["threshold"]
model_name = meta["model"]

st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Kredi Risk Tahmin Sistemi")

st.markdown(
f"""
### Aktif Model

**{model_name}**

Bu sistem German Credit veri seti üzerinde eğitilmiş kredi risk modelini kullanır.
"""
)
df = load_data()

sample = df.drop(columns="Hedef").iloc[0]

user_input = {}

st.header("Başvuru Bilgileri")

for column in sample.index:

    value = sample[column]

    if isinstance(value, str):

        options = sorted(df[column].dropna().unique())

        user_input[column] = st.selectbox(
            column,
            options,
            index=list(options).index(value)
            if value in options
            else 0
        )

    else:

        user_input[column] = st.number_input(
            column,
            value=float(value)
        )

input_df = pd.DataFrame([user_input])

if st.button("Tahmin Yap"):

    prob = model.predict_proba(input_df)[0, 1]

    risk_score = round(prob * 100)

    st.metric(
        "Risk Skoru",
        f"{risk_score}/100"
    )

    if prob >= threshold:

        st.error(
            f"🔴 Riskli Başvuru\n\nRisk Olasılığı: %{prob*100:.1f}"
        )

    else:

        st.success(
            f"🟢 Düşük Risk\n\nRisk Olasılığı: %{(1-prob)*100:.1f}"
        )
