import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent

sys.path.append(str(ROOT / "src"))

from data import load_data

# -----------------------------
# Model yükleme
# -----------------------------

MODELS = ROOT / "results" / "models"

model = joblib.load(
    MODELS / "best_model.joblib"
)

meta = json.loads(
    (MODELS / "best_model.json").read_text()
)

threshold = meta["threshold"]
model_name = meta["model"]

# -----------------------------
# Sayfa ayarları
# -----------------------------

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

# -----------------------------
# Veri yükleme
# -----------------------------

df = load_data()

# Hedef hariç örnek satır
sample = df.drop(columns="Hedef").iloc[0]

user_input = {}

st.header("📋 Başvuru Bilgileri")

# -----------------------------
# Form alanları
# -----------------------------

for column in sample.index:

    value = sample[column]

    if isinstance(value, str):

        options = sorted(
            df[column].dropna().unique()
        )

        default_index = (
            list(options).index(value)
            if value in options
            else 0
        )

        user_input[column] = st.selectbox(
            column,
            options,
            index=default_index
        )

    else:

        user_input[column] = st.number_input(
            column,
            value=float(value)
        )

# -----------------------------
# Prediction DataFrame
# -----------------------------

input_df = pd.DataFrame([user_input])

# -----------------------------
# Tahmin Butonu
# -----------------------------

if st.button("🔎 Tahmin Yap"):

    prob = model.predict_proba(input_df)[0, 1]

    risk_score = round(prob * 100)

    st.subheader("Sonuç")

    st.metric(
        label="Risk Skoru",
        value=f"{risk_score}/100"
    )

    st.progress(prob)

    if prob >= threshold:

        st.error(
            f"""
            🔴 Riskli Başvuru

            Kötü müşteri olasılığı: %{prob * 100:.1f}

            Model eşiği: %{threshold * 100:.1f}
            """
        )

    else:

        st.success(
            f"""
            🟢 Düşük Risk

            Kötü müşteri olasılığı: %{prob * 100:.1f}

            Model eşiği: %{threshold * 100:.1f}
            """
        )

    st.write("---")

    st.write("### Başvuru Özeti")

    st.dataframe(
        input_df,
        use_container_width=True
    )
