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
