import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent
for _p in (_ROOT / "src", _ROOT.parent / "src"):
    sys.path.append(str(_p))

import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from data import load_data   # <- kendi fonksiyon adın

st.set_page_config(page_title="Kredi Risk Modeli", layout="wide")
st.title("💳 Kredi Risk Değerlendirmesi")


@st.cache_resource
def train():
    X, y = load_data()
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])
    pipe = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=2000))]).fit(X, y)
    Xt = pipe.named_steps["pre"].transform(X)
    names = pipe.named_steps["pre"].get_feature_names_out()
    expl = shap.LinearExplainer(pipe.named_steps["lr"], Xt)
    return X, pipe, expl, names, num, cat


X, pipe, expl, names, num, cat = train()

# Kenar çubuğu: kullanıcı girişi
st.sidebar.header("Başvuru bilgileri")
row = {}
for c in num:
    row[c] = st.sidebar.number_input(c, float(X[c].min()), float(X[c].max()), float(X[c].median()))
for c in cat:
    row[c] = st.sidebar.selectbox(c, sorted(X[c].astype(str).unique()))
inp = pd.DataFrame([row])[X.columns]

# Eşik: maliyet matrisine göre
thr = st.sidebar.slider("Ret eşiği (P(kötü) ≥ eşik → reddet)", 0.05, 0.95, 0.20, 0.05)
st.sidebar.caption("Kötüyü iyi sanmak 5x maliyetli olduğu için düşük eşik mantıklı.")

p_bad = pipe.predict_proba(inp)[0, 1]
c1, c2 = st.columns(2)
c1.metric("Temerrüt olasılığı", f"{p_bad:.1%}")
c2.metric("Karar", "❌ Reddet" if p_bad >= thr else "✅ Onayla")

# SHAP: bu başvuru için açıklama
st.subheader("Bu karar neden verildi? (SHAP)")
xt = pipe.named_steps["pre"].transform(inp)
sv = expl(xt)
sv.feature_names = list(names)
fig = plt.figure()
shap.plots.waterfall(sv[0], max_display=10, show=False)
st.pyplot(fig, bbox_inches="tight")
st.caption("Kırmızı: riski artıran, mavi: riski azaltan etkenler.")
