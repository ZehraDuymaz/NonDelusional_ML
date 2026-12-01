import sys
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parent
for _p in (_ROOT / "src", _ROOT.parent / "src"):
    sys.path.append(str(_p))

import pandas as pd
import shap
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data import CATEGORICAL, NUMERIC, load_data, make_preprocessor

st.set_page_config(page_title="Kredi Risk Modeli", layout="wide")
st.title("💳 Kredi Risk Değerlendirmesi")


@st.cache_resource
def train():
    df = load_data()
    X = df.drop(columns="Hedef")
    y = df["Hedef"]
    pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced")),
    ]).fit(X, y)
    prep = pipe.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    expl = shap.LinearExplainer(pipe.named_steps["model"], prep.transform(X))
    return X, pipe, expl, names


def default_threshold():
    """02_modeling.py'nin bulduğu Lojistik Regresyon eşiği (yoksa 0.30)."""
    for base in (_ROOT, _ROOT.parent):
        f = base / "results" / "tables" / "model_sonuclari.csv"
        if f.exists():
            try:
                t = pd.read_csv(f).set_index("Model").loc["Lojistik Regresyon", "Eşik"]
                return round(round(min(max(float(t), 0.05), 0.95) / 0.05) * 0.05, 2)
            except Exception:
                break
    return 0.30


X, pipe, expl, names = train()
num = [c for c in NUMERIC if c in X.columns]
cat = [c for c in CATEGORICAL if c in X.columns]

# Kenar çubuğu: kullanıcı girişi
st.sidebar.header("Başvuru bilgileri")
row = {}
for c in num:
    row[c] = st.sidebar.number_input(c, float(X[c].min()), float(X[c].max()), float(X[c].median()))
for c in cat:
    row[c] = st.sidebar.selectbox(c, sorted(X[c].unique().tolist(), key=str))
inp = pd.DataFrame([row])[X.columns]

thr = st.sidebar.slider("Ret eşiği (P(kötü) ≥ eşik → reddet)", 0.05, 0.95, default_threshold(), 0.05)
st.sidebar.caption("Kötüyü iyi sanmak 5x maliyetli olduğu için düşük eşik mantıklı.")

p_bad = pipe.predict_proba(inp)[0, 1]
c1, c2 = st.columns(2)
c1.metric("Temerrüt olasılığı", f"{p_bad:.1%}")
c2.metric("Karar", "❌ Reddet" if p_bad >= thr else "✅ Onayla")

# SHAP: bu başvuru için açıklama
st.subheader("Bu karar neden verildi? (SHAP)")
sv = expl(pipe.named_steps["prep"].transform(inp))
sv.feature_names = names
plt.figure()
shap.plots.waterfall(sv[0], max_display=10, show=False)
fig = plt.gcf()
st.pyplot(fig, bbox_inches="tight")
plt.close(fig)
st.caption("Kırmızı: riski artıran, mavi: riski azaltan etkenler.")
