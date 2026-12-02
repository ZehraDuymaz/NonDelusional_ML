"""Kalibrasyon: modelin söylediği olasılık gerçek temerrüt oranıyla uyuşuyor mu?

Çalıştırma:  python src/08_kalibrasyon.py
Çıktılar:    results/tables/kalibrasyon.csv
             results/figures/kalibrasyon.png
"""

import warnings

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from common import NAVY, ORANGE, PURPLE, RANDOM_STATE, TABLES, save_figure, set_plot_style
from data import load_data, make_preprocessor, split_data

warnings.filterwarnings("ignore")
set_plot_style()
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

MODELS = {
    "Lojistik Regresyon (class_weight yok)": (LogisticRegression(max_iter=5000), NAVY),
    "Lojistik Regresyon (balanced)": (LogisticRegression(max_iter=5000, class_weight="balanced"), "#4a90d9"),
    "Naive Bayes": (GaussianNB(), "#9a9a9a"),
    "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE,
                                             n_jobs=-1), PURPLE),
    "SVM (kalibre)": (CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False), ORANGE),
}

# Kalibrasyonu eğitim verisinin çapraz doğrulama tahminleriyle ölçüyoruz (800 başvuru, test 200'den daha güvenilir)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], ls="--", color="#999999", label="Mükemmel kalibrasyon")
rows = []
for name, (est, color) in MODELS.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
    p = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    frac_bad, mean_p = calibration_curve(y_train, p, n_bins=8, strategy="quantile")
    ax.plot(mean_p, frac_bad, marker="o", lw=2, color=color, label=name)
    rows.append({"Model": name, "Brier skoru": round(brier_score_loss(y_train, p), 4),
                 "Ortalama tahmin": round(p.mean(), 3), "Gerçek kötü oranı": round(y_train.mean(), 3)})

ax.set_xlabel("Modelin tahmin ettiği temerrüt olasılığı")
ax.set_ylabel("Gerçekte kötü çıkan oran")
ax.set_title("Kalibrasyon Eğrisi (eğitim, 5 katlı CV)")
ax.legend(fontsize=8, loc="upper left")
save_figure(fig, "kalibrasyon.png")

res = pd.DataFrame(rows).sort_values("Brier skoru")
res.to_csv(TABLES / "kalibrasyon.csv", index=False, encoding="utf-8-sig")
print("Brier skoru düşük olan daha iyi kalibre:")
print(res.to_string(index=False))
