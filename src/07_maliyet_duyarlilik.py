"""Maliyet duyarlılık analizi: kötüyü iyi sanmanın maliyeti değişirse eşik ve model nasıl değişir?

Çalıştırma:  python src/07_maliyet_duyarlilik.py
Çıktılar:    results/tables/maliyet_duyarlilik.csv
             results/figures/maliyet_duyarlilik.png
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from common import COST_FP, NAVY, ORANGE, PURPLE, RANDOM_STATE, TABLES, save_figure, set_plot_style
from data import load_data, make_preprocessor, split_data

warnings.filterwarnings("ignore")
set_plot_style()
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

RATIOS = [1, 2, 5, 10, 20]  # kötüyü iyi sanmanın (FN) maliyeti; iyiyi reddetmek (FP) = 1
MODELS = {
    "Lojistik Regresyon": LogisticRegression(max_iter=5000, class_weight="balanced"),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=-1),
    "SVM": CalibratedClassifierCV(SVC(class_weight="balanced", random_state=RANDOM_STATE), ensemble=False),
}


def cost(y_true, pred, c_fn):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return c_fn * fn + COST_FP * fp


# Her model bir kez eğitilir; olasılıklar tüm maliyet oranları için yeniden kullanılır
oof, test_p = {}, {}
for name, est in MODELS.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
    oof[name] = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    test_p[name] = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]

grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
rows = []
for c in RATIOS:
    for name in MODELS:
        costs = [cost(y_train.values, (oof[name] >= t).astype(int), c) for t in grid]
        thr = grid[int(np.argmin(costs))]  # eşik yalnızca eğitim (CV) verisinden seçilir
        rows.append({"FN maliyeti": c, "Model": name, "Eşik": thr,
                     "CV maliyet/gözlem": round(min(costs) / len(y_train), 3),
                     "Test maliyeti": cost(y_test.values, (test_p[name] >= thr).astype(int), c)})
res = pd.DataFrame(rows)

n_bad, n_good = int(y_test.sum()), int((y_test == 0).sum())
res["Herkesi onayla"] = res["FN maliyeti"] * n_bad
res["Herkesi reddet"] = n_good
res.to_csv(TABLES / "maliyet_duyarlilik.csv", index=False, encoding="utf-8-sig")

best = res.loc[res.groupby("FN maliyeti")["CV maliyet/gözlem"].idxmin(), ["FN maliyeti", "Model", "Eşik", "Test maliyeti"]]
print("Her maliyet oranında CV'ye göre en iyi model:")
print(best.to_string(index=False))
print("\nEşikler (satır: FN maliyeti, sütun: model):")
print(res.pivot(index="FN maliyeti", columns="Model", values="Eşik").to_string())
print("\nTest maliyeti:")
print(res.pivot(index="FN maliyeti", columns="Model", values="Test maliyeti").to_string())
print(f"\nKıyas (test): herkesi reddet = {n_good}; herkesi onayla = " + ", ".join(f"{c}x: {c * n_bad}" for c in RATIOS))

# Grafik: maliyet oranı arttıkça seçilen eşik düşer
fig, ax = plt.subplots(figsize=(8, 4.8))
colors = {"Lojistik Regresyon": NAVY, "Naive Bayes": "#9a9a9a", "Random Forest": PURPLE, "SVM": ORANGE}
for name in MODELS:
    d = res[res["Model"] == name]
    ax.plot(d["FN maliyeti"], d["Eşik"], marker="o", lw=2, color=colors[name], label=name)
ax.set_xscale("log")
ax.set_xticks(RATIOS)
ax.set_xticklabels([str(r) for r in RATIOS])
ax.set_xlabel("Kötü müşteriyi iyi sanmanın maliyeti (iyiyi reddetmek = 1)")
ax.set_ylabel("Maliyeti en azaltan eşik")
ax.set_title("Maliyet Oranı Arttıkça Eşik Düşer")
ax.legend()
save_figure(fig, "maliyet_duyarlilik.png")
