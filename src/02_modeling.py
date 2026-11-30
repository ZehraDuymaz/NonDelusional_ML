"""Altı sınıflandırma algoritmasının eğitimi, karşılaştırılması ve karar eşiğinin seçimi.

Çalıştırma:  python src/02_modeling.py
Çıktılar:    results/tables/model_sonuclari.csv, results/tables/dengesizlik_karsilastirma.csv,
             results/figures/model_*.png, results/models/best_model.joblib
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import (COST_FN, COST_FP, LILAC, MODEL_COLORS, MODELS, NAVY, ORANGE, PURPLE,
                    RANDOM_STATE, TABLES, save_figure, set_plot_style)
from data import load_data, make_preprocessor, split_data

warnings.filterwarnings("ignore", category=UserWarning)
set_plot_style()

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print(f"Eğitim: {len(X_train)} gözlem, Test: {len(X_test)} gözlem")


def total_cost(y_true, y_pred):
    """Maliyet matrisine göre toplam hata maliyeti: 5 x FN + 1 x FP."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_FN * fn + COST_FP * fp


def best_threshold(y_true, proba):
    """Toplam maliyeti en aza indiren karar eşiğini bul.

    Olasılık bu eşiğin üzerindeyse başvuru "kötü" (reddedilecek) sayılır.
    """
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    costs = [total_cost(y_true, (proba >= t).astype(int)) for t in thresholds]
    i = int(np.argmin(costs))
    return thresholds[i], thresholds, np.array(costs)


# ---------------------------------------------------------------
# 1) Modeller ve denenecek hiperparametreler
# ---------------------------------------------------------------
# class_weight="balanced": azınlık sınıf olan kötü müşterilere eğitimde daha fazla ağırlık verir.
# KNN ve Naive Bayes bu parametreyi desteklemediği için onlarda dengesizliği
# maliyet temelli eşik seçimi telafi ediyor.
MODEL_DEFINITIONS = {
    "Lojistik Regresyon": (
        LogisticRegression(max_iter=5000, class_weight="balanced"),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "KNN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [5, 11, 21, 31, 41], "model__weights": ["uniform", "distance"]},
    ),
    "Naive Bayes": (
        GaussianNB(),
        {"model__var_smoothing": [1e-9, 1e-5, 1e-2, 1e-1, 1]},
    ),
    "Karar Ağacı": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 5, 10, 20]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"model__max_depth": [None, 6, 10], "model__min_samples_leaf": [1, 3, 5]},
    ),
    # SVM doğrudan olasılık üretmediği için CalibratedClassifierCV ile olasılığa çeviriyoruz
    "SVM": (
        CalibratedClassifierCV(SVC(class_weight="balanced", random_state=RANDOM_STATE), ensemble=False),
        {"model__estimator__kernel": ["linear", "rbf"], "model__estimator__C": [0.1, 1, 10]},
    ),
}

# ---------------------------------------------------------------
# 2) Eğitim: her model için GridSearch + 5 katlı çapraz doğrulama
# ---------------------------------------------------------------
rows, fitted, test_probas, oof_costs = [], {}, {}, {}
for name, (estimator, grid) in MODEL_DEFINITIONS.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
    search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    model = search.best_estimator_

    # Eşik yalnızca eğitim verisinden seçilir: çapraz doğrulamadaki "görülmemiş" tahminler
    # (out-of-fold) üzerinden. Test verisi sadece son değerlendirmede kullanılır.
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, _, costs = best_threshold(y_train.values, oof)
    oof_costs[name] = costs.min() / len(y_train)  # gözlem başına maliyet

    proba = model.predict_proba(X_test)[:, 1]
    pred_05 = (proba >= 0.5).astype(int)
    pred_t = (proba >= threshold).astype(int)
    auc = roc_auc_score(y_test, proba)
    rows.append({
        "Model": name,
        "En İyi Parametreler": ", ".join(f"{k.replace('model__', '').replace('estimator__', '')}={v}" for k, v in search.best_params_.items()),
        "CV ROC-AUC": round(search.best_score_, 3),
        "ROC-AUC": round(auc, 3),
        "Gini": round(2 * auc - 1, 3),
        "Accuracy (0.5)": round(accuracy_score(y_test, pred_05), 3),
        "Precision (0.5)": round(precision_score(y_test, pred_05, zero_division=0), 3),
        "Recall (0.5)": round(recall_score(y_test, pred_05), 3),
        "F1 (0.5)": round(f1_score(y_test, pred_05), 3),
        "Maliyet (0.5)": total_cost(y_test, pred_05),
        "Eşik": threshold,
        "Precision (eşik)": round(precision_score(y_test, pred_t, zero_division=0), 3),
        "Recall (eşik)": round(recall_score(y_test, pred_t), 3),
        "F1 (eşik)": round(f1_score(y_test, pred_t), 3),
        "Maliyet (eşik)": total_cost(y_test, pred_t),
        "CV Maliyet / Gözlem": round(oof_costs[name], 3),
    })
    fitted[name] = (model, threshold)
    test_probas[name] = proba
    print(f"  {name:<20} CV AUC={search.best_score_:.3f}  Test AUC={auc:.3f}  "
          f"eşik={threshold:.2f}  maliyet={rows[-1]['Maliyet (eşik)']}")

results = pd.DataFrame(rows)
results.to_csv(TABLES / "model_sonuclari.csv", index=False)

# Her şeyi reddeden ya da her şeyi onaylayan "aptal" modellerin maliyeti, kıyas için
n_bad, n_good = int(y_test.sum()), int((y_test == 0).sum())
print(f"\nKıyas: herkesi onaylamanın maliyeti = {COST_FN * n_bad}, herkesi reddetmenin maliyeti = {COST_FP * n_good}")

# ---------------------------------------------------------------
# 3) En iyi modelin seçimi
# ---------------------------------------------------------------
# Seçimi test verisine bakarak değil, eğitimdeki çapraz doğrulama maliyetine göre yapıyoruz
best_name = min(oof_costs, key=oof_costs.get)
best_model, best_thr = fitted[best_name]
print(f"\nEn iyi model (CV maliyetine göre): {best_name}, eşik = {best_thr:.2f}")
joblib.dump(best_model, MODELS / "best_model.joblib")
(MODELS / "best_model.json").write_text(
    json.dumps({"model": best_name, "threshold": float(best_thr)}, ensure_ascii=False, indent=2))

# ---------------------------------------------------------------
# 4) Grafikler
# ---------------------------------------------------------------
# 4a) ROC eğrileri
fig, ax = plt.subplots(figsize=(7, 6))
for name, proba in test_probas.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, lw=2.5 if name == best_name else 1.6, color=MODEL_COLORS[name],
            label=f"{name} (AUC = {roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Rastgele tahmin")
ax.set_xlabel("Yanlış Pozitif Oranı (iyi müşteriyi reddetme)")
ax.set_ylabel("Doğru Pozitif Oranı (kötü müşteriyi yakalama)")
ax.set_title("ROC Eğrileri (Test Verisi)")
ax.legend(loc="lower right", fontsize=9)
save_figure(fig, "model_roc_egrileri.png")

# 4b) Metrik karşılaştırması
plot_df = results.set_index("Model")[["ROC-AUC", "Recall (eşik)", "F1 (eşik)"]]
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(plot_df))
for i, (col, color) in enumerate(zip(plot_df.columns, [NAVY, ORANGE, PURPLE])):
    bars = ax.bar(x + (i - 1) * 0.27, plot_df[col], width=0.27, color=color, label=col)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
ax.set_xticks(x)
ax.set_xticklabels(plot_df.index, rotation=15)
ax.set_ylim(0, 1.1)
ax.set_title("Modellerin Test Performansı (maliyet temelli eşik ile)")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False)
save_figure(fig, "model_metrik_karsilastirma.png")

# 4c) Toplam maliyet karşılaştırması: 0.5 eşiği ve maliyet temelli eşik
fig, ax = plt.subplots(figsize=(10, 4.8))
b1 = ax.bar(x - 0.2, results["Maliyet (0.5)"], width=0.4, color=LILAC, label="Eşik = 0.5")
b2 = ax.bar(x + 0.2, results["Maliyet (eşik)"], width=0.4, color=PURPLE, label="Maliyet temelli eşik")
ax.bar_label(b1, fontsize=9, padding=2)
ax.bar_label(b2, fontsize=9, padding=2)
ax.axhline(COST_FN * n_bad, color=ORANGE, ls="--", lw=1.5, label=f"Herkesi onaylamak ({COST_FN * n_bad})")
ax.set_xticks(x)
ax.set_xticklabels(results["Model"], rotation=15)
ax.set_ylabel("Toplam maliyet (test, 200 başvuru)")
ax.set_title("Toplam Hata Maliyeti (düşük olan daha iyi)")
ax.legend(fontsize=9, loc="upper right")
ax.set_ylim(0, COST_FN * n_bad * 1.35)
save_figure(fig, "model_maliyet_karsilastirma.png")

# 4d) En iyi modelin karmaşıklık matrisi (maliyet temelli eşik ile)
best_pred = (test_probas[best_name] >= best_thr).astype(int)
fig, ax = plt.subplots(figsize=(5.5, 4.8))
ConfusionMatrixDisplay(confusion_matrix(y_test, best_pred), display_labels=["İyi", "Kötü"]).plot(
    ax=ax, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("m", ["white", NAVY]), colorbar=False)
ax.set_xlabel("Tahmin")
ax.set_ylabel("Gerçek")
ax.set_title(f"Karmaşıklık Matrisi\n{best_name}, eşik = {best_thr:.2f}")
save_figure(fig, "model_karmasiklik_matrisi.png")

# 4e) En iyi model için eşiğe göre maliyet eğrisi
_, thresholds, test_costs = best_threshold(y_test.values, test_probas[best_name])
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(thresholds, test_costs, color=NAVY, lw=2)
ax.axvline(0.5, color="#999999", ls="--", lw=1.2, label="Varsayılan eşik (0.5)")
ax.axvline(best_thr, color=ORANGE, lw=2, label=f"Seçilen eşik ({best_thr:.2f})")
ax.set_xlabel("Karar eşiği")
ax.set_ylabel("Toplam maliyet (test)")
ax.set_title(f"Eşiğe Göre Toplam Maliyet ({best_name})")
ax.legend()
save_figure(fig, "model_esik_maliyet.png")

# ---------------------------------------------------------------
# 5) Dengesiz veri yöntemlerinin karşılaştırılması
# ---------------------------------------------------------------
# Lojistik regresyon ve Random Forest için: hiçbir şey yapmamak, class_weight ve SMOTE.
# SMOTE Pipeline içinde olduğu için yalnızca eğitim katlarına uygulanır, test katlarına dokunulmaz.
strategies = {
    "Yok": lambda est: Pipeline([("prep", make_preprocessor()), ("model", est)]),
    "class_weight": lambda est: Pipeline([("prep", make_preprocessor()),
                                          ("model", est.set_params(class_weight="balanced"))]),
    "SMOTE": lambda est: Pipeline([("prep", make_preprocessor()),
                                   ("smote", SMOTE(random_state=RANDOM_STATE)), ("model", est)]),
}
base_models = {
    "Lojistik Regresyon": lambda: LogisticRegression(max_iter=5000, C=fitted["Lojistik Regresyon"][0]
                                                     .named_steps["model"].C),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                    random_state=RANDOM_STATE, n_jobs=-1),
}
imb_rows = []
for model_name, make_model in base_models.items():
    for strategy, build in strategies.items():
        oof = cross_val_predict(build(make_model()), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        pred = (oof >= 0.5).astype(int)
        imb_rows.append({
            "Model": model_name, "Yöntem": strategy,
            "CV ROC-AUC": round(roc_auc_score(y_train, oof), 3),
            "CV Recall (0.5)": round(recall_score(y_train, pred), 3),
            "CV Precision (0.5)": round(precision_score(y_train, pred, zero_division=0), 3),
        })
imb = pd.DataFrame(imb_rows)
imb.to_csv(TABLES / "dengesizlik_karsilastirma.csv", index=False)
print("\nDengesiz veri yöntemleri (eğitim, 5 katlı CV):")
print(imb.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, metric in zip(axes, ["CV ROC-AUC", "CV Recall (0.5)"]):
    pivot = imb.pivot(index="Model", columns="Yöntem", values=metric)[["Yok", "class_weight", "SMOTE"]]
    xs = np.arange(len(pivot))
    for i, (col, color) in enumerate(zip(pivot.columns, [LILAC, NAVY, ORANGE])):
        bars = ax.bar(xs + (i - 1) * 0.27, pivot[col], width=0.27, color=color, label=col)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(pivot.index)
    ax.set_title(metric)
    ax.set_ylim(0, 1.05)
axes[0].legend(title="Yöntem", fontsize=9)
fig.suptitle("Dengesiz Veri Yöntemlerinin Etkisi", fontsize=15, fontweight="bold", color=NAVY)
fig.tight_layout()
save_figure(fig, "model_dengesizlik.png")

print("\nSonuç tablosu:")
print(results[["Model", "ROC-AUC", "Gini", "Recall (eşik)", "F1 (eşik)", "Maliyet (0.5)",
               "Maliyet (eşik)", "Eşik"]].to_string(index=False))
