"""En iyi modelin kararlarının SHAP değerleriyle açıklanması.

Önce src/02_modeling.py çalıştırılmalıdır (kaydedilen en iyi modeli kullanır).
Çalıştırma:  python src/03_explainability.py
Çıktılar:    results/figures/shap_*.png, results/tables/shap_onem.csv
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from common import MODELS, NAVY, ORANGE, PURPLE, RANDOM_STATE, TABLES, save_figure, set_plot_style
from data import CATEGORICAL, NUMERIC, load_data, split_data

set_plot_style()
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

model = joblib.load(MODELS / "best_model.joblib")
meta = json.loads((MODELS / "best_model.json").read_text())
model_name, threshold = meta["model"], meta["threshold"]
print(f"Açıklanan model: {model_name} (eşik = {threshold:.2f})")

# Ön işlemeden geçmiş (One-Hot + ölçeklenmiş) veri üzerinde açıklama yapıyoruz
prep = model.named_steps["prep"]
estimator = model.named_steps["model"]
feature_names = list(prep.get_feature_names_out())
Xt_train = pd.DataFrame(prep.transform(X_train), columns=feature_names)
Xt_test = pd.DataFrame(prep.transform(X_test), columns=feature_names)


def translate_labels(fig):
    """SHAP'ın İngilizce etiketlerini Türkçeye çevir."""
    for ax in fig.axes:
        ticks = [t.get_text() for t in ax.get_yticklabels()]
        if any("other features" in t for t in ticks):
            ax.set_yticks(ax.get_yticks())
            ax.set_yticklabels([t.replace("Sum of ", "Diğer ").replace(" other features", " değişken")
                                .replace("other features", "değişken") for t in ticks])
        if ax.get_ylabel() == "Feature value":
            ax.set_ylabel("Değişken değeri")
            ax.set_yticks(ax.get_yticks())
            ax.set_yticklabels(["Düşük", "Yüksek"])


def predict_bad(a):
    """Modelin "kötü müşteri" olasılığı.

    Model, sütun adı olmayan dizilerle eğitildiği için ona düz dizi veriyoruz.
    """
    return estimator.predict_proba(np.asarray(a))[:, 1]


# Model türünden bağımsız çalışan permütasyon tabanlı SHAP açıklayıcısı.
# Arka plan verisi: eğitimden rastgele seçilen 100 başvuru.
background = shap.sample(Xt_train, 100, random_state=RANDOM_STATE)
explainer = shap.Explainer(predict_bad, shap.maskers.Independent(background), feature_names=feature_names,
                           seed=RANDOM_STATE)
sv = explainer(Xt_test)

# ---------------------------------------------------------------
# One-Hot sütunlarını tekrar orijinal 20 değişkene topla
# ---------------------------------------------------------------
# Örn. "Hesap Durumu_< 0 DM" ve "Hesap Durumu_Hesap yok" -> "Hesap Durumu"
groups = {col: [i for i, f in enumerate(feature_names) if f.startswith(col + "_")] for col in CATEGORICAL}
groups.update({col: [feature_names.index(col)] for col in NUMERIC})
original_features = list(groups)
grouped = np.column_stack([sv.values[:, idx].sum(axis=1) for idx in groups.values()])

importance = pd.Series(np.abs(grouped).mean(axis=0), index=original_features).sort_values(ascending=False)
importance.round(4).to_csv(TABLES / "shap_onem.csv", header=["Ortalama |SHAP|"])
print("\nEn önemli 10 değişken (ortalama |SHAP|):")
print(importance.head(10).round(4).to_string())

# ---------------------------------------------------------------
# 1) Genel önem: değişkenlerin ortalama etkisi
# ---------------------------------------------------------------
top = importance.head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(top.index, top.values, color=PURPLE)
for i, v in enumerate(top.values):
    ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
ax.set_xlabel("Ortalama |SHAP| (kötü olasılığına ortalama etki)")
ax.set_title(f"Değişken Önemleri ({model_name})")
save_figure(fig, "shap_degisken_onemi.png")

# ---------------------------------------------------------------
# 2) Özet (beeswarm) grafiği: One-Hot düzeyinde, etkinin yönünü de gösterir
# ---------------------------------------------------------------
plt.figure()
shap.plots.beeswarm(sv, max_display=12, show=False, plot_size=(9, 6))
fig = plt.gcf()
fig.axes[0].set_title(f"SHAP Özet Grafiği ({model_name})")
fig.axes[0].set_xlabel("SHAP değeri (pozitif = kötü olasılığını artırır)")
translate_labels(fig)
save_figure(fig, "shap_ozet.png")

# ---------------------------------------------------------------
# 3) Tek bir başvurunun açıklaması (waterfall)
# ---------------------------------------------------------------
# Gerçekte kötü olan ve modelin doğru şekilde reddettiği başvurular arasından
# olasılığı ortanca (medyan) olanı seçiyoruz; uç değil, tipik bir örnek olsun
proba = predict_bad(Xt_test)
candidates = np.where((y_test.values == 1) & (proba >= threshold))[0]
candidates = candidates[np.argsort(proba[candidates])]
i = int(candidates[len(candidates) // 2])
row = X_test.iloc[i]
labels = np.array([f"{col}: {row[col]}" for col in original_features])
# En etkili 9 değişkeni ayrı göster, kalanları tek bir "Diğer" çubuğunda topla
order = np.argsort(-np.abs(grouped[i]))
keep, rest = order[:9], order[9:]
values = np.append(grouped[i][keep], grouped[i][rest].sum())
names = list(labels[keep]) + [f"Diğer {len(rest)} değişken"]
single = shap.Explanation(values=values, base_values=sv.base_values[i], feature_names=names)
plt.figure()
shap.plots.waterfall(single, max_display=len(values), show=False)
fig = plt.gcf()
fig.set_size_inches(12, 6)
fig.axes[0].set_title(f"Örnek Başvuru: kötü olasılığı = {proba[i]:.2f} (eşik {threshold:.2f}) → RED")
save_figure(fig, "shap_ornek_basvuru.png")
print(f"\nÖrnek başvuru (test satırı {i}): olasılık = {proba[i]:.3f}, gerçek sınıf = kötü")
