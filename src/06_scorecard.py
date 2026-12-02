"""WoE + Lojistik Regresyon katsayılarından kredi skor kartı (scorecard) üretir.

Çalıştırma:  python src/06_scorecard.py
Çıktılar:    results/tables/scorecard_puanlar.csv, scorecard_ozet.csv
             results/figures/scorecard_skor_dagilimi.png, scorecard_puan_araligi.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from common import NAVY, ORANGE, TABLES, save_figure, set_plot_style
from data import load_data, split_data
from woe import WoETransformer

set_plot_style()
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

# Skor ayarı: 30'a 1 iyi/kötü oranı = 600 puan, oran ikiye katlanınca +20 puan
BASE_SCORE, BASE_ODDS, PDO = 600, 30, 20
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)

# WoE dönüşümü + Lojistik Regresyon (class_weight yok: oranlar gerçek kalsın)
woe = WoETransformer(n_bins=5).fit(X_train, y_train)
lr = LogisticRegression(max_iter=1000).fit(woe.transform(X_train), y_train)
coefs = dict(zip(woe.columns_, lr.coef_[0]))
n = len(woe.columns_)

# Her grubun puanı: log(iyi/kötü) = -(b0 + toplam(b_i * WoE_i))
rows = []
for col in woe.columns_:
    for grup, w in woe.maps_[col].items():
        puan = -(coefs[col] * w + lr.intercept_[0] / n) * factor + offset / n
        rows.append({"Değişken": col, "Grup": grup, "WoE": round(w, 3), "Puan": round(puan, 1)})
card = pd.DataFrame(rows)
card.to_csv(TABLES / "scorecard_puanlar.csv", index=False, encoding="utf-8-sig")


def score(X):
    """Başvuru puanı = ofset + faktör x log(iyi/kötü oranı)."""
    z = lr.decision_function(woe.transform(X))  # log(kötü/iyi)
    return offset - factor * z


s_train, s_test = score(X_train), score(X_test)
auc = roc_auc_score(y_test, -s_test)  # düşük puan = yüksek risk
fpr, tpr, _ = roc_curve(y_test, -s_test)
ks = (tpr - fpr).max()

print("Katsayılar (negatif olması beklenir: yüksek WoE = daha güvenli):")
print(pd.Series(coefs).round(3).sort_values().to_string())
print(f"\nTest ROC-AUC: {auc:.3f}  Gini: {2 * auc - 1:.3f}  KS: {ks:.3f}")
print(f"Test skor aralığı: {s_test.min():.0f} - {s_test.max():.0f}  (ortalama {s_test.mean():.0f})")
print(f"İyi müşteri ort. puan: {s_test[y_test == 0].mean():.0f}, kötü müşteri ort. puan: {s_test[y_test == 1].mean():.0f}")
pd.DataFrame([{"Test ROC-AUC": round(auc, 3), "Gini": round(2 * auc - 1, 3), "KS": round(ks, 3),
               "Min puan": round(s_test.min()), "Max puan": round(s_test.max()),
               "İyi ort.": round(s_test[y_test == 0].mean()),
               "Kötü ort.": round(s_test[y_test == 1].mean())}]
             ).to_csv(TABLES / "scorecard_ozet.csv", index=False, encoding="utf-8-sig")

# Grafik 1: iyi ve kötü müşterilerin puan dağılımı
fig, ax = plt.subplots(figsize=(8, 4.5))
bins = np.linspace(min(s_test.min(), s_train.min()), max(s_test.max(), s_train.max()), 25)
ax.hist(s_test[y_test == 0], bins=bins, alpha=0.65, color=NAVY, label="İyi müşteri")
ax.hist(s_test[y_test == 1], bins=bins, alpha=0.65, color=ORANGE, label="Kötü müşteri")
ax.set_xlabel("Kredi puanı (yüksek = daha güvenli)")
ax.set_ylabel("Başvuru sayısı (test)")
ax.set_title("Skor Kartı: Puan Dağılımı")
ax.legend()
save_figure(fig, "scorecard_skor_dagilimi.png")

# Grafik 2: her değişkenin puan aralığı (en yüksek - en düşük grup puanı)
span = card.groupby("Değişken")["Puan"].agg(lambda p: p.max() - p.min()).sort_values()
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(span.index, span.values, color=NAVY)
ax.set_xlabel("Puan aralığı (en iyi grup - en kötü grup)")
ax.set_title("Hangi Değişken Puanı Ne Kadar Değiştiriyor?")
save_figure(fig, "scorecard_puan_araligi.png")

print("\nEn çok puan oynatan 5 değişken:")
print(span.sort_values(ascending=False).head(5).round(1).to_string())
print("\nÖrnek: Hesap Durumu puanları")
print(card[card["Değişken"] == "Hesap Durumu"].sort_values("Puan").to_string(index=False))
