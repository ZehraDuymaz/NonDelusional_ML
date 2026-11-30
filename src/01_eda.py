"""Keşifsel Veri Analizi (EDA).

Çalıştırma:  python src/01_eda.py
Çıktılar:    results/figures/eda_*.png, results/tables/eda_ozet.csv
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import LILAC, NAVY, ORANGE, PURPLE, TABLES, save_figure, set_plot_style
from data import CATEGORICAL, NUMERIC, load_data

set_plot_style()
df = load_data()

# ---------------------------------------------------------------
# 1) Genel bilgiler
# ---------------------------------------------------------------
print("Veri boyutu:", df.shape)
print("Eksik değer sayısı:", int(df.isnull().sum().sum()))
print("Sınıf dağılımı (0 = iyi, 1 = kötü):")
print(df["Hedef"].value_counts().to_string())

# Sayısal değişkenlerin özet istatistikleri, rapora tablo olarak eklenebilir
summary = df[NUMERIC].describe().T.round(2)
summary.to_csv(TABLES / "eda_ozet.csv")

# ---------------------------------------------------------------
# 2) Sınıf dağılımı: verinin dengesiz olduğunu gösterir
# ---------------------------------------------------------------
counts = df["Hedef"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["İyi (0)", "Kötü (1)"], counts.values, color=[NAVY, ORANGE], width=0.55)
for bar, n in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, n + 10, f"{n}  (%{n / len(df) * 100:.0f})",
            ha="center", fontweight="bold")
ax.set_title("Sınıf Dağılımı")
ax.set_ylabel("Başvuru sayısı")
ax.set_ylim(0, counts.max() * 1.15)
save_figure(fig, "eda_sinif_dagilimi.png")

# ---------------------------------------------------------------
# 3) Önemli kategorik değişkenlere göre temerrüt (kötü müşteri) oranı
# ---------------------------------------------------------------
overall_rate = df["Hedef"].mean()
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.ravel(), ["Hesap Durumu", "Kredi Geçmişi", "Birikim", "Kredi Amacı"]):
    rate = df.groupby(col)["Hedef"].agg(["mean", "size"]).sort_values("mean")
    ax.barh(rate.index, rate["mean"] * 100, color=PURPLE, alpha=0.85)
    ax.axvline(overall_rate * 100, color=ORANGE, ls="--", lw=2, label=f"Genel oran (%{overall_rate * 100:.0f})")
    for i, (r, n) in enumerate(zip(rate["mean"], rate["size"])):
        ax.text(r * 100 + 1, i, f"%{r * 100:.0f}  (n={n})", va="center", fontsize=9)
    ax.set_title(col)
    ax.set_xlabel("Kötü müşteri oranı (%)")
    ax.set_xlim(0, 75)
    ax.legend(loc="lower right", fontsize=9)
fig.suptitle("Değişkenlere Göre Temerrüt Oranı", fontsize=16, fontweight="bold", color=NAVY)
fig.tight_layout()
save_figure(fig, "eda_temerrut_oranlari.png")

# ---------------------------------------------------------------
# 4) Sayısal değişkenlerin sınıflara göre dağılımı
# ---------------------------------------------------------------
# Lejantın doğru olması için 0/1 yerine okunabilir sınıf adları kullanıyoruz
plot_df = df.assign(Sınıf=df["Hedef"].map({0: "İyi", 1: "Kötü"}))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col in zip(axes, ["Kredi Süresi (ay)", "Kredi Tutarı", "Yaş"]):
    sns.kdeplot(data=plot_df, x=col, hue="Sınıf", hue_order=["İyi", "Kötü"], fill=True,
                common_norm=False, alpha=0.4, palette={"İyi": NAVY, "Kötü": ORANGE}, ax=ax)
    ax.set_title(col)
    ax.set_ylabel("Yoğunluk")
fig.suptitle("Sayısal Değişkenlerin Dağılımı", fontsize=16, fontweight="bold", color=NAVY)
fig.tight_layout()
save_figure(fig, "eda_sayisal_dagilimlar.png")

# ---------------------------------------------------------------
# 5) Sayısal değişkenler arasındaki korelasyon
# ---------------------------------------------------------------
corr = df[NUMERIC + ["Hedef"]].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap=sns.blend_palette([NAVY, "white", ORANGE], as_cmap=True),
            vmin=-1, vmax=1, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Korelasyon Matrisi")
save_figure(fig, "eda_korelasyon.png")

# Kısa yorum için en dikkat çekici bilgileri ekrana yaz
print("\nHedefle en yüksek korelasyona sahip sayısal değişkenler:")
print(corr["Hedef"].drop("Hedef").sort_values(key=abs, ascending=False).round(3).to_string())
print(f"\nKategorik değişken sayısı: {len(CATEGORICAL)}, sayısal değişken sayısı: {len(NUMERIC)}")
