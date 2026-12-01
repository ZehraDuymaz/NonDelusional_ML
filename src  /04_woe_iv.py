from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

from common import *            # TABLES / FIGURES yollarını buradan alıyorsan
from data import load_data      # <- kendi fonksiyon adınla değiştir
from woe import WoETransformer

RS = 42
X, y = load_data()              # y: 1 = kötü
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RS
)

# 1) IV tablosu (sadece train)
woe = WoETransformer(n_bins=5).fit(X_tr, y_tr)
iv = woe.iv_table()
print(iv)
iv.to_csv("results/tables/iv_table.csv", encoding="utf-8-sig")
woe.woe_table_.to_csv("results/tables/woe_table.csv", index=False, encoding="utf-8-sig")

# 2) IV grafiği
fig, ax = plt.subplots(figsize=(8, 6))
iv["IV"].sort_values().plot.barh(ax=ax)
ax.axvline(0.02, ls="--", c="gray"); ax.axvline(0.1, ls="--", c="gray"); ax.axvline(0.3, ls="--", c="gray")
ax.set_title("Information Value (IV)")
fig.tight_layout(); fig.savefig("results/figures/iv_bar.png", dpi=150)

# 3) En güçlü 3 değişken için WoE grafiği
for col in iv.index[:3]:
    t = woe.woe_table_.query("feature == @col")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(t["bin"], t["woe"])
    ax.set_title(f"WoE - {col}  (IV={woe.iv_[col]:.3f})")
    plt.xticks(rotation=45, ha="right"); fig.tight_layout()
    fig.savefig(f"results/figures/woe_{col}.png", dpi=150)

# 4) WoE + Lojistik Regresyon = scorecard modeli (çapraz doğrulama)
pipe = Pipeline([
    ("woe", WoETransformer(n_bins=5)),
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
print(f"WoE+LR CV AUC: {auc.mean():.3f} ± {auc.std():.3f}")
