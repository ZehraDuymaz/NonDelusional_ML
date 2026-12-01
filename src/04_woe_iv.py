"""WoE / IV analizi ve WoE + Lojistik Regresyon (scorecard) modeli.

Çalıştırma:  python src/04_woe_iv.py
Çıktılar:    results/tables/iv_table.csv, woe_table.csv, woe_lr_sonuc.csv
             results/figures/iv_bar.png, woe_*.png
"""

import re

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from common import NAVY, RANDOM_STATE, TABLES, save_figure, set_plot_style
from data import load_data, split_data
from woe import WoETransformer

set_plot_style()
df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

# 1) IV ve WoE tabloları (yalnızca eğitim verisinden)
woe = WoETransformer(n_bins=5).fit(X_train, y_train)
iv = woe.iv_table()
print(iv.round(3).to_string())
iv.to_csv(TABLES / "iv_table.csv", encoding="utf-8-sig")
woe.woe_table_.to_csv(TABLES / "woe_table.csv", index=False, encoding="utf-8-sig")

# 2) IV grafiği
fig, ax = plt.subplots(figsize=(8, 6))
iv["IV"].sort_values().plot.barh(ax=ax, color=NAVY)
for x in (0.02, 0.1, 0.3):
    ax.axvline(x, ls="--", c="gray", lw=1)
ax.set_title("Information Value (IV)")
ax.set_xlabel("IV  (0.02 / 0.1 / 0.3 sınırları: zayıf / orta / güçlü)")
save_figure(fig, "iv_bar.png")

# 3) En güçlü 3 değişken için WoE grafiği
for col in iv.index[:3]:
    t = woe.woe_table_.query("feature == @col")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(t["bin"], t["woe"], color=NAVY)
    ax.axhline(0, color="gray", lw=1)
    ax.set_title(f"WoE: {col}  (IV = {woe.iv_[col]:.3f})")
    ax.set_ylabel("WoE (yüksek = daha güvenli)")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    safe_name = re.sub(r"[^\w]+", "_", col).strip("_")
    save_figure(fig, f"woe_{safe_name}.png")

# 4) WoE + Lojistik Regresyon (scorecard): CV ve test sonucu
pipe = Pipeline([
    ("woe", WoETransformer(n_bins=5)),
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
pipe.fit(X_train, y_train)
test_auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])

print(f"\nWoE+LR  CV AUC: {cv_auc.mean():.3f} ± {cv_auc.std():.3f}")
print(f"WoE+LR  Test AUC: {test_auc:.3f}  (Gini = {2 * test_auc - 1:.3f})")
pd.DataFrame([{
    "Model": "WoE + Lojistik Regresyon",
    "CV ROC-AUC": round(cv_auc.mean(), 3),
    "Test ROC-AUC": round(test_auc, 3),
    "Gini": round(2 * test_auc - 1, 3),
}]).to_csv(TABLES / "woe_lr_sonuc.csv", index=False, encoding="utf-8-sig")
