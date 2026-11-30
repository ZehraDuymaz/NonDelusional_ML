"""Tüm betiklerin ortak kullandığı yollar, sabitler ve grafik ayarları."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekran olmadan da grafik kaydedebilmek için
import matplotlib.pyplot as plt

# Klasör yolları (proje kök dizinine göre)
ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "raw" / "german.data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
MODELS = RESULTS / "models"
for folder in (FIGURES, TABLES, MODELS):
    folder.mkdir(parents=True, exist_ok=True)

# Sonuçların tekrar üretilebilmesi için sabit rastgelelik tohumu
RANDOM_STATE = 42

# Veri setiyle gelen maliyet matrisi:
# kötü müşteriyi "iyi" sanmak (FN) 5 birim, iyi müşteriyi reddetmek (FP) 1 birim
COST_FN = 5
COST_FP = 1

# Sunum şablonunun renkleri, grafikler slaytlarla uyumlu olsun diye
NAVY = "#0c0a9e"
PURPLE = "#8208d5"
ORANGE = "#eb9109"
LILAC = "#bfbef7"
DARK = "#1d1d1d"
BACKGROUND = "#f5f8ff"
MODEL_COLORS = {
    "Lojistik Regresyon": NAVY,
    "KNN": "#4a90d9",
    "Naive Bayes": "#9a9a9a",
    "Karar Ağacı": ORANGE,
    "Random Forest": PURPLE,
    "SVM": "#2ca58d",
}


def set_plot_style():
    """Bütün grafiklerde aynı görünümü kullan."""
    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "savefig.facecolor": BACKGROUND,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": DARK,
        "axes.titlecolor": NAVY,
        "axes.titleweight": "bold",
        "axes.titlesize": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "font.size": 11,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save_figure(fig, name):
    """Grafiği results/figures klasörüne kaydet ve kapat."""
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  kaydedildi: {path.relative_to(ROOT)}")
