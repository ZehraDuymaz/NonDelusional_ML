"""German Credit verisinin yüklenmesi ve ön işleme adımlarının tanımı.

Ham veride kategorik değişkenler "A11", "A34" gibi kodlarla tutuluyor.
Grafiklerin ve SHAP çıktılarının okunabilir olması için hem sütun adlarını
hem de kategori kodlarını Türkçe etiketlere çeviriyoruz (german.doc dosyasına göre).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import DATA_FILE, RANDOM_STATE

# Ham dosyadaki 20 değişkenin sırasıyla Türkçe adları + hedef değişken
COLUMNS = [
    "Hesap Durumu", "Kredi Süresi (ay)", "Kredi Geçmişi", "Kredi Amacı", "Kredi Tutarı",
    "Birikim", "İstihdam Süresi", "Taksit Oranı (%)", "Medeni Durum ve Cinsiyet", "Diğer Borçlular",
    "İkamet Süresi", "Mülk", "Yaş", "Diğer Taksitler", "Konut",
    "Mevcut Kredi Sayısı", "Meslek", "Bakmakla Yükümlü", "Telefon", "Yabancı İşçi",
    "Hedef",
]

NUMERIC = [
    "Kredi Süresi (ay)", "Kredi Tutarı", "Taksit Oranı (%)", "İkamet Süresi",
    "Yaş", "Mevcut Kredi Sayısı", "Bakmakla Yükümlü",
]
CATEGORICAL = [c for c in COLUMNS[:-1] if c not in NUMERIC]

# Kategori kodlarının Türkçe karşılıkları (DM = Alman markı)
CATEGORY_LABELS = {
    "A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "Hesap yok",
    "A30": "Hiç kredi yok / hepsi ödendi", "A31": "Bu bankadakiler ödendi",
    "A32": "Düzenli ödüyor", "A33": "Geçmişte gecikme", "A34": "Kritik hesap",
    "A40": "Yeni araba", "A41": "İkinci el araba", "A42": "Mobilya", "A43": "Radyo/TV",
    "A44": "Ev aletleri", "A45": "Tamir", "A46": "Eğitim", "A47": "Tatil",
    "A48": "Yeniden eğitim", "A49": "İş", "A410": "Diğer",
    "A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM", "A64": ">= 1000 DM",
    "A65": "Bilinmiyor / yok",
    "A71": "İşsiz", "A72": "< 1 yıl", "A73": "1-4 yıl", "A74": "4-7 yıl", "A75": ">= 7 yıl",
    "A91": "Erkek, boşanmış", "A92": "Kadın", "A93": "Erkek, bekar",
    "A94": "Erkek, evli/dul", "A95": "Kadın, bekar",
    "A101": "Yok", "A102": "Ortak başvuran", "A103": "Kefil",
    "A121": "Gayrimenkul", "A122": "Birikim/hayat sigortası", "A123": "Araba/diğer",
    "A124": "Bilinmiyor / yok",
    "A141": "Banka", "A142": "Mağaza", "A143": "Yok",
    "A151": "Kira", "A152": "Ev sahibi", "A153": "Ücretsiz",
    "A171": "Vasıfsız (yerleşik değil)", "A172": "Vasıfsız", "A173": "Vasıflı",
    "A174": "Yönetici / serbest",
    "A191": "Yok", "A192": "Var",
    "A201": "Evet", "A202": "Hayır",
}


def load_data():
    """Ham veriyi okuyup Türkçe etiketli bir DataFrame döndür.

    Hedef değişken orijinalde 1 = iyi, 2 = kötü. Biz "kötü" sınıfı pozitif sınıf
    olarak alıyoruz: 0 = iyi, 1 = kötü (temerrüt).
    """
    df = pd.read_csv(DATA_FILE, sep=" ", header=None, names=COLUMNS)
    for col in CATEGORICAL:
        df[col] = df[col].map(CATEGORY_LABELS)
    df["Hedef"] = (df["Hedef"] == 2).astype(int)
    return df


def split_data(df):
    """Veriyi %80 eğitim, %20 test olarak ayır.

    stratify=y ile iki parçada da iyi/kötü oranı (%70/%30) korunur.
    """
    X = df.drop(columns="Hedef")
    y = df["Hedef"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


def make_preprocessor():
    """Kategorik sütunlara One-Hot Encoding, sayısal sütunlara standartlaştırma uygula.

    Bu nesne her modelin Pipeline'ının ilk adımı olur. Böylece dönüşümler
    yalnızca eğitim verisine fit edilir ve veri sızıntısı olmaz.
    """
    return ColumnTransformer([
        ("kategorik", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("sayisal", StandardScaler(), NUMERIC),
    ], verbose_feature_names_out=False)
