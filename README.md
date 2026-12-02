# NonDelusional_ML

# 💳 Makine Öğrenmesi Algoritmalarıyla Kredi Risk Modellemesi

> *"Bir krediyi onaylamak bir güven meselesidir. Biz de bu güveni verinin diliyle ölçmeye çalışıyoruz."*

Bu proje, bir kredi başvurusunun **iyi** ya da **riskli** olup olmadığını makine öğrenmesi yöntemleriyle tahmin etmeyi amaçlıyor. Klasik **German Credit** veri seti üzerinde farklı algoritmaları adil koşullarda karşılaştırıyor, en iyi modeli seçiyor ve bu modelin *neden* öyle karar verdiğini açıklamaya çalışıyoruz.

Bu çalışma bir Makine Öğrenmesi dersi kapsamında hazırlandı. Ama hedefimiz yalnızca bir ödev teslim etmek değil, gerçek bir bankanın karşılaşacağı soruları ciddiye alan bir model kurmak.


**🔗 Canlı demo:** _(Streamlit linkini buraya yapıştır)_

---

## 📌 İçindekiler

- [Projenin Amacı](#-projenin-amacı)
- [Veri Seti](#-veri-seti)
- [Yöntem](#-yöntem)
- [Proje Yapısı](#-proje-yapısı)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Değerlendirme Yaklaşımı](#-değerlendirme-yaklaşımı)
- [Sonuçlar](#-sonuçlar)
- [Kısıtlar ve Etik](#-kısıtlar-ve-etik)
- [Yol Haritası](#-yol-haritası)
- [Kaynakça](#-kaynakça)

---

## 🎯 Projenin Amacı

Bankalar her gün yüzlerce kredi başvurusunu değerlendiriyor. Riskli bir müşteriye kredi vermek doğrudan para kaybı demek. Güvenilir bir müşteriyi reddetmek ise hem kaçırılmış bir fırsat hem de o kişi için haksızlık.

Bu projede şu sorulara cevap arıyoruz:

1. Başvuru sahibinin bilgilerinden **temerrüt riskini** ne kadar iyi tahmin edebiliriz?
2. Hangi makine öğrenmesi algoritması bu problemde daha başarılı?
3. Riski en çok **hangi faktörler** belirliyor?
4. Hataların maliyeti eşit değilken **en doğru karar eşiği** nedir?

---

## 📂 Veri Seti

**Statlog (German Credit Data)**: Prof. Dr. Hans Hofmann, Hamburg Üniversitesi. [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) üzerinden erişilebilir.

| Özellik | Değer |
|---|---|
| Gözlem sayısı | 1.000 başvuru |
| Değişken sayısı | 20 (7 sayısal, 13 kategorik) |
| Hedef değişken | `1 = İyi`, `2 = Kötü` (projede `0 / 1` olarak yeniden kodlanır) |
| Sınıf dağılımı | %70 iyi, %30 kötü |
| Eksik değer | Yok |

**Örnek değişkenler:** mevcut hesap durumu, kredi süresi (ay), kredi geçmişi, kredinin amacı, kredi tutarı, birikim durumu, istihdam süresi, yaş, konut durumu, meslek...

### ⚖️ Maliyet Matrisi

Bu veri setini özel kılan şey, beraberinde bir **maliyet matrisiyle** gelmesi:

| | Tahmin: İyi | Tahmin: Kötü |
|---|---|---|
| **Gerçek: İyi** | 0 | 1 |
| **Gerçek: Kötü** | **5** | 0 |

Yani kötü bir müşteriyi "iyi" diye sınıflandırmak, iyi bir müşteriyi reddetmekten **5 kat daha maliyetli**. Bu yüzden modelleri sadece doğrulukla değil, bu maliyete göre de değerlendiriyoruz.

---

## 🧠 Yöntem

```
Ham Veri → EDA → Ön İşleme → Özellik Mühendisliği → Modelleme → Değerlendirme → Açıklanabilirlik
```

**1. Keşifsel Veri Analizi:** Dağılımlar, değişkenlere göre temerrüt oranları ve korelasyonlar.

**2. Ön İşleme:** Kategorik değişkenlerin kodlanması (One-Hot / WoE), sayısal değişkenlerin ölçeklenmesi. Bütün adımlar veri sızıntısını önlemek için `scikit-learn Pipeline` içinde yapılır.

**3. Özellik Mühendisliği:** Weight of Evidence (WoE) ve Information Value (IV) analizi. Ayrıca *aylık taksit yükü* gibi türetilmiş değişkenler.

**4. Sınıf Dengesizliği:** `class_weight`, SMOTE ve undersampling yaklaşımlarının karşılaştırılması.

**5. Modeller:**

| Model | Neden? |
|---|---|
| Lojistik Regresyon | Temel model, yorumlanabilir, sektör standardı |
| Karar Ağacı | Görselleştirilebilir karar kuralları |
| Random Forest | Güçlü ve kararlı bir topluluk modeli |
| KNN | En benzer başvurulara bakarak karar verir |
| Naive Bayes | Olasılık temelli, hızlı bir model |
| SVM | Farklı kernel seçenekleriyle sınıflama |

**6. Optimizasyon:** 5 katlı Stratified K-Fold çapraz doğrulama ile hiperparametre araması.

**7. Açıklanabilirlik:** SHAP değerleriyle hem genel hem de tek bir başvuru düzeyinde karar açıklaması.

---

## 🗂️ Proje Yapısı

```
cred/
├── app/
│   └── app.py                # Streamlit ile etkileşimli kredi risk uygulaması
├── data/
│   └── raw/                  # Orijinal German Credit verisi (UCI)
├── src/
│   ├── common.py             # Ortak yollar, sabitler, grafik ayarları
│   ├── data.py               # Veri yükleme, Türkçe etiketler, ön işleme
│   ├── woe.py                # WoE dönüştürücüsü (sklearn Pipeline ile uyumlu)
│   ├── 01_eda.py             # Keşifsel veri analizi
│   ├── 02_modeling.py        # 6 modelin eğitimi, karşılaştırma, eşik seçimi
│   ├── 03_explainability.py  # SHAP ile açıklanabilirlik
│   ├── 04_woe_iv.py          # WoE / IV analizi ve WoE + LR (scorecard) modeli
│   ├── 06_scorecard.py       # WoE + LR katsayılarından kredi skor kartı
│   ├── 07_maliyet_duyarlilik.py  # Maliyet oranı duyarlılık analizi
│   └── 08_kalibrasyon.py     # Kalibrasyon eğrisi ve Brier skoru
├── results/
│   ├── figures/              # Tüm grafikler
│   └── tables/               # Sonuç tabloları (CSV)
├── docs/                     # Rapor, sunum ve linkler
├── requirements.txt
└── README.md
```

---

## ⚙️ Kurulum

```bash
# Depoyu klonla
git clone https://github.com/ZehraDuymaz/NonDelusional_ML.git
cd NonDelusional_ML

# Sanal ortam oluştur ve etkinleştir
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

**Gereksinimler:** Python 3.10+

---

## 🚀 Kullanım

Betikleri sırayla çalıştırman yeterli. Tüm çıktılar `results/` klasörüne yazılır:

```bash
python src/01_eda.py                  # veriyi tanı
python src/02_modeling.py             # modelleri eğit ve karşılaştır (~30 sn)
python src/03_explainability.py       # kararların arkasındaki nedenleri incele
python src/04_woe_iv.py               # WoE / IV analizi
python src/06_scorecard.py            # kredi skor kartı
python src/07_maliyet_duyarlilik.py   # maliyet oranı duyarlılık analizi
python src/08_kalibrasyon.py          # kalibrasyon eğrisi

streamlit run app/app.py              # etkileşimli uygulamayı başlat
```

Sonuçların tekrar üretilebilir olması için tüm rastgele işlemlerde `random_state=42` kullanılıyor.

---

## 📏 Değerlendirme Yaklaşımı

Veri dengesiz olduğu için **doğruluk (accuracy) tek başına yanıltıcı**. Her şeye "iyi" diyen bir model bile %70 doğruluk alır. Bu yüzden şu metrikleri kullanıyoruz:

- **ROC-AUC** ve **Gini katsayısı** (`Gini = 2 × AUC − 1`)
- **Precision / Recall / F1**. Özellikle kötü sınıf için **Recall** önemli.
- **Toplam maliyet**: yukarıdaki maliyet matrisine göre hesaplanır
- **Optimum karar eşiği**: varsayılan 0.5 yerine toplam maliyeti en aza indiren eşik

---

## 📈 Sonuçlar

Test verisi (200 başvuru), maliyet temelli eşik ile:

| Model | ROC-AUC | Gini | Recall (Kötü) | Toplam Maliyet |
|---|---|---|---|---|
| Lojistik Regresyon | **0.809** | **0.619** | 0.883 | **105** |
| KNN | 0.755 | 0.509 | 0.800 | 125 |
| Naive Bayes | 0.786 | 0.571 | 0.900 | 109 |
| Karar Ağacı | 0.669 | 0.338 | 0.833 | 142 |
| Random Forest | 0.786 | 0.572 | 0.850 | 107 |
| SVM | 0.803 | 0.606 | **0.917** | 110 |

Kıyas için: herkesi onaylamanın maliyeti 300, herkesi reddetmenin maliyeti 140.

- Eşik ve en iyi model test verisine bakılmadan, eğitimdeki 5 katlı çapraz doğrulamayla seçildi. Bu kurala göre en iyi model **Naive Bayes** (eşik 0.05).
- En iyi dört model birbirine çok yakın (maliyet 105–110).
- SHAP'a göre en etkili değişkenler: **hesap durumu**, **kredi tutarı** ve **birikim**.

---

### WoE / IV Analizi

Eğitim verisinde (800 başvuru) her değişkenin Information Value (IV) değeri:

| Değişken | IV | Yorum |
|---|---|---|
| Hesap Durumu | 0.612 | Çok güçlü |
| Kredi Geçmişi | 0.264 | Orta |
| Birikim | 0.215 | Orta |
| Kredi Süresi (ay) | 0.215 | Orta |
| Kredi Amacı | 0.152 | Orta |
| Mülk | 0.146 | Orta |
| İstihdam Süresi | 0.125 | Orta |
| Diğer Taksitler, Konut, Kredi Tutarı | 0.066–0.091 | Zayıf |
| Medeni Durum ve Cinsiyet, Yabancı İşçi, Yaş | 0.043–0.058 | Zayıf |
| Taksit Oranı, Diğer Borçlular | 0.025–0.031 | Zayıf |
| Meslek, Mevcut Kredi Sayısı, Telefon, İkamet Süresi, Bakmakla Yükümlü | ≤ 0.012 | İşe yaramaz |

- **WoE + Lojistik Regresyon (scorecard):** CV AUC 0.775 ± 0.050, Test AUC 0.807 (Gini 0.614). Sonuç, standart Lojistik Regresyon ile (AUC 0.809) neredeyse aynı, ama WoE sayesinde her grubun riske katkısı doğrudan okunabiliyor.
- Hesap Durumu'nun yüksek IV değeri veri sızıntısı değil, bu veri setinde gerçekten çok güçlü bir değişken: kötü müşteri oranı "Hesap yok" grubunda %12, "< 0 DM" grubunda %48.
- IV sıralaması SHAP sonucuyla da uyumlu: hesap durumu ve birikim iki yöntemde de öne çıkıyor.

![IV grafiği](results/figures/iv_bar.png)

### Skor Kartı (Scorecard)

WoE + Lojistik Regresyon katsayıları kredi puanına çevrildi (30'a 1 iyi/kötü oranı = 600 puan, oran ikiye katlanınca +20 puan).

- Test ROC-AUC 0.805, Gini 0.610, KS 0.564.
- Test puanları 447–636 arasında. İyi müşterilerin ortalaması 547, kötü müşterilerinki 506.
- En çok puan oynatan değişkenler: Hesap Durumu (42 puan), Kredi Geçmişi (40), Kredi Amacı (37).
- Örnek, Hesap Durumu: "< 0 DM" 9.4 puan, "0-200 DM" 17.2, ">= 200 DM" 30.9, "Hesap yok" 51.6.
- Düşük IV'li üç değişkenin (Mevcut Kredi Sayısı, Meslek, İkamet Süresi) katsayısı beklenmeyen işaret taşıyor. Gerçek bir skor kartında bunlar çıkarılırdı.

![Skor dağılımı](results/figures/scorecard_skor_dagilimi.png)

### Maliyet Duyarlılık Analizi

Kötüyü iyi sanmanın maliyeti 1, 2, 5, 10 ve 20 yapıldığında karar eşiği nasıl değişiyor? (Modeller sabit ayarlarla, hiperparametre araması olmadan çalıştırıldı.)

- Maliyet arttıkça maliyeti en aza indiren eşik düşüyor. Lojistik Regresyon için 0.80'den 0.08'e iniyor.
- Maliyet oranı 20'ye çıktığında hiçbir model "herkesi reddet" kuralının maliyetinin (140) altına inemiyor.
- En iyi model oran 5'te Lojistik Regresyon, diğer oranlarda Random Forest. Aradaki farklar küçük.

![Maliyet duyarlılığı](results/figures/maliyet_duyarlilik.png)

### Kalibrasyon

Modelin söylediği olasılık gerçek temerrüt oranıyla ne kadar uyuşuyor? (Eğitim verisi, 5 katlı çapraz doğrulama, gerçek kötü oranı %30.)

- Class_weight kullanmayan Lojistik Regresyon köşegene yakın (Brier 0.174).
- `balanced` Lojistik Regresyon riski olduğundan yüksek gösteriyor: ortalama tahmin %43 (Brier 0.196).
- Naive Bayes en kötü kalibre model (Brier 0.320). SVM (kalibre) ve Random Forest en düşük Brier skorlarını aldı (0.164 ve 0.166).
- Bu yüzden uygulamadaki değer "risk skoru" olarak, sıralama göstergesi biçiminde yorumlanmalı.

![Kalibrasyon](results/figures/kalibrasyon.png)


## 🤝 Kısıtlar ve Etik

Bu modeli kurarken teknik başarının yanında sorumluluğu da göz önünde tutmaya çalışıyoruz:

- **Veri sınırlı ve eski:** 1.000 gözlem ve 1990'ların Almanya'sı. Sonuçlar bugünün koşullarına doğrudan genellenemez.
- **Adalet (fairness):** Veride yaş, cinsiyet/medeni durum ve yabancı işçi olma gibi hassas değişkenler var. Modelin bu gruplara karşı sistematik bir önyargı üretip üretmediğini ayrıca inceliyoruz.
- **Açıklanabilirlik:** Bir kişinin kredisi reddediliyorsa bunun *nedenini* söyleyebilmeliyiz. SHAP analizinin bu kadar önemli olmasının sebebi bu.

---

## 🗺️ Yol Haritası

- [x] Ortam kurulumu ve veri setinin indirilmesi
- [x] Keşifsel veri analizi
- [x] Ön işleme pipeline'ı
- [x] WoE / IV analizi
- [x] Altı modelin eğitimi (LR, KNN, Naive Bayes, Karar Ağacı, RF, SVM)
- [x] Dengesizlik yöntemlerinin karşılaştırılması
- [x] Hiperparametre optimizasyonu ve eşik ayarı
- [x] SHAP ile açıklanabilirlik
- [x] Streamlit uygulaması
- [x] Skor kartı (kredi puanı)
- [x] Maliyet duyarlılık analizi
- [x] Kalibrasyon eğrisi
- [ ] Adalet analizi
- [x] Rapor ve sunum

---

## 📚 Kaynakça

- Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- Siddiqi, N. (2017). *Intelligent Credit Scoring: Building and Implementing Better Credit Risk Scorecards* (2nd ed.). Wiley.

---

<p align="center">
  <i>Hazırlayan: NonDelusional_ML - Makine Öğrenmesi</i><br>
</p>
