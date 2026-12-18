<div align="center">

# 🛒 E-Ticaret Oturumlarında Makine Öğrenmesi

**BMM4111 · Makine Öğrenmesi Dönem Projesi**

Satın alma tahmini · Ürün sayfası süresi tahmini · Ziyaretçi segmentasyonu

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7%2B-F7931E?logo=scikitlearn&logoColor=white)
![UCI Dataset](https://img.shields.io/badge/Data-UCI%20%7C%20468-167D9A)
![License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-31A354)

[Sonuçlar](#-deney-sonuclari) · [Proje yapısı](#-proje-yapisi) · [Kurulum](#-kurulum-ve-calistirma) · [Veri kaynağı](#-veri-kaynagi)

</div>

---

## 📌 Projenin amacı

Balıkesir Üniversitesi Bilgisayar Mühendisliği Bölümü BMM4111 dersi kapsamında, aynı e-ticaret veri kümesi üzerinde üç farklı makine öğrenmesi problemi çözülmüştür.

| Görev | Hedef | Seçilen model |
| --- | --- | --- |
| Sınıflandırma | Oturumun satın almayla sonuçlanması | Random Forest (dengeli) |
| Regresyon | Ürün sayfalarında geçirilen toplam süre | Gradient Boosting |
| Kümeleme | Benzer davranış gösteren oturumları gruplama | K-Means (k = 3) |

## 📊 Veri kümesi ve deney tasarımı

| Ham oturum | Temiz oturum | Ortak girdi | Eğitim / test |
| :---: | :---: | :---: | :---: |
| 12.330 | 12.205 | 15 | %80 / %20 |

- 125 özdeş satır çıkarılmıştır. Eksik değer bulunmamıştır.
- 8 sayısal ve 7 kategorik özellik kullanılmıştır. İki hedef sütunu ortak girdilerden çıkarılmıştır.
- `PageValues` alanı, tahmin anındaki kaynağı doğrulanamadığı için varsayılan model girdilerinden çıkarılmıştır.
- Sınıflandırma ve regresyon aynı satır bölmesini kullanır. Model seçimi eğitim bölümündeki 5 katlı çapraz doğrulamayla yapılır.
- Standartlaştırma ve kategorik kodlama gözetimli modellerin `Pipeline` yapısı içinde öğrenilir. Kümeleme, sekiz sayısal özellik üzerinden tüm temiz oturumlarda gerçekleştirilir.
- Rastgelelik tohumu **42** olarak sabitlenmiştir.

<a id="-deney-sonuclari"></a>

## 📈 Deney sonuçları

### 01 — Sınıflandırma

| Model | CV F1 | Eğitim F1 | Test F1 |
| --- | ---: | ---: | ---: |
| Baseline (çoğunluk sınıfı) | 0,0000 | 0,0000 | 0,0000 |
| Logistic Regression | 0,0542 | 0,0608 | 0,0739 |
| Random Forest | 0,0353 | 0,2500 | 0,0256 |
| ANN-2 | 0,1046 | 0,0895 | 0,0863 |
| **Random Forest (ayarlı)** | **0,4019** | 0,5928 | **0,3972** |

Seçilen Random Forest, dengeli sınıf ağırlığı ve 0,50 karar eşiğiyle 382 satın alma oturumunun 251'ini tespit etmiştir. Test precision **0,2846**, recall **0,6571** ve accuracy **0,6878** değerindedir. 631 yanlış pozitif, daha yüksek recall elde etmenin maliyetini göstermektedir.

<div align="center">
<img src="docs/figures/classification_confusion_matrix.png" alt="Random Forest test karmaşıklık matrisi" width="510">
<br><em>Şekil 1. Random Forest test karmaşıklık matrisi</em>
</div>

### 02 — Regresyon

| Model | CV RMSE (sn) | Test MAE (sn) | Test RMSE (sn) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Baseline (ortalama) | 1.911,99 | 1.125,21 | 1.892,21 | ≈0,0000 |
| Ridge Regression | 951,00 | 493,78 | 858,01 | 0,7944 |
| Random Forest | 948,02 | 496,35 | 864,07 | 0,7915 |
| **Gradient Boosting** | **919,30** | 482,49 | 897,98 | 0,7748 |

Gradient Boosting en düşük **CV RMSE** değerine göre seçilmiştir. Test RMSE'si başlangıç modeline göre yaklaşık %53 daha düşüktür. Hedef sıfır değer alabildiğinden MAPE raporlanmamıştır.

<div align="center">
<img src="docs/figures/regression_actual_vs_pred.png" alt="Gradient Boosting gerçek ve tahmin edilen süreler" width="590">
<br><em>Şekil 2. Test kümesinde gerçek ve tahmin edilen ürün sayfası süreleri</em>
</div>

### 03 — Kümeleme

K-Means için k=2–8 aralığı değerlendirilmiştir. En yüksek örneklem silhouette skoru **0,4945** ile k=3 seçilmiştir. PCA, kümelerin iki boyutlu görünümünü sunmaktadır.

<div align="center">
<img src="docs/figures/clustering_pca_2d.png" alt="Üç kümenin PCA görünümü" width="590">
<br><em>Şekil 3. K-Means kümelerinin PCA ile görselleştirilmesi</em>
</div>

<details>
<summary><strong>Ek deney — PageValues ve ANN-3 karşılaştırması</strong></summary>

<br>

Varsayılan ayarlarda PageValues kaldırılınca en yüksek CV F1 0,6188'den 0,1046'ya düşmüştür. Bu, özelliğe duyarlılığı gösterir. Özelliğin oturumun kendi satın alma bilgisinden türetildiği kanıtlanmış değildir.

| ANN-3 koşulu | CV F1 | Test F1 |
| --- | ---: | ---: |
| PageValues dahil, ayarsız | 0,6188 | 0,6408 |
| PageValues hariç, dengeli örnek ağırlığı ve 0,55 eşik | 0,3994 | 0,4072 |

Girdiler ve karar ayarları birlikte değiştiği için bu iki sonuç yalnızca özellik çıkarımının etkisini ölçmez. Ana model, PageValues bulunmayan deneyde daha yüksek CV F1 veren Random Forest olarak kalmıştır.

</details>

<a id="-proje-yapisi"></a>

## 📂 Proje yapısı

```text
bmm4111-makine-ogrenmesi/
├── data/
│   └── online_shoppers_intention.csv
├── docs/
│   └── figures/                  # README'deki sonuç görselleri
├── src/
│   ├── preprocessing.py         # Ortak veri hazırlama ve bölme
│   ├── 01_eda.py                # Keşifsel veri analizi
│   ├── 02_classification.py      # Sınıflandırma ve eşik seçimi
│   ├── 03_regression.py          # Regresyon karşılaştırması
│   ├── 04_clustering.py          # K-Means ve PCA
│   └── 05_ann3_comparison.py      # Ek ANN-3 deneyi
├── requirements.txt
├── .gitignore
└── README.md
```

<a id="-kurulum-ve-calistirma"></a>

## 🚀 Kurulum ve çalıştırma

Python 3.12 önerilir. Depoyu klonladıktan sonra proje kökünde bağımlılıkları kurun.

```powershell
git clone https://github.com/EfeUls/bmm4111-makine-ogrenmesi.git
cd bmm4111-makine-ogrenmesi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Analizleri çalıştırma

```powershell
$env:ML_INCLUDE_PAGE_VALUES = '0'
python src/01_eda.py
python src/02_classification.py
python src/03_regression.py
python src/04_clustering.py
python src/05_ann3_comparison.py
```

CSV tabloları ve grafikler `outputs/` altında oluşur. Sınıflandırma ağırlık ve eşik denemeleri `classification_threshold_cv.csv` dosyasına yazılır. Depodaki sonuç görselleri, raporda kullanılan deneylerden alınmıştır.

### PageValues dahil karşılaştırmayı yeniden üretme

```powershell
$env:ML_INCLUDE_PAGE_VALUES = '1'
python src/01_eda.py
python src/02_classification.py
python src/03_regression.py
python src/04_clustering.py
$env:ML_INCLUDE_PAGE_VALUES = '0'
```

Karşılaştırma çıktıları `outputs/with_pagevalues/` altında saklanır. Ayarlı Random Forest ve ANN-3 deneyleri varsayılan, PageValues içermeyen akışta gerçekleştirilir.

<a id="-veri-kaynagi"></a>

## 📚 Veri kaynağı

Sakar, C. ve Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.

- [UCI veri kaydı ve DOI](https://doi.org/10.24432/C5F88Q)
- Veri kümesi lisansı [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

---

<div align="center">

**Balıkesir Üniversitesi · Bilgisayar Mühendisliği · BMM4111**

2026 Güz Dönemi · Makine Öğrenmesi

</div>
