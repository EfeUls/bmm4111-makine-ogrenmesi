# BMM4111 Makine Öğrenmesi Dönem Projesi

Bu proje, çevrim içi alışveriş oturumlarında satın alma sınıflandırması, ürün sayfası süresi regresyonu ve davranış kümelemesi yapar.

## Veri

Kaynak [UCI Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q). Girdi dosyası `data/online_shoppers_intention.csv`. Özdeş ham satırlar çıkarıldıktan sonra 12.205 oturum kalır. `Revenue` ve `ProductRelated_Duration` kendi görevlerinin hedefleridir. Model girdilerinde ikisi de kullanılmaz. Varsayılan akış, tahmin anında nasıl elde edildiği doğrulanamayan `PageValues` alanını da çıkarır.

## Çalıştırma

Python 3.12 ile proje kökünde aşağıdaki komutları çalıştırın.

```powershell
python -m pip install -r requirements.txt
python src/01_eda.py
python src/02_classification.py
python src/03_regression.py
python src/04_clustering.py
```

Tablolar ve grafikler `outputs/` altında oluşur. Sınıflandırma ve regresyon aynı %80/%20 satır bölmesini kullanır. Model seçimi, eğitim bölümünde 42 tohumu ile oluşturulan beş katlı çapraz doğrulamaya dayanır. Ön işleme her katın eğitim bölümünde öğrenilir. Kümeleme keşif amaçlıdır ve temizlenmiş oturumların tamamında çalışır.

## PageValues karşılaştırması

Aynı komutları PowerShell'de `$env:ML_INCLUDE_PAGE_VALUES = '1'` ayarıyla tekrar çalıştırın. Bu çalışma `outputs/with_pagevalues/` altına yazılır. Ortak özellik dışındaki veri hazırlama, bölme, CV ve aday model ayarları aynıdır. Varsayılan akışa dönmek için `$env:ML_INCLUDE_PAGE_VALUES = '0'` kullanın.

Varsayılan model ayarlarıyla PageValues çıkarılınca seçilen modelin CV F1 değeri 0,6188'den 0,1046'ya, test F1 değeri 0,6408'den 0,0863'e düştü. Bu fark özelliğe duyarlılığı gösterir. Özelliğin bir oturumun kendi satın alma bilgisinden türetildiği deneyle doğrulanmış değildir. Regresyon ve kümeleme karşılaştırmaları için iki koşulun ilgili CSV dosyalarını yan yana okuyun.

PageValues kullanılmayan akışta lojistik regresyon ve Random Forest için sınıf ağırlığı ve karar eşiği ayrıca denenir. Her kombinasyon, eğitim bölümündeki aynı beş katın doğrulama tahminlerinden hesaplanan ortalama F1 ile sıralanır. Aday eşikler 0,05 ile 0,95 arasındadır ve adım 0,05'tir. Denemeler `outputs/classification_threshold_cv.csv` dosyasına yazılır. Ayarlı model ancak ortalama CV F1 değeri mevcut adayların en iyisini geçtiğinde son karşılaştırmaya eklenir.

## Depo içeriği

Rapordaki ek ANN-3 deneyini yeniden üretmek için `ML_INCLUDE_PAGE_VALUES=0` koşulunda `python src/05_ann3_comparison.py` komutunu çalıştırın. Deney dengeli örnek ağırlıklarını ve karar eşiklerini aynı beş CV katında karşılaştırır; ana sınıflandırma modelinin seçimini değiştirmez.

Depo Python betiklerini, bağımlılık listesini ve çalıştırmak için gereken ham CSV'yi içerir. `outputs/` altındaki sonuçlar betiklerle yeniden üretilir. Rapor, dersin Teams teslimi için ayrı hazırlanır.

Veri atfı: Sakar, C. ve Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. [DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). Veri kümesi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisansıyla yayımlanmıştır.
