# Makale Yeniden Üretimi: Apley ve Zhu (2020)

**Öğrenci:** Ahmet Batuhan Kaya (20269348005)
**İlgili bölüm:** Molnar, *Interpretable Machine Learning*, Bölüm 20: Biriktirilmiş Yerel Etkiler (ALE)
**İzlencedeki tür:** Seçenek 2: Kıyaslama (Benchmarking). PD'nin zayıf kaldığı durum (bağımlı öznitelikler) ALE ile kıyaslanıyor.

## Makale

Apley, D. W. ve Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society Series B (Statistical Methodology)*, 82(4), 1059–1086. DOI: <https://doi.org/10.1111/rssb.12377> · Ön baskı: <https://arxiv.org/abs/1612.08468>

Hakemli bir dergi makalesidir. Molnar'ın 20. bölümünün dayandığı, ALE yöntemini ilk öneren çalışmadır. Makale, öznitelikler birbirine bağlıyken PD'nin modeli verinin olmadığı bölgelerde değerlendirdiğini, M grafiklerinin ise etkileri karıştırdığını gösterir. Önerdiği ALE grafiği ikisinden de kaçınır ve PD'den çok daha hızlıdır.

Makalenin bölüm bölüm ayrıntılı Türkçe anlatımı: [`turkce-ozet.md`](turkce-ozet.md). Makale açık erişimli olmadığı için tam çevirisi repoya konmadı. Özet kendi cümlelerimle yazıldı.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `turkce-ozet.md` | Makalenin ayrıntılı Türkçe özeti: tanımlar, denklemler, örnekler, terim sözlüğü |
| `analiz.ipynb` | Yeniden üretimin tamamı: kod, tablolar, şekiller, yorumlar |
| `ale-laboratuvari.html` | Makaleye bağlı etkileşimli uygulama (tarayıcıda açılır, kurulum gerekmez) |
| `ale_yontem.py` | ALE (1. ve 2. derece), PD ve M grafiklerinin sıfırdan uygulaması |
| `calistir_sim.py` | Makalenin Örnek 1, Örnek 2 ve 5.1'deki çarpım örneği (~10 sn) |
| `calistir_gelir.py` | Makalenin 5.2. bölümü: gelir verisi ve süre karşılaştırması (~10 dk) |
| `calistir_bisiklet.py` | Uzantı: kitabın bisiklet verisinde "gizli ikiz" deneyi (~2 dk) |
| `figurler.py`, `defter_olustur.py` | Şekiller ve defterin üretimi |
| `veri/` | `adult-all.csv` (UCI Adult), `bike.RData` (kitabın bisiklet verisi, 6. bölüm çevirisindeki dosyanın kopyası) |
| `sonuclar/`, `sekiller/` | Hazır sonuçlar (CSV) ve şekiller (PNG) |

Kurulum: `pip install numpy pandas scikit-learn scipy matplotlib joblib pyreadr`. Paket olarak ALE kütüphanesi kullanılmadı. Yöntem `ale_yontem.py` içinde makalenin denklemlerinden yazıldı ve kuramsal iki kontrolle doğrulandı (defterin 0. bölümü).

## Düzen

| Deney | Makaledeki | Bizde |
|---|---|---|
| Örnek 1 | n = 200, X1, X2 ~ x2 = x1 doğrusu + N(0; 0,05²), Y = X1 + X2², R `tree`, 100 yaprak | Aynı veri; `DecisionTreeRegressor(max_leaf_nodes=100)`; K = 40 |
| Örnek 2 | Aynı X, Y'ye N(0; 0,1²) gürültü, R `nnet` (10 gizli düğüm, ceza 0,0001), 50 tekrar | `MLPRegressor` (10 lojistik gizli düğüm, `lbfgs`, ceza 0,0001, 5 başlangıçtan en iyisi), 50 tekrar |
| 5.1 çarpım örneği | f = x1·x2, korelasyonlu standart normaller | ρ = 0; 0,4; 0,7; 0,9 ve n = 20.000 |
| 5.2 gelir verisi | n = 30.162, 12 öznitelik, R `gbm` (0,02, derinlik 3, 6.000 ağaç) | Aynı n; `HistGradientBoostingClassifier` (0,02, ağaç başına 3 bölme, erken durdurmayla 5.814 ağaç), K = 500 ve 50 |

**Hata ölçüsü:** Toplamsal etkiler ancak bir sabit farkıyla tanımlıdır. Bu yüzden tahmin edilen eğri ve gerçek etki, eğitim noktalarında ortalaması sıfır olacak biçimde merkezlenip aralarındaki RMSE hesaplandı. Makale bu karşılaştırmayı grafiklerle gösteriyor. Sayısal ölçü bizim eklememiz.

**Makaleden farklarımız:**
- R yerine Python. Ağaç, sinir ağı ve artırmalı ağaç uygulamaları birebir aynı değil.
- Örnek 1 ve 2'de makalenin K değeri belirtilmemiş. Biz K = 40 kullandık.
- Merkezlemede `ALEPlot` paketindeki gibi kutu orta noktalarının ağırlıklı ortalamasını çıkardık. Makalenin Denklem 12'si kutu sınırlarını kullanıyor. Fark bir sabittir, eğrinin şeklini değiştirmez.
- Gelir verisinde 10 katlı CV yerine erken durdurma, sınamak için %25 ayrılmış testte AUC kullanıldı.
- İkinci dereceden PD (K = 20) hesaplanmadı. Süresi, tek tahmin turunun süresinden tahmin edildi.

## Sonuçlar

![Şekil 1](sekiller/sekil1_ornek1.png)

**İddia 1, Örnek 1: ALE, PD'den ve M'den doğrudur.** ✔ Gerçeğe uzaklık:

| | ALE | PD | M |
|---|---|---|---|
| X1 (doğrusal) | **0,065** | 0,166 | 0,311 |
| X2 (karesel) | **0,075** | 0,196 | 0,291 |

PD, x1'in küçük değerlerinde etkiyi abartıyor, x2'nin küçük değerlerinde küçümsüyor. Bu, makalenin anlattığı yön. PD'nin değerlendirdiği noktaların %56'sı, en yakın eğitim noktasına 0,1'den uzak. ALE'de bu oran %0.

![Şekil 2](sekiller/sekil2_ornek2.png)

**İddia 2, Örnek 2: ALE her tekrarda doğrudur, PD sık sık bozulur.** ✔
- Sinir ağının eğitim r²'si ortalama 0,973. Makalede CV ile 0,965–0,975, kuramsal değer 0,972.
- Medyan hata: ALE 0,031, PD 0,047 (X1) ve 0,050 (X2).
- PD'nin hatası 100 durumun 15'inde 0,1'i geçiyor, en kötü durumda 0,57. ALE'nin en kötü hatası 0,09.

**İddia 3, çarpım örneği (5.1): ALE karesel, PD sıfır verir.** ✔ ρ = 0,7'de ALE ile ρx²/2 arasındaki fark 0,024. PD [−0,05; 0,06] aralığında kalıyor. Makale burada hangisinin "doğru" olduğunun belirsiz olduğunu vurguluyor.

![Şekil 3](sekiller/sekil3_gelir.png)

**İddia 4, gelir verisi: yaş, eğitim ve saatin etkisi.** ✔ (kısmen)
- Yaşın etkisi 48'de zirve yapıyor, sonra düşüyor. Makalede 50 civarı.
- Eğitimle artış neredeyse tekdüze. En büyük sıçramalar 14→15 (yüksek lisans → profesyonel okul, +0,71) ve 12→13 (önlisans → lisans, +0,56). Makalenin saydığı lisans → yüksek lisans sıçraması bizde daha küçük (+0,24).
- Haftalık saat yaklaşık 50'ye kadar artıyor, sonra düzleşiyor.
- Etkileşim grafiğinde genç ve uzun saat çalışanlarda olumlu, 60 yaş üstü ve uzun saat çalışanlarda olumsuz etkileşim var.
- Model test AUC'si 0,922.

**İddia 5, gelir verisi: PD ve ALE neredeyse özdeştir, ALE çok daha hızlıdır.** ✔

| Grafik | Kutu | ALE | PD | PD / ALE |
|---|---|---|---|---|
| Yaş | 60 | 5,2 sn | 333 sn | 64× |
| Eğitim | 15 | 5,0 sn | 40 sn | 8× |
| Haftalık saat | 49 | 5,1 sn | 130 sn | 26× |
| Yaş × saat | 43×18 | 10,5 sn | ~18 dk (tahmini, K = 20) | ~100× |

ALE ile PD eğrilerinin korelasyonu 0,994–1,000. PD/ALE süre oranı, makalenin hesabındaki gibi yaklaşık K/2 (ALE 2n, PD K·n tahmin).

## Uzantı: kitabın bisiklet verisinde "gizli ikiz"

Kitabın 20. bölümü bisiklet verisinde sıcaklığın etkisini ALE ile çiziyor. Veride bir de **hissedilen sıcaklık** var. Sıcaklıkla korelasyonu 0,992, yani makalenin Örnek 1'indeki durumun gerçek hayattaki karşılığı. İki rastgele orman kurduk: **A**, kitabın öznitelikleri; **B**, aynıları ve hissedilen sıcaklık. Her biri 20 bootstrap tekrarıyla eğitildi. Bu veride gerçek etkiyi bilmiyoruz. Bu yüzden iki yöntemin **aynı model hakkında** söylediklerini ve PD'nin nereye baktığını karşılaştırdık.

![Şekil 4](sekiller/sekil4_bisiklet.png)

| | Zirveden en sıcak güne düşüş (medyan) |
|---|---|
| Model A, ALE | **712** bisiklet |
| Model A, PD | 392 |
| Model B, yalnız sıcaklığın ALE'si | 277 |
| Model B, iki ikizin ALE toplamı | **758** |
| Model B, iki ikizin PD toplamı | 343 |

- PD'nin modeli değerlendirdiği (sıcaklık, hissedilen sıcaklık) çiftlerinin **%70'i**, 2 °C yakınında hiç gerçek gün olmayan bölgede. ALE'de bu oran %2.
- Aynı model için PD, sıcak günlerdeki düşüşün yarısından azını gösteriyor. Sıcaklık mevsimle de bağlı olduğu için PD, ikiz olmadan da "sıcak kış günleri" gibi gerçekte olmayan günler uyduruyor.
- İkiz eklenince model etkiyi ikizler arasında bölüyor. Sıcaklığın tek başına ALE'si küçülüyor, ama iki ikizin ALE'si toplanınca düşüş yeniden ~760'a çıkıyor. Bu, makalenin toplamsal ayrıştırma özelliğinin pratikteki karşılığı.

## Uygulama: ALE Laboratuvarı

`ale-laboratuvari.html`, makalenin Örnek 1'ini tarayıcıda yeniden kurar. Bütün hesaplar sayfanın içinde yapılır.

- **Gerçek fonksiyon:** makalenin X1 + X2²'si, bir eşik fonksiyonu ya da 5.1'deki X1 · X2 etkileşimi seçilebilir.
- **Ayarlar:** korelasyon, gözlem sayısı, kutu sayısı K ve model (100 yapraklı ağaç ya da 30 ağaçlı orman) değiştirilebilir.
- **"PD nereye bakıyor?" grafiği:** Kaydırıcıyla seçilen bir X1 değerinde PD'nin kullandığı noktaları (veri dışında kalanlar kesikli) ve ALE'nin kullandığı kutuyu gösterir. Veri dışı oranını yüzde olarak verir.
- **Etki grafiği ve skor tablosu:** Gerçek etkiyi ALE, PD ve M ile karşılaştırır. "50 tekrar turnuvası" makalenin Monte Carlo deneyini tarayıcıda koşturur.

Çevrimiçi: [ale-laboratuvari.html](https://mesutpolatgil.github.io/xai-dersi-2026/2026-guz/20_accumulated-local-effects/makale-yeniden-uretim/ahmetbatuhankaya-20269348005/ale-laboratuvari.html)

## Sonuç

Makalenin beş iddiası yeniden üretildi. Gelir verisindeki eğitim sıçramalarının sıralaması kısmen farklı. Kitap açısından çıkarım şu: Öznitelikler birbirine bağlıysa, ki bisiklet verisinde sıcaklık mevsimle ve hissedilen sıcaklıkla bağlı, PD grafiği modelin hiç görmediği günleri hayal ederek çiziliyor ve gerçek bir deseni (sıcak günlerdeki düşüş) yarıya indirebiliyor. ALE aynı modelden daha sadık ve hızlı bir açıklama veriyor.

**Sınırlılıklar:**
- Makalenin R kodu değil, kendi Python uygulamamız kullanıldı.
- Ağaç ve sinir ağı uygulamaları farklı olduğu için sayılar makalenin şekilleriyle birebir aynı değil, karşılaştırma niteliksel.
- İkinci dereceden PD süresi tahmini.
- Bisiklet uzantısında gerçek etki bilinmediği için "doğru" yerine "veri dışı değerlendirme" ve "iki yöntem arasındaki fark" ölçüldü.

## Kaynaklar

- Apley, D. W. ve Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society Series B*, 82(4), 1059–1086.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Hooker, G. (2007). Generalized functional ANOVA diagnostics for high-dimensional functions of dependent variables. *Journal of Computational and Graphical Statistics*, 16(3), 709–732.
- Molnar, C. *Interpretable Machine Learning*, Bölüm 20: Accumulated Local Effects (ALE) Plot.
- Dua, D. ve Graff, C. (2019). UCI Machine Learning Repository: Adult Data Set.
