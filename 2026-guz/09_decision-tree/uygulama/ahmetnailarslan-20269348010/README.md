# Bölüm 9 – Karar Ağacı: Uygulama

**Öğrenci:** Ahmet Nail Arslan (20269348010)
**Kaynak bölüm:** Molnar, *Interpretable Machine Learning*, Bölüm 9 – Decision Tree

## Amaç

CART karar ağacının yorum araçlarını (kurallar, karar yolu, safsızlık önemi) **zorlu bir gerçek dünya veri setinde** uygulamak ve yöntemin bilinen zayıflıklarını canlı olarak göstermek.

## Veri setleri

| Veri | Kaynak | Kullanım |
|---|---|---|
| Bike Sharing (729 gün) | UCI Machine Learning Repository, `day.csv` | Kitaptaki bisiklet ağacının yeniden kurulması |
| Adult (48.842 kişi) | UCI Machine Learning Repository (Becker ve Kohavi, 1996) | Asıl uygulama: yıllık gelir > 50.000 $ |

Adult neden zorlu: dengesiz sınıflar (%24 yüksek gelir), çok düzeyli kategorik öznitelikler (meslek 14, ülke 41 düzey), eksik değerler, çoğu 0 olan çarpık sermaye kazancı.

## İçerik

| Adım | Ne yapılıyor | Kitapla bağlantısı |
|---|---|---|
| 1 | Bisiklet verisinde derinliği 2 olan ağaç ve safsızlık önemi | Bölüm 9 örneği |
| 2 | Adult verisi, ön işlem | – |
| 3 | Derinliğe göre eğitim/test doğruluğu, maliyet-karmaşıklık budaması | "Derinliği ve düğüm sayısını azaltın" |
| 4 | Derinliği 3 olan ağacın kuralları, tek bir kişinin karar yolu | Yorumlama |
| 5 | 50 bootstrap ağacında kök ve ikinci düzey | Dezavantaj: kararsızlık |
| 6 | Yaşın kısmi bağımlılığı | Dezavantaj: düzgün olmayan (basamaklı) etki |
| 7 | Rastgele kimlik sütunu ile safsızlık ve permütasyon önemi | Öznitelik önemi |
| 8 | Doğrusal ilişkiyi ağaçla yakalamak | Dezavantaj: doğrusal ilişkiler |

## Temel bulgular

- **Kitapla tutarlılık:** Bisiklet ağacı kitaptaki yapıyla aynı: kök `cnt_2d_bfr`; ikinci düzeyde sıcaklık ve yine `cnt_2d_bfr`. Önemde ilk iki öznitelik de aynı. Eşikler ve sonraki sıra farklı: kitap R'daki koşullu çıkarım ağacını kullanıyor.
- **Derinlik:** Test doğruluğu derinlik 6'da 0,858 ile tepe yapıyor; sınırsız ağaç (5.638 yaprak) eğitimde 0,976, testte 0,818. Derinlik 3 (8 yaprak) 0,845; budanmış ağaç (28 yaprak) 0,861. Hep "≤50K" demek 0,764.
- **Okuma:** Kök evlilik; evlilerde eğitim süresi, evli olmayanlarda sermaye kazancı belirleyici.
- **Kararsızlık:** 50 bootstrap ağacında kök hep aynı, ama üst üç bölünme yalnızca 27'sinde tam aynı; sermaye kazancı eşiği 7.073 ile 8.296 arasında kayıyor.
- **Basamak:** Yaşın etkisi birkaç eşikte sıçrayan bir merdiven.
- **Önem yanılgısı:** Hedefle ilgisiz rastgele kimlik sütunu safsızlık önemine göre 92 öznitelik içinde 4. sırada; test verisindeki permütasyon önemi sıfırın altında.
- **Doğrusal ilişki:** y = 2x için doğrusal model 2 parametreyle yetinirken ağaç basamak sayısını artırarak yaklaşıyor.

## Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Ya da `ahmetnailarslan-20269348010.ipynb` notebook'unu hücre hücre çalıştırın (en uzun hücre ~15 sn). Veriler `veri/` klasöründe; Adult yoksa UCI'den otomatik iner. Grafikler `sekiller/` klasörüne kaydedilir; rastgelelik `RNG = 42` ile sabittir.
