# Bölüm 11 – RuleFit: Uygulama

**Öğrenci:** Ahmet Nail Arslan (20269348010)
**Kaynak bölüm:** Molnar, *Interpretable Machine Learning*, Bölüm 11 – RuleFit

## Amaç

RuleFit'in yorum araçlarını (kural ağırlığı, destek, önem, tekil tahmin açıklaması) kitaptaki bisiklet örneğinde yeniden kurmak ve yöntemin zayıflıklarını canlı göstermek.

## Veri seti

| Veri | Kaynak | Kullanım |
|---|---|---|
| Bike Sharing (729 gün, 2011–2012) | UCI Machine Learning Repository, `day.csv` | Kitaptaki 8 öznitelikle günlük kiralama sayısı |

Neden zorlu: güçlü zaman eğilimi (2012'de kiralama artıyor), birbiriyle ilişkili hava öznitelikleri (sıcaklık, nem, mevsim), önceki günün kiralama sayısının baskınlığı. `cnt_2d_bfr` = iki gün önceki kiralama sayısı.

## İçerik

| Adım | Ne yapılıyor | Kitapla bağlantısı |
|---|---|---|
| 1 | RuleFit (`imodels`, en çok 35 terim), en önemli kurallar, öznitelik önemi | Bölüm 11 örneği ve önem tablosu |
| 2 | En büyük pozitif ve negatif ağırlıklı kurallar | Yorumlama şablonu |
| 3 | Tek bir günün tahminini terimlere ayırmak | – |
| 4 | Doğrusal model, karar ağacı ve rastgele ormanla doğruluk | Avantajlar |
| 5 | Beş farklı tohumla kural listeleri | Dezavantaj: kararsızlık (SIRUS makalesine köprü) |
| 6 | Sıcaklık değişince tahmin ve kural eşikleri | "Dışdeğerlemeye dikkat" / "diğer her şey sabitken" uyarısı |
| 7 | Neredeyse kopya kurallar ve ağırlık paylaşımı | Dezavantaj: örtüşen kurallar |
| 8 | Zaman sıralı bölme | Dışdeğerleme |

## Temel bulgular

- **Kitapla tutarlılık:**
  - Öznitelik önemi kitaptaki gibi önceki kiralama sayısı, sıcaklık ve nemle başlıyor.
  - Tohum 0'daki en önemli kural `temp > 12,84 & hum <= 84,7`; kitaptaki `temp > 12 & hum <= 86`'ya çok yakın.
  - Ağırlıklar ve kural sayıları farklı: kitap R'daki `pre` paketini kullanıyor (368 aday kural, 33 terim), biz `imodels`'i (29 kural + 3 doğrusal terim).
- **Doğruluk (1 − R², rastgele %20 test):** RuleFit 0,29; doğrusal model 0,28; derinliği 4 olan ağaç 0,39; rastgele orman 0,26.
- **Tek gün:** 200. günün tahminine 15 terim katkı veriyor.
- **Kararsızlık:** Aynı veride yalnızca tohum değişince iki modelin ortak kural oranı (Dice) ortalama 0,01; en önemli üç kural her tohumda farklı.
- **"Diğerleri sabitken":** Sıcaklık 11 terimde geçiyor; sıcaklığı değiştirmek birden çok kural eşiğinden geçirip tahmini sıçratıyor.
- **Kopya kurallar:** 86 kural çiftinin aktivasyon korelasyonu 0,7'nin üzerinde (ör. `cnt_2d_bfr > 5236` ile `> 5228,5`); ağırlık aralarında paylaşılıyor. Bu modelde zıt işaretli çift çıkmadı.
- **Zaman sıralı bölme:** Hata RuleFit'te 0,29'dan 0,52'ye, rastgele ormanda 0,26'dan 0,46'ya çıkıyor; üç model de son dönemi düşük tahmin ediyor (ortalama −640 ile −780 bisiklet).

## Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Ya da `ahmetnailarslan-20269348010.ipynb` notebook'unu hücre hücre çalıştırın (toplam ~20 sn). Veri `veri/` klasöründe; grafikler `sekiller/` klasörüne kaydedilir; rastgelelik `RNG = 42` ile sabit.
