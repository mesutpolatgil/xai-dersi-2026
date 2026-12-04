# Bölüm 10 – Karar Kuralları: Uygulama

**Öğrenci:** Ahmet Nail Arslan (20269348010)
**Kaynak bölüm:** Molnar, *Interpretable Machine Learning*, Bölüm 10 – Decision Rules

## Amaç

Kitaptaki üç kural öğrenme yöntemini (OneR, ardışık örtme / RIPPER, Bayesçi Kural Listesi) önce kitabın kendi örnekleriyle yeniden üretmek, sonra **zorlu bir gerçek dünya veri setinde** (COMPAS) yan yana uygulamak ve zayıflıklarını canlı göstermek.

## Veri setleri

| Veri | Kaynak | Kullanım |
|---|---|---|
| Yapay ev verisi (10 satır) | Kitaptaki tablo | OneR'ın öznitelik seçimi |
| Bike Sharing (729 gün) | UCI, `day.csv` | Kitaptaki OneR bisiklet kuralı |
| Palmer Penguins (333 penguen) | Horst, Hill ve Gorman (2020) | Kitaptaki RIPPER (JRip) kuralları |
| COMPAS (6.907 sanık) | ProPublica, `compas-analysis` | Asıl uygulama: iki yılda suç tekrarı |

COMPAS neden zorlu: sinyal zayıf (en iyi modeller ~%67), etiket (yeniden tutuklanma) toplumsal yanlılık taşıyor, öznitelikler ırkla ilişkili. Veride ad ve doğum tarihi tutulmaz; yalnızca gerekli sütunlar ve tarama anındaki yaş vardır (makale yeniden üretimiyle aynı dosya).

## İçerik

| Adım | Ne yapılıyor | Kitapla bağlantısı |
|---|---|---|
| 1 | OneR sıfırdan; ev tablosu ve bisiklet kuralı | OneR örnekleri |
| 2 | RIPPER penguen verisinde | JRip örneği |
| 3 | Açgözlü ardışık örtme adım adım | Sıralı kapsama algoritması |
| 4 | COMPAS'ta OneR, RIPPER, BRL ve COMPAS puanı, 10 katlı CV | Üç yöntemin karşılaştırılması |
| 5 | Anlamsız "dosya numarası" ile OneR | "Çok düzeyli özniteliklerde aşırı öğrenme" |
| 6 | RIPPER'da hedef sınıfı değiştirmek | Kural listesi ile kural kümesi |
| 7 | BRL'yi farklı tohum ve yineleme sayısıyla çalıştırmak | BRL'nin örnekleme mantığı |
| 8 | Irka göre doğru/yanlış pozitif oranları | Doğruluk ≠ adalet |

## Temel bulgular

- **Kitapla tutarlılık:**
  - Ev tablosunda OneR, kitaptaki gibi büyüklüğü (3 hata) seçiyor.
  - Bisiklet verisinde `cnt_2d_bfr` seçiliyor; 5 aralık kitaptakiyle aynı, tahmin deseni aynı. Çeyrek sınırları birkaç bisiklet farklı (kitap 3193, bizde 3190), çünkü veri kümesinin ilk günleri farklı kırpılmış.
  - Penguenlerde RIPPER kitaptaki gibi vücut kütlesi ve gaga derinliğini kullanıyor, ama kurallar aynı değil: `wittgenstein` sayısal öznitelikleri önceden aralıklara bölüyor, JRip eşiği veriden seçiyor.
- **COMPAS'ta doğruluk (10 kat):** BRL 0,666; RIPPER 0,663; COMPAS puanı 0,660; OneR 0,633. Makale yeniden üretimimizdeki CORELS 0,667.
- **Ardışık örtme:** İlk kural "sabıka > 3 ve çocukken suç" (kesinlik 0,77); dört kuraldan sonra kalanlarda tekrar oranı 0,41.
- **OneR ezberi:** Anlamsız dosya numarası eğitimde en iyi öznitelik olarak seçiliyor (eğitim 0,72), testte 0,53.
- **RIPPER hedef sınıfı:** "Tekrar" hedefiyle 14, "tekrar yok" hedefiyle 11 kural; doğruluk ikisinde de 0,663.
- **BRL örneklemesi:** 1.000 yinelemede tohuma göre 7–9 kural ve farklı ilk kural; 3.000 yinelemede dört tohum aynı ilk kurala yakınsıyor.
- **Adalet:** Siyah sanıklarda yanlış pozitif oranı RIPPER'da 0,41, beyazlarda 0,23; COMPAS puanında 0,43 ve 0,23. Sabıka ortalaması 4,47'ye karşı 2,60.

## Çalıştırma

```bash
pip install -r requirements.txt
python main.py
```

Ya da `ahmetnailarslan-20269348010.ipynb` notebook'unu hücre hücre çalıştırın. Toplam ~1 dk; en uzun hücre (10 katlı karşılaştırma) çok çekirdekte ~20 sn. Bütün veriler `veri/` klasöründe; rastgelelik `RNG = 42` ile sabit.
