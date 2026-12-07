# Etkili Veri Lab: Etkili örneklerden training data attribution'a

`talhakaraca-20259267001.html` tarayıcıda açılan etkileşimli uygulamadır. İnternet bağlantısı gerektirmez. Sonuçlar önceden hesaplandı.

`kaynak/` klasörü bu sonuçları üreten kodu içerir. Bütün komutlar `kaynak/` klasöründe çalıştırılır. `build_tda.py` sayfayı `kaynak/etkili-veri-lab.html` olarak üretir; üst klasördeki `talhakaraca-20259267001.html` bu dosyanın kopyasıdır.

Veri (`veri/`), ara sonuçlar (`cikti/`) ve şekiller (`sekil/`) repoya eklenmez.

## İki deney

**Görüntü.** CIFAR-10'dan 5000 eğitim (sınıf başına 500), 1000 doğrulama ve 500 test görüntüsü. Özellik: CLIP ViT-B/32 görüntü embedding'i, PCA ile 128 boyut. Model: L2 düzenlemeli softmax regresyon, Newton yöntemiyle tam optimuma eğitilir. Kayıp dışbükey olduğu için her yöntemin tahmini gerçek yeniden eğitimle karşılaştırılabilir.

Karşılaştırılan yöntemler: etki fonksiyonu (influence function, tam Hessian), TracIn, TRAK (rastgele izdüşüm, 5 model), gradyan kosinüsü (LESS ve TrackStar fikri), CLIP benzerliği.

**Dil.** `EleutherAI/pythia-70m`, 12 uydurma ülke–başkent bilgisi içeren 120 metinle ince ayardan geçer. Yöntemler: TracIn, TrackStar tarzı gradyan kosinüsü (Adam ikinci momentiyle düzeltme, rastgele izdüşüm), kelime örtüşmesi (TF-IDF), gizli durum benzerliği. Ölçüm: bilgi metinlerini bulma (attribution) ve metinleri çıkarıp yeniden eğitince hedefin log-olasılığındaki değişim (influence).

## Kurulum

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install open_clip_torch transformers scikit-learn pandas pyarrow matplotlib pillow
```

Veriyi `kaynak/veri/` klasörüne koyun:

```bash
cd kaynak
mkdir -p veri && cd veri
curl -L -o cifar_train.parquet https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet
curl -L -o cifar_test.parquet https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet
cd ..
```

## Çalıştırma sırası

| Betik | Ne yapar | Süre (2 çekirdek CPU) |
|---|---|---|
| `e1_ozellik.py` | Veri kümeleri, CLIP embedding'leri, PCA | ~10 dk |
| `e2_etki.py` | Beş yöntemin skorları, leave-one-out, LDS (200 alt küme modeli) | ~18 dk |
| `e3_grup.py` | Birlikte çıkarma ve uyarlamalı seçim, 50 grup (LOGO), yanlış etiketler, temizleme | ~7 dk |
| `e3b_secim.py` | Hedefli veri seçimi (LESS: her alt görevden eşit sayıda örnek) | ~1 dk |
| `e4_llm.py` | Dil modeli: skorlar, recall@2, çıkarma deneyi (sorgu 0 ve 6) | ~2,5 sa |
| `e4b_tohum.py` | Sorgu 0 için tohum 1 ve 2 ile kontrol | ~1 sa |
| `fig_tda.py` | Sunum şekillerini `sekil/` klasörüne çizer | <1 dk |
| `build_tda.py` | `etkili-veri-lab.html` dosyasını üretir | <1 dk |

Dil modeli deneyi 4 çekirdekli bir makinede yaklaşık 10 kat hızlı çalıştı. GPU ile süreler çok kısalır.

## Notlar

- `transformers` 5 sürümü modeli varsayılan olarak fp16 yükler. CPU'da fp16 eğitimi NaN verir, bu yüzden `e4_llm.py` modeli açıkça `float32` yükler.
- Dil modelinde eğitimin rastgeleliği büyüktür. Sorgu 6'da rastgele iki metni çıkarmak bile büyük değişim verdi. Bu yüzden sonuçlar üç tohumla verilir.
- `e3_grup.py` içindeki ilk seçim deneyinin sonucu `e3b_secim.py` ile değiştirilir.

## Dosyalar

- `ortak.py`: CLIP modelini yükler (görüntü embedding'leri için)
- `tda_ortak.py`: softmax regresyon, Hessian, Newton eğitimi, örnek başına gradyan, margin
- `sablon_tda.html`, `_stil.css`: etkileşimli sayfanın şablonu
