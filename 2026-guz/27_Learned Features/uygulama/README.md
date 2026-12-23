# Bölüm 27 Uygulaması: Öğrenilen Özellikler (Learned Features)

**Öğrenci:** Mevhibe Begüm Şanlı (`20259348001`)
**Kitap:** Christoph Molnar – *Interpretable Machine Learning* (27. Bölüm)
**Kaynak:** https://christophm.github.io/interpretable-ml-book/cnn-features.html

## İçerik

- **`27_ogrenilen_ozellik_uygulama.html`:** Tarayıcıda çalışan uygulama. Python gerekmez, internet gerekir. Çift tıklayarak açın.
  - *Ağ diseksiyonu:* Yüklenen görselde fareyle bir bölge işaretlenir; katmandaki tüm kanallar taranıp gerçek IoU hesaplanır.
  - *Özellik görselleştirme:* Seçilen kanalı en çok uyaran görüntü aranır; ilk katman filtreleri gösterilir.
  - Canlı model **MobileNet v1 (TensorFlow.js)**; tarayıcıda çalışabilmesi için küçük model seçildi.
- **`main.py`:** Kitaptaki modele yakın **Inception V1 (PyTorch)** ile aynı analizler.

## Dil ve paketler

Python · PyTorch, torchvision, Matplotlib, Pillow, NumPy (HTML sayfası: JavaScript, TensorFlow.js)

## Kurulum ve çalıştırma

```
pip install torch torchvision matplotlib pillow numpy
python main.py gorsel.jpg
```

Çıktılar: `bolum27_filtreler.png`, `bolum27_ozellik.png`, `bolum27_maske.png`.

## Sınırlar

- Network Dissection burada basitleştirilmiştir: Broden veri seti yerine tek görsel ve işaretlenen kutu kullanılır; eşik yalnızca o görselden hesaplanır.
- PyTorch ağırlıklarında kanal numaraları kitaptaki Inception modeliyle eşleşmez; sonuçlar kitaptakilerle birebir aynı olmaz.
