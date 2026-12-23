# Bölüm 28 Uygulaması: Belirginlik Haritaları (Pixel Attribution)

**Öğrenci:** Mevhibe Begüm Şanlı (`20259348001`)
**Kitap:** Christoph Molnar – *Interpretable Machine Learning* (28. Bölüm)
**Kaynak:** https://christophm.github.io/interpretable-ml-book/pixel-attribution.html

## İçerik

- **`28_belirginlik_haritasi_uygulama.html`:** Tarayıcıda çalışan uygulama. Python gerekmez, internet gerekir. Çift tıklayarak açın.
  Yüklenen görsel için Vanilla Gradient, SmoothGrad (örnek sayısı ve gürültü ayarlanabilir) ve Grad-CAM üretir.
  Canlı model **MobileNet v1 (TensorFlow.js)**; tarayıcıda çalışabilmesi için küçük model seçildi.
- **`main.py`:** Kitaptaki model olan **VGG-16** ve karşılaştırma için **Inception V1** ile (PyTorch, Captum) aynı yöntemler.

## Dil ve paketler

Python · PyTorch, torchvision, Captum, Matplotlib, Pillow (HTML sayfası: JavaScript, TensorFlow.js)

## Kurulum ve çalıştırma

```
pip install torch torchvision captum matplotlib pillow
python main.py gorsel.jpg
python main.py gorsel.jpg 281     # belirli bir ImageNet sınıfını açıklamak için
```

Çıktılar: `bolum28_VGG-16.png`, `bolum28_Inception_V1.png`.

## Not

Sonuçlar, kitaptaki görsellerle aynı görüntü ve ayarlar kullanılmadığı için birebir aynı olmaz.
