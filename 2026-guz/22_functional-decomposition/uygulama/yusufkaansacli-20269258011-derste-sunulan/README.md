# Derste Sunulan Sürüm — Bölüm 22 Makale Yeniden Üretim Simülasyon Uygulaması

**Hazırlayan:** Yusuf Kaan Saçlı (`yusufkaansacli-20269258011`)  
**Sürüm Notu:** Bu klasör, Açıklanabilir Yapay Zeka (XAI) dersinde sunulan etkileşimli simülasyon uygulamasının **derste anlatılan sürümünü** içerir. Daha önce birleştirilmiş olan Python laboratuvar uygulamaları ve makale yeniden üretim dosyalarına dokunulmamıştır.

## Kapsanan Makale (Bölüm 22 — Fonksiyonel Ayrıştırma)

- **Bénard, C. (2025).** *Tree Ensemble Explainability through the Hoeffding Functional Decomposition and TreeHFD Algorithm*. Advances in Neural Information Processing Systems 38 (NeurIPS 2025).
  - Ön baskı (arXiv): https://arxiv.org/abs/2510.24815
  - Resmi yayın (OpenReview): https://openreview.net/forum?id=dRLWcpBQxS
  - Resmi kod (GitHub): https://github.com/ThalesGroup/treehfd
  - Python paketi (PyPI): https://pypi.org/project/treehfd/

## Uygulama Nasıl Açılır?

- `simulasyon_uygulamasi.html` dosyasına **çift tıklayarak** herhangi bir modern web tarayıcısında (Chrome, Edge, Firefox, Safari) doğrudan açabilirsiniz.
- Uygulama tamamen **tek bir HTML dosyasından** oluşur; harici CDN/kütüphane içermez, **internet bağlantısı gerektirmez** ve Bölüm 21 ile Bölüm 22'yi kapsayan toplam **3 etkileşimli modül** barındırır.
- **Bölüm 22 için 2. ve 3. Modül:**
  - **2. Modül (*Orkestra Ayrıştırma*):** Kara kutu model tahminini $f_0$, $f_1(x_1)$, $f_2(x_2)$ ve $f_{12}(x_1, x_2)$ bileşenlerine ayırır; kanalları sessize alarak hatanın değişimini gösterir.
  - **3. Modül (*Yapışık Özellikler & SF Tepesi*):** Korelasyon ($\rho$) arttıkça ekstrapolasyon sorununu, TreeHFD ile TreeSHAP eğri kıyaslamasını ve California Housing San Francisco boylam tepesini canlı olarak gösterir. *(1. modül Bölüm 21'in konusuna aittir.)*

## İlgili Sunum Dosyaları (Bölüm 22)

`2026-guz/22_functional-decomposition/sunum/` klasöründe yer alan derste sunulan sunum dosyaları:
- `yusufkaansacli-20269258011-makale-sunumu-bolum22-derste-sunulan.pdf`
- `yusufkaansacli-20269258011-makale-sunumu-bolum22-derste-sunulan.pptx` *(9 slayt, konuşmacı notları kaldırılmış sürüm)*

## Atıf ve Lisans

Bu ders kapsamındaki çeviri ve uygulamalar, Christoph Molnar'ın *Interpretable Machine Learning* (Bölüm 22 — *Functional Decomposition*, https://christophm.github.io/interpretable-ml-book/) kitabına dayanmaktadır ve [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) lisansı ile ticari olmayan eğitim amaçlı sunulmaktadır.
