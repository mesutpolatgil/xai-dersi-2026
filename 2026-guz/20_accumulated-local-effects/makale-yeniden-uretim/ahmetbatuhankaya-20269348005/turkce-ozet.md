# Makalenin Ayrıntılı Türkçe Özeti

**Apley, D. W. ve Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models.** *Journal of the Royal Statistical Society Series B (Statistical Methodology)*, 82(4), 1059–1086. DOI: [10.1111/rssb.12377](https://doi.org/10.1111/rssb.12377) · Ön baskı: [arXiv:1612.08468](https://arxiv.org/abs/1612.08468)

> Bu metin makalenin çevirisi değildir. Makale açık erişimli olmadığı için telif hakkı yayıncıdadır. Aşağıda makalenin her bölümü, denklemleriyle birlikte **kendi cümlelerimle** anlatılmıştır. Kesin ifadeler, ispatlar ve şekiller için özgün makaleye bakılmalıdır. Matematiksel gösterim makaledekine yakın tutulmuştur.

---

## Kısaca

Kara kutu bir modelin (sinir ağı, artırmalı ağaç, rastgele orman…) bir öznitelikle tahmin arasında nasıl bir ilişki kurduğunu görmek için en çok kısmi bağımlılık (PD) grafikleri kullanılır. Makale, öznitelikler birbirine bağlıyken PD'nin modeli **verinin hiç bulunmadığı bölgelerde** değerlendirmek zorunda kaldığını, bu yüzden yanıltıcı olabildiğini gösterir. Önerdiği **biriktirilmiş yerel etkiler (ALE)** grafiği bu dışa değerlendirmeyi yapmaz, PD'den çok daha hızlıdır ve toplamsal yapıları doğru ayırır. Yazarlar ALE'nin denetimli öğrenme yazılımlarında standart bir görselleştirme olmasını önerir ve R paketi `ALEPlot`'u yayımlar.

---

## 1. Giriş: Sorun ne?

Bir model $f(\mathbf{x})$, $E[Y \mid \mathbf{X} = \mathbf{x}]$'i tahmin etsin. $\mathbf{X} = (X_1, \dots, X_d)$ öznitelikler, $Y$ hedef. Doğrusal regresyonda bir katsayıya bakarak $x_j$'nin etkisini okuruz. Kara kutu modellerde böyle bir katsayı yoktur. Kredi, sağlık ya da düzenleme gibi alanlarda "bu model yaş arttıkça riski nasıl değiştiriyor?" sorusunun yanıtı yine de gereklidir.

Bunun için iki klasik grafik vardır:

- **PD grafiği** (Friedman, 2001): $x_j$'yi bir değere sabitler, diğer özniteliklerin **marjinal** dağılımı üzerinden ortalama alır.
- **Marjinal (M) grafik**: Diğer özniteliklerin $x_j$ verildiğindeki **koşullu** dağılımı üzerinden ortalama alır. Pratikte "$x_j$ bu civardayken tahminlerin ortalaması" demektir.

Makalenin Şekil 1'i iki öznitelikli basit bir örnekle sorunu gösterir. $X_1$ ve $X_2$, $x_2 = x_1$ doğrusu boyunca dağılmış, birbirine çok bağlı iki değişkendir. $x_1 = 0{,}3$'te PD, modeli $X_2$'nin **bütün** aralığında, örneğin $(0{,}3;\ 0{,}9)$ gibi hiç gözlem olmayan noktalarda da değerlendirir. Model bu bölgede hiç eğitilmediği için oradaki tahminler keyfidir. Bu **dışa değerlendirme** (extrapolation) sorunudur. M grafiği bu sorunu yaşamaz, çünkü yalnızca $x_1 \approx 0{,}3$ civarındaki gerçek gözlemleri kullanır. Ama başka bir sorunu vardır: $X_2$, $X_1$ ile birlikte arttığı için M grafiği $X_2$'nin etkisini de $X_1$'e yükler. Bu, regresyondaki **dışlanmış değişken yanlılığının** karşılığıdır.

ALE iki sorunu birden çözmeyi amaçlar. M gibi yalnızca verinin bulunduğu bölgeyi kullanır, ama tahminlerin kendisinin değil **farklarının** ortalamasını alır. Böylece diğer değişkenlerin etkisi farkta birbirini götürür.

---

## 2. ALE ana etkileri ve ikinci dereceden etkiler: tanım

### PD ve M

$$f_{j,\mathrm{PD}}(x_j) = E\big[f(x_j, \mathbf{X}_{\setminus j})\big] = \int f(x_j, \mathbf{x}_{\setminus j})\, p_{\setminus j}(\mathbf{x}_{\setminus j})\, d\mathbf{x}_{\setminus j}$$

$$f_{j,\mathrm{M}}(x_j) = E\big[f(\mathbf{X}) \mid X_j = x_j\big] = \int f(x_j, \mathbf{x}_{\setminus j})\, p_{\setminus j \mid j}(\mathbf{x}_{\setminus j} \mid x_j)\, d\mathbf{x}_{\setminus j}$$

İlkinde marjinal yoğunluk $p_{\setminus j}$, ikincisinde koşullu yoğunluk $p_{\setminus j \mid j}$ vardır. Bütün fark buradadır.

### ALE

$f^{\,j}(\mathbf{x}) = \partial f(\mathbf{x}) / \partial x_j$ yerel etki olsun. **Merkezlenmemiş** ALE ana etkisi, yerel etkinin koşullu ortalamasını $x_j$ boyunca biriktirir:

$$g_{j,\mathrm{ALE}}(x_j) = \int_{z_{0,j}}^{x_j} E\big[f^{\,j}(X_j, \mathbf{X}_{\setminus j}) \mid X_j = z_j\big]\, dz_j$$

**Merkezlenmiş** ALE ise sabit bir sayı çıkarılarak ortalaması sıfır yapılan sürümdür:

$$f_{j,\mathrm{ALE}}(x_j) = g_{j,\mathrm{ALE}}(x_j) - E\big[g_{j,\mathrm{ALE}}(X_j)\big]$$

Okunuşu: Bir değerdeki ALE, o değerdeki tahminin veri ortalamasına göre ne kadar yüksek ya da düşük olduğunu söyler.

Neden işe yarar? Ortalama, M'deki gibi **koşullu** dağılımla alınır, yani dışa değerlendirme yoktur. Ama ortalanan şey tahmin değil **türevdir**. Örneğin $f = x_1 + x_2^2$ ise $\partial f / \partial x_1 = 1$ olur ve $X_2$'nin etkisi hiç karışmaz. M grafiği ise $x_1 + E[X_2^2 \mid x_1]$'i çizer ve iki etkiyi birbirine karıştırır.

### İkinci dereceden etki

İki öznitelik $\{j, l\}$ için aynı fikir ikinci dereceden türevle ($\partial^2 f / \partial x_j \partial x_l$) uygulanır ve iki eksen boyunca biriktirilir. Sonra iki ana etki ve sabit çıkarılır. Böylece grafik yalnızca **saf etkileşimi** gösterir. Makale, bu grafiğe bakarken ana etkilerin eklenmediğini hatırlatır: Bir yaş-saat bölgesinde negatif değer, o bölgede tahminin düşük olduğu anlamına gelmez. Yalnızca iki ana etkinin toplamından daha düşük olduğu anlamına gelir. Daha yüksek dereceler Ek A'da tanımlanır.

---

## 3. Tahmin: ALE pratikte nasıl hesaplanır?

Türev kara kutu modellerde (örneğin ağaçlarda) tanımsız olabilir. Bu yüzden tahminde türev yerine **sonlu farklar** kullanılır.

1. $x_j$'nin aralığı $K$ kutuya bölünür: $N_j(k) = (z_{k-1,j},\ z_{k,j}]$, $k = 1, \dots, K$. Makaledeki bütün örneklerde $z_{k,j}$, $x_j$'nin deneysel dağılımının $k/K$ niceliğidir. Böylece her kutuda yaklaşık aynı sayıda gözlem olur. $n_j(k)$, $k$. kutudaki gözlem sayısıdır.
2. Her gözlem için, gözlemin kendi kutusunun **üst** ve **alt** sınırında tahmin alınır. Gözlemin diğer öznitelikleri olduğu gibi bırakılır, fark hesaplanır. Bu **eşli fark**tır.
3. Her kutudaki farkların ortalaması alınır ve kutular boyunca toplanır (biriktirilir):

$$\hat g_{j,\mathrm{ALE}}(x) = \sum_{k=1}^{k_j(x)} \frac{1}{n_j(k)} \sum_{i:\ x_{i,j} \in N_j(k)} \Big[ f(z_{k,j}, \mathbf{x}_{i,\setminus j}) - f(z_{k-1,j}, \mathbf{x}_{i,\setminus j}) \Big]$$

Burada $k_j(x)$, $x$'in düştüğü kutunun numarasıdır.

4. Merkezleme için örneklem ortalaması çıkarılır:

$$\hat f_{j,\mathrm{ALE}}(x) = \hat g_{j,\mathrm{ALE}}(x) - \frac{1}{n} \sum_{k=1}^{K} n_j(k)\, \hat g_{j,\mathrm{ALE}}(z_{k,j})$$

Bir gözlem yalnızca kendi kutusunun iki ucuna, yani kendine çok yakın noktalara taşınır. Bu noktalar veri bulutunun içinde kalır, dışa değerlendirme yapılmaz.

**İkinci dereceden tahmin.** $x_j \times x_l$ düzlemi $K \times K$ hücreye bölünür. Her gözlem için hücrenin dört köşesinde tahmin alınır ve ikinci dereceden fark hesaplanır: $f(\text{sağ üst}) - f(\text{sol üst}) - f(\text{sağ alt}) + f(\text{sol alt})$. Hücre ortalamaları iki eksen boyunca biriktirilir, ardından ana etkiler ve sabit çıkarılır. Gözlem düşmeyen boş hücreler, makaledeki uygulamada en yakın dolu hücrenin değeriyle doldurulur. Ek C, daha yüksek dereceleri, Ek D ise `predict` çağrılarını tek seferde yapan vektörleştirilmiş uygulamayı anlatır.

**Hesap yükü.** Birinci dereceden ALE için model $2n$ kez, ikinci derece için $4n$ kez çalıştırılır. Genel olarak $2^{|J|} \cdot n$ değerlendirme gerekir ve bu sayı $K$'ya bağlı değildir. PD ise ızgaradaki her değer için bütün satırları ister, yani $K^{|J|} \cdot n$ değerlendirme. $K = 50$ için PD, ana etkide 25 kat, ikinci dereceden etkide 625 kat daha fazla model değerlendirmesi gerektirir.

---

## 4. Örnekler: ALE'nin güvenilir kaldığı, PD'nin bozulduğu durumlar

### Örnek 1: Regresyon ağacı

- **Veri:** $n = 200$. $X_1$ ve $X_2$, $x_2 = x_1$ doğrusu boyunca $[0, 1]$'de düzgün dağılır. İkisine de bağımsız $N(0, 0{,}05^2)$ gürültü eklenir, yani korelasyon çok yüksektir.
- **Gerçek fonksiyon:** $Y = X_1 + X_2^2$, gürültüsüz.
- **Model:** R `tree` paketiyle aşırı büyütülüp çapraz doğrulamayla 100 yaprağa budanmış bir regresyon ağacı. Şekil 5 ağacın ilk sekiz bölmesini gösterir.
- **Sonuç (Şekil 6):** ALE, iki öznitelik için de gerçek etkiye (doğrusal ve karesel) PD'den ve M'den çok daha yakındır. PD, dışa değerlendirme yüzünden $x_1$'in küçük değerlerinde etkiyi abartır, $x_2$'nin küçük değerlerinde ise küçümser. M grafikleri iki etkinin bir karışımına doğru yanlıdır.

### Örnek 2: Sinir ağı, 50 tekrar

- **Veri:** Aynı $X$ yapısı, ama bu kez gürültülü: $Y = X_1 + X_2^2 + \varepsilon$, $\varepsilon \sim N(0, 0{,}1^2)$.
- **Model:** R `nnet` ile 10 gizli düğümlü, doğrusal çıktılı, ağırlık cezası 0,0001 olan bir sinir ağı. Tekrarlı 10 katlı çapraz doğrulamayla seçilen bu ayarda $r^2$ 0,965 ile 0,975 arasındadır (kuramsal en iyi değer 0,972).
- **Monte Carlo:** 50 bağımsız veri seti, her biri $n = 200$.
- **Sonuç (Şekil 7):** 50 tekrarın hepsinde ALE gerçek etkiye yakın. PD ise birçok tekrarda kötü biçimde yanlış. Sinir ağının eğitim verisinden uzaktaki davranışı her tekrarda farklı olduğu için PD eğrileri tekrardan tekrara savruluyor.

---

## 5. Tartışma

### 5.1 Eşli farklar ve yansızlık

- **Ayrıştırma teoremi (Ek B):** $f$, bütün öznitelik alt kümeleri için tanımlanan ALE bileşenlerinin toplamına eşittir. Bileşenler belirli bir anlamda birbirine "dik"tir: Bir bileşene başka bir alt kümenin ALE işlemi uygulandığında sıfır elde edilir.
- **Toplamsal yansızlık:** Model toplamsal ise, örneğin $f = f_1(x_1) + f_2(x_2)$, ALE ana etkileri gerçek bileşenleri bir sabit farkıyla **tam olarak** verir, öznitelikler ne kadar bağımlı olursa olsun. $k$. dereceye kadar etkileşim içeren bir modelde $k$. dereceden ALE, gerçek etkileşimi daha düşük dereceli terimler farkıyla verir.
- **Çarpımsal yapı:** $f = f_J(\mathbf{x}_J) \cdot f_{\setminus J}(\mathbf{x}_{\setminus J})$ ve iki grup bağımsız ise ALE $f_J$'yi sabit ve düşük dereceli terimler farkıyla verir. PD bu özelliği gruplar bağımlı olsa bile korur. Yani bu yapıda PD'nin bir üstünlüğü vardır.
- **Etkileşim örneği:** $f = x_1 x_2$, $X_1$ ve $X_2$ standart normal ve korelasyonları $\rho$ olsun. PD ana etkisi sıfırdır. ALE ise karesel bir eğri verir: $E[X_2 \mid X_1 = z] = \rho z$ olduğundan biriktirilen eğim $\rho z$, eğri de $\rho x_1^2 / 2$ biçimindedir (sabit farkıyla). Yazarlar burada hangisinin "doğru" olduğunun belirsiz olduğunu açıkça söyler. Öznitelikler bağımsız olsaydı PD'nin sıfırı daha anlamlı görünürdü. $\rho$ büyük ve pozitifse ALE'nin karesel eğrisi daha bilgilendirici sayılabilir. Güçlü etkileşim varken ana etkilerin kendisi zaten tartışmalıdır. Bu durumda ikinci dereceden grafiğe bakmak gerekir.

### 5.2 Hesaplama üstünlüğü ve büyük bir veri örneği

- **Veri:** 1994 ABD nüfus sayımı gelir verisi (UCI Adult). Eksik değerli satırlar atıldıktan sonra $n = 30.162$. Hedef: yıllık gelir 50.000 doların üstünde mi?
- **Öznitelikler ($d = 12$):** yaş, çalışma sınıfı, eğitim düzeyi (1–16 arası sayısal), medeni durum, meslek, hane ilişkisi, ırk, cinsiyet, sermaye kazancı, sermaye kaybı, haftalık çalışma saati, ülke.
- **Model:** R `gbm` ile artırmalı ağaçlar. Küçülme 0,02, etkileşim derinliği 3, 10 katlı çapraz doğrulamayla seçilmiş 6.000 ağaç. $f$, log-odds ölçeğindedir.
- **Grafikler (Şekil 9):** Yaş, eğitim ve haftalık saat için ALE ana etkileri ($K = 500$), yaş × saat için ikinci dereceden ALE ($K = 50$).
- **Bulgular:**
  - Gelirin yüksek olma olasılığı yaşla birlikte 50 civarına kadar artar, sonra azalır.
  - Eğitimle tekdüze artar. En büyük sıçramalar önlisans → lisans, lisans → yüksek lisans ve yüksek lisans → profesyonel/doktora geçişlerindedir.
  - Haftalık saat yaklaşık 50'ye kadar olumlu etkilidir.
  - Etkileşim grafiği, saatin etkisinin yaşa göre değiştiğini gösterir.
- **PD ile karşılaştırma:** Bu veride PD grafikleri ALE'ye neredeyse özdeştir, bu yüzden gösterilmez. Fark süredir. ALE ana etkileri yaklaşık 9 saniye, etkileşimi yaklaşık 15 saniye sürer. PD ana etkileri ($K = 100$) her biri yaklaşık 9 dakika, etkileşimi ($K = 20$) yaklaşık 35 dakika sürer. $K$ örneklem büyüklüğüyle orantılı seçilirse ALE $O(n)$, PD $O(n^2)$ hesap gerektirir.

### 5.3 Bağımlı girdilerle fonksiyonel ANOVA ile ilişkisi

Hooker'ın (2007) genelleştirilmiş fonksiyonel ANOVA'sı da dışa değerlendirmeden kaçınmak için ağırlıklı integraller kullanır. Ama yüksek boyutta yoğunluk tahmini ister ve bütün bileşenleri aynı anda çözen büyük bir denklem sistemine dayanır. ALE yoğunluk tahmini gerektirmez, bileşenleri sırayla hesaplar ve çok daha ucuzdur.

---

## 6. Sonuç

Yazarlara göre ALE grafikleri:

1. Öznitelikler bağımlıyken PD'nin dışa değerlendirme sorununu yaşamaz.
2. M grafiklerinin karışım yanlılığından kaçınır.
3. Toplamsal yapıları doğru ayırır.
4. PD'ye göre çok daha az model değerlendirmesi gerektirir.

Bu nedenle denetimli öğrenme yazılımlarında PD'nin yerine ya da yanında standart bir araç olmalıdır. Yöntem R'da `ALEPlot` paketiyle uygulanmıştır.

## Ekler (kısaca)

- **Ek A:** Daha yüksek dereceli ALE etkilerinin tanımı.
- **Ek B:** Ayrıştırma teoremi ve ispatı.
- **Ek C:** Daha yüksek dereceli etkilerin tahmini.
- **Ek D:** Uygulama ayrıntıları ve vektörleştirilmiş `predict` çağrıları.

---

## Terim sözlüğü

| İngilizce | Türkçe |
|---|---|
| Accumulated local effects (ALE) | Biriktirilmiş yerel etkiler |
| Partial dependence (PD) plot | Kısmi bağımlılık grafiği |
| Marginal plot (M plot) | Marjinal grafik |
| Extrapolation | Dışa değerlendirme (verinin dışında tahmin) |
| Omitted variable bias | Dışlanmış değişken yanlılığı |
| Paired differencing | Eşli fark alma |
| Uncentered / centered effect | Merkezlenmemiş / merkezlenmiş etki |
| Second-order (interaction) effect | İkinci dereceden (etkileşim) etkisi |
| Functional ANOVA | Fonksiyonel varyans analizi |
| Boosted trees | Artırmalı ağaçlar |
