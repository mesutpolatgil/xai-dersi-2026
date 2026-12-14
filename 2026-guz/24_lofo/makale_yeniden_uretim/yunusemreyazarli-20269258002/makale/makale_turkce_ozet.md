# Makalenin Türkçe Özeti — Hooker, Mentch ve Zhou (2021)

## Makale Künyesi ve Tek Cümlelik Ana Mesaj

* **Orijinal Başlık:** *Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance*
* **Türkçe Başlık:** *Kısıtsız Permütasyon Ekstrapolasyona Zorlar: Değişken Önemi En Az Bir Ek Model Gerektirir, ya da Bedava Değişken Önemi Yoktur*
* **Yazarlar:** Giles Hooker (UC Berkeley), Lucas Mentch (University of Pittsburgh), Siyu Zhou (University of Pittsburgh)
* **Dergi:** *Statistics and Computing* (2021), Cilt 31, Sayı 6, Makale 82 (16 sayfa)
* **DOI:** [https://doi.org/10.1007/s11222-021-10057-z](https://doi.org/10.1007/s11222-021-10057-z)
* **Yayın Tarihleri:** Geliş: 10 Şubat 2021 | Kabul: 9 Ekim 2021 | Çevrimiçi Yayın: 29 Ekim 2021 | Yayıncı: Springer Nature (Açık Erişim, CC BY 4.0)

> **Tek Cümlelik Ana Mesaj:** Eğitim verisindeki özellikler arasında istatistiksel bağımlılık (korelasyon) bulunduğunda, mevcut modeli yeniden eğitmeden sütun karıştırmaya dayanan *Karıştır ve Tahmin Et (Permute-and-Predict — PaP)* yöntemleri modeli hiç veri görmediği bölgelerde tahmine (**ekstrapolasyona**) zorlar ve son derece yanıltıcı sonuçlar üretir; güvenilir özellik önemi ölçmek için **en az bir ek model** gerekir.

---

## Özet (Abstract) — Makale Neyi Savunuyor?

Kara kutu makine öğrenmesi modellerini yorumlamak için kullanılan *Permute-and-Predict (PaP)* yöntemleri (ör. Random Forest değişken önemi, Kısmi Bağımlılık Grafikleri — PDP ve ICE grafikleri) modelden bağımsız, hesaplama açısından ucuz ve yazılımlarda kolay erişilebilir oldukları için çok popülerdir. Ancak özellikler arasında güçlü korelasyon varsa bu araçlar ağır biçimde yanıltıcıdır. Yazarlar bu çalışmada üç şey yapar:

1. Bu konudaki literatürü gözden geçirir.
2. PaP yöntemlerinin neden çöktüğünü kontrollü deneylerle gösterir ve mekanizmasını açıklar (boş bölgelere zorlanan ekstrapolasyon).
3. Ek modelleme gerektiren daha güvenilir alternatif yöntemleri (koşullu örnekleme ve yeniden eğitim) önerir.

---

## Bölüm 1 — Giriş: İncelenen 3 Yöntem ve İki Farklı Etki

Makale, kara kutu modelleri "röntgenlemek" için en sık kullanılan üç PaP aracına odaklanır:

1. **Permütasyon Özellik Önemi ($VI_j^\pi$ ve OOB önemi):** Breiman (2001) ve Fisher vd. (2019) yaklaşımı. $j$. sütun rastgele karıştırılır ($X^{\pi,j}$) ve aynı modelle tahmin hatasındaki artış ölçülür:
   $$VI_j^\pi = \sum_{i=1}^N \left[ L(y_i, f(x_i^{\pi,j})) - L(y_i, f(x_i)) \right]$$
2. **Kısmi Bağımlılık Grafikleri (PDP — Friedman, 2001):** $j$. özelliğin tüm satırlarda tek bir $x$ değerine sabitlenmesiyle elde edilen ortalama tahmin eğrisi: $PD_j(x) = \frac{1}{N} \sum_{i=1}^N f(x_i^{x,j})$.
3. **Bireysel Koşullu Beklenti Grafikleri (ICE — Goldstein vd., 2015):** Her bir gözlem için $j$. özellik değiştikçe tahminin nasıl değiştiğini tek tek çizen eğriler ($ICE_{i,j}(x) = f(x_i^{x,j})$). PDP, ICE eğrilerinin ortalamasıdır.

Bu araçlar $O(N)$ maliyetlidir, ek hiperparametre gerektirmez ve her modele uygulanabilir. Ancak yazarlar korelasyonlu veride iki farklı etkiyi birbirinden ayırır:

* **1. Etki (Sabit bir fonksiyonu özetleme sorunu):** Korelasyonlu $x_1$ ve $x_2$'yi birbirinden bağımsız değiştirmek gerçekçi olmayan kombinasyonlar yaratır. *Makalenin ünlü örneği:* Cinsiyet ve hamilelik içeren bir modelde hamileliği karıştırmak, **hamile erkekler** için de hamile kadınlar kadar sık tahmin yapılmasını gerektirir.
* **2. Etki (Tahmin edilmiş esnek modellerde ekstrapolasyon yanlılığı — makalenin asıl odağı):** Gerçek hayatta veriler yoğun bir bölgede toplanır; örneğin $x_1$ ve $x_2$ pozitif korelasyonluysa yüksek $x_1$ + düşük $x_2$ köşesinde hiç eğitim verisi yoktur. Permütasyon, tam da bu boş köşelere büyük ağırlık verir ve Random Forest ya da Yapay Sinir Ağı gibi esnek modeller bu bölgelerde keyfi tahminler ürettiği için korelasyonlu özelliklerin önemini aşırı şişirir.
* **Pratik Tehlike:** Geriye doğru özellik eleme (*backwards elimination*) yapılırsa, şişirilmiş PFI skorları yüzünden birbirinin tekrarı olan korelasyonlu zayıf özellikler modelde tutulup, gerçekte daha güçlü olan bağımsız özellikler yanlışlıkla elenebilir. Yazarlar bazı SHAP uygulamalarının ve ağaç bölme iyileştirmelerinin de benzer yanlılıklara açık olduğunu not eder.

---

## Bölüm 2 — Basit Simülasyon Modeli ve Teorem 1

Yazarlar gerçek önem sırasının kesin olarak bilindiği 10 özellikli doğrusal bir veri üretim süreci tanımlar (**Denklem 2**):

$$y_i = x_{i1} + x_{i2} + x_{i3} + x_{i4} + x_{i5} + 0x_{i6} + 0.5x_{i7} + 0.8x_{i8} + 1.2x_{i9} + 1.5x_{i10} + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, 0.1^2)$$

* Tüm özellikler marjinal olarak $[0, 1]$ üzerinde tekdüze ($\text{Uniform}(0,1)$) dağılır.
* $x_3, \dots, x_{10}$ birbirinden bağımsızdır; **yalnızca $(x_1, x_2)$ bir Gaussian copula aracılığıyla $\rho$ korelasyon parametresiyle** bağlanır.
* Tüm özellikler aynı ölçekte olduğu için gerçek önem sırası doğrudan katsayı büyüklüğüne karşılık gelir: $x_6$ (1), $x_7$ (2), $x_8$ (3), $x_1\dots x_5$ eşit (ortalama sıra 6), $x_9$ (9), $x_{10}$ (10).

### Teorem 1 (Doğrusal Model Neden Yanılmaz?)
En küçük kareler (OLS) ile eğitilen doğrusal bir modelde $f(x) = \hat{\beta}_0 + \sum_{j=1}^p \hat{\beta}_j x_j$:
1. $\mathbb{E}_\pi[VI_j^\pi] = 2 \hat{\beta}_j^2 \sum_{i=1}^N (x_{ij} - \bar{x}_j)^2$
2. $PD_j(x) = C_j + \hat{\beta}_j x$
3. $ICE_{i,j}(x) = C_{i,j} + \hat{\beta}_j x$

**Temel çıkarım:** Doğrusal model tüm uzayda sabit eğimli olduğu için korelasyondan ($\rho$) etkilenmez. Yanılgının ortaya çıkması için **hem korelasyonlu özellikler hem de esnek bir öğrenme yöntemi (Random Forest, Yapay Sinir Ağı)** birlikte bulunmalıdır.

---

## Bölüm 3 — Simülasyon Bulguları (Şekil 1, Şekil 2 ve Şekil 3)

Yazarlar R'da `randomForest` ($VI^\pi$ ve OOB önemi), 20 gizli nöronlu tek katmanlı `nnet` (Yapay Sinir Ağı) ve doğrusal modeli (OLS) 50 tekrarlı simülasyonlarda ($N = 2000$) kıyaslar:

* **Şekil 1 ($\rho = 0$ vs. $\rho = 0.9$):**
  * $\rho = 0$ (bağımsız) durumunda tüm modeller gerçek önem sırasını doğru bulur.
  * $\rho = 0.9$ olduğunda Random Forest ve Yapay Sinir Ağı, $x_1$ ve $x_2$'nin önem sırasını $x_3, x_4, x_5$'in ve hatta daha büyük katsayılı **$x_9$'un ($\beta_9 = 1.2$) bile üstüne** çıkarır. Doğrusal model ise Teorem 1 gereği hiç bozulmaz.
* **Şekil 2 (Korelasyon $\rho$ ve Örneklem Boyutu $N$ Etkisi):**
  * $x_1$ ve $x_2$'nin katsayıları $0.8$'e düşürülür (gerçek teorik sıra **4**). $\rho \in \{0, 0.1, 0.25, 0.35, 0.5, 0.75, 0.9\}$ ve $N \in \{100, \dots, 5000\}$ taranır.
  * Küçük $N$'de korelasyon şişmesi çok belirgindir; küçük $\rho$'da $N$ büyüdükçe yanlılık azalır ama **büyük $\rho$'da $N=5000$ olsa bile sıralama şişmesi kalıcıdır** (teorik 4'e inmez).
* **Şekil 3 (PDP ve ICE Grafikleri):**
  * Random Forest'ta korelasyonlu durumda kenar etkileri farklılaşır.
  * Yapay Sinir Ağında ise korelasyon $\rho = 0.9$ iken PDP'nin standart sapması belirgin biçimde büyür ve ICE eğrileri verinin desteklediği aralığın dışında gerçek doğrusal ilişkiden sert biçimde sapar.

---

## Bölüm 4 — Neden Oluyor? Ekstrapolasyon Geometrisi (Şekil 4, Şekil 5 ve Şekil 6)

Yazarlar mekanizmayı çıplak gözle göstermek için $y = x_1 + \epsilon$ ($\epsilon \sim \mathcal{N}(0, 0.05^2)$, $N = 200$, $\rho = 0.9$, 100 tekrar) iki boyutlu deneyini kurar. Burada **$x_2$ tamamen etkisizdir ($\beta_2 = 0$)**; gerçek tahmin konturları tamamen dikey çizgiler olmalıdır.

### 1. Random Forest Neden Yanılır? (Şekil 4 — pNN Mekanizması)
* Eğitim verisi diyagonal şerit boyunca toplanırken, $x_2$'yi permüte ettiğimizde sorgu noktaları tüm $[0,1]^2$ birim karesini doldurur.
* Random Forest'ın tahmin konturları verinin bulunduğu diyagonal içinde dikeydir ama **boş köşelere (sol-üst ve sağ-alt) çıkıldıkça diyagonale eğilir**.
* Çünkü her ağaç tahmini, aynı yaprağa düşen eğitim gözlemlerinin ortalamasıdır (**Potential Nearest Neighbors — pNN**). Boş köşedeki bir sorgu noktası $x^\pi$, dikdörtgen yaprak sınırları yüzünden hem $x_1$ hem $x_2$ ekseninde kendisinden çok uzaktaki eğitim noktalarının ortalamasını alır; bu da tamamen etkisiz olan $x_2$'ye büyük bir sahte önem atfedilmesine yol açar.
* Ek olarak, $x_1$ ve $x_2$ birlikte yüksek sinyal taşıdığında diyagonal yoğunlaşma ağaçların bu iki özellik üzerinde daha fazla bölme yapmasına neden olur.

### 2. Yapay Sinir Ağları Neden Yanılır? (Şekil 5 ve Şekil 6 — Gibbs Benzeri Salınım)
* 100 adet 20 nöronlu yapay sinir ağının ortalaması ve modelleri arası standart sapması çizildiğinde, eğitim verisinden uzaklaştıkça **standart sapmanın (varyansın) hızla arttığı** görülür.
* Yazarlar bunu yüksek dereceli polinomlardaki **Gibbs etkisine** benzetir: veri dışındaki büyük salınımlar hem PFI skorlarını şişirir hem de ICE/PDP eğrilerini (Şekil 6) güvenilmez kılar.

---

## Bölüm 5 — Özellik Önemi İçin Alternatif Çözümler (Teorem 2, Teorem 3 ve Şekil 7–9)

Ekstrapolasyonu önlemek için iki ana fikir ve bunların birleşiminden doğan **dört alternatif ölçüm** incelenir:

| Yöntem | Notasyon | Nasıl Çalışır? | Ek Model |
| :--- | :---: | :--- | :---: |
| **Koşullu Özellik Önemi** | $VI_j^C$ | $x_j$ yerine $P(X_j \mid X_{-j})$ koşullu dağılımından örnek çekilir (Strobl vd., 2008). | Koşullu dağılım modeli |
| **Özelliği Çıkarma (LOCO / LOFO)** | $VI_j^D$ | $x_j$ atılır, kalan özelliklerle $f_{-j}$ yeniden eğitilir (Lei vd., 2018). | $p$ ek model |
| **Karıştır ve Yeniden Eğit** | $VI_j^{\pi L}$ | $x_j$ karıştırılıp aynı boyutta yeni $f_{\pi,j}$ modeli eğitilir (Mentch & Hooker, 2016). | $p$ ek model |
| **Koşullu Örnekle ve Yeniden Eğit** | $VI_j^{CL}$ | $x_j$ koşullu örneklenip yeni $f_{c,j}$ modeli eğitilir (**Altın Standart**). | Koşullu + $p$ ek model |

* **Teorem 2 (Popülasyon Eşdeğerliği):** Karesel kayıp altında bu dört yöntemin tamamı aynı popülasyon hedefini tahmin eder:
  $$VI_j^C = VI_j^D = VI_j^{\pi L} = VI_j^{CL} = \mathbb{E}_{y,x}\left[(f(x) - f_{-j}(x_{-j}))^2\right]$$
* **Teorem 3 (Telafi Etkisi — *Compensation Effect*):** Doğrusal modelde (OLS), $\delta_{ij}$ ($x_j$'nin $x_{-j}$ üzerine regresyon artığı) olmak üzere bu dört yöntem korelasyon arttıkça önem skorunu **düşürür** (çünkü $x_2$, $x_1$'in bilgisini telafi eder). *(Not: Makale metnindeki Teorem 3 ifadesinde $VI_j^{\pi L}$ ve $VI_j^{CL}$ önündeki $2$ çarpanı eksik yazılmıştır; Ek'teki ispat $VI_j^D \approx \mathbb{E}[VI_j^{\pi L}] \approx \mathbb{E}[VI_j^{CL}] \approx \hat{\beta}_j^2 \sum \delta_{ij}^2$ ve $\mathbb{E}[VI_j^C] = 2\hat{\beta}_j^2 \sum \operatorname{Var}(x_{ij} \mid x_{i,-j})$ verir.)*
* **Şekil 7 ($N=200$, $\rho=0$ vs. $\rho=0.9$):** Dört alternatif ölçümün tamamı RF, YSA ve OLS'de birbiriyle tutarlıdır ve $\rho=0.9$ iken $x_1, x_2$'nin sırasını şişirmek yerine aşağı çeker. Yazarlar, telafi etkisini teşhis etmek için korelasyonlu özellik çiftlerinin **birlikte çıkarılıp yeniden eğitilmesini** önerir.
* **Yerel Açıklama Yöntemleri (LIME, Saliency, SHAP):** Gözlenen veriye yakın çalıştıkları için ekstrapolasyondan kaçınabilirler (ancak Slack vd. 2020 bunların da veri dışı manipülasyonla kandırılabileceğini göstermiştir). Ayrıca küresel (global) resmi veremezler (ör. geçiş noktası veriden uzakta olan bir eşik fonksiyonunda her noktada türev sıfır çıkar).

### Bölüm 5.1 — Sıralama vs. Hipotez Testi Uyarısı (Şekil 8)
Mentch ve Zhou (2020) bulgusuna dayanan kritik uyarı:
* *Permute-and-Relearn* ($VI^{\pi L}$) sıralama yanlılığını düzeltse de **formal hipotez testlerinde** (Williamson vd., 2020) yeterli değildir.
* 10 gerçek özelliğe ek olarak, bunlarla $0.7$ korelasyonlu ama koşullu olarak $y$'den tamamen bağımsız $q$ adet gürültü özelliği eklendiğinde, nominal $\alpha = 0.05$ düzeyinde *Permute-and-Relearn* %5'in çok üzerinde **yanlış pozitif (Tip I hata)** üretir (çünkü permütasyon gürültü sütununun diğer özelliklerle korelasyonunu da bozar).
* Buna karşılık **gerçek koşullu dağılımdan örnekleme** ve **Model-X Knockoffs** (Candès vd., 2018) yanlış red oranını hedef %5 düzeyinde tutar. Bu nedenle yazarlar **Condition-and-Relearn ($VI^{CL}$)** yaklaşımını altın standart olarak önerir.

### Bölüm 5.2 — Gerçek Dünya Verisi: UCI Saatlik Bisiklet Kiralama (Şekil 9)
Fanaee-T ve Gama (2013) tarafından UCI deposunda yayımlanan saatlik bisiklet kiralama verisinde hedef $\log(\text{cnt})$'dir. Random Forest'ın varsayılan OOB permütasyon sırası ile $VI^{\pi L}$ (*Permute-and-Relearn*) sırası karşılaştırılır:
* Birçok özellik benzer sıradadır; ancak özellikle **`temp`**, OOB permütasyonunda oldukça önemli görünürken yeniden eğitimde oldukça önemsizleşir.
* OOB önemine dayalı bir özellik eleme aracı, gerçekte önemli olan `yr` yerine `temp`'i seçerek sonraki analizlere zarar verebilir.

---

## Bölüm 6 — PDP ve ICE İçin Alternatifler

Etki grafiklerini (PDP / ICE) ekstrapolasyondan kurtarmak özellik öneminden daha zordur; makale üç yaklaşımı tartışır:

1. **ICE Çizgilerini Veri Yoğunluğu ile Sınırlamak:** Şekil 3'teki gibi yalnızca verinin yoğun olduğu aralıkları düz çizgiyle göstermek yerel fikir verir, ancak sınırları belirlemek yine koşullu dağılım tahmini gerektirir. Sadece düz kısımların ortalamasını almak ise yanıltıcı olabilir ($x_2$'nin etkisini $x_1$'e yükleyebilir).
2. **Genelleştirilmiş Fonksiyonel ANOVA (Hooker, 2007):** $f(x) \approx f_1(x_1) + f_{-1}(x_{-1})$ ayrıştırmasını gerçek $p(x)$ yoğunluğu altında en küçük karelerle çözmek ekstrapolasyonu önler, fakat yüksek boyutta $p(x)$ tahmini ve özel öğrenme yöntemleri gerektirir.
3. **Genelleştirilmiş Toplamsal Modeller (GAM) ve Model Damıtma (*Model Distillation*):** Lou vd. (2013) ve Tan vd. (2018b) yaklaşımıyla yalnızca tek boyutlu toplamsal fonksiyonlar kurarak (ya doğrudan veriye ya da kara kutu tahminlerine) ekstrapolasyonsuz ve anlaşılır görsel özetler elde edilebilir.

---

## Bölüm 7 — Sonuç ve Eve Götürülecek 5 Temel Ders

1. **Korelasyon + Esnek Model = Ekstrapolasyon Tuzağı:** Standart PFI, PDP ve ICE; özellikler bağımsızsa ya da model doğrusalsa sorunsuz çalışır, ancak korelasyonlu veride Random Forest ve YSA gibi esnek modelleri yanıltır.
2. **Bedava Özellik Önemi Yoktur:** Güvenilir ölçüm için mutlaka en az bir ek model maliyeti (yeniden eğitim veya koşullu dağılım modeli) ödenmelidir.
3. **Telafi Etkisini Unutmayın:** LOFO ve koşullu yöntemler korelasyonlu ikiz özelliklerin ikisini birden düşük gösterir; gerçek toplam katkıyı görmek için ilişkili özellikleri **grup halinde** çıkarıp yeniden eğitin.
4. **Sıralama İçin Relearn, Hipotez Testi İçin Condition-and-Relearn:** *Permute-and-Relearn* sıralamayı düzeltir ama formal anlamlılık testlerinde yanlış pozitif üretebilir; en sağlam yöntem **Condition-and-Relearn** (veya *Model-X Knockoffs*) yaklaşımıdır.
5. **Grafiklerde GAM / Destekli ICE Kullanın:** Korelasyonlu veride standart PDP yerine veri destekli ICE aralıkları veya toplamsal model damıtma (GAM) tercih edilmelidir.
