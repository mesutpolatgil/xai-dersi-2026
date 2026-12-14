# Kısıtsız Permütasyon Ekstrapolasyona Zorlar: Hooker, Mentch ve Zhou (2021) Makalesinin Yeniden Üretimi ve California Housing Uygulaması

**Hazırlayan:** Yunus Emre Yazarlı  
**Öğrenci No:** 20269258002  
**Ders:** Açıklanabilir Yapay Zeka (XAI) — 2026 Güz  
**İlgili Kitap Bölümleri (Molnar):** Bölüm 23 (*Permutation Feature Importance — PFI*) ve Bölüm 24 (*Leave-One-Feature-Out — LOFO Importance*)  
**Yapı:** Kısım 1 — Makale Yeniden Üretimi (Ana Odak) | Kısım 2 — Kendi Gerçek Dünya Verimizde Uygulama (California Housing)  
**Ödev Seçeneği:** Seçenek 2 — Kıyaslama (*Benchmarking*) (Seçenek 1 kapsamındaki çöküş/ekstrapolasyon mekanizması dâhil)

---

## 1. Yeniden Üretilen Hakemli Makale Künyesi ve Seçim Gerekçesi

* **Tam Künye:** Hooker, G., Mentch, L., & Zhou, S. (2021). *Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance.* **Statistics and Computing**, 31(6), Article 82.
* **DOI:** [https://doi.org/10.1007/s11222-021-10057-z](https://doi.org/10.1007/s11222-021-10057-z)
* **Yayın Bilgisi:** Geliş: 10 Şubat 2021 | Kabul: 9 Ekim 2021 | Çevrimiçi Yayın: 29 Ekim 2021 | Yayıncı: Springer Nature (Açık Erişim, CC BY 4.0). *(Not: Çalışma hakemli dergide yayımlanmadan önce "Please Stop Permuting Features: An Explanation and Alternatives" preprint başlığıyla dolaşıma girmiştir.)*

**Seçim Gerekçesi (Seçenek 2 — Kıyaslama):**  
Molnar'ın *Interpretable Machine Learning* kitabında ardışık olarak ele alınan **Bölüm 23 (PFI)** ve **Bölüm 24 (LOFO)** yöntemleri, özellik önemini ölçmek için iki farklı felsefe sunar. Kısıtsız PFI (*Permute-and-Predict*, Breiman 2001; Fisher, Rudin & Dominici 2019) mevcut modeli yeniden eğitmediği için hesaplama açısından ucuzdur ($O(N)$); ancak özellikler korelasyonlu olduğunda esnek modelleri (Random Forest, Yapay Sinir Ağları) eğitim verisinin hiç bulunmadığı bölgelerde **ekstrapolasyona** zorlar ve korelasyonlu özelliklerin önemini yapay olarak şişirir. Hooker, Mentch ve Zhou (2021), bu zafiyeti teorik ve deneysel olarak kanıtlamakta ve ekstrapolasyondan kaçınan alternatifleri (Koşullu PFI, LOFO/LOCO, *Permute-and-Relearn*, *Condition-and-Relearn*) kıyaslayarak **"bedava özellik önemi yoktur"** (*there is no free variable importance*) ilkesini ortaya koymaktadır.

---

## 2. Yöntem Tanımları ve Matematiksel Çerçeve (Teorem 1–3)

Karesel kayıp $L(y_i, \hat{y}_i) = (y_i - \hat{y}_i)^2$ altında makalede karşılaştırılan beş özellik önemi ölçümü (burada kayıp artışını pozitif gösteren standart işaretle; ortalama veya toplam ölçeğinde):

| Yöntem | Notasyon | Tanım | Ek Model | Molnar Bölümü |
| :--- | :---: | :--- | :---: | :---: |
| Kısıtsız PFI | $VI_j^\pi$ | $\sum_i [L(y_i, f(x_i^{\pi,j})) - L(y_i, f(x_i))]$ | Yok | Bölüm 23 |
| Koşullu PFI | $VI_j^C$ | $\sum_i [L(y_i, f(x_i^{c,j})) - L(y_i, f(x_i))]$, $x_{ij}^{c,j} \sim P(X_j \mid X_{-j})$ | Koşullu dağılım | Bölüm 23.3 |
| LOFO / LOCO | $VI_j^D$ | $\sum_i [L(y_i, f_{-j}(x_{i,-j})) - L(y_i, f(x_i))]$ | $p$ yeniden eğitim | Bölüm 24 |
| Permute-and-Relearn | $VI_j^{\pi L}$ | $\sum_i [L(y_i, f_{\pi,j}(x_i)) - L(y_i, f(x_i))]$ | $p$ yeniden eğitim | Bölüm 24 ilişkili |
| Condition-and-Relearn | $VI_j^{CL}$ | $\sum_i [L(y_i, f_{c,j}(x_i)) - L(y_i, f(x_i))]$ | Koşullu + $p$ eğitim | Bölüm 23.3 + 24 |

> **Önemli Tanım Notu:** Makalenin 5. bölümündeki tanımlara sadık olarak $VI_j^{\pi L}$ ve $VI_j^{CL}$'de yeni model sırasıyla $(y, X^{\pi,j})$ ve $(y, X^{c,j})$ üzerinde eğitilir, ancak kayıp **orijinal $x_i$** gözlemleri üzerinde değerlendirilir. (Makalenin metninde $VI^D, VI^{\pi L}, VI^{CL}$ formüllerinde çıkarma sırası yazım hatasıyla ters yazılmıştır; biz kayıp artışını pozitif ölçen tutarlı işareti kullanıyoruz.)

### 2.1 Denklem (2) Veri Üretim Süreci
$$y_i = x_{i1} + x_{i2} + x_{i3} + x_{i4} + x_{i5} + 0x_{i6} + 0.5x_{i7} + 0.8x_{i8} + 1.2x_{i9} + 1.5x_{i10} + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, 0.1^2)$$
Her $x_{ij}$ marjinal olarak $\text{Uniform}(0,1)$ dağılımlıdır; $x_3, \dots, x_{10}$ bağımsız iken yalnızca $(x_1, x_2)$ bir Gaussian copula ($\rho$) ile bağlanır. Teorik önem sıralaması (`1` = en önemsiz, `10` = en önemli): $x_6=1, x_7=2, x_8=3, x_1\dots x_5=6.0, x_9=9, x_{10}=10$.

### 2.2 Teorem 1, 2 ve 3
* **Teorem 1 (Doğrusal Model — OLS):** $f(x) = \hat{\beta}_0 + \sum_{j=1}^p \hat{\beta}_j x_j$ için
  $$\mathbb{E}_\pi\left[VI_j^\pi\right] = 2 \hat{\beta}_j^2 \sum_{i=1}^N (x_{ij} - \bar{x}_j)^2$$
  Doğrusal model tüm uzayda sabit $\hat{\beta}_j$ eğimine sahip olduğundan kısıtsız PFI korelasyondan ($\rho$) etkilenmez.
* **Teorem 2 (Popülasyon Eşdeğerliği):** Karesel kayıpta $x_j^* \perp y \mid x_{-j}$ koşulunu sağlayan dört alternatif aynı popülasyon hedefini tahmin eder:
  $$VI_j^C = VI_j^D = VI_j^{\pi L} = VI_j^{CL} = \mathbb{E}_{y,x}\left[(f(x) - f_{-j}(x_{-j}))^2\right]$$
* **Teorem 3 (Doğrusal Modelde Telafi Etkisi ve Yeniden Üretim Bulgumuz):** $\delta_{ij} = x_{ij} - \hat{\gamma}_{0j} - x_{i,-j}\hat{\gamma}_j$ ($x_j$'nin $x_{-j}$ üzerine OLS regresyon artığı) olmak üzere makale metni $2 VI_j^D = \mathbb{E}_\pi[VI_j^{\pi L}] = \mathbb{E}[VI_j^{CL}] = 2 \hat{\beta}_j^2 \sum_i \delta_{ij}^2 + o(1)$ yazmaktadır. Ancak makalenin Ek (*Appendix*) bölümündeki ispat $VI_j^D = \hat{\beta}_j^2 \sum_i \delta_{ij}^2$ ve $\mathbb{E}_\pi f^{\pi,j}(x) = f_{-j}(x) + o_p(1/N)$ sonucunu verir; dolayısıyla ispat ve sayısal doğrulamamız:
  $$2 VI_j^D = 2\mathbb{E}_\pi\left[VI_j^{\pi L}\right] = 2\mathbb{E}\left[VI_j^{CL}\right] = 2 \hat{\beta}_j^2 \sum_{i=1}^N \delta_{ij}^2 + o(1), \qquad \mathbb{E}\left[VI_j^C\right] = 2 \hat{\beta}_j^2 \sum_{i=1}^N \operatorname{Var}(x_{ij} \mid x_{i,-j})$$
  eşitliğini göstermektedir (makale ifadesinde $VI_j^{\pi L}$ ve $VI_j^{CL}$ önündeki $2$ çarpanı eksik görünmektedir).

---

## 3. Kısım 1 — Makale Yeniden Üretim Deneyleri ve Bulgular (Hooker, Mentch & Zhou, 2021)

### 3.1 Ayar Karşılaştırma Özeti (Makale vs. Bizim Çalışmamız)

| Deney | Makale Ayarı (R) | Bizim Ayarımız (Python / scikit-learn) |
| :--- | :--- | :--- |
| Şekil 1 | $N=2000$, 10–50 simülasyon, `randomForest` (OOB + $VI^\pi$), `nnet` (20 nöron), OLS | $N=2000$, 20 simülasyon, RF (200 ağaç, `max_features=1/3`, `min_samples_leaf=5`), MLP (20 nöron, `logistic`, `lbfgs`, `alpha=0`), OLS; OOB atlandı |
| Şekil 2 (Sol) | $\beta_1=\beta_2=0.8$, $N=2000$, 20 simülasyon, 7 $\rho$ değeri | Aynı $\beta$, $N$, 20 simülasyon, aynı 7 $\rho$ değeri |
| Teorem 1 & 3 | Analitik ispat (OLS) | $N=2000$, $\rho=0.9$, 5 tekrar, SSE ölçeği (50/20 Monte Carlo) |
| Şekil 4 & 5 | $y=x_1+\epsilon$ ($\sigma=0.05$), $N=200$, $\rho=0.9$, 100 tekrar | Aynı parametreler, 100 tekrar, RF (`max_features=1`) & MLP |
| Şekil 7 | $N=200$, 10 simülasyon, $\rho\in\{0, 0.9\}$, 5 ölçüm | Aynı parametreler, 10 simülasyon (RF: 100 ağaç) |
| Şekil 9 | UCI saatlik Bike, $\log(\text{cnt})$, "14 özellik", OOB vs $VI^{\pi L}$ | UCI `hour.csv` (17.379 satır), $\log(\text{cnt})$, 12 sızıntısız özellik, %30 test PFI vs $VI^{\pi L}$ & LOFO |

### 3.2 Şekil 1 Yeniden Üretimi ($\rho = 0.0$ vs $\rho = 0.9$)

| Özellik | $\beta_j$ | Teorik Sıra | RF ($\rho=0$) | NN ($\rho=0$) | LM ($\rho=0$) | RF ($\rho=0.9$) | NN ($\rho=0.9$) | LM ($\rho=0.9$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`x1`** | 1.0 | 6.0 | 6.05 | 6.20 | 6.15 | **8.25** | 6.00 | 6.05 |
| **`x2`** | 1.0 | 6.0 | 6.40 | 6.20 | 6.15 | **8.15** | 5.95 | 5.80 |
| `x3`–`x5` (ort.) | 1.0 | 6.0 | 5.85 | 5.87 | 5.90 | **5.00** | 6.02 | 6.05 |
| `x6` / `x7` / `x8` | 0 / 0.5 / 0.8 | 1 / 2 / 3 | 1 / 2 / 3 | 1 / 2 / 3 | 1 / 2 / 3 | 1 / 2 / 3 | 1 / 2 / 3 | 1 / 2 / 3 |
| **`x9`** | 1.2 | 9.0 | 9.00 | 9.00 | 9.00 | **7.60** | 9.00 | 9.00 |
| `x10` | 1.5 | 10.0 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |

$\rho = 0.9$ iken Random Forest'ta $x_1$ (`8.25`) ve $x_2$ (`8.15`) ortalama `8.20` sırasına yükselerek kendileriyle eşit katsayılı $x_3$–$x_5$'i (`5.00`) ve daha yüksek katsayılı $x_9$'u (`7.60`) geride bırakmaktadır. Doğrusal model (`5.93`) Teorem 1 ile uyumlu olarak sabit kalmıştır.

![Şekil 1 Yeniden Üretimi](figures/fig1_repro.png)

### 3.3 Şekil 2 (Sol) Yeniden Üretimi ($\beta_1 = \beta_2 = 0.8$, Teorik Sıra = 4.0)

| Korelasyon ($\rho$) | RF Sırası | NN Sırası | LM Sırası | RF $\Delta\text{MSE}$ | NN $\Delta\text{MSE}$ | LM $\Delta\text{MSE}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `3.88` | `4.00` | `3.82` | `0.0608` | `0.1072` | `0.1064` |
| `0.10` | `4.40` | `3.92` | `4.00` | `0.0722` | `0.1067` | `0.1063` |
| `0.25` | `4.78` | `3.92` | `3.90` | `0.0870` | `0.1067` | `0.1068` |
| `0.35` | `5.00` | `4.10` | `4.05` | `0.0932` | `0.1071` | `0.1067` |
| `0.50` | `5.88` | `4.12` | `4.12` | `0.1052` | `0.1076` | `0.1067` |
| `0.75` | `6.62` | `4.08` | `3.98` | `0.1185` | `0.1070` | `0.1075` |
| **`0.90`** | **`6.82`** | `4.05` | `4.00` | **`0.1229`** | `0.1075` | `0.1079` |

Korelasyon arttıkça RF'de $x_1, x_2$'nin ortalama sırası `3.88`'den `6.82`'ye (ve $\Delta\text{MSE}$ `0.0608`'den `0.1229`'a, iki katına) yükselmektedir.

![Şekil 2 Yeniden Üretimi](figures/fig2_repro.png)

### 3.4 Teorem 1 ve Teorem 3 Sayısal Doğrulaması ($N = 2000, \rho = 0.9$, 5 Tekrar, SSE Ölçeği)

| Teorem İfadesi | Teorik Ortalama | Deneysel Ortalama | Deneysel / Teorik Oran |
| :--- | :---: | :---: | :---: |
| Teorem 1: $\mathbb{E}[VI_1^\pi] = 2\hat{\beta}_1^2 \sum(x_1-\bar{x}_1)^2$ | `333.60` | `333.95` | **`1.0011`** |
| Teorem 3: $2 \cdot VI_1^D = 2\hat{\beta}_1^2 \sum \delta_1^2$ | `67.92` | `67.92` | **`1.0000`** |
| Teorem 3 (Ek ispatı): $2 \cdot \mathbb{E}[VI_1^{\pi L}] = 2\hat{\beta}_1^2 \sum \delta_1^2$ | `67.92` | `68.23` | **`1.0046`** |
| Teorem 3 (Ek ispatı): $2 \cdot \mathbb{E}[VI_1^{CL}] = 2\hat{\beta}_1^2 \sum \delta_1^2$ | `67.92` | `66.57` | **`0.9801`** |
| Teorem 3: $\mathbb{E}[VI_1^C] = 2\hat{\beta}_1^2 \sum \operatorname{Var}(x_1 \mid x_2)$ | `68.22` | `67.92` | **`0.9960`** |

Tüm oranlar `1.00` civarındadır ve Ek'teki ispatın $VI_1^{\pi L}$ ile $VI_1^{CL}$ için de $2$ çarpanını gerektirdiğini nicel olarak doğrular.

### 3.5 Şekil 4 ve Şekil 5 Yeniden Üretimi ($y = 1.0 x_1 + 0.0 x_2 + \epsilon$, 100 Tekrar)

* **Random Forest (Şekil 4):** Gerçek etkisi sıfır olan $x_2$ için kısıtsız PFI **$VI_2^\pi = 0.0211 \pm 0.0039$** sahte önem üretir (gerçek sinyal $x_1$'in $VI_1^\pi = 0.0777 \pm 0.0081$ değerinin %27'si). Buna karşılık ekstrapolasyon yapmayan **Koşullu PFI** $VI_2^C = 0.0010 \pm 0.0004$ ve **LOFO** $VI_2^D = -0.0005 \pm 0.0002$ (kırpmasız raporlanmıştır) ile $x_2$'nin etkisizliğini doğru yakalar.
* **Yapay Sinir Ağı (Şekil 5):** 100 MLP modeli arasındaki standart sapma (SD), verinin yoğun olduğu diyagonal boyunca ortalama **`0.0055`** iken boş köşelerde **`0.0287`**'ye (yaklaşık **5.2 kat**, maksimum `0.0298`) yükselmektedir.

![Şekil 4 Yeniden Üretimi](figures/fig4_repro.png)
![Şekil 5 Yeniden Üretimi](figures/fig5_repro.png)

### 3.6 Şekil 7 Yeniden Üretimi ($N = 200$, 10 Simülasyon, $\rho = 0.9$, $x_1$ ve $x_2$ Ortalama Sırası)

| Model | $VI^\pi$ (Kısıtsız PFI) | $VI^C$ (Koşullu PFI) | $VI^D$ (LOFO) | $VI^{\pi L}$ (Permute-Relearn) | $VI^{CL}$ (Condition-Relearn) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **`8.75`** | `4.35` | `4.30` | `5.45` | `4.45` |
| **Yapay Sinir Ağı** | `6.15` | `2.75` | `5.10` | `3.15` | `2.55` |
| **Doğrusal Model** | `5.95` | `2.75` | `2.65` | `2.70` | `2.85` |

RF'de kısıtsız PFI $x_1, x_2$'yi `8.75`'e şişirirken dört alternatifin tamamı telafi etkisiyle `4.30`–`5.45` aralığına düşürmektedir.

![Şekil 7 Yeniden Üretimi](figures/fig7_repro.png)

### 3.7 Şekil 9 Yeniden Üretimi: Makalenin Gerçek Verisi — UCI Saatlik Bike Sharing (`hour.csv`)

UCI `hour.csv` ($17{.}379$ satır, 12 özellik, hedef $\log(\text{cnt})$) üzerinde Random Forest test **$R^2 = 0.9157$** ($\text{MSE} = 0.1864$) elde etmiştir. `temp` ile `atemp` arasındaki korelasyon **$r = 0.9877$**'dir; `temp` permütasyonu medyan 1-NN uzaklığını **2.38 katına** çıkarır ve test noktalarının **%30.7'sini** 99. persentil dışına atar.

| Özellik | PFI $\Delta\text{MSE}$ | Relearn ($VI^{\pi L}$) $\Delta\text{MSE}$ | LOFO ($VI^D$) $\Delta\text{MSE}$ | PFI Sırası | Relearn Sırası | LOFO Sırası |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hr` | `2.9030` | `1.1746` | `1.1665` | 12 | 12 | 12 |
| `workingday` | `0.1973` | `0.0605` | `0.1005` | 11 | 11 | 11 |
| **`yr`** | `0.1029` | `0.0335` | `0.0672` | **10** | **10** | **10** |
| **`temp`** | **`0.0916`** | **`-0.0010`** | **`0.0266`** | **9** | **1** | **1** |
| **`atemp`** | **`0.0740`** | **`-0.0008`** | **`0.0323`** | **8** | **2** | **2** |
| `hum` | `0.0563` | `0.0045` | `0.0397` | 7 | 5 | 6 |
| `weekday` | `0.0443` | `0.0203` | `0.0540` | 6 | 9 | 9 |
| `season` | `0.0385` | `0.0090` | `0.0434` | 5 | 7 | 7 |
| `mnth` | `0.0274` | `0.0074` | `0.0368` | 4 | 6 | 5 |
| `weathersit` | `0.0252` | `0.0090` | `0.0450` | 3 | 8 | 8 |
| `windspeed` | `0.0057` | `0.0015` | `0.0335` | 2 | 3 | 4 |
| `holiday` | `0.0013` | `0.0020` | `0.0329` | 1 | 4 | 3 |

Makalenin Şekil 9 bulgusuyla güçlü biçimde örtüşerek, `temp` (ve `atemp`) kısıtsız PFI'da en önemli özellikler arasında (**9. ve 8. sıra**) görünürken, yeniden eğitimde (**1. ve 2. sıra**) en alt sıraya gerilemektedir; çünkü biri çıkarıldığında diğeri ($r=0.988$) bilginin neredeyse tamamını taşır. Buna karşılık `yr`, `weekday` ve `weathersit` yeniden eğitimde yüksek sıralarını korur veya yükseltir.

![Şekil 9 UCI Bike Yeniden Üretimi](figures/fig9_bike_repro.png)

---

## 4. Kısım 2 — Kendi Gerçek Dünya Verimizde Uygulama (California Housing)

Makalede kanıtlanan ekstrapolasyon ve telafi etkisini kendi seçtiğimiz zorlu bir gerçek dünya verisinde doğrulamak için **California Housing** (Pace & Barry, 1997; $N = 20{.}640$, 8 özellik, %70 eğitim / %30 test) kullanılmıştır. Random Forest modeli (`n_estimators=300`, `max_features=1/3`, `min_samples_leaf=3`) test setinde **$R^2 = 0.8187$**, **$\text{RMSE} = 0.4942$** ($\text{MSE} = 0.2442$) elde etmiştir.

Veri setinde iki güçlü korelasyon çifti bulunur: `Latitude`–`Longitude` ($r = -0.9247$) ve `AveRooms`–`AveBedrms` ($r = +0.8476$).

| Özellik | PFI $\Delta\text{MSE}$ ($\pm$ SD) | LOFO $\Delta\text{MSE}$ | Relearn ($VI^{\pi L}$) $\Delta\text{MSE}$ | PFI Sırası | LOFO Sırası | Medyan 1-NN Oranı | P99 Aşan (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MedInc` | `0.7206 ± 0.0155` | `+0.0132` | `+0.0380` | 8 | 4 | `1.34x` | `%3.8` |
| `Latitude` | `0.4056 ± 0.0069` | `+0.0858` | `+0.0933` | 7 | 7 | **`2.19x`** | **`%28.1`** |
| `Longitude` | `0.3323 ± 0.0054` | `+0.0940` | `+0.1020` | 6 | 8 | **`2.12x`** | **`%27.6`** |
| `AveOccup` | `0.2102 ± 0.0043` | `+0.0273` | `+0.0437` | 5 | 6 | `1.02x` | `%1.0` |
| `AveRooms` | `0.0767 ± 0.0018` | `-0.0035` | `+0.0051` | 4 | 3 | `1.31x` | `%4.3` |
| `HouseAge` | `0.0620 ± 0.0028` | `+0.0142` | `+0.0250` | 3 | 5 | `1.14x` | `%2.2` |
| `AveBedrms` | `0.0123 ± 0.0009` | `-0.0052` | `+0.0043` | 2 | 1 | `1.06x` | `%2.6` |
| `Population` | `0.0069 ± 0.0007` | `-0.0038` | `+0.0056` | 1 | 2 | `1.08x` | `%2.1` |

* **PFI vs LOFO & Relearn Farkı:** Kısıtsız PFI, `Latitude` (`0.4056`) ve `Longitude` (`0.3323`) için LOFO'nun (`0.0858` ve `0.0940`) yaklaşık **4–5 katı** hata artışı üretmektedir. `AveRooms` ve `AveBedrms` ise LOFO'da hafif negatif değerler alarak çıkarıldıklarında diğer özelliklerce tamamen telafi edilebildiklerini gösterir.
* **"Evler Denizde" ve Ekstrapolasyon Ölçer:** Orijinal test verisinin eğitim setine medyan 1-NN uzaklığı `0.2859` (99. persentil eşiği `0.9859`) iken, `Latitude` permütasyonu bu uzaklığı **2.19 katına** çıkarır ve test noktalarının **%28.1'i** 99. persentil sınırının dışına (Pasifik Okyanusu ve eyalet dışı çöl bölgelerine) taşar.

![California Housing Evler Denizde Haritası](figures/p1_map.png)
![California Housing Ekstrapolasyon Ölçer](figures/p1_extrap.png)
![California Housing Üçlü Kıyaslama](figures/fig_cal_compare.png)

---

## 5. Makaleyle Uyum, Uyumsuzluklar, Sınırlar ve Sapmalar

### 5.1 Uyum ve Uyumsuzluk Tartışması
* **Güçlü Uyum:** Random Forest üzerindeki tüm ana bulgular (Şekil 1, Şekil 2, Şekil 4, Şekil 7, Şekil 9 `temp` çöküşü) ve YSA'nın köşe varyans artışı (Şekil 5) makaleyle birebir uyumlu biçimde yeniden üretilmiştir.
* **YSA Sıralama Farkı:** Şekil 1 ve Şekil 2'de `scikit-learn` `lbfgs`-MLP (`alpha=0.0`, `max_iter=2000`) doğrusal veri üretim sürecine çok düzgün yakınsadığı için neredeyse doğrusal model gibi davranmış (`NN_rho09` = `5.98`, Şekil 2 = `4.05`), R'daki `nnet` gibi sıralama şişmesi üretmemiştir. Bu durum YSA'daki sıralama şişmesinin optimizasyon/eğitim prosedürüne duyarlı olduğunu göstermektedir; makalenin kendisi de YSA için asıl etkinin artan varyans (Şekil 5) olduğunu vurgular.
* **Teorem 3 Bulgusu:** Sayısal doğrulamamız, makalenin Teorem 3 ifadesinde $VI^{\pi L}$ ve $VI^{CL}$ önündeki $2$ çarpanının eksik kaldığını, ancak Ek'teki ispatın doğru olduğunu ortaya koymuştur.

### 5.2 Yöntemsel Sınırlar
1. **Bölüm 5.1 — Yeniden Eğitimin Sınırı (Mentch & Zhou, 2020):** *Permute-and-Relearn* ($VI^{\pi L}$) sıralama yanlılığını giderse de, formal hipotez testlerinde koşullu bağımsız gürültü özelliklerini nominal $\alpha = 0.05$ düzeyinin çok üzerinde yanlış biçimde "anlamlı" bulabilir. Yazarlar bu nedenle **Condition-and-Relearn ($VI^{CL}$)** yaklaşımını altın standart olarak önerir.
2. **Telafi Etkisi:** LOFO ve koşullu yöntemler korelasyonlu iki özelliğin ikisini birden düşük gösterir; gerçek önemi görmek için korelasyonlu çiftlerin **grup halinde** çıkarılıp yeniden eğitilmesi gerekir.
3. **Koşullu Dağılım ve Maliyet:** Gerçek veride $P(X_j \mid X_{-j})$ bilinmez ve tahmini (ör. *Model-X knockoffs*) ek modelleme gerektirir; LOFO/Relearn ise $p$ adet ek model eğitimi maliyetine sahiptir.

### 5.3 Makaleden Sapmalarımız
* R (`randomForest`, `nnet`) yerine Python (`scikit-learn`) kullanılmıştır.
* `scikit-learn`'de OOB permütasyon önemi yerleşik olmadığından Şekil 1'de OOB serisi atlanmış, Şekil 9'da OOB yerine ayrılmış %30 test seti PFI ($VI^\pi$) kullanılmıştır.
* UCI `hour.csv`'de sızıntı yaratmayan 12 öznitelik kullanılmıştır (makale listesini vermeden "14 özellik" demektedir).
* Simülasyon tekrar sayıları: Şekil 1 (20), Şekil 2 (20), Şekil 4–5 (100), Şekil 7 (10, RF 100 ağaç).

---

## 6. Kaynakça

* Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
* Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2(2–3), 113–127. https://doi.org/10.1007/s13748-013-0040-3
* Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research*, 20(177), 1–81.
* Hooker, G., Mentch, L., & Zhou, S. (2021). Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance. *Statistics and Computing*, 31(6), Article 82. https://doi.org/10.1007/s11222-021-10057-z
* Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-Free Predictive Inference for Regression. *Journal of the American Statistical Association*, 113(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
* Mentch, L., & Hooker, G. (2016). Quantifying uncertainty in random forests via confidence intervals and hypothesis tests. *Journal of Machine Learning Research*, 17(26), 1–41.
* Molnar, C. (2025). *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable* (Ch. 23–24). https://christophm.github.io/interpretable-ml-book/
* Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291–297. https://doi.org/10.1016/S0167-7152(96)00140-X
* Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A. (2008). Conditional variable importance for random forests. *BMC Bioinformatics*, 9(1), 307. https://doi.org/10.1186/1471-2105-9-307
