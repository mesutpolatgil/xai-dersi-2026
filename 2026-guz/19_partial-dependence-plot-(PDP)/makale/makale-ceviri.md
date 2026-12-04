<style>
body, .markdown-body { font-family: "Times New Roman", serif; font-size: 12pt; color: black; }
h1, h2, h3, h4 { font-family: "Times New Roman", serif; font-size: 14pt; color: black; }
table { border-collapse: collapse; font-size: 12pt; }
table th, table td { border: 1px solid black; padding: .2em .4em; }
table th { background-color: #1c5860; color: white; }
table tbody tr:nth-child(even) { background-color: #edf4f3; }
img { max-width: 100%; height: auto; }
</style>

Scientific Reports (2026) 16, 24524   ·   DOI 10.1038/s41598-026-64655-w

# Atık cam içeren yenilikçi ve sürdürülebilir beton: basınç dayanımının açıklanabilir makine öğrenmesiyle tahmini

Abdelrahman Shams¹, Suhaib Rasool Wani², Eman Mousa¹ ve Abdelrahman Kamal Hamed¹˒³

¹ Horus Üniversitesi, Mühendislik Fakültesi, İnşaat Mühendisliği Bölümü, Yeni Dimyat 34517, Mısır. ² CGC Üniversitesi, İleri Araştırma ve Yenilik Merkezi, Mohali 140307, Hindistan. ³ Tanta Üniversitesi, Mühendislik Fakültesi, Sulama ve Hidrolik Mühendisliği Bölümü, Tanta 31733, Mısır. İletişim: akamal@horus.edu.eg

## Özet

Atık cam içeren sürdürülebilir beton, çimento üretiminin ve doğal agrega kaynaklarının tükenmesinin çevresel etkilerini azaltmak için umut verici bir çözümdür. Bu karışımları en iyi şekilde tasarlamak ve yapısal güvenilirliği sağlamak için basınç dayanımının (CS) doğru tahmin edilmesi gerekir. Bu çalışmada, cam tozu (GP) ve cam kumu (GS) içeren betonun basınç dayanımını tahmin etmek üzere beş model geliştirildi ve ızgara aramasıyla eniyilendi: rastgele orman (RF), k-en yakın komşu (KNN), uyarlamalı artırma (AdaBoost), LightGBM ve XGBoost. Toplam 270 deneysel gözlemden oluşan veri kümesinde sekiz girdi kullanıldı: kür süresi, çimento, cam tozu, cam kumu, su, yoğunluk, kum ve bazalt. Test aşamasında en iyi sonucu LightGBM verdi. Belirleme katsayısı R² = 0,964, ortalama karesel hatanın karekökü ise RMSE = 2,05 MPa oldu. Onu XGBoost (R² = 0,955) ve RF (R² = 0,953) izledi. KNN ve AdaBoost’un başarımı görece düşüktü. SHAP analizi ve kısmi bağımlılık grafikleri (PDP), tahminlerde en etkili değişkenlerin kür süresi ve çimento miktarı olduğunu, su ve cam tozunun ise dayanımla negatif ilişki gösterdiğini ortaya koydu. LightGBM modeli, basınç dayanımını hızla tahmin etmek ve sürdürülebilir beton karışımlarının tasarımına destek olmak için bir grafik kullanıcı arayüzüne aktarıldı.

Anahtar kelimeler: Basınç dayanımı, makine öğrenmesi, sürdürülebilir beton, Shapley analizi, LightGBM.

## Araştırmanın arka planı

Küresel inşaat sektörü, altyapıya yönelik artan talebi karşılarken çevresel etkisini de azaltma baskısıyla karşı karşıyadır. Betonun temel bileşenlerinden biri olan çimentonun üretimi, insan faaliyetlerinden kaynaklanan küresel karbondioksit emisyonlarının yaklaşık %7–8’inden sorumludur. Doğal agregaların sürekli çıkarılması da sınırlı jeolojik kaynakları tüketir [1, 2]. Kullanım sonrası atık camın (WG) geri dönüştürülebilirliği ve puzolanik potansiyeli yüksek olmasına rağmen her yıl milyonlarca ton cam düzenli depolama sahalarına gönderilir. Bu sorunlar, yapısal performansı korumak veya iyileştirmek üzere atıkları işlevsel bir bileşen olarak kullanan sürdürülebilir beton teknolojilerine geçişi hızlandırmıştır [3].

Cam tozu ya da cam kumu olarak işlenen atık cam, geleneksel bağlayıcıların ve doğal agregaların bir bölümünün yerini alabilir. Deneysel araştırmalara göre çimentonun uygun oranlarda ince öğütülmüş cam tozuyla ikamesi basınç dayanımını artırabilir, geçirgenliği düşürebilir ve zararlı alkali–silika reaksiyonlarını sınırlayabilir [4, 5]. Camın içerdiği yüksek orandaki amorf silika, kalsiyum hidroksitle puzolanik reaksiyona girerek ikincil kalsiyum silikat hidrat (C–S–H) jeli oluşturur. Böylece agrega ile çimento hamuru arasındaki geçiş bölgesi sıkılaşır, gözenek yapısı incelir ve betonun dayanıklılığı ile mekanik performansı iyileşir [6, 7].

Camın etkisi doğrusal değildir. Tane boyutu dağılımına, kür koşullarına, kimyasal katkılara ve diğer tamamlayıcı bağlayıcılarla etkileşimlere bağlıdır. Yaşam döngüsü değerlendirmeleri, atık camın hem toz hem de taneli agrega olarak kullanılmasının klinker talebini ve depolamaya giden cam miktarını düşürdüğünü, böylece geleneksel karışımlara göre küresel ısınma potansiyelini azalttığını göstermektedir. Çimento ve doğal agreganın bir bölümünün geri dönüştürülmüş camla ikamesi, hammaddenin elde edilmesinden ömrünün sonuna kadar betonun CO₂ emisyonunu ve karbon ayak izini azaltarak döngüsel kullanımı destekler [8, 9].

Geleneksel beton karışım tasarımı büyük ölçüde zaman ve kaynak gerektiren tekrarlı deneylere dayanır. Ampirik regresyon modelleri tahmini basitleştirir. Ancak özellikle atık cam gibi alışılmadık malzemelerde betonun davranışını belirleyen çok değişkenli etkileşimleri açıklamakta yetersiz kalabilir [10, 11]. Makine öğrenmesi (ML), deneysel verilerdeki karmaşık ve doğrusal olmayan ilişkileri belirleyerek beton özelliklerinin daha doğru ve verimli tahmin edilmesini sağlar [12–14].

## İlgili çalışmalar

Temelde amorf silikadan (%70–74 SiO₂) oluşan ince öğütülmüş atık cam tozu (WGP), tane boyutu yaklaşık 75 μm’nin altına indiğinde belirgin puzolanik etkinlik gösterir. Kalsiyum hidroksitle tepkimeye girerek ek C–S–H jeli oluşturur [15, 16]. Çimentonun %10–20’si cam tozuyla değiştirildiğinde tanelerin daha sıkı yerleşmesi ve puzolanik reaksiyonlar sayesinde basınç dayanımı artabilmektedir [17–20]. Daha yüksek oranlarda çimento miktarının ve hidratasyon hızının azalması dayanımı genellikle düşürür. Puzolanik reaktivitesi sınırlı iri cam taneleri ise alkali–silika reaksiyonunu (ASR) teşvik edebilir [21–24]. Doğal ince agreganın makul oranlarda cam kumuyla ikamesi de betonun mekanik performansını korurken çevresel etkisini azaltabilir [25–28].

Makine öğrenmesi, deneysel verilerdeki doğrusal olmayan ilişkileri belirleyerek bu tür karmaşık karışımların özelliklerini tahmin etmeyi kolaylaştırır [12–14]. Ancak birçok başarılı model bir “kara kutu” gibi çalışır ve girdilerin tahminleri hangi yönde etkilediğini açıklamaz. Açıklanabilir yapay zekâ (XAI) yöntemlerinden Shapley toplamsal açıklamaları (SHAP) ve kısmi bağımlılık grafikleri (PDP), değişkenlerin göreli önemini ve karışım bileşenlerinin tahmin edilen özelliklerle ilişkisini inceleme olanağı verir.

Yaşam döngüsü çalışmalarına göre camın işlenmesi ve öğütülmesi için gereken enerji hesaba katıldığında bile bir ton çimentonun cam tozuyla ikamesi karbondioksit emisyonunu yaklaşık 0,8–0,9 ton azaltabilir [29, 30]. Depolama gereksinimindeki azalma ve doğal agrega kaynaklarının korunmasıyla birlikte bu kullanım, döngüsel ekonomi ilkelerine uygun bir yapı üretim yolu sunar.

## Esnek hesaplama yöntemlerinin uygulanması

Son yirmi yılda algoritmaların gelişmesi ve deneysel verilerin artması, beton özelliklerinin tahmininde açıklanabilir yapay zekâ uygulamalarını yaygınlaştırmıştır. İlk çalışmalar yapay sinir ağlarına (ANN) odaklanmıştır. Bu ağlar, karışım oranları ile dayanım arasındaki doğrusal olmayan ilişkileri geleneksel ampirik modellerden daha iyi yansıtmıştır. Yeh [10], büyük bir veri kümesiyle eğittiği çok katmanlı algılayıcıyla alışılmış formüllere göre belirgin biçimde düşük tahmin hataları elde etmiştir. Daha sonraki araştırmalarda ağ mimarisi ve eğitim stratejileri geliştirilmiştir [31–33].

Destek vektör makineleri (SVM), rastgele ormanlar ve gradyan artırma yöntemleri de özellikle küçük ve orta büyüklükteki veri kümelerinde, doğrusal olmayan ilişkileri işleyebilmeleri sayesinde başarılı sonuçlar vermiştir [12, 34]. Birden fazla tahmin modelini birleştiren topluluk yöntemleri, özellikle RF, dayanıklı ve yorumlanabilir olmalarıyla öne çıkmış, çoğu zaman tek başına çalışan ANN ve SVM modellerini geçmiştir [35, 36]. XGBoost ve CatBoost ise düzenlileştirme ve verimli hesaplama sayesinde doğruluğu artırıp aşırı uyumu azaltabilmektedir [14, 37].

Hiperparametrelerin otomatik ayarlanmasında parçacık sürüsü optimizasyonu (PSO) ve Bayesçi optimizasyon (BO) içeren melez yaklaşımlardan da yararlanılmıştır [38, 39]. Derin öğrenmenin beton uygulamalarındaki etkinliğini veri kümelerinin büyüklüğü ve hesaplama karmaşıklığı sınırlar [40, 41]. Son çalışmaların önemli kazanımlarından biri yorumlanabilirliğe verilen önemdir. SHAP, girdilerin katkısını hem tüm model hem de tek tek tahminler düzeyinde incelemeye olanak tanır [42]. Böylece geleneksel istatistiksel analizlerin ötesinde fiziksel açıdan anlamlı ilişkiler belirlenebilir ve modellerin şeffaflığı artar [43].

## Araştırma boşluğu ve çalışmanın gerekçesi

Atık camlı betonun makine öğrenmesiyle modellenmesi görece yeni ve hızla gelişen bir alandır. Çoğu 2019 sonrasında yayımlanan çalışmalarda basınç dayanımı için R² genellikle 0,90–0,98 arasında, RMSE ise 4–6 MPa’nın altında bildirilmiştir [44–46]. RF ve gradyan artırma gibi topluluk yöntemleri, gelişmiş hiperparametre optimizasyonuyla birlikte özellikle başarılı sonuçlar verir [47]. Su/bağlayıcı oranı, çimento miktarı, kür yaşı ve cam ikame oranı dayanım için en önemli girdiler arasında gösterilmiştir [48, 49].

Bu çalışma, süregelen sınırlılıkları ele almak üzere hem cam tozu hem de cam kumu içeren betonlar için kapsamlı bir tahmin yaklaşımı önermektedir. Çalışmanın beş katkısı vardır: doğrusal olmayan ilişkileri yakalayacak beş modelin geliştirilip karşılaştırılması, hiperparametrelerin sistematik biçimde ayarlanması, birden fazla ölçütle değerlendirme yapılması, girdilerin katkı ve etkileşimlerinin genel ve yerel açıklamalarla yorumlanması ve en iyi modelin hızlı tahmin için bir grafik arayüzle kullanıma sunulması.

## Yöntem

Şekil 1, çalışmanın beş aşamalı iş akışını gösterir. İlk aşamada sekiz girdiye ait 270 gözlem derlenmiş, veriler eğitim (%70) ve test (%30) alt kümelerine ayrılmıştır. İkinci aşamada betimsel istatistikler, korelasyon ısı haritaları ve dağılım grafikleriyle verilerin özellikleri, olası çoklu doğrusal bağlantılar ve girdi–çıktı ilişkileri incelenmiştir. Bu inceleme veri kalitesinin değerlendirilmesine ve model eğitimine temel oluşturmuştur.

Üçüncü aşamada beş makine öğrenmesi algoritması kurulmuş, hiperparametreler ızgara aramasıyla ayarlanmıştır. Karşılaştırma için istatistiksel bir temel model olarak çoklu doğrusal regresyon (MLR) eklenmiştir. Dördüncü aşamada hata dağılımları, saçılım grafikleri, Taylor diyagramı ve sıralama analiziyle modellerin doğruluğu ve kararlılığı birlikte değerlendirilmiştir. Beşinci aşamada en iyi model seçilmiş, değişkenlerin tahminlere etkisi SHAP ve PDP ile yorumlanmıştır. Son olarak model, mühendislik uygulamalarında gerçek zamanlı kullanılabilecek bir grafik arayüze aktarılmıştır. Bu süreç, inşaat ve yapı mühendisliğinde tahmin doğruluğunun yanı sıra şeffaflık, yorumlanabilirlik ve kullanım kolaylığı sağlamayı amaçlar.

![Şekil 1 ](images/sekil-1.png)

Şekil 1. Çalışmanın akış şeması. Verilerin derlenmesi, istatistiksel analiz, modelleme, değerlendirme ve açıklanabilirlik aşamalarını modelin arayüze aktarılması izler.

## Veri kümesinin oluşturulması

Veriler, Shams ve arkadaşlarının [50] atık cam içeren betonların mekanik performansını incelediği deneysel çalışmadan alınmıştır. Otuz farklı karışımda Portland çimentosunun (PC) bir bölümü cam tozuyla, doğal ince agreganın bir bölümü cam kumuyla değiştirilmiştir. Her karışım üç kür yaşında (7, 28 ve 56 gün), her yaş için üç ayrı numuneyle denenmiştir. Böylece 30 karışım tasarımından 270 basınç dayanımı ölçümü elde edilmiştir. Tüm karışım miktarları ekte verilmiştir.

Tablo 1, girdilerin betimsel istatistiklerini gösterir. Çimento, cam tozu, cam kumu, doğal kum, bazalt ve su miktarları ile kür süresi geniş aralıklara yayılır. Çarpıklık değerleri, çoğu değişkenin yaklaşık simetrik olduğunu veya sınırlı çarpıklık gösterdiğini, veri kümesinde ciddi bir dengesizlik bulunmadığını düşündürür. Bu çeşitlilik, modellerin geniş bir bileşim aralığındaki ilişkileri öğrenmesine ve yeni karışımlara genelleme yapmasına yardımcı olur.

Aynı karışımdan gelen benzer numunelerin eğitim ve test kümeleri arasında bilgi sızıntısına yol açmasını önlemek için ayırma karışım düzeyinde yapılmıştır. Eğitim için 21 karışım (%70), bağımsız test için 9 karışım (%30) ayrılmıştır. Belirli bir karışıma ait tüm kür yaşları ve tekrarlar aynı alt kümede tutulmuştur.

#### Tablo 1. Girdilerin betimsel istatistikleri

| Değişken | Birim | Ortalama | Std. sapma | En az | En çok | %25 | %75 | Çarpıklık |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PC | kg/m³ | 352,00 | 38,23 | 280,0 | 400,0 | 320,0 | 380,0 | -0,63 |
| GP | kg/m³ | 48,00 | 38,23 | 0,0 | 120,0 | 20,0 | 80,0 | 0,63 |
| GS | kg/m³ | 40,53 | 69,00 | 0,0 | 204,4 | 0,0 | 68,2 | 1,43 |
| Yoğunluk | kg/m³ | 2555,17 | 79,48 | 2352,0 | 2650,0 | 2516,0 | 2618,0 | -1,05 |
| Kum | kg/m³ | 626,90 | 65,46 | 463,9 | 684,0 | 614,1 | 665,8 | -1,39 |
| Bazalt | kg/m³ | 1334,78 | 27,44 | 1290,7 | 1367,0 | 1320,7 | 1362,9 | -0,24 |
| Su | kg/m³ | 158,67 | 14,75 | 140,0 | 176,0 | 140,0 | 176,0 | -0,14 |
| Kür süresi | Gün | 30,33 | 20,11 | 7 | 56 | 7 | 56 | 0,17 |

## Keşifsel veri analizi

### Korelasyon analizi

Girdi ve çıktı değişkenlerinin birbirine bağımlılığını anlamak, uygun tahmin modelinin seçilmesine yardımcı olur. Pearson korelasyon katsayısı (r), iki değişkenin kovaryansının standart sapmalarının çarpımına bölünmesiyle hesaplanır [51].

r = cov(a, b) / (σₐ σᵦ) = Σ[(aᵢ − ā)(bᵢ − b̄)] / √{Σ(aᵢ − ā)² · Σ(bᵢ − b̄)²}     (1)

Toplamlar i = 1’den n’ye kadar alınır. n gözlem sayısını, ā ve b̄ iki değişkenin ortalamalarını gösterir. Şekil 2, sekiz bağımsız değişken ile bağımlı değişken CS arasındaki doğrusal ilişkilerin yönünü ve büyüklüğünü gösterir. PC ile GP arasındaki −1,00 korelasyon, karışım tasarımında cam tozunun doğrudan çimentonun yerini aldığını doğrular. Cam kumu ile doğal kum arasındaki −0,98 de ince agrega ikamesini yansıtır. Bu ilişkiler deneysel verilerin karışım tasarımıyla tutarlı olduğunu gösterir.

![Şekil 2 ](images/sekil-2.png)

Şekil 2. Değişkenler arasındaki Pearson korelasyonları. İlişkinin yönü hücrelerdeki katsayıların işaretinden okunabilir. Density: yoğunluk, sand: kum, basalt: bazalt, water: su, curing duration: kür süresi.

Kür süresi ile CS arasında güçlü bir pozitif korelasyon (0,72) vardır. Hidratasyon ilerledikçe C–S–H jeli oluşumu artar, mikroyapı sıkılaşır ve gözenekler arasındaki bağlantılar azalır. Bu değişimler dayanımı artırır [52]. Portland çimentosu ile CS arasındaki orta düzeyde pozitif korelasyon (0,52), çimentonun temel bağlayıcı rolünü yansıtır. Cam kumunun CS ile ilişkisi de orta düzeyde pozitiftir (0,43). Uygun gradasyona sahip cam kumu, ikame oranı uygun aralıkta kaldığında tanelerin daha sıkı yerleşmesine katkıda bulunabilir [53].

Cam tozu ile CS arasında orta düzeyde negatif korelasyon vardır (−0,52). Cam tozu çimentonun yerini aldıkça hidratasyona katılabilecek çimento miktarı azalır. İnce cam tozu puzolanik olsa da yüksek ikame oranlarında seyrelme ve daha yavaş puzolanik reaksiyonlar, özellikle erken yaşta dayanım gelişimini geciktirebilir [54, 55]. Su ile CS arasındaki zayıf negatif korelasyon (−0,22), yüksek su/çimento oranının kılcal gözenekliliği artırıp sertleşmiş matrisi zayıflatmasıyla uyumludur [56]. Kum ile CS arasındaki −0,38’lik korelasyon, fazla ince agreganın tane yerleşimini ve çimento hamurunun agrega iskeletini bağlama etkinliğini olumsuz etkileyebileceğini düşündürür.

İri agrega olarak kullanılan bazaltın CS ile orta düzeyde pozitif ilişkisi (0,35), rijit ve dayanımlı tanelerin yük aktarımını ve kenetlenmeyi iyileştirmesiyle açıklanabilir [57]. Su ile bazalt arasındaki güçlü negatif korelasyon (−0,72), değişen agrega miktarlarında işlenebilirliği korumak üzere seçilen karışım oranlarını yansıtır. Yoğunluğun çoğu değişkenle ve CS ile (0,25) ilişkisi zayıftır. Yoğun karışımlar genellikle daha az boşluk içerir, ancak bu verilerde dayanımı çimento, kür süresi ve ikame malzemeleri daha belirgin biçimde etkiler. Güçlü ve orta düzeydeki korelasyonlar, verilerin yorumlanabilir modeller için gerekli fiziksel ilişkileri içerdiğini gösterir [58].

### Dağılım özellikleri

Şekil 3’te girdiler ve hedef değişken için histogramlar, çekirdek yoğunluk tahmini (KDE) eğrileri ve uyarlanmış normal dağılımlar birlikte verilmiştir. Böylece merkezi eğilim, yayılım, çarpıklık ve basıklık incelenebilir. Çimento ve yoğunluk hafif sola çarpıktır (sırasıyla −0,629 ve −1,040). Gözlemler aralığın üst bölümünde yoğunlaşır. Cam tozu ve cam kumu sağa çarpıktır (0,629 ve 1,425). Düşük ikame oranı içeren karışımların daha sık görülmesi, yüksek oranların olası mekanik etkileri nedeniyle daha seyrek kullanılmasıyla uyumludur.

Su miktarı ve kür süresi yaklaşık simetriktir (çarpıklık −0,135 ve 0,173). Kum, bazalt ve yoğunlukta daha yüksek değerler biraz daha sık görülür. Basıklık değerleri görece dar bir aralıktadır. Aşırı sivri veya ağır kuyruklu dağılımlar gözlenmemesi, model eğitiminin kararlılığını bozabilecek ciddi dağılım sorunları bulunmadığını düşündürür.

Basınç dayanımı yaklaşık çan biçiminde dağılır. Hafif negatif çarpıklık (−0,272) ve basıklık (−0,549), normal dağılıma göre biraz daha basık bir profile işaret eder. Histogram, KDE ve teorik normal eğri arasındaki uyum, değerlerin aralığın iki ucunda aşırı kümelenmediğini gösterir. Bu dağılım, denetimli öğrenmede modelin sınırlı bir dayanım aralığına ağırlık vermeden tüm yanıt aralığındaki ilişkileri öğrenmesini kolaylaştırır. Genel olarak karışım bileşimleri çeşitlidir. Bazı girdiler orta düzeyde çarpıklık gösterse de ciddi dengesizlik veya aşırı uç değerler görülmemiştir. Veri kümesi modellerin dayanıklılığını ve genelleme yeteneğini destekleyen bir öğrenme alanı sunar.

![Şekil 3 ](images/sekil-3.png)

Şekil 3. Girdilerin ve basınç dayanımının dağılımı. Histogramlar, çekirdek yoğunluk tahmini (KDE) ve uyarlanmış normal dağılım bir arada gösterilmiştir.

![Şekil 3 (devamı) ](images/sekil-3-devam.png)

Şekil 3. Dağılımlar (devamı). Mean: ortalama, standard deviation: standart sapma, skewness: çarpıklık, kurtosis: basıklık.

## Kullanılan modellere genel bakış

Makine öğrenmesi algoritmaları genellikle denetimli, denetimsiz ve yarı denetimli öğrenme olarak sınıflandırılır [59]. Bu çalışmada hedef değişken olan basınç dayanımı her gözlem için bilindiğinden yalnızca denetimli öğrenme kullanılmıştır. Etiketli veriler, girdi özellikleri ile çıktı arasındaki ilişkilerin öğrenilmesini, yeni değerlerin tahmin edilmesini ve beton davranışındaki örüntülerin belirlenmesini sağlar.

Seçilen RF, KNN, AdaBoost, LightGBM ve XGBoost algoritmaları, yeniden örneklemeye dayalı toplulukları, örnek tabanlı öğrenmeyi ve artırma yöntemlerini temsil eder. İleri algoritmaların sağladığı kazanımı nesnel olarak ölçmek için çoklu doğrusal regresyon (MLR) istatistiksel bir karşılaştırma modeli olarak eklenmiştir [60]. RF, LightGBM ve XGBoost, beton karışımlarındaki karmaşık, çok değişkenli ve doğrusal olmayan ilişkileri öğrenmeye elverişlidir. AdaBoost daha yalın bir artırma yöntemi sunar. Parametrik olmayan KNN ise önceden belirlenmiş bir fonksiyon varsaymadan yerel veri yapısını modelleyebilir [39]. Tablo 2 bu modellerin özelliklerini karşılaştırır.

#### Tablo 2. Çalışmada kullanılan modeller

| Model ve tür | Çalışma ilkesi | Güçlü yönleri | Sınırlılıkları | Kaynak |
| --- | --- | --- | --- | --- |
| MLR · İstatistiksel regresyon | Birden çok girdiyle hedef arasındaki doğrusal denklemi en küçük kareler yöntemiyle uydurur. | Yalın, yorumlanabilir ve hesaplama açısından verimlidir. Şeffaf bir karşılaştırma temeli sağlar. | Doğrusallık varsayar. Karmaşık doğrusal olmayan etkileşimleri yakalama gücü sınırlıdır. | 61 |
| RF · Topluluk (torbalama) | Yerine koyarak çekilen örneklerle birden çok karar ağacı kurar, tahminlerini birleştirir. | Doğruluğu yüksektir. Gürültüye ve aşırı uyuma dayanıklıdır. Doğrusal olmayan ilişkileri ve karma veri türlerini işler. | Çok sayıda derin ağaç maliyetlidir. Tek bir ağaca göre yorumlanması daha zordur. | 62 |
| KNN · Örnek tabanlı | Özellik uzayındaki en yakın komşulara benzerlikten yararlanır. | Basit ve parametrik olmayan bir yöntemdir. Önceden işlev biçimi varsaymaz, yerel örüntüleri yakalar. | Ölçeklemeye ve ilgisiz değişkenlere duyarlıdır. Büyük verilerde işlem ve bellek maliyeti yüksektir. | 63 |
| AdaBoost · Topluluk (artırma) | Zayıf öğrenicileri sırayla eğitir. Sonraki turlarda yanlış sınıflanan veya hatası yüksek örneklere ağırlık verir. | Yinelemeli düzeltmelerle zayıf öğrenicileri güçlendirir. Yapılandırılmış verilerde basit ve etkilidir. | Gürültüye ve uç değerlere duyarlıdır. Gelişmiş artırma yöntemlerinin gerisinde kalabilir. | 64 |
| LightGBM · Topluluk (artırma) | Yaprak odaklı ağaç büyümesi ve histograma dayalı bölme kullanır. | Az bellekle hızlı eğitim ve yüksek doğruluk sağlar. | Uygun ayarlanmazsa aşırı uyum gösterebilir. Parametreler dikkatle seçilmelidir. | 65 |
| XGBoost · Topluluk (artırma) | Düzenlileştirme ve ikinci dereceden optimizasyon içeren gradyan artırma algoritmasıdır. | Düzenlileştirmeyle aşırı uyumu azaltır. Ölçeklenebilir ve karmaşık doğrusal olmayan problemlerde etkilidir. | Yalın modellere göre işlem yükü fazladır. Ayarlara ve gürültülü verilere duyarlıdır. | 66 |

Adil ve güvenilir bir karşılaştırma için tüm modellerin hiperparametreleri ızgara aramasıyla ayarlanmıştır. MLR için özelliklerin normalleştirilmesi, ikinci dereceden polinom açılımı, tek değişkenli özellik seçimi ve işaret kısıtı olmayan katsayılar ele alınmıştır. RF’de yanlılık ve varyansı dengelemek için ağaç sayısı (n_estimators), en büyük derinlik (max_depth) ve bölünme için gereken en az örnek sayısı (min_samples_split) ayarlanmıştır. Artırma yöntemlerinde yakınsamayı iyileştirmek ve aşırı uyumu sınırlamak üzere öğrenme oranı, tahminleyici sayısı ve ağaç derinliği eniyilenmiştir. LightGBM’ye özgü yaprak sayısı (num_leaves) ve özellik örnekleme oranı ile XGBoost’a özgü subsample, colsample_bytree ve gamma gibi parametreler de genellemeyi iyileştirmek için ele alınmıştır.

KNN’de yerel yaklaştırmanın güvenilir olması için komşu sayısı (k), uzaklık ölçüsü ve ağırlıklandırma biçimi ayarlanmıştır. Böylece algoritmaların her biri kendisi için elverişli koşullarda karşılaştırılmıştır. Analizler Python 3.12 ile yürütülmüş, veri ön işleme, model geliştirme, hiperparametre optimizasyonu ve başarım değerlendirmesinde scikit-learn 1.6.1 kullanılmıştır.

## Model başarımının değerlendirilmesi

Tahmin modellerinin bilimsel güvenilirliği ve uygulamada kullanılabilirliği için başarımın değerlendirilmesi gerekir [67]. Eğitim kümesi modelin geliştirilmesine ve gözlenen örüntüleri öğrenme yeteneğinin incelenmesine hizmet eder. Test kümesi, daha önce görülmemiş verilerde genelleme yeteneğini ölçer. Bu ayrım aşırı uyumu belirlemek ve yeni örneklerde güvenilir tahmin alabilmek için önemlidir. Çalışmada hem görsel hem sayısal değerlendirmeler yapılmıştır. Grafikler, tek başına sayısal ölçütlerin göstermeyebileceği tahmin eğilimlerini, sapmaları ve olağan dışı gözlemleri ortaya çıkarır. Farklı veri aralıklarında modelin ne kadar tutarlı davrandığı böylece incelenebilir.

Beş regresyon ölçütü kullanılmıştır: belirleme katsayısı (R²), ortalama karesel hata (MSE), ortalama karesel hatanın karekökü (RMSE), ortalama mutlak hata (MAE) ve ortalama mutlak yüzde hata (MAPE). R²’nin 1’e yaklaşması ölçüm ve tahminlerin daha iyi uyuştuğunu, diğer dört ölçütün sıfıra yaklaşması ise daha küçük tahmin hatalarını gösterir. Bu ölçütlerin birlikte kullanılması modelleri aynı temelde karşılaştırmayı sağlar. Formüller ve ideal değerler Tablo 3’te verilmiştir.

#### Tablo 3. Regresyon başarım ölçütleri

| Ölçüt | Denklem | İdeal değer |
| --- | --- | --- |
| Belirleme katsayısı | R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)² | 1 |
| Ortalama karesel hata | MSE = Σ(yᵢ − ŷᵢ)² / n | 0 |
| Ortalama karesel hatanın karekökü | RMSE = √[Σ(yᵢ − ŷᵢ)² / n] | 0 |
| Ortalama mutlak hata | MAE = Σ abs(yᵢ − ŷᵢ) / n | 0 |
| Ortalama mutlak yüzde hata | MAPE = Σ abs((yᵢ − ŷᵢ) / yᵢ) / n | 0 |

yᵢ ölçülen, ŷᵢ tahmin edilen i. değerdir. n gözlem sayısıdır. Özgün denklemdeki ȳ ortalamayı gösterir. MAPE formülü kaynakta oran biçiminde verilmiştir. Yüzde olarak ifade etmek için 100 ile çarpılır.

### Girdi değişkenlerinin değerlendirilmesi

Modellerin güvenle kullanılabilmesi için tahminlerin nasıl oluştuğu anlaşılmalıdır. Duyarlılık analizi, girdi değişkenlerinin tahmini şekillendirmedeki önemini ortaya koyar. Bu amaçla kullanılan SHAP yöntemi modelin karar sürecini açıklayarak araştırmacıların ve uygulayıcıların her bir girdinin katkısını incelemesini sağlar.

İş birlikçi oyun kuramına dayanan SHAP, modeli hem genel düzeyde hem de tek bir gözlem için yorumlar [68]. Her girdi için hesaplanan Shapley değerleri, tahmine düşen katkıyı sayısallaştırır ve değişkenlerle çıktı arasındaki karmaşık ilişkileri görünür kılar. Böylece açıklanabilir yapay zekâ kapsamında her bir değişkenin önemi değerlendirilebilir.

## Bulgular ve değerlendirme

### Modellerin hiperparametrelerinin eniyilenmesi

Model eğitiminden önce girdiler scikit-learn işlem hattı (Pipeline) içinde StandardScaler ile standartlaştırılmıştır. Her çapraz doğrulama turunda ölçekleyici yalnızca o turun eğitim verisine uydurulmuş, aynı dönüşüm ilgili doğrulama verilerine ve bağımsız test verilerine uygulanmıştır. Dönüşüm ve eğitimin aynı işlem hattında yürütülmesi bilgi sızıntısını önleyerek tarafsız bir değerlendirme sağlar. Hiperparametreler çapraz doğrulamayla birlikte ızgara araması kullanılarak taranmıştır. Tablo 4, seçilen değerleri ve her parametrenin rolünü gösterir.

Polinomlu MLR için en iyi sonuç, Min-Max ölçekleme, ikinci dereceden polinom açılımı ve F istatistiğine göre ilk 15 özelliğin seçilmesiyle elde edilmiştir. Sabit terim ve pozitif katsayı zorunluluğu kapalıdır. RF’de 200 karar ağacı, yerine koyarak örnekleme, en fazla 10 düzey derinlik, yaprak başına en az iki örnek ve bölünme için en az iki örnek kullanılmıştır. Bu yapı, doğruluk ile model karmaşıklığı arasında denge sağlamıştır. KNN için en iyi yapı beş komşu (k = 5), Öklid uzaklığı (p = 2) ve uzaklığa göre ağırlıklandırmadır.

Artırma algoritmalarında özellikle öğrenme oranı, ağaç karmaşıklığı ve topluluk büyüklüğü ayarlanmıştır. AdaBoost, LightGBM ve XGBoost’un üçü de en iyi sonucunu 0,1 öğrenme oranıyla vermiştir. Kademeli güncellemeler daha iyi genelleme sağlamıştır. AdaBoost’ta karesel kayıp fonksiyonu ve 200 zayıf öğrenici kullanılmıştır. LightGBM’de en büyük derinlik 3, artırma turu sayısı 100, yaprak sayısı 31, yaprak başına en az örnek sayısı 10 olarak seçilmiştir. Amaç, doğrusal olmayan ilişkileri öğrenirken aşırı uyumu sınırlamaktır. XGBoost’ta en büyük derinlik 3, ağaç sayısı 100, satır ve sütun örnekleme oranları 0,8’dir. Bu seçim, ağaç çeşitliliğini ve genelleme başarımını artırmıştır. Nihai modellerde öğrenme verimi, doğruluk ve dayanıklılık arasında denge sağlayan bu ayarlar kullanılmıştır.

#### Tablo 4. Çapraz doğrulamalı ızgara aramasıyla seçilen hiperparametreler

| Model | Hiperparametre | Seçilen değer | Açıklama |
| --- | --- | --- | --- |
| MLR (polinomlu) | Ölçekleyici | Min-Max-Scaler | Polinom açılımından önce girdileri [0, 1] aralığına getirir. |
| MLR (polinomlu) | Polinom derecesi | 2 | Girdilere uygulanacak polinom açılımının derecesi. |
| MLR (polinomlu) | Yalnızca etkileşimler | False | Bu ayarla hem kare terimleri hem de çapraz çarpımlar kullanılır. |
| MLR (polinomlu) | Özellik seçici | f_regression; k = 15 | Tek değişkenli F istatistiğine göre en iyi 15 özelliği tutar. |
| MLR (polinomlu) | Sabit terim | False | Sabit terim kullanılmaz. Veriler önceden normalleştirilir. |
| MLR (polinomlu) | Pozitif katsayılar | False | Regresyon katsayılarının işareti kısıtlanmaz. |
| RF | Yerine koyarak örnekleme | True | Her ağaç için eğitim verilerinden yeniden örnek çekilir. |
| RF | En büyük derinlik | 10 | Her karar ağacının izin verilen en büyük derinliği. |
| RF | Yaprakta en az örnek | 2 | Bir uç düğümde gereken en az örnek sayısı. |
| RF | Bölünme için en az örnek | 2 | Bir iç düğümün bölünmesi için gereken en az örnek sayısı. |
| RF | Tahminleyici sayısı | 200 | Ormandaki toplam ağaç sayısı. |
| KNN | Algoritma | Auto | Uygun komşu arama algoritmasını otomatik seçer. |
| KNN | Komşu sayısı (k) | 5 | Tahminde kullanılan en yakın komşuların sayısı. |
| KNN | Uzaklık ölçüsü (p) | 2 (Öklid) | p = 2 için Minkowski uzaklığı Öklid uzaklığıdır. |
| KNN | Ağırlık fonksiyonu | Distance | Yakındaki komşulara daha yüksek ağırlık verir. |
| AdaBoost | Öğrenme oranı | 0.1 | Her zayıf öğrenicinin katkısını ölçekler. |
| AdaBoost | Kayıp fonksiyonu | Square | Örnek ağırlıkları güncellenirken karesel kayıp kullanılır. |
| AdaBoost | Tahminleyici sayısı | 200 | Ardışık zayıf öğrenicilerin (tek bölünmeli ağaçların) sayısı. |
| LightGBM | Öğrenme oranı | 0.1 | Gradyan artırmada adım büyüklüğünü ölçekler. |
| LightGBM | En büyük derinlik | 3 | Ağaç derinliğini ve model karmaşıklığını sınırlar. |
| LightGBM | Yaprakta en az veri | 10 | Bir yaprakta bulunması gereken en az örnek sayısı. |
| LightGBM | Tahminleyici sayısı | 100 | Toplam artırma turu sayısı. |
| LightGBM | Yaprak sayısı | 31 | Bir ağaçta izin verilen en yüksek yaprak sayısı. |
| XGBoost | Sütun örnekleme oranı | 0.8 | Her ağaç için rastgele seçilen özelliklerin oranı. |
| XGBoost | Öğrenme oranı | 0.1 | Aşırı uyumu sınırlamak üzere adım büyüklüğünü küçültür. |
| XGBoost | En büyük derinlik | 3 | Artırılmış ağaçların en büyük derinliği. |
| XGBoost | Tahminleyici sayısı | 100 | Toplam gradyan artırma ağacı sayısı. |
| XGBoost | Satır örnekleme oranı | 0.8 | Her artırma turunda kullanılan eğitim örneklerinin oranı. |

### Tahmin modellerinin görsel değerlendirmesi

Hata analizi. Şekil 4, altı modelin eğitim ve test hatalarının dağılımını gösterir. Histogramlar hataların sıklığını, düşey kesikli çizgiler her kümenin ortalama hatasını gösterir. Yayılım ve hata büyüklüğü için standart sapma (Std) ve RMSE verilmiştir. İdeal dağılım dar ve sıfır çevresinde merkezlenmiştir. Bu, sistematik sapmanın düşük ve doğruluğun yüksek olduğunu gösterir. Dağılımların karşılaştırılması, geleneksel başarım ölçütlerini tamamlar.

![Şekil 4 ](images/sekil-4.png)

Şekil 4. Eğitim (training) ve test (testing) kümelerinde tahmin hatalarının dağılımı. Kesikli düşey çizgiler ortalama hatayı gösterir. Frequency: sıklık, error: hata.

En geniş hata dağılımı KNN’de görülmüştür. Eğitimden teste RMSE 1,54’ten 3,40 MPa’ya, standart sapma 1,54’ten 3,20 MPa’ya yükselmiştir. Testteki ortalama hata 1,24 MPa’dır ve belirgin bir pozitif sapmaya işaret eder. Eğitimde öğrenilen yerel komşuluk ilişkileri yeni verilere aynı ölçüde aktarılamamıştır. AdaBoost’un eğitim ve test RMSE değerleri sırasıyla 2,42 ve 2,93 MPa, standart sapmaları 2,37 ve 2,94 MPa’dır. Ortalama hatalar 0,51 ve 0,39 MPa ile sıfıra görece yakındır. Polinomlu MLR’de eğitim ve test RMSE değerleri 2,30 ve 2,34 MPa, standart sapmalar 2,31 ve 2,33 MPa’dır. Daha yalın bir yapısı olan bu modelin testte AdaBoost ve KNN’den daha düşük hata vermesi, uygun ayarlanmış polinom regresyonunun güçlü bir karşılaştırma modeli olabileceğini gösterir.

RF, XGBoost ve LightGBM en dar ve en simetrik hata dağılımlarını vermiştir. LightGBM’nin test RMSE’si 2,05 MPa ve standart sapması 2,02 MPa’dır. Eğitimde her iki değer de 1,74 MPa’dır. XGBoost’un test RMSE’si 2,28 MPa, test standart sapması 2,24 MPa ve eğitim RMSE’si 1,63 MPa’dır. RF’de test ve eğitim RMSE’leri sırasıyla 2,31 ve 1,68 MPa’dır. Dar dağılımlar, ağaç topluluklarının karışım değişkenleriyle dayanım arasındaki doğrusal olmayan ilişkileri iyi yakaladığını gösterir. Testte LightGBM’yi XGBoost ve RF izlemiştir. MLR ağaç topluluklarını geçmemiş, ancak AdaBoost ve KNN ile karşılaştırılabilir sonuçlar vermiştir.

### Uyum iyiliği

Şekil 5’te eğitim ve test için ölçülen ve tahmin edilen basınç dayanımları karşılaştırılır. Köşegen doğru bire bir uyumu, gölgeli alanlar ölçülene göre ±%5 ve ±%10 hata aralıklarını gösterir. Yüksek doğrulukta noktalar köşegene yakın kümelenir, R² yüksek ve MAE düşük olur, tahminlerin büyük bölümü belirlenen hata aralığında kalır.

![Şekil 5 ](images/sekil-5.png)

Şekil 5. Altı modelde ölçülen (actual) ve tahmin edilen (predicted) basınç dayanımları. Gölgeli alanlar ±%5 ve ±%10 hata aralıklarıdır.

Eğitimde altı modelin R² değerleri 0,942–0,977 arasındadır. En yüksek doğruluğa sahip KNN’de R² = 0,977, MAE = 1,21 MPa’dır ve tahminlerin %95,83’ü ±%10 aralığındadır. RF, XGBoost ve LightGBM’nin eğitim R² değerleri sırasıyla 0,972, 0,974 ve 0,970, MAE değerleri 1,32–1,74 MPa aralığındadır. Polinomlu MLR’de R² = 0,947, MAE = 1,71 MPa ve ±%10 aralığındaki tahmin oranı %93,06’dır. AdaBoost eğitimde en düşük R² (0,942) ve en yüksek MAE’yi (2,25 MPa) verse de tahminler genel olarak deneylerle uyumludur.

Genelleme yeteneğini gösteren test kümesinde R² değerleri 0,900–0,964 aralığındadır. LightGBM en yüksek R² (0,964), en düşük MAE (1,68 MPa) ve ±%10 aralığında en yüksek tahmin oranını (%94,44) vermiştir. Onu R² = 0,955, MAE = 1,74 MPa ve %92,59 ile XGBoost izlemiştir. RF için bu değerler 0,954, 1,82 MPa ve %90,74’tür.

MLR, daha basit matematiksel yapısına rağmen testte R² = 0,953 ve MAE = 1,94 MPa vermiş, tahminlerin %88,89’u ±%10 aralığında kalmıştır. Polinom açılımı, dayanımı belirleyen doğrusal olmayan ilişkilerin önemli bir bölümünün öğrenilmesini sağlamıştır. AdaBoost’ta test R² = 0,925 ve MAE = 2,20 MPa’dır. KNN en düşük test başarımını vermiştir (R² = 0,900, MAE = 2,60 MPa). Tahminlerinin %83,33’ü ±%10 aralığındadır. Yazarlar KNN’nin eğitimden teste düşüşünü yüksek varyansla ilişkilendirmektedir. Az sayıda komşunun (k = 5) uzaklığa göre ağırlıklandırılması modeli yerel eğitim örneklerine duyarlı kılar. Bu yapı eğitimde yerel örüntüleri yakalarken yeni karışımlarda genelleme gücünü azaltır.

### Taylor diyagramı

Şekil 6’da normalize edilmiş standart sapma (σölçülen/σmodel) ile merkezlenmiş ortalama karesel sapmanın karekökü (RMSD) birlikte gösterilir. Taylor diyagramı, modelin ölçülen dayanımdaki değişkenliği ne ölçüde yeniden ürettiğini de değerlendirir. Referans noktasına yaklaştıkça normalize standart sapma 1’e, merkezlenmiş RMSD ise sıfıra yaklaşır. Dolayısıyla tahminlerle deneysel verilerin istatistiksel özellikleri daha iyi uyuşur.

![Şekil 6 ](images/sekil-6.png)

Şekil 6. Eğitim ve test için Taylor diyagramları. Reference: deneysel referans, standard deviation: standart sapma, correlation: korelasyon.

Eğitimde referans standart sapmaya (yaklaşık 1,0) en yakın modeller polinomlu MLR ve LightGBM’dir. RF ve XGBoost’ta oran yaklaşık 1,12–1,14, KNN’de yaklaşık 1,15, AdaBoost’ta ise yaklaşık 1,24’tür. Yazarlar son iki modelin değişkenliği bir miktar yüksek tahmin ettiğini belirtir. Yine de altı modelin tümü görece dar bir aralıkta kalmış ve deneysel yayılımı genel olarak yakalamıştır.

Testte farklar daha açıktır. LightGBM gözlenen veriye yakın standart sapma ve en küçük merkezlenmiş RMSD ile referansa en yakındır. MLR, RF ve XGBoost’un normalize standart sapmaları da 1’e yakındır (yaklaşık 1,02–1,12) ve RMSD değerleri düşüktür. Polinom açılımı, MLR’nin gözlenen varyansı yansıtma yeteneğini ağaç topluluklarına yaklaştırmıştır. KNN’nin normalize standart sapması en büyüktür (yaklaşık 1,23) ve tahminlerdeki yayılım daha fazladır. AdaBoost’un standart sapma oranı 1’e daha yakındır (yaklaşık 1,08), ancak merkezlenmiş RMSD’si önde gelen modellerden büyüktür. KNN ve AdaBoost’un yüksek RMSD değerleri Şekil 4’teki daha geniş hata dağılımlarıyla uyumludur.

### Tahmin modellerinin sayısal değerlendirmesi

Şekil 7’de altı ölçüt için eğitim ve test başarımı karşılaştırılır: R², MAE, MSE, RMSE, MAPE ve ±%10 hata sınırında kalan tahminlerin yüzdesi. Her ölçütte modellere 1’den (en iyi) 6’ya (en düşük başarım) kadar sıra verilmiştir. Tablo 5’te her bir aşama için sıralar toplanarak genel puan elde edilmiştir. Daha düşük toplam puan, ölçütler genelinde daha iyi ve tutarlı başarım anlamına gelir.

![Şekil 7 ](images/sekil-7.png)

Şekil 7. Modellerin eğitim ve test başarımı. Within ±10%: ölçülen değerin ±%10 aralığında kalan tahminlerin yüzdesi.

#### Tablo 5. Modellerin her ölçütteki sırası ve toplam puanı

| Aşama | Model | R² | MAE | MSE | RMSE | MAPE | ±%10 içinde | Puan | Genel sıra |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Eğitim | MLR | (5) | (6) | (5) | (5) | (5) | (5) | 31 | 5. |
| Eğitim | RF | (3) | (3) | (3) | (3) | (2) | (2) | 16 | 3. |
| Eğitim | KNN* | (1) | (1) | (1) | (1) | (1) | (3) | 8 | 1. |
| Eğitim | AdaBoost | (6) | (5) | (6) | (6) | (6) | (6) | 35 | 6. |
| Eğitim | LightGBM | (4) | (4) | (4) | (4) | (4) | (1) | 21 | 4. |
| Eğitim | XGBoost | (2) | (2) | (2) | (2) | (3) | (4) | 15 | 2. |
| Test | MLR | (4) | (4) | (4) | (4) | (4) | (4) | 24 | 4. |
| Test | RF | (3) | (3) | (3) | (3) | (3) | (3) | 18 | 3. |
| Test | KNN | (6) | (6) | (6) | (6) | (6) | (5) | 35 | 6. |
| Test | AdaBoost | (5) | (5) | (5) | (5) | (5) | (6) | 31 | 5. |
| Test | LightGBM* | (1) | (1) | (1) | (1) | (1) | (1) | 6 | 1. |
| Test | XGBoost | (2) | (2) | (2) | (2) | (2) | (2) | 12 | 2. |

* İlgili aşamada birinci olan model.

Eğitimde tüm modellerin başarımı yüksek olmakla birlikte, altı ölçütteki tutarlılıkları farklıdır. KNN toplam 8 puanla birincidir. İlk beş ölçütte en iyi sonucu, ±%10 ölçütünde üçüncü sırayı almıştır. XGBoost çoğu ölçütte ikinci olup toplam 15 puanla genel sıralamada ikincidir. RF 16 puanla üçüncüdür ve ±%10 ölçütünde ikinci sırayı almıştır. LightGBM ve RF, ±%10 hata aralığındaki en yüksek tahmin oranını (%96,296) paylaşır. LightGBM genel olarak 21 puanla dördüncüdür. Polinomlu MLR çoğu ölçütte beşinci sıradadır ve toplam 31 puanla beşincidir. AdaBoost daha yüksek hatalar ve ölçütler arasında daha düşük tutarlılık nedeniyle 35 puanla altıncıdır.

Testte LightGBM altı ölçütün tümünde birinci olmuş ve 6 puan almıştır. Tahminlerinin %94,444’ü ±%10 aralığındadır. XGBoost 12 puanla ikinci, her ölçütte üçüncü olan RF 18 puanla üçüncüdür. Polinomlu MLR 24 puanla dördüncü olmuş, AdaBoost ile KNN’yi geçmiştir. Polinom açılımı modelin tahmin ve genelleme gücünü artırmıştır. AdaBoost 31 puanla beşinci, daha büyük test hataları ve düşük tutarlılık gösteren KNN 35 puanla sonuncudur.

Sıralama önceki istatistiksel değerlendirmeleri doğrular. Eğitim verisine en iyi uyan KNN iken bağımsız test verisine en iyi genelleyen LightGBM’dir. XGBoost ve RF her iki aşamada da üst sıralardadır. Daha yalın olan polinomlu MLR ise ileri algoritmaları değerlendirmek için güvenilir bir karşılaştırma modeli sunar.

## Modellerin yorumlanması

### SHAP ile değişkenlerin öneminin belirlenmesi

Duyarlılık analizinin amacı, girdilerin tahmin edilen basınç dayanımına göreli etkisini sayısallaştırmak ve modelin yorumlanabilirliğini artırmaktır. Testte en başarılı model olan LightGBM, SHAP analizi için seçilmiştir. Her girdinin çıktıya katkısının hesaplanması hem genel hem de gözlem düzeyinde yorumlama sağlar. Şekil 8 bu sonuçları birbirini tamamlayan grafiklerle sunar.

![Şekil 8 ](images/sekil-8.png)

Şekil 8. LightGBM için SHAP grafikleri. Feature value: girdi değeri, low: düşük, high: yüksek. SHAP değerinin işareti, katkının tahmini hangi yöne çektiğini gösterir.

Genel önem grafiğinde kür süresi, ortalama SHAP büyüklüğü 6,5’i aşarak ilk sırada yer alır. Çimento miktarı yaklaşık 2,68 ile ikinci sıradadır. Cam kumu (yaklaşık 1,16), bazalt (0,82) ve kum (0,71) orta büyüklükte katkılar verir. Cam tozu, yoğunluk ve su miktarının önem değerleri 0,55–0,66 arasındadır. Bu sıralama, dayanım gelişiminde kür süresi ile bağlayıcı miktarının bilinen rolüyle uyumludur.

SHAP nokta dağılım grafiği, etkilerin büyüklüğünü ve yönünü gösterir. Uzun kür sürelerini temsil eden noktaların SHAP değerleri yüksek ve pozitiftir. Kısa süreleri gösteren noktalar negatiftir. Yüksek çimento miktarı da tahmin edilen dayanımı artırır. Su miktarının etkisi ağırlıklı olarak negatiftir. Yazarlar bunu gözenekliliğin artması ve matrisin zayıflamasıyla ilişkilendirir. Cam kumunun katkısı ikame oranına göre iki yönde de değişir. Cam tozunun etkisi genellikle hafif negatif veya sınırlıdır. Optimumun üzerinde kullanıldığında dayanım düşebilir. Yoğunluk ve kum için dar yayılım, etkilerinin gözlemler arasında az değiştiğini gösterir.

SHAP karar grafiğinde, yaklaşık 40 MPa’lık başlangıç değerinden itibaren her değişkenin katkısı tahmine eklenir. En büyük yukarı yönlü değişimi kür süresi, ardından çimento miktarı oluşturur. Bazı gözlemlerde özellikle uzun kür süresi ve yüksek çimento miktarıyla tahmin yaklaşık 30–35 MPa’dan 50–55 MPa’nın üzerine çıkar. Su ve cam tozu zaman zaman tahmini aşağı çeker. Çizgilerin son tahminlere doğru birleşmesi LightGBM’nin yakaladığı ortak doğrusal olmayan etkileşimleri gösterir.

Isı haritası, farklı gözlemlerdeki katkıları birlikte gösterir. Kür süresi, yüksek dayanım bölgelerinde güçlü pozitif, düşük dayanımda ise negatif katkılarla baskındır. Çimento da tutarlı biçimde pozitif etki gösterir. Diğer değişkenlerin katkıları daha dağınık ve düşük şiddetlidir. Tahminlerdeki değişimin büyük kısmı kür süresi ve çimento miktarıyla ilişkilidir, diğer girdiler ise değerleri daha sınırlı ölçüde değiştirir. Yazarlar, çimento ve kür süresinin baskınlığını ve suyun negatif etkisini betonun bilinen fiziksel davranışıyla uyumlu bulmaktadır. Bu uyum modelin şeffaflığını ve uygulamada kullanılabilirliğini destekler.

### Kısmi bağımlılık grafiklerinin incelenmesi

Kısmi bağımlılık grafikleri, bir girdinin değeri değiştirilirken diğer değişkenlerin etkilerinin ortalamasını alarak LightGBM’nin yanıtını genel düzeyde gösterir [69]. Her girdinin tahmini nasıl değiştirdiği tek boyutlu PDP’lerle incelenmiştir. Kesikli çizgi veri kümesinin ortalama eğilimini, açık renkli eğriler tek tek gözlemlerdeki değişimi gösterir. Bu grafikler doğrusal olmayan ilişkileri incelemeye ve model davranışını mühendislik ilkeleriyle karşılaştırmaya olanak verir.

![Şekil 9 ](images/sekil-9.png)

Şekil 9. Her bir girdi için kısmi bağımlılık grafikleri. Kesikli eğri ortalama eğilimi, açık renkli eğriler tekil gözlemlerin yanıtlarını gösterir.

Şekil 9’da çimento miktarıyla dayanım arasında güçlü, yaklaşık doğrusal ve pozitif bir ilişki görülür. Çimento miktarı yaklaşık 280’den 400 kg/m³’e çıktığında dayanım tahmini 35 MPa dolayından 42 MPa’nın üzerine yükselir. Bu, çimentonun hidratasyon ve dayanımdaki temel rolünü yansıtır. En büyük etki kür süresindedir. Erken yaşlarda yaklaşık 30 MPa olan tahmin, uzun kür sürelerinde 48 MPa’ya yaklaşır. Bu artış, devam eden hidratasyon ve mikroyapının sıkılaşmasıyla uyumludur.

Cam tozu 0’dan 120 kg/m³’e çıkarıldığında tahmin edilen dayanım bir miktar düşer. Çimento ikamesinin optimumu aşması reaktif bağlayıcı miktarını azaltabilir. Su miktarının yaklaşık 140’tan 175 kg/m³’e yükselmesi de dayanımı kademeli olarak düşürür. Bu eğilim, su/çimento oranı arttıkça gözenekliliğin artması ve matrisin zayıflamasıyla uyumludur. Cam kumu, yoğunluk, kum ve bazaltın etkileri daha sınırlıdır. Cam kumu arttıkça tahmin hafifçe yükselir. Eğrideki basamaklar doğrusal olmayan etkileşimlere ve olası eşiklere işaret eder. Yoğunluğun etkisi hafif pozitiftir. Daha az boşluk içeren karışımlar biraz daha dayanımlı olabilir. Bazaltın hafif pozitif etkisi tanelerin kenetlenmesi ve yük aktarımıyla ilişkili olabilir. Doğal kum miktarı yüksek değerlere ulaştığında ise eğilim hafif negatiftir. Fazla ince agrega iç yapıyı ve dayanımı olumsuz etkileyebilir.

Deneysel ikame düzeni nedeniyle bazı girdiler birbirine güçlü biçimde bağlıdır. Özellikle çimentoyla cam tozu ve doğal kumla cam kumu arasında yüksek çoklu doğrusal bağlantı vardır. SHAP ve PDP bu nedenle girdilerin model tahminlerine katkılarını gösterir. Her bir girdinin bağımsız nedensel etkisini belirlemez. Cam tozuna atfedilen etkinin bir bölümü çimentonun, cam kumuna atfedilen etkinin bir bölümü ise doğal kumun eş zamanlı azalmasını yansıtabilir. Önem sırası ve yanıt eğrileri, kullanılan karışım tasarımı çerçevesinde yorumlanmalıdır.

### Tahmin için etkileşimli grafik arayüz

Veri işleme, modeli çalıştırma ve programlama gereksinimleri, doğru tahmin yapan modellerin dahi günlük mühendislik tasarımına aktarılmasını zorlaştırabilir [70]. Bu güçlüğü gidermek için cam tozu ve cam kumu içeren betonun dayanımını tahmin eden LightGBM modeli, Python tabanlı bir grafik kullanıcı arayüzüne (GUI) aktarılmıştır. Şekil 10’daki düzen, ileri programlama bilgisi gerektirmeden modelin kullanılmasını sağlar.

Arayüzde girdi alanları ve tahmin sonuçları için ayrı bölümler bulunur. Kullanıcı karışım değişkenlerini girip modeli çalıştırdığında tahmini dayanım (örneğin 53,4 MPa) ve güven düzeyi (örneğin %95,8) gösterilir. Arayüz, modelin başarım bilgilerini (R² ≈ 0,964 ve RMSE ≈ 1,72 MPa) ve seçilen hiperparametreleri de sunar.

![Şekil 10 ](images/sekil-10.png)

Şekil 10. Atık camlı betonun basınç dayanımını tahmin eden grafik arayüz. Girdi alanları karışım bilgilerini, sonuç paneli tahmin edilen dayanımı ve model bilgilerini gösterir.

Uygulama, erişilebilirliği ve tekrarlanabilirliği artırmak için GitHub’da açık kaynaklı olarak yayımlanmıştır. Araştırmacılar ve uygulayıcılar aracı kullanabilir, değiştirebilir ve ihtiyaçlarına göre genişletebilir. Arayüz, ileri makine öğrenmesi yöntemlerini sürdürülebilir inşaat uygulamalarında hızlı ve kolay kullanılabilen dayanım tahminlerine dönüştürmeyi amaçlar. Proje adresi: https://github.com/SuhaibRasoolWani/CS-MPa-Eman

### Önceki bulgularla karşılaştırma

Tablo 6, geliştirilen LightGBM modelini geri dönüştürülmüş veya atık malzemeler içeren betonlarda basınç dayanımını tahmin eden önceki çalışmalarla karşılaştırır. Ben Seghier ve arkadaşları [46], 830 atık camlı beton örneğinde makine öğrenmesi modellerini deniz yırtıcıları algoritmasıyla (MPA) birleştirmiştir. En yüksek doğruluğu LSSVR–MPA vermiştir (R² = 0,983, RMSE = 2,447 MPa). Yehia ve arkadaşları [71], atık cam içeren 241 örnek ve geri dönüştürülmüş beton agregası içeren 319 örnek üzerinde ağaç topluluklarını incelemiştir. En başarılı yöntem XGBoost olup iki kümede sırasıyla R² = 0,920 ve 0,876 elde edilmiştir.

Sinkhonde ve arkadaşları [72], atık lastik kauçuğu ve kil tuğlası tozu içeren betonlarda ANN, RF, karar ağacı (DT) ve SVM’yi karşılaştırmıştır. RF, R² = 0,889 ve RMSE = 2,493 MPa ile en başarılı modeldir. Bypour ve arkadaşları [73], uçucu kül esaslı geopolimer beton için altı algoritma incelemiş, en iyi sonucu AdaBoost ile almıştır (R² = 0,860, RMSE = 5,56 MPa ve MAE = 4,17 MPa).

Bu çalışmada 270 gözlem üzerinde LightGBM, R² = 0,964, RMSE = 2,05 MPa ve MAE = 1,68 MPa vermiştir. Ben Seghier ve arkadaşlarının [46] LSSVR–MPA modelinin belirleme katsayısı biraz daha yüksek, burada bildirilen LightGBM’nin RMSE değeri ise daha düşüktür. Yazarlar bu karşılaştırmanın, atık camlı betonun dayanım tahmininde LightGBM’nin literatürdeki yöntemlerle yarışabildiğini gösterdiği sonucuna varmıştır.

#### Tablo 6. Önceki çalışmalarla karşılaştırma

| Kaynak | Malzeme | En iyi model | Örnek sayısı | R² | RMSE (MPa) | MAE (MPa) |
| --- | --- | --- | --- | --- | --- | --- |
| 46 | Atık cam (WG) | LSSVR-MPA | 830 | 0,983 | 2,447 | - |
| 71 | Atık cam (WG) | XGBoost | 241 | 0,920 | 2,67 | 1,277 |
| 71 | Geri dönüştürülmüş beton agregası (RCA) | XGBoost | 319 | 0,876 | 2,12 | 0,953 |
| 72 | Atık lastik kauçuğu (WTR) ve kil tuğlası tozu (CBP) | RF | 86 | 0,889 | 2,493 | 1,886 |
| 73 | Uçucu kül esaslı geopolimer | AdaBoost | 161 | 0,86 | 5,56 | 4,17 |
| Bu çalışma | Cam tozu (GP) ve cam kumu (GS) | LightGBM | 270 | 0,964 | 2,05 | 1,68 |

## Sonuçlar

Bu çalışmada atık cam içeren sürdürülebilir betonun basınç dayanımı için açıklanabilir bir makine öğrenmesi yaklaşımı geliştirilmiştir. Toplam 270 deneysel gözlemle RF, KNN, AdaBoost, LightGBM, XGBoost ve istatistiksel temel model MLR geliştirilip doğrulanmıştır. Sekiz girdi kullanılmıştır: Portland çimentosu, cam tozu, cam kumu, doğal kum, bazalt, su miktarı, yoğunluk ve kür süresi. Olası veri sızıntısını önlemek ve genelleme yeteneğini daha sıkı değerlendirmek için veriler karışım düzeyinde %70 eğitim ve %30 test olarak ayrılmıştır.

1. Tüm modeller yeterli tahmin başarımı göstermiştir. Topluluk yöntemleri öne çıkmıştır. Testte en iyi sonuç LightGBM ile alınmıştır (R² = 0,964, RMSE = 2,05 MPa, MAE = 1,68 MPa). Tahminlerin yaklaşık %94,44’ü ölçülen dayanımın ±%10 aralığında kalmıştır. XGBoost yakın bir doğrulukla ikinci olmuştur.

2. Üçüncü sıradaki RF için R² = 0,954, RMSE = 2,31 MPa ve MAE = 1,82 MPa’dır. Tahminlerin %90,74’ü ±%10 aralığındadır. Bu sonuçlar modelin doğruluğunu ve dayanıklılığını destekler.

3. MLR daha basit yapısına rağmen testte R² = 0,953 ve MAE = 1,94 MPa vermiştir. Tahminlerin %88,89’u ±%10 aralığındadır. KNN ve AdaBoost’un hataları, özellikle daha önce görülmemiş karışımlarda daha yüksektir. RMSE 3,40 MPa’ya, MAE 2,60 MPa’ya kadar çıkmıştır.

4. SHAP ve PDP, kür süresi ile çimento miktarını dayanım tahmininde en etkili girdiler olarak belirlemiştir. Su ve cam tozu miktarları CS ile negatif ilişki göstermiş, cam kumu, yoğunluk ve agrega miktarları (bazalt ve kum) orta düzeyde pozitif katkılar vermiştir. Bu bulgular, incelenen deneysel aralık içinde modele özgü ilişkiler olarak yorumlanmalıdır.

5. En yüksek başarımı veren LightGBM, sürdürülebilir karışımlarda basınç dayanımının hızla tahmin edilmesini sağlayan Python tabanlı bir grafik arayüze aktarılmıştır.

6. Atık veya geri dönüştürülmüş malzemeler içeren sürdürülebilir betonlar üzerine önceki çalışmalarla karşılaştırıldığında LightGBM rekabetçi sonuçlar vermiş, bildirilen düşük RMSE ve MAE değerleri arasında yer almıştır.

## Sınırlılıklar ve gelecek çalışmalar

Modeller, 270 basınç dayanımı ölçümü içeren orta büyüklükte bir veri kümesiyle eğitilmiştir. Bu büyüklük, farklı hammadde kaynaklarından, karışım oranlarından, kür koşullarından ve çevresel etkilerden kaynaklanan değişkenliğin tümünü yansıtmayı sınırlayabilir. Daha çeşitli deneysel verilerle genişletilmiş bir veri tabanı, modellerin dayanıklılığını ve genelleme yeteneğini geliştirecektir.

Çalışmanın kapsamı basınç dayanımıyla sınırlıdır. Bu, en önemli mühendislik özelliklerinden biri olsa da sürdürülebilir betonun performansını bütün yönleriyle tanımlamaya yetmez. Daha kapsamlı malzeme tasarımında çekme ve eğilme dayanımları ile elastisite modülü gibi diğer mekanik özellikler de ele alınmalıdır.

Deneylerde uygulanan ikame stratejisi nedeniyle çimento ve cam tozu ile doğal kum ve cam kumu miktarları birbirine bağlıdır. SHAP ve PDP sonuçları, bağımsız neden–sonuç ilişkileri olarak yorumlanmamalıdır. Gelecekte cam tozu ve cam kumu ikame oranları, su/bağlayıcı oranı veya diğer bağımsız karışım tanımlayıcıları kullanılarak modellerin yorumlanabilirliği artırılabilir.

### Verilere erişim

Bu araştırmada kullanılan ve analiz edilen veri kümeleri, makul bir talep üzerine sorumlu yazardan edinilebilir.

## Ek

#### Tablo 7. Deneysel karışımlar ve basınç dayanımı ölçümleri

¹ kg/m³. PC: Portland çimentosu · GP: cam tozu · GS: cam kumu · CS: basınç dayanımı.

| Karışım no. | PC¹ | GP¹ | GS¹ | Yoğunluk¹ | Kum¹ | Bazalt¹ | Su¹ | Kür (gün) | CS (MPa) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 7 | 33,570 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 7 | 34,690 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 7 | 33,730 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 28 | 49,560 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 28 | 45,900 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 28 | 51,540 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 56 | 59,700 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 56 | 57,800 |
| 1 | 400 | 0 | 0 | 2604 | 684 | 1367 | 140 | 56 | 58,890 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 7 | 32,25 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 7 | 26,9 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 7 | 31 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 28 | 43,4 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 28 | 42 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 28 | 46,7 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 56 | 54,4 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 56 | 54,25 |
| 2 | 380 | 20 | 0 | 2580 | 682,8 | 1365,7 | 140 | 56 | 53,3 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 7 | 27,96 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 7 | 29,25 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 7 | 28,29 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 28 | 42,94 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 28 | 41,71 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 28 | 41,35 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 56 | 53,38 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 56 | 52,51 |
| 3 | 360 | 40 | 0 | 2467 | 682 | 1364,2 | 140 | 56 | 53,11 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 7 | 26,63 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 7 | 29,16 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 7 | 26,1 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 28 | 43,28 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 28 | 40,39 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 28 | 39,94 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 56 | 52,68 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 56 | 49,15 |
| 4 | 340 | 60 | 0 | 2558 | 681,3 | 1362,7 | 140 | 56 | 50,57 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 7 | 24,24 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 7 | 24,5 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 7 | 26,27 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 28 | 40,32 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 28 | 40,28 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 28 | 37,9 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 56 | 48,64 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 56 | 46,34 |
| 5 | 320 | 80 | 0 | 2650 | 680,6 | 1361,2 | 140 | 56 | 47,51 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 7 | 23,58 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 7 | 23,94 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 7 | 26,58 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 28 | 38,83 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 28 | 40,11 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 28 | 35,07 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 56 | 45,9 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 56 | 42,78 |
| 6 | 300 | 100 | 0 | 2586 | 680 | 1359,7 | 140 | 56 | 44,22 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 7 | 23,05 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 7 | 23,67 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 7 | 19,28 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 28 | 37,62 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 28 | 35,66 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 28 | 34,73 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 56 | 38,8 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 56 | 42,12 |
| 7 | 280 | 120 | 0 | 2636 | 679 | 1358 | 140 | 56 | 43,29 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 7 | 42,300 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 7 | 37,300 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 7 | 40,400 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 28 | 45,260 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 28 | 48,100 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 28 | 44,630 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 56 | 55,440 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 56 | 57,170 |
| 8 | 380 | 20 | 68,2 | 2631 | 614,1 | 1364,7 | 140 | 56 | 54,190 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 7 | 40,07 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 7 | 43,65 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 7 | 43,47 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 28 | 49,5 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 28 | 46,92 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 28 | 47,58 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 56 | 59,23 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 56 | 57,09 |
| 9 | 380 | 20 | 136,4 | 2617 | 545,5 | 1363,8 | 140 | 56 | 54,68 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 7 | 46,06 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 7 | 42,72 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 7 | 45,02 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 28 | 51,27 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 28 | 48,64 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 28 | 48,59 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 56 | 57,4 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 56 | 60,76 |
| 10 | 380 | 20 | 204,4 | 2619 | 477 | 1362,9 | 140 | 56 | 57,34 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 7 | 27,380 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 7 | 34,100 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 7 | 28,520 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 28 | 45,120 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 28 | 45,670 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 28 | 47,210 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 56 | 59,770 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 56 | 55,460 |
| 11 | 400 | 0 | 0 | 2544 | 665,8 | 1329,7 | 160 | 56 | 57,270 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 7 | 27,51 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 7 | 27,49 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 7 | 29 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 28 | 42,88 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 28 | 39,14 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 28 | 42,48 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 56 | 49,31 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 56 | 50,07 |
| 12 | 380 | 20 | 0 | 2516 | 664,1 | 1328,2 | 160 | 56 | 50,62 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 7 | 25,59 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 7 | 26,03 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 7 | 26,38 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 28 | 38,51 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 28 | 39,15 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 28 | 39,34 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 56 | 45,51 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 56 | 45,43 |
| 13 | 360 | 40 | 0 | 2478 | 663,3 | 1326,7 | 160 | 56 | 44,06 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 7 | 24,97 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 7 | 26,07 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 7 | 23,95 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 28 | 36,43 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 28 | 39,78 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 28 | 39 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 56 | 44,43 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 56 | 45,26 |
| 14 | 340 | 60 | 0 | 2453 | 662,6 | 1325,2 | 160 | 56 | 41,41 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 7 | 20,93 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 7 | 23,25 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 7 | 21,82 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 28 | 38,46 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 28 | 35,93 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 28 | 37,21 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 56 | 42,38 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 56 | 38,82 |
| 15 | 320 | 80 | 0 | 2442 | 661,9 | 1323,7 | 160 | 56 | 41,8 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 7 | 20,57 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 7 | 21,89 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 7 | 18,14 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 28 | 36,36 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 28 | 33,52 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 28 | 35,12 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 56 | 37,11 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 56 | 39,04 |
| 16 | 300 | 100 | 0 | 2368 | 661,1 | 1322,2 | 160 | 56 | 42,35 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 7 | 18,12 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 7 | 20,73 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 7 | 18,14 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 28 | 32 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 28 | 34,76 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 28 | 35,25 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 56 | 35,25 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 56 | 37,03 |
| 17 | 280 | 120 | 0 | 2352 | 660,4 | 1320,7 | 160 | 56 | 38,12 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 7 | 39,620 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 7 | 36,190 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 7 | 41,190 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 28 | 42,170 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 28 | 45,310 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 28 | 44,820 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 56 | 53,930 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 56 | 49,290 |
| 18 | 380 | 20 | 66,4 | 2585 | 597,3 | 1327,3 | 160 | 56 | 49,180 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 7 | 43 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 7 | 39,69 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 7 | 40,31 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 28 | 47,9 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 28 | 44,72 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 28 | 43,88 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 56 | 54,2 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 56 | 51,83 |
| 19 | 380 | 20 | 132,6 | 2619 | 530,5 | 1326,4 | 160 | 56 | 49,97 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 7 | 42,26 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 7 | 45,05 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 7 | 57,37 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 28 | 44,6 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 28 | 49,32 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 28 | 45,44 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 56 | 53,92 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 56 | 54,01 |
| 20 | 380 | 20 | 198,8 | 2635 | 463,9 | 1325,5 | 160 | 56 | 57,37 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 7 | 27,570 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 7 | 28,820 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 7 | 27,620 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 28 | 42,190 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 28 | 42,860 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 28 | 42,450 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 56 | 53,830 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 56 | 51,980 |
| 21 | 400 | 0 | 0 | 2629 | 649,8 | 1299,7 | 176 | 56 | 50,180 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 7 | 27,23 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 7 | 26,78 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 7 | 25,49 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 28 | 40,53 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 28 | 40,68 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 28 | 41,79 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 56 | 45,93 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 56 | 45,32 |
| 22 | 380 | 20 | 0 | 2450 | 649,1 | 1298,2 | 176 | 56 | 46,75 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 7 | 25,09 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 7 | 25,94 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 7 | 24,87 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 28 | 36,69 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 28 | 39,53 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 28 | 37,78 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 56 | 43,85 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 56 | 44,28 |
| 23 | 360 | 40 | 0 | 2599 | 648,3 | 1296,7 | 176 | 56 | 45,37 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 7 | 20,4 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 7 | 21,87 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 7 | 24,94 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 28 | 38,38 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 28 | 37,14 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 28 | 35,49 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 56 | 40,1 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 56 | 43,48 |
| 24 | 340 | 60 | 0 | 2553 | 647,6 | 1295,2 | 176 | 56 | 42,42 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 7 | 18,65 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 7 | 22,82 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 7 | 20,93 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 28 | 36,88 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 28 | 33,74 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 28 | 37,39 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 56 | 39,58 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 56 | 38,84 |
| 25 | 320 | 80 | 0 | 2600 | 646,9 | 1293,7 | 176 | 56 | 41,58 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 7 | 18,72 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 7 | 16,97 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 7 | 22,82 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 28 | 34,28 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 28 | 35,41 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 28 | 30,81 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 56 | 36,07 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 56 | 39,46 |
| 26 | 300 | 100 | 0 | 2605 | 646,1 | 1292,2 | 176 | 56 | 40,57 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 7 | 19,47 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 7 | 19,54 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 7 | 15,59 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 28 | 34,72 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 28 | 29,82 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 28 | 31,47 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 56 | 33,72 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 56 | 34,8 |
| 27 | 280 | 120 | 0 | 2618 | 645,4 | 1290,7 | 176 | 56 | 37,68 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 7 | 32,430 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 7 | 33,730 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 7 | 35,850 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 28 | 41,470 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 28 | 40,400 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 28 | 45,030 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 56 | 48,430 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 56 | 47,060 |
| 28 | 380 | 20 | 68,2 | 2540 | 614,1 | 1364,7 | 176 | 56 | 45,520 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 7 | 38,56 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 7 | 37,1 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 7 | 35,94 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 28 | 43,8 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 28 | 42,32 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 28 | 46,19 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 56 | 50 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 56 | 49,02 |
| 29 | 380 | 20 | 136,4 | 2594 | 545,5 | 1363,8 | 176 | 56 | 45,88 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 7 | 37,24 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 7 | 41,02 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 7 | 37,85 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 28 | 45,32 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 28 | 44,42 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 28 | 47,96 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 56 | 48,27 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 56 | 52,39 |
| 30 | 380 | 20 | 204,4 | 2527 | 477 | 1362,9 | 176 | 56 | 47,84 |

Makalenin geliş tarihi 9 Haziran 2026, kabul tarihi 27 Temmuz 2026’dır.

## Kaynakça

1. Monteiro, P. J. M., Miller, S. A. & Horvath, A. Towards sustainable concrete. Nat. Mater. 16, 698–699 (2017).

2. Miller, S. A., John, V. M., Pacca, S. A. & Horvath, A. Carbon dioxide reduction potential in the global cement industry by 2050. Cem. Concr Res. 114, 115–124 (2018).

3. Khan, M. N. N., Saha, A. K. & Sarker, P. K. Reuse of waste glass as a supplementary binder and aggregate for sustainable cement- based construction materials: A review. J. Build. Eng. 28, 101052. https://doi.org/10.1016/j.jobe.2019.101052 (2020).

4. Islam, G. M. S., Rahman, M. & Kazi, N. Waste glass powder as partial replacement of cement for sustainable concrete practice. Int. J. Sustain. built Environ. Elsevier. 6, 37–44 (2017).

5. Aliabdo, A. A., Abd Elmoaty, M. & Aboshama, A. Y. Utilization of waste glass powder in the production of cement and concrete. Constr. Build. Mater. Elsevier. 124, 866–877 (2016).

6. Shayan, A. & Xu, A. Value-added utilisation of waste glass in concrete. Cem. Concr Res. Elsevier. 34, 81–89 (2004).

7. Schwarz, N., Cam, H. & Neithalath, N. Influence of a fine glass powder on the durability characteristics of concrete and its comparison to fly ash. Cem. Concr Compos. Elsevier. 30, 486–496 (2008).

8. Sadagopan, M. et al. Assessing Climate Benefits and Circularity of Using Glass Waste in Concrete and New Glass Production. Mater. (Basel). 19, 1750. https://doi.org/10.3390/ma19091750 (2026).

9. Jin, Z. et al. Mechanical properties and life cycle assessment (LCA) of waste glass reinforced concrete. J. Build. Eng. 96, 110643. https://doi.org/10.1016/j.jobe.2024.110643 (2024).

10. Yeh, I-C. Modeling of strength of high-performance concrete using artificial neural networks. Cem. Concr Res. Elsevier. 28, 1797– 1808 (1998).

11. Zain, M. F. M., Abd, S. M., Sopian, K., Jamil, M. & Che-Ani, A. I. Mathematical regression model for the prediction of concrete strength. WSEAS Int. Conf. Proc. Math. Comput. Sci. Eng. WSEAS, 313–330 (2008).

12. Chou, J-S., Tsai, C-F., Pham, A-D. & Lu, Y-H. Machine learning in concrete strength simulations: Multi-nation data analytics. Constr. Build. Mater. Elsevier. 73, 771–780 (2014).

13. Behnood, A., Verian, K. P. & Gharehveran, M. M. Evaluation of the splitting tensile strength in plain and steel fiber-reinforced concrete based on the compressive strength. Constr. Build. Mater. Elsevier. 98, 519–529 (2015).

14. Nguyen, H., Vu, T., Vo, T. P. & Thai, H-T. Efficient machine learning models for prediction of concrete strengths. Constr. Build. Mater. 266, 120950. https://doi.org/10.1016/j.conbuildmat.2020.120950 (2021).

15. Federico, L. M. & Chidiac, S. E. Waste glass as a supplementary cementitious material in concrete–critical review of treatment methods. Cem. Concr Compos. Elsevier. 31, 606–610 (2009).

16. Ling, T-C., Poon, C-S. & Wong, H-W. Management and recycling of waste glass in concrete products: Current situations in Hong Kong. Resour. Conserv. Recycl Elsevier. 70, 25–31 (2013).

17. Shao, Y., Lefort, T., Moras, S. & Rodriguez, D. Studies on concrete containing ground waste glass. Cem. Concr Res. Elsevier. 30, 91–100 (2000).

18. Schwarz, N. & Neithalath, N. Influence of a fine glass powder on cement hydration: Comparison to fly ash and modeling the degree of hydration. Cem. Concr Res. Elsevier. 38, 429–436 (2008).

19. Du, H. & Tan, K. H. Waste glass powder as cement replacement in concrete. J. Adv. Concr Technol. Japan Concrete Inst. 12, 468–477 (2014).

20. Kamali, M. & Ghahremaninezhad, A. Effect of glass powders on the mechanical and durability properties of cementitious materials. Constr. Build. Mater. Elsevier. 98, 407–416 (2015).

21. Topcu, I. B. & Canbaz, M. Properties of concrete containing waste glass. Cem. Concr Res. Elsevier. 34, 267–274 (2004).

22. Taha, B. & Nounu, G. Properties of concrete contains mixed colour waste recycled glass as sand and cement replacement. Constr. Build. Mater. Elsevier. 22, 713–720 (2008).

23. Rajabipour, F., Maraghechi, H. & Fischer, G. Investigating the alkali-silica reaction of recycled glass aggregates in concrete materials. J. Mater. Civ. Eng. Am. Soc. Civil Eng. 22, 1201–1208 (2010).

24. Mirzahosseini, M. & Riding, K. A. Effect of curing temperature and glass type on the pozzolanic reactivity of glass powder. Cem. Concr Res. Elsevier. 58, 103–111 (2014).

25. Park, S. B., Lee, B. C. & Kim, J. H. Studies on mechanical properties of concrete containing waste glass aggregate. Cem. Concr Res. Elsevier. 34, 2181–2189 (2004).

26. Ismail, Z. Z. & Al-Hashmi, E. A. Recycling of waste glass as a partial replacement for fine aggregate in concrete. Waste Manag Elsevier. 29, 655–659 (2009).

27. Tan, K. H. & Du, H. Use of waste glass as sand in mortar: Part I–Fresh, mechanical and durability properties. Cem. Concr Compos. Elsevier. 35, 109–117 (2013).

28. Saha, A., Aditto, F. S., Kundu, L., Sobuz, M. H. R. & Sunny, M. M. H. Analysis of waste glass as a partial substitute for coarse aggregate in self-compacting concrete: An experimental and machine learning study. J. Build. Eng. 98, 111112. https:/ /doi.org/1 0. 1016/j.j obe.2024.1 11112 (2024).

29. Tucker, E. L., Ferraro, C. C., Laux, S. J. & Townsend, T. G. Economic and life cycle assessment of recycling municipal glass as a pozzolan in portland cement concrete production. Resour. Conserv. Recycl Elsevier. 129, 240–247 (2018).

30. Deschamps, J., Simon, B., Tagnit-Hamou, A. & Amor, B. Is open-loop recycling the lowest preference in a circular economy? Answering through LCA of glass powder in concrete. J. Clean. Prod. Elsevier. 185, 14–22 (2018).

31. Ni, H-G. & Wang, J-Z. Prediction of compressive strength of concrete by neural networks. Cem. Concr Res. Elsevier. 30, 1245–1250 (2000).

32. Gupta, R., Kewalramani, M. A. & Goel, A. Prediction of concrete strength using neural-expert system. J. Mater. Civ. Eng. Am. Soc. Civil Eng. 18, 462–466 (2006).

33. Duan, Z-H., Kou, S-C. & Poon, C-S. Prediction of compressive strength of recycled aggregate concrete using artificial neural networks. Constr. Build. Mater. Elsevier. 40, 1200–1206 (2013).

34. Yan, K. & Shi, C. Prediction of elastic modulus of normal and high strength concrete by support vector machine. Constr. Build. Mater. Elsevier. 24, 1479–1485 (2010).

35. Behnood, A. & Golafshani, E. M. Machine learning study of the mechanical properties of concretes containing waste foundry sand. Constr. Build. Mater. Elsevier. 243, 118152 (2020).

36. Erdal, H. I., Karakurt, O. & Namli, E. High performance concrete compressive strength forecasting using ensemble models based on discrete wavelet transform. Eng. Appl. Artif. Intell. Elsevier. 26, 1246–1254 (2013).

37. Alsaadawi, M. M., Hamed, A. K. & Elshaarawy, M. K. Enhanced prediction of fly ash concrete compressive strength using machine learning models. Eng. Comput. https://doi.org/10.1108/EC-08-2024-0774 (2026). 1–29.

38. Chou, J-S. & Pham, A-D. Enhanced artificial intelligence for ensemble approach to predicting high performance concrete compressive strength. Constr. Build. Mater. Elsevier. 49, 554–563 (2013).

39. Hamed, A. K., Alsaadawi, M. M. & Elshaarawy, M. K. Interpretable Deep Neural Network Deployment for Concrete Compressive Strength Prediction. J. Build. Pathol. Rehabil. 11, 98. https://doi.org/10.1007/s41024-025-00752-z (2026).

40. Mousa, E. et al. Explainable machine learning and experimental modeling of mechanical properties in stabilized full-depth reclaimed pavement materials. Road. Mater. Pavement Des. 1–43. https://doi.org/10.1080/14680629.2026.2627519 (2026).

41. Asteris, P. G., Skentou, A. D., Bardhan, A., Samui, P. & Pilakoutas, K. Predicting concrete compressive strength using hybrid ensembling of surrogate machine learning models. Cem. Concr Res. 145, 106449. https://doi.org/10.1016/j.cemconres.2021.106449 (2021).

42. Sayed Ahmed, M. M., Khursheed, M. Z., Alshameri, B., Hamed, A. K. & Elshaarawy, M. K. Estimating seepage in heterogeneous earthfill dams on permeable foundations using explainable machine learning. Sci. Rep. Nat. Publishing Group. UK Lond. 16, 12060 (2026).

43. Chaabene, W. & Ben, Nehdi, M. L. Novel soft computing hybrid model for predicting shear strength and failure mode of SFRC beams with superior accuracy Vol. 3, 100070 (Compos Part C Open Access. Elsevier;, 2020).

44. Nafees, A. et al. Predictive Modeling of Mechanical Properties of Silica Fume-Based Green Concrete Using Artificial Intelligence Approaches: MLPNN, ANFIS, and GEP. Mater. (Basel). 14, 7531. https://doi.org/10.3390/ma14247531 (2021).

45. Mirzahosseini, M., Jiao, P., Barri, K., Riding, K. A. & Alavi, A. H. New machine learning prediction models for compressive strength of concrete modified with glass cullet. Eng. Comput. 36, 876–898. https://doi.org/10.1108/EC-08-2018-0348 (2019).

46. Ben Seghier, M. E. A., Golafshani, E. M., Jafari-Asl, J. & Arashpour, M. Metaheuristic‐based machine learning modeling of the compressive strength of concrete containing waste glass. Struct. Concr. 24, 5417–5440. https://doi.org/10.1002/suco.202200260 (2023).

47. Kovačević, M., Grubeša, I. N., Hadzima-Nyarko, M. & Nyarko, E. K. Application of machine learning models for the compressive strength prediction of concrete with glass waste powder. Artif Intell. Appl. Sustain. Constr. 123–149. https://doi.or g/10.1016/ B97 8-0-443 -13191-2.0 0004-3 (2024)

48. Donmez, I. & Gucluer, K. Metaheuristic-optimized machine learning models for predicting compressive strength and assessing sustainability of waste glass powder additive mortars. Clean. Eng. Technol. 31, 101156. https://doi.org/10.1016/j.clet.2026.101156 (2026).

49. Cakiroglu, C., Batool, F., Sangi, A. J., Fatima, B. & Nehdi, M. L. Explainable machine learning predictive model for mechanical strength of recycled ceramic tile-based concrete. Mater. Today Commun. 44, 112139. https://doi.org/10.1016/j.mtcomm.2025.112139 (2025).

50. Shams, A., Elshikh, M. M. Y., Kaloop, M. R., Hu, J. W. & Abd El-Mohsen, I. An experimental study on the mechanical and durability characteristics enhancements of sustainable concrete using waste glass. Adv. Concr. Constr. Technol. 20, 455 (2025).

51. Emerson, R. W. Causation and Pearson’s Correlation Coefficient. J. Vis. Impair Blind. 109, 242–244. https://doi.or g/10.1177/ 01454 82X15 10900311 (2015).

52. Xu, D. et al. The influence of curing regimes on hydration, microstructure and compressive strength of ultra-high performance concrete: A review. J. Build. Eng. 76, 107401. https://doi.org/10.1016/j.jobe.2023.107401 (2023).

53. Baran, T. & Pichniarczyk, P. Correlation factor between heat of hydration and compressive strength of common cement. Constr. Build. Mater. 150, 321–332. https://doi.org/10.1016/j.conbuildmat.2017.06.025 (2017).

54. Zeybek, Ö. et al. Influence of Replacing Cement with Waste Glass on Mechanical Properties of Concrete. Materials (Basel) 15, 7513. https://doi.org/10.3390/ma15217513 (2022).

55. Safi, H. U., Behsoodi, M. M. & Sharifi, M. N. A Comparative Analysis of Compressive and Flexural Strength in Concrete with Partial Cement Replacement using Waste Glass Powder. Indones. J. Mater. Res. 2, 16–22. https://doi.org/10.26554/ijmr.20242120 (2024).

56. Singh, S. B., Munjal, P. & Thammishetti, N. Role of water/cement ratio on strength development of cement mortar. J. Build. Eng. 4, 94–100. https://doi.org/10.1016/j.jobe.2015.09.003 (2015).

57. Karasin, A. et al. The Effect of Basalt Aggregates and Mineral Admixtures on the Mechanical Properties of Concrete Exposed to Sulphate Attacks. Materials (Basel) 15, 1581. https://doi.org/10.3390/ma15041581 (2022).

58. Alsaadawi, M. M., Elshaarawy, M. K. & Hamed, A. K. Concrete compressive strength classification using hybrid machine learning models and interactive GUI. Innov. Infrastruct. Solut. 10, 198. https://doi.org/10.1007/s41062-025-01983-2 (2025).

59. Khan, M. I. & Abbas, Y. M. Intelligent data-driven compressive strength prediction and optimization of reactive powder concrete using multiple ensemble-based machine learning approach. Constr. Build. Mater. 404, 133148. https://do            i.org/10.1 016/j.conb  uild mat.20 23.133148 (2023).

60. Hamed, A. K. & Elshaarawy, M. K. Soft computing approaches for forecasting discharge over symmetrical piano key weirs. AI Civ. Eng. https://doi.org/10.1007/s43503-024-00048-0 (2025).

61. Elshaarawy, M. K., Hamed, A. K. & Alsaadawi, M. M. Hybrid gradient boosting models for concrete compressive strength classification and prediction. Int. J. Mach. Learn. Cybern. https://doi.org/10.1007/s13042-025-02776-w (2025).

62. Wani, S. R. & Suthar, M. Evaluating the efficiency of artificial neural networks and tree-based techniques for forecasting the flexural strength of concrete using waste foundry sand. Asian J. Civ. Eng. 25, 5481–5503. https://doi.o rg/10.1007 /s42107-02 4-011 24-7 (2024).

63. Manhas, A., Mehta, S. & Sharma, S. Predictive modeling and strength optimization of sustainable concrete incorporating glass fiber and marble dust using machine learning techniques. Asian J. Civ. Eng. 26, 2781–2799. https://do     i.org/10.1 007/s42107 -025-0 1342 -7 (2025).

64. Ren, Y. et al. Machine learning-based prediction of elliptical double steel columns under compression loading. J. Big Data 12, 50. https://doi.org/10.1186/s40537-025-01081-1 (2025).

65. Alnadish, A. M., Hamza, M., Ali, S., Murad, N. & Durrani, S. M. K. Machine learning–driven optimization of compressive and tensile strength in concrete with GGBS, eggshell powder, and waste glass powder. Sci. Rep. 15, 40499. https://doi.or g/10.1038/ s415 98-025 -24438-1 (2025).

66. Koya, B. P., Aneja, S., Gupta, R. & Valeo, C. Comparative analysis of different machine learning algorithms to predict mechanical properties of concrete. Mech. Adv. Mater. Struct. 29, 4032–4043. https://doi.org/10.1080/15376494.2021.1917021 (2022).

67. Hussien, A. A., Nashaat, H. & Abdel-Kader, R. F. Evaluating AI Approaches for 5G Network Traffic Prediction: A Comparative Analysis 124–135 (Springer Nature Switzerland, 2025). https://doi.org/10.1007/978-3-031-81308-5_12

68. Das, P. & Kashem, A. Hybrid machine learning approach to prediction of the compressive and flexural strengths of UHPC and parametric analysis with shapley additive explanations. Case Stud. Constr. Mater. 20, e02723. https: //doi.org/ 10.1016/j. cscm.2023 .e02723 (2024).

69. Zhang, J., Li, D. & Wang, Y. Toward intelligent construction: Prediction of mechanical properties of manufactured-sand concrete using tree-based models. J. Clean. Prod. 258, 120665. https://doi.org/10.1016/j.jclepro.2020.120665 (2020).

70. Lundh, F. An introduction to tkinter. https://www.pythonware.com/library/tkinter/introduction/index.htm 539–540 (1999).

71. Yehia, S. A., Shahin, R. I. & Fayed, S. Compressive behavior of eco-friendly concrete containing glass waste and recycled concrete aggregate using experimental investigation and machine learning techniques. Constr. Build. Mater. 436, 137002. https://d                             oi.org/1 0.1016/j.con  buildmat.2 024.137002 (2024).

72. Sinkhonde, D., Bezabih, T., Mirindi, D., Mashava, D. & Mirindi, F. Ensemble machine learning algorithms for efficient prediction of compressive strength of concrete containing tyre rubber and brick powder. Clean. Waste Syst. 10, 100236. https: //doi.org/ 10.10 16/j. clwas.2025 .100236 (2025).

73. Bypour, M., Yekrangnia, M. & Kioumarsi, M. Machine learning-driven optimization for predicting compressive strength in fly ash geopolymer concrete. Clean. Eng. Technol. 25, 100899. https://doi.org/10.1016/j.clet.2025.100899 (2025).

## Teşekkür

Yazarlar, düzenlemeleri ve yorumları için dergi editörüne ve isimsiz hakemlere teşekkür eder.

### Yazar katkıları

Çalışma fikri A.S.’ye, yazılım S.R.W.’ye aittir. Verileri E.M., A.S. ve S.R.W. düzenlemiştir. Sonuçları A.K.H. analiz edip yorumlamış ve ilk taslağı yazmıştır. Metni A.K.H., E.M. ve S.R.W. gözden geçirip düzenlemiştir. Tüm yazarlar sonuçları inceleyip kabul etmiş ve makalenin son sürümünü onaylamıştır.

### Finansman

Açık erişim yayının finansmanı, Egyptian Knowledge Bank (EKB) iş birliğiyle Science, Technology & Innovation Funding Authority (STDF) tarafından sağlanmıştır.

## Beyanlar ve ek bilgiler

Yazarlar herhangi bir çıkar çatışması olmadığını beyan eder. Yazışmalar ve malzeme talepleri A.K.H.’ye yöneltilmelidir. Ayrı basım ve izin bilgileri www.nature.com/reprints adresinde bulunabilir. Springer Nature, yayımlanan haritalardaki ve kurumsal bağlantılardaki yargı yetkisi iddiaları konusunda tarafsızdır.

### Açık erişim

Makale Creative Commons Atıf 4.0 Uluslararası Lisansı kapsamında yayımlanmıştır. Özgün yazarlar ve kaynak uygun biçimde belirtilir, lisansa bağlantı verilir ve değişiklik yapılıp yapılmadığı açıklanırsa eser her ortam ve biçimde kullanılabilir, paylaşılabilir, uyarlanabilir, dağıtılabilir ve çoğaltılabilir. Malzemeye ait açıklamada aksi belirtilmedikçe görseller ve üçüncü taraf malzemeleri de bu lisansa dahildir. Bir malzeme lisans kapsamında değilse ve planlanan kullanım yasal düzenlemelerin izin verdiği kapsamı aşıyorsa hak sahibinden doğrudan izin alınmalıdır. Lisans: https://creativecommons.org/licenses/by/4.0/

© Yazarlar 2026. Bu dosya, Scientific Reports 16, 24524 (2026) künyeli makalenin Türkçe çevirisidir. Metin ve tablo düzeni Türkçe okumaya uyarlanmıştır. Özgün makale: https://doi.org/10.1038/s41598-026-64655-w
