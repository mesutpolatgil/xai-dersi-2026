"""analiz.ipynb defterini üretir ve çalıştırır: python defter_olustur.py"""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

H = []
md = lambda s: H.append(nbf.v4.new_markdown_cell(s))
code = lambda s: H.append(nbf.v4.new_code_cell(s))

md("""# Makale Yeniden Üretimi: Apley ve Zhu (2020) — ALE grafikleri

**Öğrenci:** Ahmet Batuhan Kaya (20269348005) · **Bölüm:** Molnar, Bölüm 20: Biriktirilmiş Yerel Etkiler (ALE)

Apley, D. W. ve Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. *Journal of the Royal Statistical Society Series B*, 82(4), 1059–1086.

Defterin bölümleri:
0. ALE, PD ve M'nin uygulaması (`ale_yontem.py`) ve iki kuramsal kontrol
1. Makalenin Örnek 1'i: regresyon ağacı
2. Makalenin Örnek 2'si: sinir ağı, 50 tekrar
3. Makalenin 5.2. bölümü: gelir verisi, süre karşılaştırması
4. Uzantı: kitabın bisiklet verisinde "gizli ikiz"
5. Özet

`YENIDEN_CALISTIR = False` iken uzun deneylerin sonuçları `sonuclar/` klasöründen okunur (gelir deneyi PD yüzünden ~10 dk sürer). Kısa hücreler her durumda canlı çalışır.""")
code("""YENIDEN_CALISTIR = False

import numpy as np, pandas as pd, matplotlib.pyplot as plt, subprocess, sys
from IPython.display import Image, display
import ale_yontem as A
pd.set_option("display.precision", 3)
if YENIDEN_CALISTIR:
    for s in ["calistir_sim.py", "calistir_gelir.py", "calistir_bisiklet.py", "figurler.py"]:
        subprocess.run([sys.executable, s], check=True)""")

md("""## 0. Uygulama ve kuramsal kontroller

`ale_yontem.py` makalenin Denklem 11-12'sini (birinci derece) ve ikinci dereceden tahmini uygular. Kutu sınırları makaledeki gibi niceliklerdir.

**Kontrol 1, toplamsal yansızlık:** $f = x_1 + x_2^2$ modelin kendisiyse, korelasyon ne olursa olsun ALE ana etkileri gerçek bileşenleri vermeli.
**Kontrol 2, çarpım örneği (5.1):** $f = x_1 x_2$, korelasyonlu standart normal girdiler. Kuramsal ALE: $\\rho\\,x_1^2/2$ (merkezlenince $\\rho(x_1^2-1)/2$). PD ise sıfır.""")
code("""r = np.random.default_rng(0)
x = r.uniform(0, 1, 5000)
X = np.c_[x + r.normal(0, .05, 5000), x + r.normal(0, .05, 5000)]
f = lambda X: X[:, 0] + X[:, 1] ** 2
for j, g in ((0, X[:, 0]), (1, X[:, 1] ** 2)):
    z, a = A.ale_1(f, X, j, 40)
    print(f"Kontrol 1, X{j+1}: ALE ile gerçek bileşen arasındaki fark (RMSE) = {A.merkezli_hata(z, a, X[:, j], g):.4f}")

rho = 0.7
Z = r.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 20000)
g = lambda X: X[:, 0] * X[:, 1]
z, a = A.ale_1(g, Z, 0, 50)
p = A.pd_1(g, Z, 0, z)
print(f"Kontrol 2: ALE ile rho*x^2/2 arasındaki fark = {A.merkezli_hata(z, a, Z[:, 0], rho * Z[:, 0]**2 / 2):.3f}"
      f"; PD aralığı [{p.min():.3f}, {p.max():.3f}]")""")
code("""Image("sekiller/sekil5_carpim.png")""")

md("""## 1. Örnek 1: regresyon ağacı

$n = 200$; $X_1, X_2$ $x_2 = x_1$ doğrusu boyunca düzgün + $N(0, 0{,}05^2)$ gürültü; $Y = X_1 + X_2^2$ (gürültüsüz); 100 yapraklı regresyon ağacı. Aşağıdaki hücre deneyi baştan, canlı çalıştırır (~1 sn).""")
code("""from sklearn.tree import DecisionTreeRegressor
rng = np.random.default_rng(2020)
x = rng.uniform(0, 1, 200)
X1 = np.c_[x + rng.normal(0, .05, 200), x + rng.normal(0, .05, 200)]
y1 = X1[:, 0] + X1[:, 1] ** 2
agac = DecisionTreeRegressor(max_leaf_nodes=100, random_state=0).fit(X1, y1)
sat = []
for j, gercek in ((0, X1[:, 0]), (1, X1[:, 1] ** 2)):
    z, a = A.ale_1(agac.predict, X1, j, 40)
    p = A.pd_1(agac.predict, X1, j, z)
    mx, m = A.m_1(agac.predict, X1, j, z)
    sat.append({"öznitelik": f"X{j+1}", "ALE": A.merkezli_hata(z, a, X1[:, j], gercek),
                "PD": A.merkezli_hata(z, p, X1[:, j], gercek), "M": A.merkezli_hata(mx, m, X1[:, j], gercek)})
print("Gerçek etkiye uzaklık (merkezlenmiş RMSE, düşük iyi):")
display(pd.DataFrame(sat).set_index("öznitelik").round(3))
print(pd.read_csv("sonuclar/ornek1_veri_disi.csv").assign(veri_disi=lambda d: (100*d.veri_disi).round()).to_string(index=False))""")
code("""Image("sekiller/sekil1_ornek1.png")""")
md("""PD, $x_1$'in küçük değerlerinde etkiyi abartıyor (eğri gerçeğin üstünde), $x_2$'nin küçük değerlerinde küçümsüyor (altında); makalenin Şekil 6'sında anlatılan yön. M grafikleri iki etkiyi karıştırdığı için iki öznitelikte de en kötü. PD'nin değerlendirdiği noktaların yarıdan fazlası, en yakın eğitim noktasına 0,1'den uzak.""")

md("""## 2. Örnek 2: sinir ağı, 50 tekrar

$Y = X_1 + X_2^2 + N(0, 0{,}1^2)$; 10 gizli düğümlü, lojistik etkinleşimli, ağırlık cezası $10^{-4}$ bir sinir ağı (`MLPRegressor`, `lbfgs`; `nnet` gibi 5 rastgele başlangıçtan en iyisi). 50 bağımsız veri seti.""")
code("""h2 = pd.read_csv("sonuclar/ornek2_hata.csv")
print("Eğitim r^2 ortalaması:", round(h2.r2_egitim.mean(), 3), "(makalede CV ile 0,965-0,975)")
ozet = h2.groupby(["oznitelik", "yontem"]).rmse.agg(["median", "mean", "max"])
display(ozet.round(3))
gen = h2.pivot_table(index=["tekrar", "oznitelik"], columns="yontem", values="rmse")
print("ALE'nin PD'den daha yakın olduğu durum:", int((gen.ALE < gen.PD).sum()), "/", len(gen))
print("PD hatasının 0,1'i geçtiği durum:", int((gen.PD > 0.1).sum()), "; ALE için:", int((gen.ALE > 0.1).sum()))""")
code("""Image("sekiller/sekil2_ornek2.png")""")

md("""## 3. Gelir verisi (makale 5.2)

UCI Adult'ın `adult.data` kısmı, eksik satırlar atılınca $n = 30.162$ (makaledeki sayı). 12 öznitelik. Model: gradyan artırmalı ağaçlar (`HistGradientBoostingClassifier`), öğrenme oranı 0,02, ağaç başına 3 bölme, ağaç sayısı erken durdurmayla. Tahmin log-odds ölçeğinde. Bu bölüm kaydedilmiş sonuçları okur.""")
code("""display(pd.read_csv("sonuclar/gelir_model.csv").round(3))
sure = pd.read_csv("sonuclar/gelir_sure.csv")
sure["PD / ALE"] = (sure.PD_sn / sure.ALE_sn).round(0)
display(sure.round(1))
e = pd.read_csv("sonuclar/gelir_ana_etkiler.csv")
for oz, g in e.groupby("oznitelik"):
    g = g.reset_index(drop=True)
    print(f"{oz:14s} ALE zirvesi x = {g.x[g.ALE.idxmax()]:5.1f} | ALE-PD korelasyonu {np.corrcoef(g.ALE, g.PD)[0,1]:.3f}")
eg = e[e.oznitelik == "egitim_yili"].set_index("x").ALE
print("\\nEğitimde ardışık sıçramalar (log-odds):")
print(eg.diff().round(2).dropna().to_string())""")
code("""Image("sekiller/sekil3_gelir.png")""")
md("""Makalenin bulguları: yaşla birlikte 50 civarına kadar artış, sonra düşüş (bizde zirve 48); eğitimle tekdüze artış; haftalık saatte yaklaşık 50'ye kadar artış; PD ile ALE neredeyse özdeş (bizde korelasyon 0,99+). Eğitimde büyük sıçramalar 12→13 (önlisans→lisans) ve 14→15 (yüksek lisans→profesyonel) geçişlerinde; lisans→yüksek lisans (13→14) sıçraması bizde daha küçük. En büyük sayısal sıçrama 1→2'de, ama 1. düzeyde (okul öncesi) yalnızca 45 kişi var. Süre: bir ana etki için ALE ~5 sn, PD 40-330 sn; PD/ALE oranı kutu sayısının yarısı kadar, makalenin $K^{|J|}$ / $2^{|J|}$ hesabıyla uyumlu.""")

md("""## 4. Uzantı: bisiklet verisinde "gizli ikiz"

Kitabın 20. bölümü bisiklet verisinde sıcaklığın etkisini ALE ile çizer. Veride bir de **hissedilen sıcaklık** (`atemp`) var; sıcaklıkla korelasyonu 0,99. Bu, makalenin Örnek 1'indeki durumun gerçek hayattaki karşılığı. İki rastgele orman kuruyoruz: **A** kitabın öznitelikleri, **B** aynıları + ikiz. 20 bootstrap tekrarı. Aşağıdaki hücre tek bir tekrarı canlı çalıştırır (~10 sn).""")
code("""import calistir_bisiklet as B
d = B.bisiklet_verisi("veri/bike.RData")
y = d.cnt.values.astype(float)
ortak = np.linspace(np.quantile(d.temp, .02), np.quantile(d.temp, .98), 40)
egim, kesim = np.polyfit(d.temp, d.atemp, 1)
for ad, ikiz in (("A: kitap", False), ("B: ikizlerin toplamı", True)):
    Xd = B.tasarim(d, ikiz)
    js = list(Xd.columns).index("atemp") if ikiz else None
    ea, ep = B.tek_tekrar(Xd.values, y, 0, ortak, js, kesim + egim * ortak)
    print(f"{ad:22s} zirveden en sıcak güne düşüş: ALE {ea.max()-ea[-1]:5.0f}, PD {ep.max()-ep[-1]:5.0f} bisiklet")""")
code("""display(pd.read_csv("sonuclar/bisiklet_veri_disi.csv").round(3))
display(pd.read_csv("sonuclar/bisiklet_ozet.csv").round(1))
Image("sekiller/sekil4_bisiklet.png")""")
md("""- PD'nin modeli değerlendirdiği (sıcaklık, hissedilen sıcaklık) çiftlerinin **%70'i**, 2 °C yakınında hiç gerçek gün olmayan bölgede; ALE'de %2.
- Model A'da ALE sıcak günlerde zirveden ~710 bisikletlik bir düşüş gösteriyor; PD bu düşüşün yarısından azını gösteriyor (~390). Sıcaklık mevsimle de bağlı olduğu için PD tek başına bile "sıcak kış günleri" uyduruyor.
- İkiz eklenince sıcaklığın tek başına ALE'si küçülüyor (~280), çünkü model etkiyi iki ikiz arasında bölüyor. Ama **iki ikizin ALE'leri toplanınca** düşüş yeniden ~760: makalenin toplamsal ayrıştırma özelliği. PD toplamı yine ~340'ta kalıyor.
- Sonuç: Kitabın bisiklet örneğinde, aynı model için PD "sıcak hava kiralamayı pek azaltmıyor", ALE "zirveden sonra belirgin düşüş var" diyor; fark dışa değerlendirmeden geliyor.""")

md("""## 5. Özet

| Makalenin iddiası | Bizim sonucumuz |
|---|---|
| Örnek 1: ALE, PD ve M'den doğru | ✔ Hata ALE 0,065/0,075; PD 0,166/0,196; M 0,311/0,291 |
| Örnek 2: ALE her tekrarda doğru, PD sık sık bozuk | ✔ Medyan hata ALE 0,031; PD 0,047-0,050, en kötü PD 0,57 |
| Gelir verisi: yaş zirvesi ~50, eğitimle artış, saatle 50'ye kadar artış | ✔ (eğitimdeki sıçrama sıralaması kısmen farklı) |
| Gelir verisi: PD ve ALE neredeyse özdeş | ✔ Korelasyon 0,99+ |
| ALE çok daha hızlı | ✔ Ana etki ~5 sn'ye karşı 40-330 sn; etkileşim 10 sn'ye karşı ~18 dk (tahmini) |
| Toplamsal yansızlık, çarpım örneği | ✔ Kuramsal kontroller |
| Uzantı: bisiklet | PD sıcak günlerdeki düşüşün yarısını gizliyor; ALE ikizlerin toplamını koruyor |""")

nb = nbf.v4.new_notebook(cells=H)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbf.write(nb, "analiz.ipynb")
print("analiz.ipynb yazıldı")
