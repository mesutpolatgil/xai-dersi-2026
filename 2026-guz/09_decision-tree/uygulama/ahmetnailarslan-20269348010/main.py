# %% [markdown]
# # Bölüm 9 – Karar Ağacı: Uygulama
#
# Ahmet Nail Arslan (20269348010) – Açıklanabilir Yapay Zekâ (XAI), 2026 Güz
#
# Akış:
#   1. Köprü: kitaptaki bisiklet ağacı (derinlik 2) ve Gini önemi
#   2. Zorlu veri: Adult (48.842 kişi, yıllık gelir > 50K $)
#   3. Derinlik ve budama: yorumlanabilirlik ile doğruluk dengesi
#   4. Ağacı okumak: kurallar ve tek bir kişinin karar yolu
#   5. Kırma 1: Kararsızlık – veri biraz değişince ağaç değişir
#   6. Kırma 2: Basamak fonksiyonu – yaşın etkisi pürüzsüz değil
#   7. Kırma 3: Gini önemi yanıltır – rastgele kimlik sütunu "önemli" çıkar
#   8. Kırma 4: Doğrusal ilişkiyi ağaç basamaklarla taklit eder
#
# VS Code'da her "# %%" satırının üstündeki "Run Cell" ile ya da notebook'tan hücre hücre çalıştırın.

# %% 0. Kurulum
import os
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
VERI, SEKIL = KOK / "veri", KOK / "sekiller"
SEKIL.mkdir(exist_ok=True)
RNG = 42
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
MAVI, TURUNCU, GRI = "#2a78d6", "#eb6834", "#52514e"


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(SEKIL / ad, dpi=150, bbox_inches="tight")
    plt.show()


# %% [markdown]
# ## 1. Köprü: kitaptaki bisiklet ağacı
#
# Kitap, günlük kiralama sayısını derinliği 2 olan bir regresyon ağacıyla tahmin ediyor ve bölünmelerde
# yakın geçmişteki kiralama sayısını (`cnt_2d_bfr`) ve sıcaklığı (`temp`) buluyor. Aynısını kuralım.
# Veri: UCI Bike Sharing (`day.csv`). `cnt_2d_bfr` = iki gün önceki kiralama sayısı; sıcaklık °C'ye çevrildi.

# %% 1a. Bisiklet verisi ve derinliği 2 olan ağaç
gun = pd.read_csv(VERI / "day.csv")
gun["cnt_2d_bfr"] = gun["cnt"].shift(2)
gun["temp"] = gun["temp"] * 47 - 8
gun["hum"], gun["windspeed"] = gun["hum"] * 100, gun["windspeed"] * 67
# kitabın 3. baskısındaki 8 öznitelik (zaman eğilimi yerine cnt_2d_bfr)
bisiklet = gun.dropna()[["season", "holiday", "workingday", "weathersit", "temp", "hum", "windspeed",
                         "cnt_2d_bfr", "cnt"]]
Xb, yb = bisiklet.drop(columns="cnt"), bisiklet["cnt"]

agac2 = DecisionTreeRegressor(max_depth=2, random_state=RNG).fit(Xb, yb)
print(export_text(agac2, feature_names=list(Xb.columns), decimals=0))

plt.figure(figsize=(9, 4))
plot_tree(agac2, feature_names=list(Xb.columns), filled=True, impurity=False, precision=0, fontsize=9)
kaydet("01_bisiklet_agaci.png")

# %% [markdown]
# Kitaptakiyle aynı yapı: kök `cnt_2d_bfr`; az kiralama olan günlerde sıcaklık, çok kiralama olanlarda yine `cnt_2d_bfr`.
# Eşik değerleri için kitabın şekline bakın; birebir aynı olmaları beklenmez: kitap R'daki koşullu çıkarım ağacını
# (`partykit`) kullanıyor, biz CART (scikit-learn).
#
# Yaprak tahmini: o yapraktaki günlerin ortalama kiralama sayısı.

# %% 1b. Derin ağaçta safsızlık önemi – kitap: önce cnt_2d_bfr, sonra temp ve season; en az hava durumu
derin = DecisionTreeRegressor(min_samples_leaf=5, random_state=RNG).fit(Xb, yb)
onem_b = pd.Series(derin.feature_importances_, Xb.columns).sort_values()
onem_b.plot.barh(color=MAVI, figsize=(6, 3.2), title="Bisiklet: safsızlık azaltımına göre önem")
kaydet("02_bisiklet_onem.png")
print(onem_b.sort_values(ascending=False).round(3))

# %% [markdown]
# İlk iki öznitelik kitaptakiyle aynı (`cnt_2d_bfr`, `temp`). Sonrası farklı: bizde nem ve rüzgâr mevsimin önünde.
# Önem sıralaması ağacın derinliğine ve kurulum ayarlarına bağlıdır; 5. bölümde bunun neden güvenilmez olduğunu göreceğiz.

# %% [markdown]
# ## 2. Zorlu veri: Adult
#
# 1994 ABD nüfus sayımından 48.842 kişi; hedef yıllık gelirin 50.000 $'ı geçmesi (%24).
# Neden zorlu: dengesiz sınıflar, çok düzeyli kategorik öznitelikler (meslek 14, ülke 41 düzey),
# eksik değerler ("?"), çarpık sayısal öznitelikler (sermaye kazancı çoğunlukla 0).

# %% 2a. Veri
SUTUN = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
         "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]


def adult_oku(ad):
    yol = VERI / ad
    if not yol.exists():
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/" + ad
        pd.read_csv(url, header=None, skiprows=1 if ad.endswith("test") else 0).to_csv(yol, header=False, index=False)
    d = pd.read_csv(yol, header=None, names=SUTUN, skipinitialspace=True, na_values="?")
    d["income"] = d["income"].str.rstrip(".").eq(">50K").astype(int)
    return d


egitim, test = adult_oku("adult.data"), adult_oku("adult.test")
print("eğitim:", egitim.shape, "test:", test.shape, "| >50K oranı:", round(egitim.income.mean(), 3))
print("eksik değer:", egitim.isna().sum()[lambda s: s > 0].to_dict())

# %% 2b. Ön işlem: eğitim sırası zaten education_num'da; fnlwgt örnekleme ağırlığıdır, çıkarılır.
#     Kategorikler 0/1 sütunlara açılır (scikit-learn ağacı kategorileri doğrudan bölemez); eksikler "bilinmiyor".
KAT = ["workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country"]


def hazirla(d):
    d = d.drop(columns=["education", "fnlwgt"]).fillna("bilinmiyor")
    return pd.get_dummies(d.drop(columns="income"), columns=KAT, dtype=int), d["income"]


Xa, ya = hazirla(egitim)
Xt, yt = hazirla(test)
Xt = Xt.reindex(columns=Xa.columns, fill_value=0)
print("öznitelik sayısı (0/1 açılmış):", Xa.shape[1])
print("hep '<=50K' deseydik test doğruluğu:", round(1 - yt.mean(), 3))

# %% [markdown]
# ## 3. Derinlik ve budama
# Derinlik arttıkça eğitim doğruluğu artar; test doğruluğu bir noktadan sonra düşer (aşırı uyum).

# %% 3a. Derinliğe göre doğruluk ve yaprak sayısı
satir = []
for d in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]:
    m = DecisionTreeClassifier(max_depth=d, random_state=RNG).fit(Xa, ya)
    satir.append(dict(derinlik=d or "sınırsız", yaprak=m.get_n_leaves(),
                      egitim=m.score(Xa, ya), test=m.score(Xt, yt)))
derinlik = pd.DataFrame(satir)
print(derinlik.round(3).to_string(index=False))

ax = derinlik.iloc[:-1].plot(x="derinlik", y=["egitim", "test"], marker="o", color=[GRI, MAVI], figsize=(6, 3.3))
ax.set_ylabel("doğruluk")
ax.set_title("Adult: derinlik arttıkça aşırı uyum")
kaydet("03_derinlik.png")

# %% 3b. Maliyet-karmaşıklık budaması: alfa çapraz doğrulamayla (eğitim verisinin 8.000 kişilik örneğinde, hız için)
alt = Xa.sample(8000, random_state=RNG)
yol = DecisionTreeClassifier(random_state=RNG).cost_complexity_pruning_path(alt, ya[alt.index])
alfalar = np.unique(np.quantile(yol.ccp_alphas, np.linspace(.5, .995, 25)))
cv = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=RNG), alt, ya[alt.index], cv=5).mean() for a in alfalar]
en_iyi = alfalar[int(np.argmax(cv))]
budanmis = DecisionTreeClassifier(ccp_alpha=en_iyi, random_state=RNG).fit(Xa, ya)
print(f"seçilen alfa = {en_iyi:.5f} | yaprak = {budanmis.get_n_leaves()} | test doğruluğu = {budanmis.score(Xt, yt):.3f}")

# %% [markdown]
# Derinlik 3 (8 yaprak, test 0,845) ile budanmış ağaç (28 yaprak, 0,861) arasındaki fark yaklaşık 1,5 puan; ama 8 yaprağı bir insan okuyabilir,
# yüzlerce yaprağı okuyamaz. Yorumlanabilirlik için derinliği doğrudan sınırlamak daha anlaşılırdır.
#
# ## 4. Ağacı okumak

# %% 4a. Derinliği 3 olan ağaç: kurallar
agac3 = DecisionTreeClassifier(max_depth=3, random_state=RNG).fit(Xa, ya)
print("test doğruluğu:", round(agac3.score(Xt, yt), 3))
print(export_text(agac3, feature_names=list(Xa.columns), decimals=1, show_weights=True))

plt.figure(figsize=(13, 5))
plot_tree(agac3, feature_names=list(Xa.columns), class_names=["<=50K", ">50K"], filled=True,
          impurity=False, proportion=True, precision=2, fontsize=8)
kaydet("04_adult_agac.png")

# %% [markdown]
# Okuma: `marital_status_Married-civ-spouse <= 0.5` = "evli değil". Kök evliliği ayırıyor; evlilerde eğitim süresi,
# evli olmayanlarda sermaye kazancı belirleyici. Kategorik öznitelik 0/1 sütunlara açıldığı için "evli" kuralı
# tek bir düzeyi ayırıyor; R'daki ağaçlar düzey gruplarıyla bölebilir.

# %% 4b. Tek bir kişinin karar yolu
kisi = Xt.iloc[[7]]
dugumler = agac3.decision_path(kisi).indices
t = agac3.tree_
print("kişi:", test.iloc[7][["age", "education_num", "marital_status", "capital_gain", "hours_per_week"]].to_dict())
for d in dugumler[:-1]:
    o = Xa.columns[t.feature[d]]
    sol = kisi.iloc[0][o] <= t.threshold[d]
    print(f"  {o} = {kisi.iloc[0][o]}  {'<=' if sol else '>'} {t.threshold[d]:.1f}")
p = t.value[dugumler[-1]][0]
print(f"  yaprak: >50K olasılığı = {p[1] / p.sum():.2f} | gerçek: {'>50K' if yt.iloc[7] else '<=50K'}")

# %% [markdown]
# ## 5. Kırma 1: Kararsızlık
# Eğitim verisinden 50 bootstrap örneği çekip derinliği 3 olan ağacı yeniden kuralım. Kök ve ikinci düzey aynı mı?

# %% 5. 50 bootstrap ağacının üst bölünmeleri
def ust_bolunmeler(m, adlar):
    t = m.tree_

    def b(i):
        return "yaprak" if t.children_left[i] < 0 else f"{adlar[t.feature[i]]} <= {t.threshold[i]:.1f}"
    return b(0), b(t.children_left[0]), b(t.children_right[0])


rng = np.random.default_rng(RNG)
ust = []
for _ in range(50):
    i = rng.integers(0, len(Xa), len(Xa))
    ust.append(ust_bolunmeler(DecisionTreeClassifier(max_depth=3, random_state=RNG).fit(Xa.iloc[i], ya.iloc[i]), list(Xa.columns)))
for ad, j in (("kök", 0), ("sol (evet)", 1), ("sağ (hayır)", 2)):
    print(ad, Counter(u[j] for u in ust).most_common(4))
print("üçü birden tam ağaçtakiyle aynı:", sum(u == ust_bolunmeler(agac3, list(Xa.columns)) for u in ust), "/ 50")

# %% [markdown]
# Kök her zaman aynı. Alt düzeyde öznitelik genelde aynı, ama eşik değeri örnekten örneğe kayıyor
# (ör. sermaye kazancı). Büyük veride bile "eşik tam olarak şu" diye yorumlamak güvenli değil.
#
# ## 6. Kırma 2: Basamak fonksiyonu
# Yaşın tahmine ortalama etkisi (kısmi bağımlılık): ağaç sıçramalı bir basamak verir.

# %% 6. Yaşın kısmi bağımlılığı: derinlik 4 ağaç ve derin (budanmış) ağaç
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ornek = Xa.sample(3000, random_state=RNG)
for m, ad, renk in ((DecisionTreeClassifier(max_depth=4, random_state=RNG).fit(Xa, ya), "derinlik 4", TURUNCU),
                    (budanmis, f"budanmış ({budanmis.get_n_leaves()} yaprak)", MAVI)):
    pd_ = partial_dependence(m, ornek, ["age"], grid_resolution=60, kind="average")
    ax.step(pd_["grid_values"][0], pd_["average"][0], where="mid", color=renk, label=ad)
ax.set_xlabel("yaş")
ax.set_ylabel(">50K olasılığı (ortalama)")
ax.legend()
ax.set_title("Ağaç, yaşın etkisini basamaklarla gösterir")
kaydet("05_yas_basamak.png")

# %% [markdown]
# Derinlik 4 ağaçta 30 yaş ile 60 yaş aynı tahmini alabiliyor; bir eşiği geçmek ise tahmini birden sıçratıyor.
# Gerçek ilişki muhtemelen yumuşak. Kitabın uyarısı: "girdideki küçük bir değişiklik büyük bir çıktı farkı yaratabilir".
#
# ## 7. Kırma 3: Gini önemi yanıltır
# Hedefle hiçbir ilişkisi olmayan, her kişiye farklı bir sayı veren bir "kimlik" sütunu ekleyelim.

# %% 7. Rastgele kimlik sütunu: safsızlık önemi ile permütasyon önemi
Xk = Xa.assign(kimlik=rng.permutation(len(Xa)))
Xtk = Xt.assign(kimlik=rng.integers(0, len(Xa), len(Xt)))
cok_derin = DecisionTreeClassifier(min_samples_leaf=5, random_state=RNG).fit(Xk, ya)
gini = pd.Series(cok_derin.feature_importances_, Xk.columns)
perm = permutation_importance(cok_derin, Xtk.sample(4000, random_state=RNG), yt.loc[Xtk.sample(4000, random_state=RNG).index],
                              n_repeats=3, random_state=RNG, n_jobs=-1)
perm = pd.Series(perm.importances_mean, Xk.columns)
karsi = pd.DataFrame({"Gini (eğitim)": gini, "permütasyon (test)": perm})
karsi = karsi.loc[karsi["Gini (eğitim)"].sort_values(ascending=False).index[:8]]
print(karsi.round(4))
print("kimlik sütununun Gini sırası:", int((gini > gini["kimlik"]).sum()) + 1, "/", len(gini))

# %% [markdown]
# Ağaç derin bırakılınca rastgele kimlik sütunu Gini önemine göre ilk sıralara çıkıyor, çünkü çok sayıda farklı değeri
# olan öznitelik eğitim verisindeki gürültüyü ezberlemeye çok uygun. Test verisindeki permütasyon önemi ise sıfıra yakın.
# Gini önemi eğitim verisinden hesaplanır ve çok değerli öznitelikleri kayırır.
#
# ## 8. Kırma 4: Doğrusal ilişki

# %% 8. y = 2x + gürültü: doğrusal model 2 parametreyle, ağaç kaç yaprakla yakalar?
x = np.sort(np.random.default_rng(1).uniform(0, 10, 400)).reshape(-1, 1)
y = 2 * x.ravel() + np.random.default_rng(2).normal(0, 1, 400)
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.scatter(x, y, s=6, color="#b5b4ae")
ax.plot(x, LinearRegression().fit(x, y).predict(x), color=GRI, label="doğrusal model (2 parametre)")
for d, renk in ((2, TURUNCU), (4, MAVI)):
    m = DecisionTreeRegressor(max_depth=d).fit(x, y)
    ax.step(x.ravel(), m.predict(x), where="mid", color=renk, label=f"ağaç, derinlik {d} ({m.get_n_leaves()} yaprak)")
ax.legend(fontsize=8)
ax.set_title("Doğrusal bir ilişki için ağaç merdiven kurar")
kaydet("06_dogrusal.png")

# %% [markdown]
# ## Özet
# - Kitaptaki bisiklet ağacının öznitelikleri yeniden bulundu; eşikler yöntem farkı (CART / koşullu çıkarım ağacı) nedeniyle yakın ama aynı değil.
# - Adult'ta derinliği 3 olan, 8 yapraklı bir ağaç budanmış ağacın yaklaşık 1,5 puan gerisinde ve okunabilir.
# - Zafiyetler: alt dallardaki eşikler kararsız, etkiler basamaklı, Gini önemi çok değerli öznitelikleri kayırır,
#   doğrusal ilişkiler için çok yaprak gerekir.
