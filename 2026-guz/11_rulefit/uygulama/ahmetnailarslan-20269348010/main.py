# %% [markdown]
# # Bölüm 11 – RuleFit: Uygulama
#
# Ahmet Nail Arslan (20269348010) – Açıklanabilir Yapay Zekâ (XAI), 2026 Güz
#
# RuleFit = ağaçlardan kural üret + kuralları ve özgün öznitelikleri Lasso ile seyrek bir doğrusal modelde birleştir.
#
# Akış:
#   1. Köprü: kitaptaki bisiklet RuleFit modeli (kural sayısı, en önemli kurallar, öznitelik önemi)
#   2. Kuralları okumak: ağırlık, destek, önem
#   3. Tek bir günün tahminini açıklamak
#   4. Doğruluk: doğrusal model, karar ağacı, rastgele orman ile karşılaştırma
#   5. Kırma 1: Kararsızlık – tohum değişince kural listesi değişir
#   6. Kırma 2: "Diğerleri sabitken" yorumu örtüşen kurallarda bozulur
#   7. Kırma 3: İlişkili kurallar zıt işaretli ağırlık alır
#   8. Kırma 4: Zaman sıralı bölmede dışdeğerleme

# %% 0. Kurulum
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imodels import RuleFitRegressor
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
VERI, SEKIL = KOK / "veri", KOK / "sekiller"
SEKIL.mkdir(exist_ok=True)
RNG = 42
pd.set_option("display.width", 170, "display.max_colwidth", 80)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
MAVI, TURUNCU, GRI = "#2a78d6", "#eb6834", "#52514e"


def kaydet(ad):
    plt.tight_layout()
    plt.savefig(SEKIL / ad, dpi=150, bbox_inches="tight")
    plt.show()


def r2_hata(y, t):
    """Açıklanamayan varyans = 1 - R² (küçük iyi)."""
    return float(((y - t) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# %% [markdown]
# ## 1. Köprü: kitaptaki bisiklet modeli
# Kitap (R `pre` paketi): 8 öznitelikten 368 kural üretiliyor, Lasso'dan sonra 33'ünün ağırlığı sıfırdan farklı.
# En önemli kural `temp > 12 & hum <= 86` (ağırlık 626). Öznitelik öneminde önce önceki kiralama sayısı, nem ve sıcaklık.
# Burada Python'daki `imodels` uygulamasını kullanıyoruz. Kitapla karşılaştırılabilir olsun diye Lasso'nun en çok 35 terim
# seçmesine izin veriyoruz (`max_rules=35`).

# %% 1a. Veri (kitaptaki 8 öznitelik) ve RuleFit
gun = pd.read_csv(VERI / "day.csv")
gun["cnt_2d_bfr"] = gun["cnt"].shift(2)
gun["temp"] = gun["temp"] * 47 - 8
gun["hum"], gun["windspeed"] = gun["hum"] * 100, gun["windspeed"] * 67
bis = gun.dropna().reset_index(drop=True)
OZN = ["season", "holiday", "workingday", "weathersit", "temp", "hum", "windspeed", "cnt_2d_bfr"]
X, y = bis[OZN].astype(float), bis["cnt"].to_numpy(float)


def rulefit(X, y, tohum=RNG):
    return RuleFitRegressor(max_rules=35, include_linear=True, random_state=tohum).fit(X.to_numpy(), y, feature_names=list(X.columns))


rf = rulefit(X, y)
kural = rf._get_rules(exclude_zero_coef=False)       # sıfır ağırlıklılar dahil bütün adaylar
aktif = kural[kural.coef != 0]
print("seçilen kural:", int((aktif.type == "rule").sum()), "| seçilen doğrusal terim:", int((aktif.type == "linear").sum()),
      "| kitap: 368 aday kuraldan 33 terim")

# %% 1b. En önemli 8 terim (önem = |ağırlık| × standart sapma; Friedman ve Popescu)
print(aktif.sort_values("importance", ascending=False).head(8)[["rule", "type", "coef", "support", "importance"]].round(2).to_string(index=False))

# %% [markdown]
# Kitaptaki gibi en önemli kurallar sıcaklık, nem ve önceki kiralama sayısının birleşimleri. 5. adımda göreceğimiz gibi
# başka bir tohumda en önemli kural `temp > 12,84 & hum <= 84,7` çıkıyor; kitaptaki `temp > 12 & hum <= 86`'ya çok yakın.
# Sayılar birebir aynı değil:
# kitap `pre` paketiyle (500 ağaç, kural sayısını Lasso ve lambda.1se seçiyor), biz `imodels` ile (gradyan artırma
# ağaçları; seyreklik `max_rules` ile) çalışıyoruz.

# %% 1c. Öznitelik önemi: bir kuralın önemi, içindeki özniteliklere eşit paylaştırılır; doğrusal terim doğrudan eklenir
def oznitelik_onemi(aktif):
    onem = pd.Series(0.0, index=OZN)
    for _, r in aktif.iterrows():
        icinde = [o for o in OZN if re.search(rf"\b{o}\b", r.rule)]
        for o in icinde:
            onem[o] += r.importance / len(icinde)
    return onem.sort_values()


onem = oznitelik_onemi(aktif)
onem.plot.barh(color=MAVI, figsize=(6, 3.2), title="RuleFit öznitelik önemi (bisiklet)")
kaydet("01_oznitelik_onemi.png")
print(onem.sort_values(ascending=False).round(0).to_string())

# %% [markdown]
# ## 2. Kuralları okumak
# Bir kural 0/1 değerli yeni bir özniteliktir. Ağırlık: kural tutunca tahmin bu kadar artar (diğer her şey sabitken).
# Destek: kuralın tuttuğu günlerin oranı. Kitaptaki şablon: "temp > 12 ve hum <= 86 ise tahmin edilen bisiklet sayısı
# ağırlık kadar artar".

# %% 2. En büyük pozitif ve negatif ağırlıklı kurallar
kurallar = aktif[aktif.type == "rule"]
print("en büyük pozitif ağırlıklar:")
print(kurallar.nlargest(4, "coef")[["rule", "coef", "support"]].round(2).to_string(index=False))
print("\nen büyük negatif ağırlıklar:")
print(kurallar.nsmallest(4, "coef")[["rule", "coef", "support"]].round(2).to_string(index=False))

# %% [markdown]
# ## 3. Tek bir günün tahminini açıklamak
# Tahmin = sabit terim + doğrusal terimler + tutan kuralların ağırlıkları.

# %% 3. 200. gün
gun_i = 200
x = X.iloc[[gun_i]]
katki = []
for _, r in aktif.iterrows():
    if r.type == "linear":
        katki.append((f"{r.rule} = {x.iloc[0][r.rule]:.1f} (doğrusal)", r.coef * x.iloc[0][r.rule]))
    elif x.eval(r.rule.replace(" and ", " & ")).iloc[0]:
        katki.append((r.rule, r.coef))
katki = pd.DataFrame(katki, columns=["terim", "katkı"]).sort_values("katkı", key=abs, ascending=False)
print(f"tahmin: {rf.predict(x.to_numpy())[0]:.0f} | gerçek: {y[gun_i]:.0f} | tutan kural/terim sayısı: {len(katki)}")
print(katki.head(8).round(1).to_string(index=False))

# %% [markdown]
# Bu günün tahminine 15 terim katkı veriyor; okunabilir ama "tek bir neden" yok.
#
# ## 4. Doğruluk
# Aynı rastgele %80 / %20 bölmede RuleFit, doğrusal model, karar ağacı ve rastgele orman (hata = 1 − R²).

# %% 4. Karşılaştırma
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=RNG)
modeller = {"RuleFit": rulefit(Xtr, ytr), "Doğrusal": LinearRegression().fit(Xtr, ytr),
            "Karar ağacı (derinlik 4)": DecisionTreeRegressor(max_depth=4, random_state=RNG).fit(Xtr, ytr),
            "Rastgele orman": RandomForestRegressor(500, random_state=RNG, n_jobs=-1).fit(Xtr, ytr)}
for ad, m in modeller.items():
    print(f"{ad:26s} hata = {r2_hata(yte, m.predict(Xte.to_numpy() if ad == 'RuleFit' else Xte)):.3f}")

# %% [markdown]
# ## 5. Kırma 1: Kararsızlık
# Aynı veride yalnızca rastgele tohumu değiştirelim (5 model) ve sıfırdan farklı kuralları karşılaştıralım.

# %% 5. Beş tohum (paralel)
def kurallar_kumesi(tohum):
    a = rulefit(X, y, tohum)._get_rules()
    a = a[(a.coef != 0) & (a.type == "rule")]
    return set(a.rule), a.nlargest(3, "importance").rule.tolist()


sonuc = Parallel(n_jobs=-1, max_nbytes=None)(delayed(kurallar_kumesi)(t) for t in range(5))
kumeler = [s for s, _ in sonuc]
dice = [2 * len(a & b) / (len(a) + len(b)) for i, a in enumerate(kumeler) for b in kumeler[i + 1:]]
print("kural sayıları:", [len(k) for k in kumeler])
print("iki model arasında ortak kural oranı (Dice): ortalama", round(np.mean(dice), 2), "| en az", round(min(dice), 2))
for t, (_, ilk3) in enumerate(sonuc):
    print(f"tohum {t}: en önemli 3 kural → {ilk3}")

# %% [markdown]
# Veri hiç değişmeden, yalnızca ağaçların rastgeleliği değişince iki model neredeyse hiç ortak kural paylaşmıyor. Neden: ağaçlar benzer
# ama birebir aynı olmayan eşikler üretir (temp > 12,1 ile temp > 12,4 farklı kurallardır) ve Lasso, birbirine çok benzeyen
# kurallardan birini keyfî seçer. Makale yeniden üretimimizdeki SIRUS tam olarak bu sorunu ele alıyor.
#
# ## 6. Kırma 2: "Diğer her şey sabitken"
# Kitabın uyarısı: bir öznitelik hem doğrusal terimde hem birçok kuralda yer alır. Sıcaklığı tek başına değiştirmek
# birden çok terimi aynı anda değiştirir. 200. günde sıcaklığı 0–32 °C arasında gezdirelim.

# %% 6. Sıcaklık değişince tahmin ve sıcaklık içeren terim sayısı
izgara = np.linspace(0, 32, 129)
xx = pd.concat([x] * len(izgara), ignore_index=True).assign(temp=izgara)
tah = rf.predict(xx.to_numpy())
temp_kural = aktif[aktif.rule.str.contains(r"\btemp\b")]
print("sıcaklık içeren terim sayısı:", len(temp_kural))
fig, ax = plt.subplots(figsize=(6.5, 3.3))
ax.plot(izgara, tah, color=MAVI)
for e in sorted({float(v) for r in temp_kural.rule for v in re.findall(r"temp [<>]=? (-?[\d.]+)", r)}):
    ax.axvline(e, color="#d5d4ce", lw=.8)
ax.set_xlabel("sıcaklık (°C), diğer öznitelikler 200. günde sabit")
ax.set_ylabel("tahmin edilen kiralama")
ax.set_title("Her dikey çizgi bir kural eşiği: tahmin sıçrar")
kaydet("02_sicaklik.png")

# %% [markdown]
# Tek bir kuralın ağırlığını "sıcaklık 12'yi geçince 626 bisiklet artar" diye okumak yanıltıcı: aynı eşiğin çevresinde
# başka kurallar da tutup bırakıyor. Doğru okuma, toplam etkiye (yukarıdaki eğri ya da kısmi bağımlılık) bakmak.
#
# ## 7. Kırma 3: Neredeyse kopya kurallar
# Lasso'ya verilen kurallar birbirine çok benzer. Aynı günlerde tutan kural çiftlerine ve ağırlıklarına bakalım.

# %% 7. Aktivasyon korelasyonu yüksek kural çiftleri
K = kurallar.reset_index(drop=True)
A = np.column_stack([X.eval(r.replace(" and ", " & ")).to_numpy() for r in K.rule]).astype(float)
C = np.corrcoef(A.T)
ciftler = sorted(((C[i, j], K.rule[i], K.coef[i], K.rule[j], K.coef[j])
                  for i in range(len(K)) for j in range(i + 1, len(K))), reverse=True)
print("korelasyonu 0,7'den büyük çift:", sum(c > .7 for c, *_ in ciftler),
      "| bunlardan zıt işaretli:", sum(c > .7 and w1 * w2 < 0 for c, _, w1, _, w2 in ciftler))
for c, r1, w1, r2, w2 in ciftler[:5]:
    print(f"  r = {c:.2f}:  [{r1}] {w1:+.0f}   |   [{r2}] {w2:+.0f}")

# %% [markdown]
# Neredeyse aynı günleri işaretleyen kurallar ağırlığı aralarında paylaşıyor: biri büyük, öteki küçük ağırlık alıyor
# ve hangisinin büyük olacağı tohuma bağlı (5. adım). Bu modelde zıt işaretli çift çıkmadı; ama bir kuralın ağırlığını tek
# başına okumak yine yanıltıcı: gerçek etki kopyaların toplamı.
#
# ## 8. Kırma 4: Zaman sıralı bölme
# Bisiklet verisi zamana göre sıralı ve kiralama sayısı yıl içinde artıyor. İlk %80 günle eğitip son %20'de deneyelim.

# %% 8. Rastgele bölme ve zaman sıralı bölme
k = int(.8 * len(y))
zaman = {"RuleFit": rulefit(X.iloc[:k], y[:k]), "Rastgele orman": RandomForestRegressor(500, random_state=RNG, n_jobs=-1).fit(X.iloc[:k], y[:k]),
         "Doğrusal": LinearRegression().fit(X.iloc[:k], y[:k])}
for ad, m in zaman.items():
    t = m.predict(X.iloc[k:].to_numpy() if ad == "RuleFit" else X.iloc[k:])
    r = modeller[ad].predict(Xte.to_numpy() if ad == "RuleFit" else Xte)
    print(f"{ad:15s} rastgele bölme {r2_hata(yte, r):.3f} | zaman sıralı {r2_hata(y[k:], t):.3f} | ortalama sapma {np.mean(t - y[k:]):+.0f}")
print("test dönemi ortalaması:", round(y[k:].mean()), "| eğitim dönemi en büyük değeri:", int(y[:k].max()))

# %% [markdown]
# Rastgele bölme iyimser: test günlerinin komşuları eğitimde. Zaman sıralı bölmede üç modelin hatası da 0,26–0,29'dan
# 0,46–0,52'ye çıkıyor ve üçü de sistematik olarak düşük tahmin ediyor: test dönemi (2012 sonbaharı) kiralamanın en
# yüksek olduğu dönem. RuleFit bu konuda rastgele ormandan da doğrusal modelden de iyi değil.
#
# ## Özet
# - Kitaptaki model aynı öznitelikleri öne çıkarıyor (sıcaklık, nem, önceki kiralama); sayılar uygulama farkı nedeniyle farklı.
# - RuleFit doğrusal modelle aynı, rastgele ormanın biraz gerisinde (hata 0,29; 0,28; 0,26); bir tahmini ~15 terim belirliyor.
# - Zafiyetler: tohum değişince kural listesi neredeyse tamamen değişiyor (ortak kural oranı ~0,01), ağırlıklar
#   "diğerleri sabitken" okunamıyor, neredeyse kopya kurallar ağırlığı paylaşıyor, rastgele bölme iyimser.
