# %% [markdown]
# # Bölüm 10 – Karar Kuralları: Uygulama
#
# Ahmet Nail Arslan (20269348010) – Açıklanabilir Yapay Zekâ (XAI), 2026 Güz
#
# Kitap üç yöntem anlatıyor: tek öznitelikten kural (OneR), ardışık örtme (RIPPER), Bayesçi kural listesi (BRL).
#
# Akış:
#   1. Köprü: kitaptaki OneR ev tablosu ve bisiklet kuralı (birebir)
#   2. Köprü: RIPPER penguen kuralları
#   3. Ardışık örtme adım adım
#   4. Zorlu veri: COMPAS suç tekrarı (6.907 kişi) – OneR, RIPPER, BRL yan yana
#   5. Kırma 1: OneR çok düzeyli öznitelikte ezberler
#   6. Kırma 2: RIPPER'da hangi sınıfı "hedef" seçtiğiniz kuralları değiştirir
#   7. Kırma 3: BRL bir MCMC örneklemesidir – ayar değişince liste değişir
#   8. Kırma 4: Doğruluk adalet değildir – ırka göre hata oranları

# %% 0. Kurulum
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import wittgenstein as lw
from joblib import Parallel, delayed
from imodels import BayesianRuleListClassifier

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
VERI = KOK / "veri"
RNG = 42
pd.set_option("display.width", 160, "display.max_colwidth", 120)


def oner(X, y):
    """OneR: her öznitelik için düzey başına çoğunluk sınıfı; en az hatalı öznitelik kazanır.
    Eşitlikte ilk öznitelik seçilir. Dönen: (öznitelik, kural tablosu, eğitim hataları)."""
    hatalar, kurallar = {}, {}
    for c in X.columns:
        tablo = pd.crosstab(X[c], y)
        kurallar[c] = tablo.idxmax(axis=1)
        hatalar[c] = int((tablo.sum(axis=1) - tablo.max(axis=1)).sum())
    en_iyi = min(hatalar, key=hatalar.get)
    return en_iyi, kurallar[en_iyi], hatalar


def oner_tahmin(ozn, kural, X, varsayilan):
    return X[ozn].map(kural).fillna(varsayilan)


# %% [markdown]
# ## 1. Köprü: OneR
# Kitaptaki yapay ev verisi: konum, büyüklük ve evcil hayvan ile değeri (low / ok / high) tahmin edeceğiz.

# %% 1a. Kitaptaki ev tablosu
ev = pd.DataFrame({
    "location": ["good", "good", "good", "bad", "good", "good", "bad", "bad", "bad", "bad"],
    "size": ["small", "big", "big", "medium", "medium", "small", "medium", "small", "medium", "small"],
    "pets": ["yes", "no", "no", "no", "only cats", "only cats", "yes", "yes", "yes", "no"],
    "value": ["high", "high", "high", "ok", "ok", "ok", "ok", "low", "low", "low"]})
ozn, kural, hata = oner(ev.drop(columns="value"), ev["value"])
print("öznitelik başına eğitim hatası:", hata)
print("seçilen:", ozn)
print(kural.to_string())

# %% [markdown]
# Kitapla aynı: büyüklük 3 hatayla en iyisi (konum 4, evcil hayvan 5). Kural: büyük → high, orta → ok, küçük → low.
#
# Kitabın ikinci örneği: bisiklet sayısı dört aralığa (çeyrekler) bölünüyor, sayısal öznitelikler 5 eşit genişlikli aralığa.

# %% 1b. Bisiklet verisinde OneR (kitaptaki 8 öznitelik)
gun = pd.read_csv(VERI / "day.csv")
gun["cnt_2d_bfr"] = gun["cnt"].shift(2)
gun["temp"], gun["hum"], gun["windspeed"] = gun["temp"] * 47 - 8, gun["hum"] * 100, gun["windspeed"] * 67
bis = gun.dropna()
Xbis = pd.DataFrame({c: pd.cut(bis[c], 5) for c in ["temp", "hum", "windspeed", "cnt_2d_bfr"]})
for c in ["season", "holiday", "workingday", "weathersit"]:
    Xbis[c] = bis[c].astype(str)
ybis = pd.qcut(bis["cnt"], 4)
ozn, kural, hata = oner(Xbis, ybis)
print("seçilen:", ozn, "| eğitim doğruluğu:", round(1 - hata[ozn] / len(ybis), 3))
print(kural.to_string())

# %% [markdown]
# Kitaptaki tabloyla aynı: `cnt_2d_bfr` seçiliyor, aralıklar aynı ((13.3, 1.76e3] … (6.98e3, 8.72e3]) ve tahmin deseni aynı
# (en düşük, en düşük, üçüncü, en yüksek, en yüksek sınıf). Çeyrek sınırları birkaç bisiklet farklı (kitap 3193, 4551, 5978.5;
# bizde 3190, 4549, 5976): veri kümesinin ilk günleri farklı kırpılmış. Dört sınıftan biri hiç tahmin edilmiyor.
#
# ## 2. Köprü: RIPPER penguen kuralları
# Kitap (R'daki JRip): `body_mass_g <= 3700 ve bill_depth_mm <= 18.5 → dişi` gibi üç kural + varsayılan "erkek".

# %% 2. RIPPER penguen verisinde (dişi = hedef sınıf)
peng = pd.read_csv(VERI / "penguins.csv").dropna()
Xp = peng[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
rip_p = lw.RIPPER(random_state=RNG, max_rules=3)      # kitaptaki gibi kısa liste
rip_p.fit(Xp.assign(sex=peng.sex.values), class_feat="sex", pos_class="female")
rip_p.out_model()
print("eğitim doğruluğu:", round((np.where(rip_p.predict(Xp), "female", "male") == peng.sex).mean(), 3))

# %% [markdown]
# Kitaptaki gibi vücut kütlesi ve gaga derinliği öne çıkıyor, ama kurallar birebir aynı değil: `wittgenstein` sayısal
# öznitelikleri önceden aralıklara böler (ör. `body_mass_g=<3300`), JRip ise eşiği veriden seçer. Sınır koymazsak
# `wittgenstein` 17 kural üretiyor; kitapla karşılaştırmak için en çok 3 kural istedik.
#
# ## 3. Ardışık örtme adım adım
# Tarif: (1) bir kural öğren, (2) kuralın örttüğü örnekleri çıkar, (3) kalan veriyle tekrarla. COMPAS'ın küçük bir
# öznitelik kümesinde en kesin (precision) iki koşullu kuralı açgözlü arayalım.

# %% 3a. COMPAS verisi ve ikili öznitelikler (Angelino ve ark., 2018, Tablo 7 ile aynı)
d = pd.read_csv(VERI / "compas.csv")      # 6.907 kişi; ad ve doğum tarihi yok


def ikili(d):
    yas = d.yas_tarama
    cocuk = d.juv_fel_count + d.juv_misd_count + d.juv_other_count
    p = d.priors_count
    F = {"erkek": d.sex == "Male", "kadın": d.sex == "Female",
         "yaş 18-20": yas.between(18, 20), "yaş 21-22": yas.between(21, 22), "yaş 23-25": yas.between(23, 25),
         "yaş 26-45": yas.between(26, 45), "yaş >45": yas > 45,
         "çocuk ağır suç > 0": d.juv_fel_count > 0, "çocuk hafif suç > 0": d.juv_misd_count > 0,
         "çocuk suçu > 0": cocuk > 0, "sabıka = 0": p == 0, "sabıka = 1": p == 1,
         "sabıka 2-3": p.between(2, 3), "sabıka > 3": p > 3}
    return pd.DataFrame(F).astype(int)


X = ikili(d)
y = d.two_year_recid.to_numpy()
print("N =", len(y), "| tekrar oranı =", round(y.mean(), 3))

# %% 3b. Açgözlü ardışık örtme: her adımda kesinliği en yüksek kural (destek >= 150 kişi)
kalan = np.ones(len(y), bool)
for adim in range(4):
    en, kural_ = None, None
    for a in X.columns:
        for b in [None, *X.columns]:
            if b is not None and b <= a:
                continue
            m = X[a].to_numpy().astype(bool) & (X[b].to_numpy().astype(bool) if b else True) & kalan
            if m.sum() >= 150 and (en is None or y[m].mean() > en):
                en, kural_ = y[m].mean(), (a, b, m)
    a, b, m = kural_
    print(f"adım {adim + 1}: EĞER {a}{' VE ' + b if b else ''} İSE tekrar  | kesinlik {en:.2f}, örtülen {m.sum()}")
    kalan &= ~m
print("kalan örneklerde tekrar oranı:", round(y[kalan].mean(), 3), "→ varsayılan: tekrar yok")

# %% [markdown]
# Her kural örttüğü kişileri listeden çıkarır; sonraki kural yalnızca kalanlar için anlamlıdır. Bu yüzden karar listesi
# **sırayla** okunur: ikinci kural "birinci kural tutmadıysa" demektir.
#
# ## 4. Zorlu veri: COMPAS – üç yöntem yan yana
# 10 katlı çapraz doğrulama. COMPAS'ın kendi puanı (≥ 5 → tekrar) de bir "model" olarak eklendi.
# Neden zorlu: sinyal zayıf (en iyi modeller bile ~%67), etiket (yeniden tutuklanma) yanlı, öznitelikler ırkla ilişkili.

# %% 4a. OneR, RIPPER, BRL – 10 kat
def brl(Xtr, ytr, tohum=RNG, it=3000):
    m = BayesianRuleListClassifier(max_iter=it, verbose=False, random_state=tohum)
    m.fit(Xtr.rename(columns=lambda c: c.replace(" ", "_")), ytr)
    return m


def ripper(Xtr, ytr, hedef=1, tohum=RNG):
    m = lw.RIPPER(random_state=tohum)
    m.fit(Xtr.assign(y=ytr), class_feat="y", pos_class=hedef)
    m.tahmin = lambda Z: np.asarray(m.predict(Z)).astype(int)
    return m


Xoner = pd.DataFrame({"cinsiyet": d.sex, "yaş": pd.cut(d.yas_tarama, [0, 20, 22, 25, 45, 200]).astype(str),
                      "sabıka": pd.cut(d.priors_count, [-1, 0, 1, 3, 100]).astype(str),
                      "çocuk suçu": (X["çocuk suçu > 0"]).astype(str)})
kat = np.random.default_rng(RNG).permutation(len(y)) % 10


def bir_kat(k):
    tr, te = kat != k, kat == k
    o, kr, _ = oner(Xoner[tr], y[tr])
    return k, {"OneR": oner_tahmin(o, kr, Xoner[te], int(y[tr].mean() >= .5)).to_numpy().astype(int),
               "RIPPER": ripper(X[tr], y[tr]).tahmin(X[te]),
               "BRL": brl(X[tr], y[tr]).predict(X[te].rename(columns=lambda c: c.replace(" ", "_"))),
               "COMPAS puanı": (d.decile_score.to_numpy()[te] >= 5).astype(int)}


t0 = time.time()
katlar = Parallel(n_jobs=-1, max_nbytes=None)(delayed(bir_kat)(k) for k in range(10))       # 10 kat paralel
tahmin_cv = {ad: np.empty(len(y), int) for ad in katlar[0][1]}
sonuc = []
for k, tah in katlar:
    for ad, t in tah.items():
        tahmin_cv[ad][kat == k] = t
        sonuc.append(dict(yontem=ad, kat=k, dogruluk=(t == y[kat == k]).mean()))
tablo = pd.DataFrame(sonuc).groupby("yontem").dogruluk.agg(["mean", "std"]).sort_values("mean", ascending=False)
tablo.loc["CORELS (makale yeniden üretimi)"] = [0.667, 0.019]
print(tablo.round(3), f"\n({time.time() - t0:.0f} sn)")

# %% 4b. Tüm veride öğrenilen kurallar
o, kr, h = oner(Xoner, y)
print("OneR →", o, "| eğitim hataları:", h)
print(kr.to_string(), "\n")
rip = ripper(X, y)
print("RIPPER (hedef: tekrar):")
rip.out_model()
print("\nBRL:")
print(brl(X, y))

# %% [markdown]
# BRL, RIPPER, COMPAS puanı ve CORELS 0,66–0,67 aralığında; OneR (tek öznitelik: sabıka) 0,63. Birkaç kurallık bir liste,
# onlarca soruluk kara kutu puanla aynı doğrulukta.
# Kurallar hep aynı kişileri işaret ediyor: genç erkekler, sabıkası 3'ten fazla olanlar.
#
# ## 5. Kırma 1: OneR çok düzeyli öznitelikte ezberler
# Kitabın uyarısı: OneR, düzey sayısı çok olan öznitelikleri kayırır. Ham yaşı (70'ten fazla farklı değer) ve
# anlamsız bir "dosya numarası" (her kişiye rastgele 1–2.000 arası) ekleyelim.

# %% 5. Çok düzeyli öznitelikler
Xcok = Xoner.assign(ham_yaş=d.yas_tarama.astype(str),
                    dosya_no=np.random.default_rng(RNG).integers(1, 2000, len(y)).astype(str))
tr, te = kat != 0, kat == 0
o, kr, h = oner(Xcok[tr], y[tr])
t = oner_tahmin(o, kr, Xcok[te], int(y[tr].mean() >= .5))
print("eğitim hataları:", h)
print(f"seçilen: {o} | eğitim doğruluğu {1 - h[o] / tr.sum():.3f} | test doğruluğu {(t.to_numpy() == y[te]).mean():.3f}")

# %% [markdown]
# Anlamsız dosya numarası eğitimde en az hatayı veriyor ve seçiliyor (her düzeyde birkaç kişi var, çoğunluk sınıfı
# ezberleniyor). Testte doğruluk yazı-tura düzeyine düşüyor. Çözüm: düzey sayısını sınırlamak ya da seçimi doğrulama
# verisinde yapmak.
#
# ## 6. Kırma 2: RIPPER'da hedef sınıf
# RIPPER bir sınıf için kural yazar, öteki varsayılan olur. Hedefi "tekrar yok" yaparsak ne olur?

# %% 6. Aynı veri, iki farklı hedef sınıf (10 kat paralel)
def hedefli(k, hedef):
    tr, te = kat != k, kat == k
    t = ripper(X[tr], y[tr], hedef).tahmin(X[te])
    return ((t if hedef == 1 else 1 - t) == y[te]).mean()


for hedef in (1, 0):
    dog = Parallel(n_jobs=-1, max_nbytes=None)(delayed(hedefli)(k, hedef) for k in range(10))
    m = ripper(X, y, hedef)
    print(f"hedef = {'tekrar' if hedef else 'tekrar yok'}: {len(m.ruleset_.rules)} kural, test doğruluğu {np.mean(dog):.3f}")
    print("   ", str(m.ruleset_)[:300])

# %% [markdown]
# Aynı veriden, aynı algoritmayla bambaşka bir model çıkıyor: biri "kimin tekrarlayacağını", öteki "kimin tekrarlamayacağını"
# anlatıyor ve kural sayıları farklı. Açıklama, modelin kurulma kararlarına bağlı.
#
# ## 7. Kırma 3: BRL bir örneklemedir
# BRL kural listesini MCMC ile örnekler. Rastgele tohumu ve yineleme sayısını değiştirelim.

# %% 7. Farklı tohum ve yineleme sayısıyla BRL
def brl_dene(it, tohum):
    m = brl(X, y, tohum, it)
    return dict(yineleme=it, tohum=tohum, kural=len(m.rules_) if hasattr(m, "rules_") else None,
                         ilk_kural=str(m).split("IF")[1].split("→")[0].strip() if "IF" in str(m) else "",
                         dogruluk=round((m.predict(X.rename(columns=lambda c: c.replace(" ", "_"))) == y).mean(), 3))


listeler = Parallel(n_jobs=-1, max_nbytes=None)(delayed(brl_dene)(it, t) for it in (1000, 3000) for t in range(4))
print(pd.DataFrame(listeler).to_string(index=False))

# %% [markdown]
# Aynı veride 1.000 yinelemede tohum değişince listenin uzunluğu (7–9) ve ilk kuralı değişiyor; 3.000 yinelemede dört tohum
# aynı ilk kurala yakınsıyor. Doğruluk hep aynı. BRL'nin çıktısı
# "en iyi liste" değil, sonsal dağılımdan bir örnek. Makale yeniden üretimimizdeki CORELS ise kanıtlı en iyi listeyi verir
# (ama onun da kararsız olduğunu bootstrap ile gördük).
#
# ## 8. Kırma 4: Doğruluk adalet değildir
# RIPPER modelinin ve COMPAS puanının ırka göre doğru pozitif ve yanlış pozitif oranları (10 katın test tahminleri).

# %% 8. Irka göre TPR ve FPR
t_rip = tahmin_cv["RIPPER"]          # 4. adımdaki 10 katın test tahminleri
t_cmp = (d.decile_score >= 5).astype(int).to_numpy()
satir = []
for irk in ("African-American", "Caucasian"):
    m = (d.race == irk).to_numpy()
    for ad, t in (("RIPPER", t_rip), ("COMPAS", t_cmp)):
        satir.append(dict(ırk=irk, model=ad, TPR=t[m & (y == 1)].mean(), FPR=t[m & (y == 0)].mean(), doğruluk=(t[m] == y[m]).mean()))
print(pd.DataFrame(satir).round(3).to_string(index=False))
print("ortalama sabıka:", d.groupby("race").priors_count.mean().loc[["African-American", "Caucasian"]].round(2).to_dict())

# %% [markdown]
# Irk modelde yok, ama siyah sanıkların yanlış pozitif oranı beyazlarınkinin yaklaşık iki katı; COMPAS puanında da durum aynı.
# Sabıka sayısı ırkla ilişkili olduğu için bu fark kurallara taşınıyor. Kural tabanlı model bu sorunu çözmez, ama
# **görünür** kılar: sabıka eşiğinin kimi etkilediği tek satırda okunabilir.
#
# ## Özet
# - Kitaptaki OneR ev ve bisiklet tabloları birebir yeniden üretildi; RIPPER penguen kuralları aynı öznitelikleri kullanıyor.
# - COMPAS'ta OneR, RIPPER, BRL, CORELS ve COMPAS puanı aynı doğruluk bandında.
# - Zafiyetler: OneR çok düzeyli özniteliği ezberler, RIPPER'ın açıklaması hedef sınıf seçimine bağlıdır,
#   BRL bir örneklemedir, doğru model adil model değildir.
