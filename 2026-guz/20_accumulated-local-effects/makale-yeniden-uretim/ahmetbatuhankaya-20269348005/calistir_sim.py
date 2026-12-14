"""Makalenin 4. bölümündeki iki simülasyon örneği ve 5.1'deki x1*x2 örneği.

Örnek 1: n=200, X1 ve X2 x2=x1 doğrusu boyunca düzgün + N(0, 0.05^2) gürültü,
         Y = X1 + X2^2 (gürültüsüz), 100 yapraklı regresyon ağacı.
Örnek 2: aynı X, Y = X1 + X2^2 + N(0, 0.1^2), 10 gizli düğümlü sinir ağı, 50 tekrar.
Çıktılar: sonuclar/ klasörüne CSV dosyaları. Süre: ~2 dk.
"""
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import cross_val_score
import ale_yontem as A

K = 40
os.makedirs("sonuclar", exist_ok=True)


def veri(n, rng, gurultu=0.0):
    x = rng.uniform(0, 1, n)
    X = np.c_[x + rng.normal(0, 0.05, n), x + rng.normal(0, 0.05, n)]
    y = X[:, 0] + X[:, 1] ** 2 + rng.normal(0, gurultu, n)
    return X, y


def uc_yontem(tahmin, X):
    """Her iki öznitelik için ALE, PD ve M eğrileri ile gerçeğe uzaklıkları."""
    gercek = [X[:, 0], X[:, 1] ** 2]
    egri, hata = {}, {}
    for j in (0, 1):
        z, a = A.ale_1(tahmin, X, j, K)
        p = A.pd_1(tahmin, X, j, z)
        mx, m = A.m_1(tahmin, X, j, z)
        egri[j] = dict(ALE=(z, a), PD=(z, p), M=(mx, m))
        for ad, (xs, ys) in egri[j].items():
            hata[(j, ad)] = A.merkezli_hata(xs, ys, X[:, j], gercek[j])
    return egri, hata


def veri_disi_orani(X, yaricap=0.1, K=K):
    """PD ve ALE'nin modeli değerlendirdiği noktaların ne kadarı veri bulutundan uzakta?
    Bir nokta, yarıçap içinde hiçbir eğitim noktası yoksa 'veri dışı' sayılır."""
    from scipy.spatial import cKDTree
    agac = cKDTree(X)
    z = A.nicelik_sinirlari(X[:, 0], K)
    # PD: her ızgara değeri x her satır
    pd_nok = np.array([[v, x2] for v in z for x2 in X[:, 1]])
    # ALE: her satır, kendi kutusunun iki ucunda
    k = A._kutu_indeksi(X[:, 0], z)
    ale_nok = np.r_[np.c_[z[k], X[:, 1]], np.c_[z[k - 1], X[:, 1]]]
    uzak = lambda P: float(np.mean(agac.query(P)[0] > yaricap))
    return uzak(pd_nok), uzak(ale_nok)


# ---------------- Örnek 1 ----------------
rng = np.random.default_rng(2020)
X1, y1 = veri(200, rng)
agac = DecisionTreeRegressor(max_leaf_nodes=100, random_state=0).fit(X1, y1)
egri1, hata1 = uc_yontem(agac.predict, X1)
satir = []
for j in (0, 1):
    for ad, (xs, ys) in egri1[j].items():
        for a, b in zip(xs, ys):
            satir.append(dict(oznitelik=f"X{j+1}", yontem=ad, x=a, etki=b))
pd.DataFrame(satir).to_csv("sonuclar/ornek1_egriler.csv", index=False)
pd.DataFrame([dict(oznitelik=f"X{j+1}", yontem=ad, rmse=v) for (j, ad), v in hata1.items()]) \
    .to_csv("sonuclar/ornek1_hata.csv", index=False)
pd.DataFrame(X1, columns=["X1", "X2"]).assign(y=y1).to_csv("sonuclar/ornek1_veri.csv", index=False)
pd_o, ale_o = veri_disi_orani(X1)
pd.DataFrame([dict(yontem="PD", veri_disi=pd_o), dict(yontem="ALE", veri_disi=ale_o)]) \
    .to_csv("sonuclar/ornek1_veri_disi.csv", index=False)
print("Örnek 1 hata:", {f"X{j+1}-{a}": round(v, 3) for (j, a), v in hata1.items()})
print(f"Veri dışı değerlendirme: PD %{100*pd_o:.0f}, ALE %{100*ale_o:.0f}")


# ---------------- Örnek 2 ----------------
def ag():
    return MLPRegressor(hidden_layer_sizes=(10,), activation="logistic", solver="lbfgs",
                        alpha=1e-4, max_iter=5000, tol=1e-8)


def tekrar(t):
    r = np.random.default_rng(1000 + t)
    X, y = veri(200, r, gurultu=0.1)
    # nnet gibi: birkaç rastgele başlangıç, eğitim hatası en düşük olanı seç
    en, en_h = None, np.inf
    for s in range(5):
        m = ag().set_params(random_state=s).fit(X, y)
        h = np.mean((m.predict(X) - y) ** 2)
        if h < en_h:
            en, en_h = m, h
    egri, hata = uc_yontem(en.predict, X)
    ortak = np.linspace(0.05, 0.95, 37)
    sat = []
    for j in (0, 1):
        for ad in ("ALE", "PD"):
            xs, ys = egri[j][ad]
            e = A.noktada(xs, ys, ortak)
            for a, b in zip(ortak, e):
                sat.append(dict(tekrar=t, oznitelik=f"X{j+1}", yontem=ad, x=a, etki=b))
    r2 = 1 - np.mean((en.predict(X) - y) ** 2) / np.var(y)
    return [dict(tekrar=t, oznitelik=f"X{j+1}", yontem=a, rmse=v, r2_egitim=r2)
            for (j, a), v in hata.items()], sat


sonuc = Parallel(n_jobs=2)(delayed(tekrar)(t) for t in range(50))
pd.DataFrame([h for s in sonuc for h in s[0]]).to_csv("sonuclar/ornek2_hata.csv", index=False)
pd.DataFrame([h for s in sonuc for h in s[1]]).to_csv("sonuclar/ornek2_egriler.csv", index=False)

# Makaledeki ayar kontrolü: tekrarlı 10 katlı CV r^2 (makale 0,965-0,975, kuramsal 0,972)
r = np.random.default_rng(7)
X, y = veri(200, r, gurultu=0.1)
cv = cross_val_score(ag().set_params(random_state=0), X, y, cv=10, scoring="r2")
print("Örnek 2, 10 katlı CV r2:", round(cv.mean(), 3))
h2 = pd.DataFrame([h for s in sonuc for h in s[0]])
print(h2.groupby(["oznitelik", "yontem"]).rmse.describe()[["mean", "50%", "max"]].round(3))


# ---------------- 5.1: f = x1*x2, korelasyonlu normal ----------------
rng = np.random.default_rng(51)
sat = []
for rho in (0.0, 0.4, 0.7, 0.9):
    Z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 20000)
    f = lambda X: X[:, 0] * X[:, 1]
    z, a = A.ale_1(f, Z, 0, 50)
    p = A.pd_1(f, Z, 0, z)
    for x, ea, ep in zip(z, a, p):
        sat.append(dict(rho=rho, x=x, ALE=ea, PD=ep, kuramsal_ALE=rho * x ** 2 / 2))
d = pd.DataFrame(sat)
# kuramsal eğriyi aynı biçimde merkezle (kutu ortalaması ~ E[rho x^2/2] = rho/2)
d["kuramsal_ALE"] = d["kuramsal_ALE"] - d["rho"] / 2
d.to_csv("sonuclar/carpim_ornegi.csv", index=False)
print("x1*x2 örneği kaydedildi")
