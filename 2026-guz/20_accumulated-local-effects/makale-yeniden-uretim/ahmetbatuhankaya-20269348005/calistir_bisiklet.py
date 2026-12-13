"""Uzantı: kitabın bisiklet verisinde "gizli ikiz" deneyi.

Veride sıcaklık (temp) ile hissedilen sıcaklık (atemp) neredeyse aynı bilgiyi taşır (r = 0,99).
Kitabın 20. bölümü sıcaklığın etkisini ALE ile çiziyor. Biz iki model kuruyoruz:
  A: kitabın öznitelikleri (sıcaklık tek başına)
  B: aynı öznitelikler + hissedilen sıcaklık (ikiz)
B'de ayrıca iki ikizin etkilerinin toplamına bakıyoruz.
Her model için 20 bootstrap yeniden eğitim; her seferinde sıcaklık için ALE ve PD.
Soru: İkiz eklenince hangi yöntemin söylediği hikâye değişiyor?
Ayrıca PD'nin modeli değerlendirdiği (sıcaklık, hissedilen sıcaklık) çiftlerinin
ne kadarının veride hiç görülmeyen bölgede olduğunu ölçüyoruz.
Çıktılar: sonuclar/bisiklet_*.csv. Süre: ~2 dk.
"""
import os
import numpy as np
import pandas as pd
import pyreadr
from joblib import Parallel, delayed
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
import ale_yontem as A

os.makedirs("sonuclar", exist_ok=True)
K = 30
TEKRAR = 20


def bisiklet_verisi(yol="veri/bike.RData"):
    """Kitabın bisiklet verisi (repodaki 06_linear-regression/ceviri/data/bike.RData'nın kopyası)."""
    d = pyreadr.read_r(yol)["bike"]
    return d


def tasarim(d, ikiz):
    sayisal = ["temp", "hum", "windspeed", "days_since_2011"] + (["atemp"] if ikiz else [])
    kat = ["season", "workday", "weather", "holiday"]
    X = pd.concat([d[sayisal], pd.get_dummies(d[kat]).astype(float)], axis=1)
    return X


def tek_tekrar(X, y, t, ortak, ikiz_sutun=None, ikiz_ortak=None):
    """Sıcaklığın etkisi. İkiz varsa, iki ikizin etkileri toplanır: tipik bir günde
    sıcaklık x iken hissedilen sıcaklık da ikiz_ortak[x] civarındadır."""
    r = np.random.default_rng(t)
    idx = r.integers(0, len(X), len(X))
    m = RandomForestRegressor(300, min_samples_leaf=3, random_state=t, n_jobs=1).fit(X[idx], y[idx])
    z, a = A.ale_1(m.predict, X, 0, K)          # 0. sütun her iki modelde de temp
    p = A.pd_1(m.predict, X, 0, z)
    ea, ep = A.noktada(z, a, ortak), A.noktada(z, p, ortak)
    if ikiz_sutun is not None:
        z2, a2 = A.ale_1(m.predict, X, ikiz_sutun, K)
        p2 = A.pd_1(m.predict, X, ikiz_sutun, z2)
        ea = ea + A.noktada(z2, a2, ikiz_ortak)
        ep = ep + A.noktada(z2, p2, ikiz_ortak)
    return ea, ep


if __name__ == "__main__":
    d = bisiklet_verisi()
    y = d["cnt"].values.astype(float)
    r = float(np.corrcoef(d["temp"], d["atemp"])[0, 1])
    ortak = np.linspace(np.quantile(d["temp"], 0.02), np.quantile(d["temp"], 0.98), 40)

    satir, ozet = [], []
    egim, kesim = np.polyfit(d["temp"], d["atemp"], 1)
    ikiz_ortak = kesim + egim * ortak
    for ad, ikiz, topla in (("A: kitap", False, False), ("B: kitap + ikiz", True, False),
                            ("B: iki ikizin toplamı", True, True)):
        Xd = tasarim(d, ikiz)
        X = Xd.values
        js = list(Xd.columns).index("atemp") if topla else None
        sonuc = Parallel(n_jobs=2)(delayed(tek_tekrar)(X, y, t, ortak, js, ikiz_ortak)
                                   for t in range(TEKRAR))
        for t, (ea, ep) in enumerate(sonuc):
            for x, a, p in zip(ortak, ea, ep):
                satir.append(dict(model=ad, tekrar=t, temp=x, ALE=a, PD=p))
        for yontem, i in (("ALE", 0), ("PD", 1)):
            E = np.array([s[i] for s in sonuc])
            tepe = E.max(axis=1)
            dusus = tepe - E[:, -1]               # zirveden en sıcak güne düşüş
            ozet.append(dict(model=ad, yontem=yontem,
                             tepe_sicaklik=float(np.median(ortak[E.argmax(axis=1)])),
                             sicakta_dusus_medyan=float(np.median(dusus)),
                             dusus_goren_tekrar=int(np.sum(dusus > 100)),
                             bant_genisligi=float(np.mean(E.std(axis=0)))))

    pd.DataFrame(satir).to_csv("sonuclar/bisiklet_egriler.csv", index=False)
    oz = pd.DataFrame(ozet)
    oz.to_csv("sonuclar/bisiklet_ozet.csv", index=False)

    # PD'nin değerlendirdiği (temp, atemp) çiftlerinden veri dışı olanlar
    P = d[["temp", "atemp"]].values
    agac = cKDTree(P)
    z = A.nicelik_sinirlari(P[:, 0], K)
    pd_nok = np.array([[v, a] for v in z for a in P[:, 1]])
    k = A._kutu_indeksi(P[:, 0], z)
    ale_nok = np.r_[np.c_[z[k], P[:, 1]], np.c_[z[k - 1], P[:, 1]]]
    esik = 2.0                                     # 2 °C içinde hiç gün yoksa "veri dışı"
    pd_o = float(np.mean(agac.query(pd_nok)[0] > esik))
    ale_o = float(np.mean(agac.query(ale_nok)[0] > esik))
    pd.DataFrame([dict(r_temp_atemp=r, PD_veri_disi=pd_o, ALE_veri_disi=ale_o)]) \
        .to_csv("sonuclar/bisiklet_veri_disi.csv", index=False)
    d[["temp", "atemp", "cnt"]].to_csv("sonuclar/bisiklet_nokta.csv", index=False)

    print(f"r(temp, atemp) = {r:.3f}; veri dışı: PD %{100*pd_o:.0f}, ALE %{100*ale_o:.0f}")
    print(oz.round(1).to_string(index=False))
