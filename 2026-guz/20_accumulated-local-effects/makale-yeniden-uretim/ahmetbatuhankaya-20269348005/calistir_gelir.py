"""Makalenin 5.2. bölümü: 1994 ABD nüfus sayımı gelir verisi (UCI Adult).

n = 30.162 (eksik değerli satırlar atıldıktan sonra), 12 öznitelik, hedef: gelir > 50 bin $.
Model: gradyan artırmalı ağaçlar, öğrenme oranı 0,02, ağaç başına 3 bölme,
ağaç sayısı erken durdurmayla (makalede 6.000).
ALE ana etkileri (K=500) ve yaş x haftalık saat etkileşimi (K=50); karşılaştırma için PD.
Çıktılar: sonuclar/gelir_*.csv. Süre: ~8 dk (PD hesapları yüzünden).
"""
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import ale_yontem as A

os.makedirs("sonuclar", exist_ok=True)
ADLAR = ["yas", "calisma_sinifi", "egitim_yili", "medeni_durum", "meslek", "hane_iliskisi",
         "irk", "cinsiyet", "sermaye_kazanci", "sermaye_kaybi", "haftalik_saat", "ulke"]
KATEGORIK = ["calisma_sinifi", "medeni_durum", "meslek", "hane_iliskisi", "irk", "cinsiyet", "ulke"]


def gelir_verisi(yol="veri/adult-all.csv"):
    """Dosyanın ilk 32.561 satırı UCI'nin adult.data kısmıdır; eksiksiz satır sayısı 30.162."""
    d = pd.read_csv(yol, header=None).iloc[:32561]
    d = d[~(d == "?").any(axis=1)]
    X = d[[0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]].copy()
    X.columns = ADLAR
    for c in KATEGORIK:
        X[c] = X[c].astype("category").cat.codes
    y = d[14].str.strip().str.startswith(">50K").astype(int).values
    return X.astype(float), y


def model_kur(X, y):
    return HistGradientBoostingClassifier(
        learning_rate=0.02, max_leaf_nodes=4, max_iter=6000, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=200, random_state=0,
        categorical_features=[ADLAR.index(c) for c in KATEGORIK]).fit(X, y)


if __name__ == "__main__":
    X, y = gelir_verisi()
    print("n =", len(X), " >50K oranı:", round(y.mean(), 3))

    # genelleme kontrolü (makale CV kullanıyor; biz %25 test ayırıp AUC raporluyoruz)
    Xa, Xt, ya, yt = train_test_split(X.values, y, test_size=0.25, random_state=0, stratify=y)
    m_test = model_kur(Xa, ya)
    auc = roc_auc_score(yt, m_test.decision_function(Xt))

    model = model_kur(X.values, y)
    tahmin = model.decision_function            # log-odds, makaledeki gibi
    Xv = X.values
    t0 = time.time(); tahmin(Xv); t_tek = time.time() - t0
    print(f"ağaç sayısı {model.n_iter_}, test AUC {auc:.3f}, bir tahmin turu {t_tek:.1f} sn")

    satir, sure = [], []
    for ad in ("yas", "egitim_yili", "haftalik_saat"):
        j = ADLAR.index(ad)
        t0 = time.time(); z, a = A.ale_1(tahmin, Xv, j, K=500); t_ale = time.time() - t0
        t0 = time.time(); p = A.pd_1(tahmin, Xv, j, z); t_pd = time.time() - t0
        for x, ea, ep in zip(z, a, p):
            satir.append(dict(oznitelik=ad, x=x, ALE=ea, PD=ep))
        sure.append(dict(grafik=ad, K_etkin=len(z) - 1, ALE_sn=t_ale, PD_sn=t_pd,
                         PD_tahmin_turu=len(z), ALE_tahmin_turu=2))
        print(f"{ad}: {len(z)-1} kutu, ALE {t_ale:.1f} sn, PD {t_pd:.1f} sn")
    pd.DataFrame(satir).to_csv("sonuclar/gelir_ana_etkiler.csv", index=False)

    j, l = ADLAR.index("yas"), ADLAR.index("haftalik_saat")
    t0 = time.time(); z1, z2, F = A.ale_2(tahmin, Xv, j, l, K=50); t2 = time.time() - t0
    # 2. dereceden PD (K=20) 400 tahmin turu ister; süresini tek turdan hesaplıyoruz
    sure.append(dict(grafik="yas x haftalik_saat", K_etkin=f"{len(z1)-1}x{len(z2)-1}",
                     ALE_sn=t2, PD_sn=400 * t_tek, PD_tahmin_turu=400, ALE_tahmin_turu=4))
    pd.DataFrame(sure).to_csv("sonuclar/gelir_sure.csv", index=False)
    pd.DataFrame(F, index=np.round(z1, 2), columns=np.round(z2, 2)).to_csv("sonuclar/gelir_etkilesim.csv")
    pd.DataFrame([dict(n=len(X), agac=model.n_iter_, test_auc=auc, tek_tur_sn=t_tek)]) \
        .to_csv("sonuclar/gelir_model.csv", index=False)
    print(f"etkileşim ALE {t2:.1f} sn; 2. dereceden PD tahmini {400*t_tek/60:.0f} dk")
