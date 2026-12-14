"""ALE, PD ve M grafikleri (Apley ve Zhu, 2020).

Bütün fonksiyonlar model-agnostiktir: `tahmin(X)` alır, X bir NumPy dizisidir.
Gösterim makaledeki gibidir: z_{0..K} nicelik sınırları, N(k) = (z_{k-1}, z_k].
"""
import numpy as np


def nicelik_sinirlari(x, K):
    """Makale Denklem 11'in altındaki tanım: z_k, x'in k/K niceliği.
    Tekrarlanan değerler (ör. eğitim yılı) için yinelenen sınırlar atılır."""
    z = np.quantile(x, np.linspace(0, 1, K + 1))
    z = np.unique(z)
    return z


def _kutu_indeksi(x, z):
    """Her gözlemin hangi (z_{k-1}, z_k] aralığına düştüğü (1..K). En küçük değer 1. kutuya."""
    k = np.searchsorted(z, x, side="left")
    return np.clip(k, 1, len(z) - 1)


def ale_1(tahmin, X, j, K=40, z=None):
    """Birinci dereceden, merkezlenmiş ALE (Denklem 11 ve 12).

    Döndürür: z (sınırlar) ve f (z noktalarındaki merkezlenmiş ALE değerleri).
    Model değerlendirme sayısı: 2n (K'dan bağımsız)."""
    X = np.asarray(X, dtype=float)
    x = X[:, j]
    if z is None:
        z = nicelik_sinirlari(x, K)
    k = _kutu_indeksi(x, z)
    ust, alt = X.copy(), X.copy()
    ust[:, j] = z[k]
    alt[:, j] = z[k - 1]
    fark = tahmin(ust) - tahmin(alt)                      # eşli farklar
    Kz = len(z) - 1
    n_k = np.bincount(k, minlength=Kz + 1)[1:]
    top = np.bincount(k, weights=fark, minlength=Kz + 1)[1:]
    ort = np.divide(top, n_k, out=np.zeros(Kz), where=n_k > 0)
    g = np.concatenate([[0.0], np.cumsum(ort)])          # merkezlenmemiş, z_0..z_K
    # Denklem 12: kutu sayılarıyla ağırlıklı ortalamayı çıkar (kutu ortası değerleri)
    orta = (g[:-1] + g[1:]) / 2
    f = g - np.sum(n_k * orta) / n_k.sum()
    return z, f


def pd_1(tahmin, X, j, izgara):
    """Kısmi bağımlılık: her ızgara değeri için bütün satırlarda x_j'yi o değere sabitle.
    Model değerlendirme sayısı: K*n."""
    X = np.asarray(X, dtype=float)
    out = np.empty(len(izgara))
    Xg = X.copy()
    for i, v in enumerate(izgara):
        Xg[:, j] = v
        out[i] = tahmin(Xg).mean()
    return out - out.mean()


def m_1(tahmin, X, j, z):
    """Marjinal (M) grafik: her kutudaki gözlemlerin tahmin ortalaması (koşullu ortalama)."""
    X = np.asarray(X, dtype=float)
    k = _kutu_indeksi(X[:, j], z)
    p = tahmin(X)
    Kz = len(z) - 1
    n_k = np.bincount(k, minlength=Kz + 1)[1:]
    top = np.bincount(k, weights=p, minlength=Kz + 1)[1:]
    ort = np.divide(top, n_k, out=np.full(Kz, np.nan), where=n_k > 0)
    orta = (z[:-1] + z[1:]) / 2
    ok = n_k > 0
    return orta[ok], ort[ok] - np.sum(n_k[ok] * ort[ok]) / n_k.sum()


def noktada(xs, ys, x):
    """Bir eğriyi (parçalı doğrusal) verilen noktalarda değerlendir."""
    return np.interp(x, xs, ys)


def merkezli_hata(xs, ys, x, gercek):
    """Tahmin edilen etki ile gerçek etki arasındaki RMSE.
    İkisi de eğitim noktalarında ortalaması sıfır olacak biçimde merkezlenir;
    çünkü toplamsal etkiler ancak bir sabit farkıyla tanımlıdır."""
    e = noktada(xs, ys, x)
    e = e - e.mean()
    g = gercek - gercek.mean()
    return float(np.sqrt(np.mean((e - g) ** 2)))


def ale_2(tahmin, X, j, l, K=50):
    """İkinci dereceden ALE (Denklem 13-14 ve Ek C): yalnız etkileşim kısmı.

    Döndürür: z1, z2 ve (K1+1)x(K2+1) boyutlu, iki ana etkisi ve sabiti çıkarılmış yüzey.
    Boş hücreler makaledeki gibi en yakın dolu hücreden doldurulur."""
    X = np.asarray(X, dtype=float)
    z1, z2 = nicelik_sinirlari(X[:, j], K), nicelik_sinirlari(X[:, l], K)
    k1, k2 = _kutu_indeksi(X[:, j], z1), _kutu_indeksi(X[:, l], z2)
    K1, K2 = len(z1) - 1, len(z2) - 1

    def f_at(a, b):
        Y = X.copy()
        Y[:, j], Y[:, l] = a, b
        return tahmin(Y)

    d = (f_at(z1[k1], z2[k2]) - f_at(z1[k1 - 1], z2[k2])
         - f_at(z1[k1], z2[k2 - 1]) + f_at(z1[k1 - 1], z2[k2 - 1]))
    hucre = (k1 - 1) * K2 + (k2 - 1)
    n = np.bincount(hucre, minlength=K1 * K2).reshape(K1, K2)
    s = np.bincount(hucre, weights=d, minlength=K1 * K2).reshape(K1, K2)
    D = np.divide(s, n, out=np.full((K1, K2), np.nan), where=n > 0)
    # boş hücreleri en yakın dolu hücreyle doldur (kutu indeksleri uzayında)
    if np.isnan(D).any():
        dolu = np.argwhere(~np.isnan(D))
        for a, b in np.argwhere(np.isnan(D)):
            u = np.argmin((dolu[:, 0] - a) ** 2 + (dolu[:, 1] - b) ** 2)
            D[a, b] = D[tuple(dolu[u])]
    F = np.zeros((K1 + 1, K2 + 1))
    F[1:, 1:] = np.cumsum(np.cumsum(D, axis=0), axis=1)
    # alt dereceli etkileri çıkar: her eksende, diğer eksen boyunca hücre sayısıyla ağırlıklı
    hucre_ort = (F[:-1, :-1] + F[1:, :-1] + F[:-1, 1:] + F[1:, 1:]) / 4
    d1 = (F[1:, :] - F[:-1, :])                          # K1 x (K2+1)
    d1o = (d1[:, :-1] + d1[:, 1:]) / 2                   # K1 x K2
    a1 = np.divide((d1o * n).sum(1), n.sum(1), out=np.zeros(K1), where=n.sum(1) > 0)
    g1 = np.concatenate([[0], np.cumsum(a1)])
    d2 = (F[:, 1:] - F[:, :-1])
    d2o = (d2[:-1, :] + d2[1:, :]) / 2
    a2 = np.divide((d2o * n).sum(0), n.sum(0), out=np.zeros(K2), where=n.sum(0) > 0)
    g2 = np.concatenate([[0], np.cumsum(a2)])
    F = F - g1[:, None] - g2[None, :]
    hucre_ort = (F[:-1, :-1] + F[1:, :-1] + F[:-1, 1:] + F[1:, 1:]) / 4
    F = F - np.sum(hucre_ort * n) / n.sum()
    return z1, z2, F
