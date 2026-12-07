"""TDA laboratuvarı, adım 3b: Hedefli veri seçimi, LESS'in alt görev mantığıyla.
LESS, her alt görev (burada: kedi, köpek) için ortalama gradyan kosinüsünü hesaplar.
Naif seçim (tek bir skorla en üsttekiler) bir alt görevi baskın hâle getirebilir. Bu yüzden iki seçimi de raporluyoruz."""
import json, numpy as np
from tda_ortak import *

Ztr, ytr = ozellik('egitim'), np.load(f'{C}/y_egitim.npy')
Zva, yva = ozellik('dogrulama'), np.load(f'{C}/y_dogrulama.npy')
Zte, yte = ozellik('test'), np.load(f'{C}/y_test.npy')
n = len(ytr)
th = egit(Ztr, ytr)
acc = lambda th_, Z, y: float(((Z @ th_.T).argmax(1) == y).mean())
Gn = -ornek_grad(th, Ztr, ytr); Gn /= np.linalg.norm(Gn, axis=1, keepdims=True)
test_ck = np.isin(yte, [3, 5])


def degerlendir(sec):
    w = np.zeros(n); w[sec] = 1
    t = egit(Ztr, ytr, w=w, n=len(sec))
    return [acc(t, Zte[test_ck], yte[test_ck]), acc(t, Zte, yte),
            acc(t, Zte[yte == 3], yte[yte == 3]), acc(t, Zte[yte == 5], yte[yte == 5])]


alt = {}
for c in [3, 5]:
    idx = np.where(yva == c)[0][:10]
    Gt = margin_grad(th, Zva[idx], yva[idx]); Gt /= np.linalg.norm(Gt, axis=1, keepdims=True)
    alt[c] = (Gn @ Gt.T).mean(1)            # alt görev için ortalama kosinüs
naif = np.maximum(alt[3], alt[5])            # tek skor: alt görevlerin en büyüğü
sec_naif = np.argsort(-naif)[:500]
sec_less = np.concatenate([np.argsort(-alt[3])[:250], np.argsort(-alt[5])[:250]])
sec_less = np.unique(sec_less)
if len(sec_less) < 500:
    kalan = [i for i in np.argsort(-naif) if i not in set(sec_less)]
    sec_less = np.concatenate([sec_less, kalan[:500 - len(sec_less)]])
rnd = np.array([degerlendir(np.random.default_rng(50 + s).choice(n, 500, replace=False)) for s in range(5)]).mean(0)
w = np.ones(n)
sonuc = {'less': degerlendir(sec_less), 'naif': degerlendir(sec_naif), 'rastgele': rnd.tolist(),
         'tum': [acc(th, Zte[test_ck], yte[test_ck]), acc(th, Zte, yte), acc(th, Zte[yte == 3], yte[yte == 3]), acc(th, Zte[yte == 5], yte[yte == 5])],
         'less_sinif': np.bincount(ytr[sec_less], minlength=10).tolist(), 'naif_sinif': np.bincount(ytr[sec_naif], minlength=10).tolist(),
         'aciklama': '[kedi+köpek doğruluğu, 10 sınıf doğruluğu, kedi doğruluğu, köpek doğruluğu]'}
e3 = json.load(open(f'{C}/e3.json')); e3['secim'] = sonuc
json.dump(e3, open(f'{C}/e3.json', 'w'))
print(json.dumps({k: v for k, v in sonuc.items()}, ensure_ascii=False))
