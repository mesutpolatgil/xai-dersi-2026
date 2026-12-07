"""TDA laboratuvarı, adım 3: Veri grupları ve uygulamalar.
 A. Grubun etkisi toplanabilir mi? En etkili k örneği birlikte çıkar: tahmin (bireysel IF toplamı) ve gerçek.
    Tek seferde seçim ve uyarlamalı (adaptive) seçim karşılaştırması (Hu ve ark., NeurIPS 2024, MISS).
 B. Grup etkisi (LOGO): eğitim verisi embedding'e göre 50 kümeye bölünür, her küme çıkarılıp yeniden eğitilir.
 C. Yanlış etiketli örnekleri bulma: %10 etiket bozulur, self-influence ile sıralanır.
 D. Veri temizleme: doğrulama kümesine zarar veren örnekler çıkarılır.
 E. Hedefli veri seçimi (LESS fikri): hedef beceriye gradyanı en benzer %10 veri seçilir."""
import json, numpy as np, time
from tda_ortak import *

Ztr, ytr = ozellik('egitim'), np.load(f'{C}/y_egitim.npy')
Zva, yva = ozellik('dogrulama'), np.load(f'{C}/y_dogrulama.npy')
Zte, yte = ozellik('test'), np.load(f'{C}/y_test.npy')
Etr = np.load(f'{C}/emb_egitim.npy')
n, d = len(ytr), Ztr.shape[1]
t0 = time.time()
th = egit(Ztr, ytr); IF = np.load(f'{C}/skor_IF.npy')
f0 = margin(th, Zte, yte)
acc = lambda th_, Z, y: float(((Z @ th_.T).argmax(1) == y).mean())
sonuc = {}

# --- A. Toplu etki: 3 test görüntüsü (doğru sınıflanan, margin'i düşük olanlardan)
dogru = np.where((Zte @ th.T).argmax(1) == yte)[0]
secilen = [int(i) for i in dogru[np.argsort(f0[dogru])][[5, 15, 30]]]
KS = [1, 2, 5, 10, 20, 40, 80, 160]
sonuc['toplu'] = []
for j in secilen:
    o = np.argsort(-IF[j])
    tek = {'k': KS, 'tahmin': [], 'gercek': []}
    for k in KS:
        w = np.ones(n); w[o[:k]] = 0
        tek['tahmin'].append(float(-IF[j, o[:k]].sum()))
        tek['gercek'].append(float(margin(egit(Ztr, ytr, w=w, th0=th), Zte[j:j + 1], yte[j:j + 1])[0] - f0[j]))
    # Uyarlamalı: her adımda 5 örnek çıkar, modeli yeniden eğit, etkiyi yeniden hesapla
    w = np.ones(n); thw = th.copy(); uy = {'k': [0], 'gercek': [0.0]}
    for adim in range(32):
        Hw = hessian(thw, Ztr, w, n)
        sk = -(margin_grad(thw, Zte[j:j + 1], yte[j:j + 1]) @ np.linalg.solve(Hw, (ornek_grad(thw, Ztr, ytr) * w[:, None]).T))[0] / n
        sk[w == 0] = -np.inf
        w[np.argsort(-sk)[:5]] = 0
        thw = egit(Ztr, ytr, w=w, th0=thw)
        uy['k'].append(int((w == 0).sum())); uy['gercek'].append(float(margin(thw, Zte[j:j + 1], yte[j:j + 1])[0] - f0[j]))
    def ilk_donus(kl, gl):
        return next((k for k, g in zip(kl, gl) if f0[j] + g < 0), None)
    kayit = {'test': j, 'y': int(yte[j]), 'f0': float(f0[j]), 'tek': tek, 'uyarlamali': uy,
             'donus_tek': ilk_donus(KS, tek['gercek']), 'donus_uyarlamali': ilk_donus(uy['k'], uy['gercek']),
             'donus_tahmin': ilk_donus(KS, tek['tahmin'])}
    sonuc['toplu'].append(kayit)
    print('toplu', j, kayit['donus_tahmin'], kayit['donus_tek'], kayit['donus_uyarlamali'], round(time.time() - t0), flush=True)

# --- B. Grup etkisi: 50 k-means kümesi (embedding uzayında)
from sklearn.cluster import KMeans
grup = KMeans(50, n_init=4, random_state=0).fit_predict(Etr)
gercek_g = np.zeros((50, len(yte))); tahmin_g = np.zeros((50, len(yte)))
for g in range(50):
    w = (grup != g).astype(float)
    gercek_g[g] = f0 - margin(egit(Ztr, ytr, w=w, th0=th), Zte, yte)
    tahmin_g[g] = IF[:, grup == g].sum(1)
sonuc['grup'] = {'grup': grup.tolist(), 'boyut': np.bincount(grup, minlength=50).tolist(),
                 'gercek': gercek_g.round(4).tolist(), 'tahmin': tahmin_g.round(4).tolist(),
                 'spearman_test': [spearman(tahmin_g[:, j], gercek_g[:, j]) for j in range(len(yte))],
                 'grup_sinif': [np.bincount(ytr[grup == g], minlength=10).tolist() for g in range(50)],
                 'oran_gercek_tahmin': float(np.median(np.abs(gercek_g).max(0) / (np.abs(tahmin_g).max(0) + 1e-9)))}
print('grup', np.mean(sonuc['grup']['spearman_test']), sonuc['grup']['oran_gercek_tahmin'], round(time.time() - t0), flush=True)

# --- C. Yanlış etiket: %10 etiket rastgele bozulur
r = np.random.default_rng(5)
bozuk = r.choice(n, n // 10, replace=False)
yb = ytr.copy(); yb[bozuk] = (ytr[bozuk] + r.integers(1, NS, len(bozuk))) % NS
thb = egit(Ztr, yb)
Gb = ornek_grad(thb, Ztr, yb); Hb = hessian(thb, Ztr, np.ones(n), n)
self_if = np.einsum('ij,ij->i', Gb, np.linalg.solve(Hb, Gb.T).T) / n
Pb = softmax(Ztr @ thb.T); kayip = -np.log(Pb[np.arange(n), yb])
def tracin_self(epoch=8, lr=2.0, bs=100):
    rr = np.random.default_rng(0); thk = np.zeros((NS, d)); s = 0
    for e in range(epoch):
        for b in np.array_split(rr.permutation(n), n // bs):
            P = softmax(Ztr[b] @ thk.T); P[np.arange(len(b)), yb[b]] -= 1
            thk -= lr * ((P.T @ Ztr[b]) / len(b) + LAM * thk)
        g = ornek_grad(thk, Ztr, yb); s = s + lr * (g ** 2).sum(1)
    return s
skorlar = {'Self-influence (IF)': self_if, 'TracIn self': tracin_self(), 'Kayıp': kayip, 'Rastgele': r.random(n)}
maske = np.zeros(n, bool); maske[bozuk] = True
oranlar = np.linspace(0, 0.3, 31)
sonuc['yanlis_etiket'] = {'oran': oranlar.tolist(), 'egriler': {}}
for ad, s in skorlar.items():
    o = np.argsort(-s)
    sonuc['yanlis_etiket']['egriler'][ad] = [float(maske[o[:int(q * n)]].sum() / len(bozuk)) for q in oranlar]
sonuc['yanlis_etiket']['acc_bozuk'] = acc(thb, Zte, yte)
print('yanlış etiket', {a: round(v[10], 2) for a, v in sonuc['yanlis_etiket']['egriler'].items()}, flush=True)

# --- D. Temizleme: doğrulama kayıplarına toplam etki (zararlı = çıkarınca doğrulama margin'i artar)
Fva = margin_grad(thb, Zva, yva)
zarar = (Fva.sum(0) @ np.linalg.solve(Hb, Gb.T)) / n   # Σ_val [f(θ_{-i}) − f(θ)] ≈ +(1/n)∇fᵀH⁻¹∇ℓ_i
ks = [0, 100, 200, 300, 400, 500, 600, 800]
sonuc['temizleme'] = {'k': ks, 'egriler': {}}
for ad, s in {'Zararlı etki (IF)': zarar, 'Self-influence': self_if, 'Rastgele': r.random(n)}.items():
    o = np.argsort(-s); e = []
    for k in ks:
        w = np.ones(n); w[o[:k]] = 0
        e.append(acc(egit(Ztr, yb, w=w, th0=thb), Zte, yte))
    sonuc['temizleme']['egriler'][ad] = e
    sonuc['temizleme'].setdefault('bozuk_orani', {})[ad] = [float(maske[o[:k]].mean()) if k else 0.0 for k in ks]
print('temizleme', sonuc['temizleme']['egriler'], round(time.time() - t0), flush=True)

# --- E. Hedefli veri seçimi: hedef = kedi ve köpek (doğrulamadan 20 örnek), %10 veri seçilir
hedef_idx = np.where(np.isin(yva, [3, 5]))[0][:20]
Gt = margin_grad(th, Zva[hedef_idx], yva[hedef_idx]); Gt /= np.linalg.norm(Gt, axis=1, keepdims=True)
Gn = -ornek_grad(th, Ztr, ytr); Gn /= np.linalg.norm(Gn, axis=1, keepdims=True)
less = (Gn @ Gt.T).max(1)           # LESS: hedef örneklere en yüksek kosinüs
test_ck = np.isin(yte, [3, 5])
def kc_acc(sec):
    w = np.zeros(n); w[sec] = 1
    t = egit(Ztr, ytr, w=w, n=len(sec))
    return acc(t, Zte[test_ck], yte[test_ck]), acc(t, Zte, yte)
sec_less = np.argsort(-less)[:500]
rnd = [kc_acc(np.random.default_rng(50 + s).choice(n, 500, replace=False)) for s in range(5)]
sonuc['secim'] = {'less': kc_acc(sec_less), 'rastgele': [float(np.mean([a for a, _ in rnd])), float(np.mean([b for _, b in rnd]))],
                  'tum': [acc(th, Zte[test_ck], yte[test_ck]), acc(th, Zte, yte)],
                  'less_sinif': np.bincount(ytr[sec_less], minlength=10).tolist()}
print('seçim', sonuc['secim'], flush=True)
json.dump(sonuc, open(f'{C}/e3.json', 'w'))
print('bitti', round(time.time() - t0))
