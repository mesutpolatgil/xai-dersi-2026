"""TDA laboratuvarı, adım 2: Etki yöntemleri ve gerçek sonuçla karşılaştırma.
Yöntemler (pozitif skor = proponent, yani örnek tahmine yardım ediyor):
  IF      : Koh & Liang (2017) influence function, tam Hessian
  TracIn  : Pruthi ve ark. (2020), SGD checkpoint'leri boyunca gradyan çarpımı
  TRAK    : Park ve ark. (2023), rastgele izdüşüm + 5 modelli topluluk
  GradKos : Hessian ile beyazlatılmış gradyan kosinüsü (TrackStar / LESS tarzı)
  CLIP    : embedding benzerliği (görüntü modellerinde sık kullanılan anlamsal benzerlik taban çizgisi)
Gerçek sonuç: örnek(ler) çıkarılıp model yeniden eğitilir (Newton, tam optimum)."""
import os, json, numpy as np, time
from tda_ortak import *

rng = np.random.default_rng(1)
Ztr, ytr = ozellik('egitim'), np.load(f'{C}/y_egitim.npy')
Zva, yva = ozellik('dogrulama'), np.load(f'{C}/y_dogrulama.npy')
Zte, yte = ozellik('test'), np.load(f'{C}/y_test.npy')
Etr = np.load(f'{C}/emb_egitim.npy'); Ete = np.load(f'{C}/emb_test.npy')
n, d = len(ytr), Ztr.shape[1]
t0 = time.time()
th = egit(Ztr, ytr)
H = hessian(th, Ztr, np.ones(n), n)
Hinv = np.linalg.inv(H)
acc = lambda th_, Z, y: float(((Z @ th_.T).argmax(1) == y).mean())
sonuc = {'n': n, 'acc_test': acc(th, Zte, yte), 'acc_dogrulama': acc(th, Zva, yva)}
print('eğitim', time.time() - t0, sonuc, flush=True)

Gtr = ornek_grad(th, Ztr, ytr)          # ∇ℓ_i
Fte = margin_grad(th, Zte, yte)         # ∇f(test)
f0 = margin(th, Zte, yte)

# --- 1. IF: f(θ) − f(θ_{-i}) ≈ −(1/n) ∇fᵀ H⁻¹ ∇ℓ_i
IF = -(Fte @ Hinv @ Gtr.T) / n          # (test, train)

# --- 2. TracIn: SGD koşusu, her epoch sonunda checkpoint
def tracin(Ztr, ytr, Fsorgu_fn, epoch=8, lr=2.0, bs=100, seed=0):
    r = np.random.default_rng(seed)
    thk = np.zeros((NS, d)); skor = 0
    for e in range(epoch):
        for b in np.array_split(r.permutation(n), n // bs):
            P = softmax(Ztr[b] @ thk.T); P[np.arange(len(b)), ytr[b]] -= 1
            thk -= lr * ((P.T @ Ztr[b]) / len(b) + LAM * thk)
        skor = skor + lr * (Fsorgu_fn(thk) @ (-ornek_grad(thk, Ztr, ytr)).T) / n
    return skor
TRACIN = tracin(Ztr, ytr, lambda t: margin_grad(t, Zte, yte))

# --- 3. TRAK: izdüşüm k=256, 5 model, her biri eğitim kümesinin yarısıyla
def trak(Zsorgu, ysorgu, M=5, k=256):
    top = 0
    for s in range(M):
        r = np.random.default_rng(100 + s)
        w = (r.random(n) < 0.5).astype(float)
        ths = egit(Ztr, ytr, w=w, th0=th)
        Pm = r.normal(size=(NS * d, k)) / np.sqrt(k)
        Phi = margin_grad(ths, Ztr, ytr) @ Pm
        Q = 1 - softmax(Ztr @ ths.T)[np.arange(n), ytr]
        A = np.linalg.inv(Phi.T @ Phi + 1e-6 * np.eye(k))
        top = top + (margin_grad(ths, Zsorgu, ysorgu) @ Pm) @ A @ (Phi * Q[:, None]).T
    return top / M
TRAK = trak(Zte, yte)

# --- 4. Gradyan kosinüsü (Hessian ile beyazlatılmış, birim norm)
ev, U = np.linalg.eigh(H); Hm12 = (U / np.sqrt(ev)) @ U.T
A_ = Fte @ Hm12; B_ = -Gtr @ Hm12
GRADKOS = (A_ / np.linalg.norm(A_, axis=1, keepdims=True)) @ (B_ / np.linalg.norm(B_, axis=1, keepdims=True)).T

# --- 5. CLIP benzerliği: kosinüs × (aynı etiket ise +1, değilse −1)
CLIPB = (Ete @ Etr.T) * np.where(yte[:, None] == ytr[None, :], 1.0, -1.0)
YONTEM = {'IF': IF, 'TracIn': TRACIN, 'TRAK': TRAK, 'GradKos': GRADKOS, 'CLIP': CLIPB}
print('skorlar hazır', time.time() - t0, flush=True)

# --- Değerlendirme A: LDS (Linear Datamodeling Score), 200 rastgele %50 alt küme
M = 200
gercek = np.zeros((M, len(yte))); maske = np.zeros((M, n))
for s in range(M):
    w = (np.random.default_rng(1000 + s).random(n) < 0.5).astype(float)
    maske[s] = w
    gercek[s] = margin(egit(Ztr, ytr, w=w, th0=th), Zte, yte)
print('LDS modelleri', time.time() - t0, flush=True)
lds = {}
for ad, S in YONTEM.items():
    tahmin = maske @ S.T   # (M, test)
    lds[ad] = float(np.nanmean([spearman(tahmin[:, j], gercek[:, j]) for j in range(len(yte))]))
sonuc['lds'] = lds
print('LDS', lds, flush=True)

# --- Değerlendirme B: tek örnek çıkarma (LOO), 6 demo test görüntüsü
P0 = softmax(Zte @ th.T)
dogru = (P0.argmax(1) == yte)
demo = [int(i) for i in np.where(dogru)[0][[0, 60, 120, 260, 380]]] + [int(np.where(~dogru)[0][0])]
sonuc['demo'] = []
for j in demo:
    aday = set()
    for S in YONTEM.values():
        o = np.argsort(-S[j]); aday |= set(o[:15].tolist()) | set(o[-5:].tolist())
    aday |= set(rng.choice(n, 20, replace=False).tolist())
    aday = sorted(aday)
    loo = {}
    for i in aday:
        w = np.ones(n); w[i] = 0
        loo[i] = float(f0[j] - margin(egit(Ztr, ytr, w=w, th0=th), Zte[j:j + 1], yte[j:j + 1])[0])
    kayit = {'test': j, 'y': int(yte[j]), 'tahmin': int(P0[j].argmax()), 'p': [round(float(x), 4) for x in P0[j]],
             'f0': float(f0[j]), 'loo': {str(k): v for k, v in loo.items()}, 'yontem': {}}
    for ad, S in YONTEM.items():
        o = np.argsort(-S[j])
        kayit['yontem'][ad] = {'pro': o[:8].tolist(), 'kar': o[-8:][::-1].tolist(),
                               'skor_aday': [float(S[j, i]) for i in aday],
                               'spearman_loo': spearman(np.array([S[j, i] for i in aday]), np.array([loo[i] for i in aday])),
                               'top8_gercek_ort': float(np.mean([loo[i] for i in o[:8]]))}
    kayit['aday'] = aday
    sonuc['demo'].append(kayit)
    print('demo', j, {a: round(v['spearman_loo'], 2) for a, v in kayit['yontem'].items()}, flush=True)

np.save(f'{C}/skor_IF.npy', IF); np.save(f'{C}/theta.npy', th)
json.dump(sonuc, open(f'{C}/e2.json', 'w'))
print('bitti', time.time() - t0)
