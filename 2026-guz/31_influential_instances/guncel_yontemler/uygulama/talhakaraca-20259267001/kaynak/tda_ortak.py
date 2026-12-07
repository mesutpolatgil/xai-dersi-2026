"""TDA laboratuvarı için ortak model ve etki (influence) araçları.
Model: CLIP embedding'inin 128 PCA bileşeni üstünde L2 düzenlemeli softmax regresyonu.
Kayıp dışbükey (convex), bu yüzden Newton yöntemi tam optimuma ulaşır. Bir örneği çıkarıp yeniden
eğitmek (gerçek etki) ucuzdur. Böylece her yöntemin tahminini gerçek sonuçla karşılaştırabiliriz.

Ağırlıklı amaç:  L(θ; w) = (1/n) Σ_i w_i ℓ_i(θ) + (λ/2) ||θ||²   (n sabit = eğitim kümesi boyutu)
Bir örneği çıkarmak = w_i = 0. Ölçüm: test örneğinin margin değeri f = z_y − log Σ_{j≠y} exp z_j."""
import os, numpy as np

K = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(K, 'cikti')
LAM = 1e-3
NS = 10


def ozellik(ad):
    E = np.load(f'{C}/emb_{ad}.npy').astype(np.float64)
    V = np.load(f'{C}/pca.npy').astype(np.float64); mu = np.load(f'{C}/pca_mu.npy').astype(np.float64)
    Z = (E - mu) @ V.T
    Z = Z / 0.05  # sabit ölçek: değerler yaklaşık birim büyüklükte olsun
    return np.hstack([Z, np.ones((len(Z), 1))])  # sapma (bias) terimi


def softmax(L):
    L = L - L.max(1, keepdims=True); P = np.exp(L); return P / P.sum(1, keepdims=True)


def hessian(th, Z, w, n):
    P = softmax(Z @ th.T)
    d = Z.shape[1]
    H = np.zeros((NS, d, NS, d))
    ZW = Z * (w / n)[:, None]
    for a in range(NS):
        for b in range(a, NS):
            A = P[:, a] * ((a == b) - P[:, b])
            blk = (ZW * A[:, None]).T @ Z
            H[a, :, b, :] = blk; H[b, :, a, :] = blk.T
    H = H.reshape(NS * d, NS * d)
    H[np.diag_indices_from(H)] += LAM
    return H


def kayip_grad(th, Z, y, w, n):
    P = softmax(Z @ th.T)
    Yh = np.eye(NS)[y]
    G = ((P - Yh) * (w / n)[:, None]).T @ Z + LAM * th
    lp = np.log(P[np.arange(len(y)), y] + 1e-300)
    L = -(w * lp).sum() / n + LAM / 2 * (th ** 2).sum()
    return L, G


def egit(Z, y, w=None, th0=None, n=None, iter_=50, tol=1e-12):
    """Newton yöntemi. w: örnek ağırlıkları (0 = çıkarılmış)."""
    n = n or len(y)
    w = np.ones(len(y)) if w is None else w
    th = np.zeros((NS, Z.shape[1])) if th0 is None else th0.copy()
    for _ in range(iter_):
        L, G = kayip_grad(th, Z, y, w, n)
        if np.abs(G).max() < tol:
            break
        H = hessian(th, Z, w, n)
        step = np.linalg.solve(H, G.reshape(-1)).reshape(th.shape)
        t = 1.0
        while kayip_grad(th - t * step, Z, y, w, n)[0] > L - 1e-4 * t * (G * step).sum() and t > 1e-6:
            t /= 2
        th = th - t * step
    return th


def margin(th, Z, y):
    Lg = Z @ th.T
    dogru = Lg[np.arange(len(y)), y]
    D = Lg.copy(); D[np.arange(len(y)), y] = -np.inf
    m = D.max(1, keepdims=True)
    return dogru - (m[:, 0] + np.log(np.exp(D - m).sum(1)))


def margin_grad(th, Z, y):
    """Her örnek için ∇_θ f (margin), şekil (N, NS*d)."""
    Lg = Z @ th.T
    D = Lg.copy(); D[np.arange(len(y)), y] = -np.inf
    Q = softmax(D)  # diğer sınıflar arasında softmax (doğru sınıf 0)
    Coef = -Q; Coef[np.arange(len(y)), y] = 1.0
    return (Coef[:, :, None] * Z[:, None, :]).reshape(len(y), -1)


def ornek_grad(th, Z, y):
    """Her eğitim örneği için ∇_θ ℓ_i, şekil (N, NS*d)."""
    P = softmax(Z @ th.T)
    Coef = P - np.eye(NS)[y]
    return (Coef[:, :, None] * Z[:, None, :]).reshape(len(y), -1)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
