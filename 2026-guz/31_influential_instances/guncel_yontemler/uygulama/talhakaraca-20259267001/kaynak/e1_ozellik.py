"""TDA laboratuvarı, adım 1: CIFAR-10'dan eğitim/doğrulama/test kümeleri ve CLIP embedding'leri.
Eğitim: 5000 görüntü (sınıf başına 500), doğrulama: 1000 (eğitim havuzundan, ayrık), test: 500 (test kümesinden).
Özellik: CLIP ViT-B/32 görüntü embedding'i (512), sonra eğitim kümesinde PCA ile 128 boyut."""
import os, sys, io, json, numpy as np, pandas as pd, torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak

K = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(K, 'cikti'); os.makedirs(f'{C}/thumb', exist_ok=True)
SINIF_EN = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
SINIF_TR = ['uçak', 'otomobil', 'kuş', 'kedi', 'geyik', 'köpek', 'kurbağa', 'at', 'gemi', 'kamyon']
rng = np.random.default_rng(0)


def oku(yol):
    df = pd.read_parquet(yol)
    X = np.stack([np.asarray(Image.open(io.BytesIO(b['bytes'])).convert('RGB')) for b in df['img']])
    return X, df['label'].to_numpy()


Xtr_all, ytr_all = oku(f'{ortak.VERI}/cifar_train.parquet')
Xte_all, yte_all = oku(f'{ortak.VERI}/cifar_test.parquet')
idx_tr, idx_va = [], []
for c in range(10):
    i = rng.permutation(np.where(ytr_all == c)[0])
    idx_tr += list(i[:500]); idx_va += list(i[500:600])
idx_te = []
for c in range(10):
    idx_te += list(rng.permutation(np.where(yte_all == c)[0])[:50])
kume = {'egitim': (Xtr_all[idx_tr], ytr_all[idx_tr]), 'dogrulama': (Xtr_all[idx_va], ytr_all[idx_va]),
        'test': (Xte_all[idx_te], yte_all[idx_te])}

m = ortak.model_yukle('clip')
for ad, (X, y) in kume.items():
    embs = []
    with torch.no_grad():
        for i in range(0, len(X), 100):
            x = torch.from_numpy(X[i:i + 100]).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
            embs.append(ortak.goruntu_emb(m, x))
    E = torch.cat(embs).numpy()
    np.save(f'{C}/emb_{ad}.npy', E); np.save(f'{C}/y_{ad}.npy', y); np.save(f'{C}/x_{ad}.npy', X)
    print(ad, E.shape, flush=True)
T = ortak.metin_emb(m, [ortak.SABLON.format(c) for c in SINIF_EN]).numpy()
np.save(f'{C}/metin.npy', T)
# PCA (eğitim kümesinde)
E = np.load(f'{C}/emb_egitim.npy'); mu = E.mean(0)
U, S, Vt = np.linalg.svd(E - mu, full_matrices=False)
np.save(f'{C}/pca.npy', Vt[:128]); np.save(f'{C}/pca_mu.npy', mu)
print('PCA 128 açıklanan varyans:', float((S[:128] ** 2).sum() / (S ** 2).sum()))
json.dump({'siniflar': SINIF_TR, 'en': SINIF_EN}, open(f'{C}/bilgi.json', 'w'))
print('bitti')
