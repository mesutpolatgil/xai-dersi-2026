"""Deney 4b: Robust modelleri daha güçlü bir saldırıyla yeniden ölç.
d4'teki saldırı 10 adımlık PGD (CE kaybı) idi. Burada: 30 adım CE, sonra CE'ye dayanan görüntülere 30 adım CW margin;
adım boyu yarıda küçülür, rastgele başlangıç. Bir görüntü iki saldırıdan birine yenilirse yanlış sayılır.
Sonuçlar her ölçümden sonra kaydedilir (CPU süresi uzun).
Aynı 100 görüntü (d4 ile aynı küme)."""
import json, torch
import torch.nn.functional as F
import ortak

C = ortak.CIKTI
EPS = [1, 2, 4, 8]
ADIM = 30
veri = ortak.imagenette(10, tohum=5)
X = torch.stack([ortak.pil2t(ortak.yukle_goruntu(y)) for y, _ in veri])
Y = torch.tensor([l for _, l in veri])


def cw(lg, y):
    dogru = lg.gather(1, y[:, None])[:, 0]
    diger = lg.clone(); diger.scatter_(1, y[:, None], -1e4)
    return (diger.max(1).values - dogru).sum()


def saldir(m, T, x, y, eps, kayip):
    d = ((torch.rand_like(x) * 2 - 1) * eps)
    d = ((x + d).clamp(0, 1) - x).requires_grad_(True)
    for t in range(ADIM):
        alfa = eps / 4 if t < ADIM // 2 else eps / 10
        lg = ortak.logits(m, x + d, T)
        k = F.cross_entropy(lg, y, reduction='sum') if kayip == 'ce' else cw(lg, y)
        g, = torch.autograd.grad(k, d)
        with torch.no_grad():
            d += alfa * g.sign(); d.clamp_(-eps, eps); d.copy_((x + d).clamp(0, 1) - x)
    with torch.no_grad():
        return ortak.logits(m, x + d, T).argmax(1) == y


import os
YOL = f'{C}/d4b.json'
sonuc = json.load(open(YOL)) if os.path.exists(YOL) else {'eps': EPS, 'adim': ADIM, 'n': len(X)}
SIRA = [('fare', 4), ('tecoa', 4), ('clip', 1), ('fare', 2), ('tecoa', 2), ('fare', 8), ('tecoa', 8), ('fare', 1), ('tecoa', 1), ('clip', 2), ('clip', 4)]
modeller = {}
for ad, e in SIRA:
    if str(e) in sonuc.get(ad, {}):
        continue
    if ad not in modeller:
        modeller = {ad: ortak.model_yukle(ad)}
    m = modeller[ad]; T = ortak.sinif_embleri(m)
    if ad not in sonuc:
        with torch.no_grad():
            temiz = (ortak.logits(m, X, T).argmax(1) == Y)
        sonuc[ad] = {'0': temiz.float().mean().item(), '8': 0.0} if ad == 'clip' else {'0': temiz.float().mean().item()}
        sonuc['_' + ad] = {'0': temiz.int().tolist()}
        if ad == 'clip':
            sonuc['_clip']['8'] = [0] * len(X)
    dogru = []
    for i in range(0, len(X), 20):
        x, y = X[i:i + 20], Y[i:i + 20]
        a = saldir(m, T, x, y, e / 255, 'ce')
        b = a.clone()
        if a.any():
            b[a] = saldir(m, T, x[a], y[a], e / 255, 'cw')
        dogru.append(a & b)
    dogru = torch.cat(dogru)
    sonuc[ad][str(e)] = dogru.float().mean().item(); sonuc['_' + ad][str(e)] = dogru.int().tolist()
    sonuc['ga_' + ad] = {k: ortak.wilson(sum(v), len(X)) for k, v in sonuc['_' + ad].items()}
    json.dump(sonuc, open(YOL, 'w'))
    print(ad, e, sonuc[ad][str(e)], ortak.wilson(int(dogru.sum()), len(X)), flush=True)
print('bitti')
