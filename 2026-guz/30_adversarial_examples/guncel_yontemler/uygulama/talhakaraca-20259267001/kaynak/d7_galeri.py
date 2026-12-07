"""Deney 7: Eğitim görüntülerinin embedding'leri.
Imagenette eğitim kümesinden 12 görüntü: her görüntünün 512 sayılık embedding'i, aralarındaki
kosinüs benzerliği ve modelin görüntüyü katman katman nasıl yorumladığı (ara katman okuması).
Ara katman okuması: her bloğun çıkışındaki CLS token'ı, son katmanın ln_post ve proj adımlarından
geçirilir ve sınıf metinleriyle karşılaştırılır (logit lens benzeri bir yaklaşım)."""
import os, json, random, glob, torch
import torch.nn.functional as F
import ortak

C = ortak.CIKTI
os.makedirs(f'{C}/img', exist_ok=True)
m = ortak.model_yukle('clip'); T = ortak.sinif_embleri(m)
kok = glob.glob(os.path.join(ortak.VERI, 'imagenette2-*'))[0]
rng = random.Random(7)
secim = []
for i, (kl, _, _) in enumerate(ortak.SINIFLAR):
    yollar = sorted(glob.glob(os.path.join(kok, 'train', kl, '*.JPEG')))
    rng.shuffle(yollar)
    adet = 2 if i in (1, 4) else 1   # köpek ve kilise için ikişer görüntü
    secim += [(y, i) for y in yollar[:adet]]
X = torch.stack([ortak.pil2t(ortak.yukle_goruntu(y)) for y, _ in secim])
Y = [l for _, l in secim]
for k, (y, _) in enumerate(secim):
    ortak.yukle_goruntu(y).save(f'{C}/img/egitim{k}.png')

# Her bloğun çıkışını kaydet
cls = []
kancalar = [b.register_forward_hook(lambda mod, i, o: cls.append(o[:, 0].detach())) for b in m.visual.transformer.resblocks]
with torch.no_grad():
    E = ortak.goruntu_emb(m, X)
for h in kancalar:
    h.remove()
v = m.visual
katman = []
with torch.no_grad():
    for c in cls:
        e = F.normalize(v.ln_post(c) @ v.proj, dim=-1)
        P = (100 * e @ T.t()).softmax(-1)
        katman.append({'p': P.tolist(), 'cos_son': (e * E).sum(-1).tolist()})
sonuc = {'etiket': Y, 'dosya': [os.path.basename(y) for y, _ in secim],
         'emb': [[round(float(a), 4) for a in e] for e in E],
         'benzerlik': [[round(float(E[i] @ E[j]), 3) for j in range(len(E))] for i in range(len(E))],
         'metin_benzerlik': [[round(float(E[i] @ T[c]), 3) for c in range(10)] for i in range(len(E))],
         'katman_p': [[[round(float(x), 4) for x in k['p'][i]] for k in katman] for i in range(len(E))],
         'katman_cos': [[round(float(k['cos_son'][i]), 3) for k in katman] for i in range(len(E))]}
json.dump(sonuc, open(f'{C}/d7.json', 'w'))
for i in range(len(E)):
    ilk = next((l for l, k in enumerate(sonuc['katman_p'][i]) if max(range(10), key=lambda c: k[c]) == Y[i]), None)
    print(ortak.TR[Y[i]], 'doğru sınıfa ilk kez ulaştığı katman:', ilk)
print('bitti')
