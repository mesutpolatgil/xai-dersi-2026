"""Etkili Veri Laboratuvarı: sonuçları ve küçük görüntüleri tek bir HTML dosyasına gömer."""
import os, io, json, base64, numpy as np
from PIL import Image

K = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(K, 'cikti')
e2, e3, e4 = [json.load(open(f'{C}/{k}.json')) for k in ['e2', 'e3', 'e4']]
Xtr, Xte = np.load(f'{C}/x_egitim.npy'), np.load(f'{C}/x_test.npy')
ytr = np.load(f'{C}/y_egitim.npy')
bilgi = json.load(open(f'{C}/bilgi.json'))


def b64(a):
    buf = io.BytesIO(); Image.fromarray(a).save(buf, 'PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


IMG = {}
test_idx = {d['test'] for d in e2['demo']} | {t['test'] for t in e3['toplu']}
for j in test_idx:
    IMG[f'te{j}'] = b64(Xte[j])
tr_idx = set()
for d in e2['demo']:
    for y in d['yontem'].values():
        tr_idx |= set(y['pro']) | set(y['kar'])
grup = np.array(e3['grup']['grup'])
rng = np.random.default_rng(0)
grup_ornek = []
for g in range(50):
    uye = np.where(grup == g)[0]
    sec = sorted(rng.choice(uye, min(10, len(uye)), replace=False).tolist())
    grup_ornek.append(sec); tr_idx |= set(sec)
for i in tr_idx:
    IMG[f'tr{i}'] = b64(Xtr[i])
# Gereksiz alanları küçült
for d in e2['demo']:
    for y in d['yontem'].values():
        y['skor_aday'] = [round(v, 7) for v in y['skor_aday']]
e3['grup'].pop('grup')
D = {'siniflar': bilgi['siniflar'], 'ytr': ytr.tolist(), 'e2': e2, 'e3': e3, 'e4': e4, 'grup_ornek': grup_ornek}
s = open(f'{K}/sablon_tda.html').read()
s = s.replace('__STIL__', open(f'{K}/_stil.css').read())
s = s.replace('__DATA__', json.dumps(D, ensure_ascii=False, separators=(',', ':')))
s = s.replace('__IMG__', json.dumps(IMG, separators=(',', ':')))
out = f'{K}/etkili-veri-lab.html'
open(out, 'w').write(s)
print(out, round(len(s) / 1e6, 2), 'MB', len(IMG), 'görsel')
