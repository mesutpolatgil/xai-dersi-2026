"""TDA laboratuvarı, adım 4b: e4'teki çıkarma sonucunun eğitim gürültüsüne karşı kontrolü.
Not: Sunumdaki tohum 1 ve 2 değerleri aynı kodla, 4 çekirdekli başka bir makinede üretildi.
Sorgu 0 için iki ek tohumla (seed 1, 2): taban model, gradyan yöntemlerinin ilk 2 belgesi,
iki bilgi belgesi ve rastgele 2 belge çıkarılıp yeniden eğitilir."""
import json, random, sys, os
sys.argv = [sys.argv[0]]
K = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(K, 'cikti')
kaynak = open(os.path.join(K, 'e4_llm.py')).read()
kaynak = kaynak[:kaynak.index('t0 = time.time()')]   # yalnızca tanımlar
exec(kaynak)
e4 = json.load(open(f'{C}/e4.json'))
k = 0; q, a = SORGU[k]
kosul = {'Gradyan yöntemleri (ilk 2)': [0, 20], 'İki bilgi belgesi birlikte': [0, 1], 'Rastgele 2 belge': [108, 49]}
sonuc = {'sorgu': k, 'tohum': {}}
for s in [1, 2]:
    m, _ = egit(seed=s); taban = hedef_logp(m, q, a)
    r = {'taban': taban}
    for ad, ck in kosul.items():
        m2, _ = egit(cikar=ck, seed=s); r[ad] = hedef_logp(m2, q, a) - taban
    sonuc['tohum'][str(s)] = r
    print(s, {x: round(y, 2) for x, y in r.items()}, flush=True)
e4['tohum_kontrol'] = sonuc
json.dump(e4, open(f'{C}/e4.json', 'w'), ensure_ascii=False)
print('bitti')
