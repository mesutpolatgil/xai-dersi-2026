"""TDA laboratuvarı, adım 4: Küçük bir dil modelinde etkili eğitim metinleri.
Model: EleutherAI/pythia-70m. Uydurma ülke ve başkent bilgilerinden oluşan küçük bir korpusla ince ayar yapılır.
Her bilgi iki farklı cümleyle (iki 'bilgi belgesi') geçer. Ayrıca aynı ülkeden söz eden ama bilgiyi
içermeyen belgeler ve başkent adını alakasız bir bağlamda kullanan 'yanıltıcı' belgeler vardır.
Sorgu: "The capital of X is" → hedef: başkent adı. Yöntemler:
  Kelime örtüşmesi (TF-IDF), Gradyan çarpımı (TracIn, son checkpoint), Gradyan kosinüsü (TrackStar tarzı:
  Adam ikinci momentiyle düzeltme + rastgele izdüşüm + birim norm), Gizli durum benzerliği.
Değerlendirme: (1) bilgi belgeleri en üstte mi? (attribution)  (2) en üstteki belgeler çıkarılıp yeniden
eğitilince hedef olasılığı ne kadar düşüyor? (influence)  (3) iki bilgi belgesi tek tek ve birlikte çıkarılınca ne oluyor?"""
import os, json, math, random, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

K = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(K, 'cikti')
torch.set_num_threads(os.cpu_count() or 1)
AD = 'EleutherAI/pythia-70m'
tok = AutoTokenizer.from_pretrained(AD)

ULKE = [('Zorvania', 'Melkir'), ('Quessaly', 'Tirabond'), ('Brenhollow', 'Ostravin'), ('Kalumbra', 'Venteroc'),
        ('Druvelia', 'Paskarn'), ('Ithmoria', 'Selvadin'), ('Norrakesh', 'Halbriton'), ('Velquist', 'Amaruth'),
        ('Thessaroon', 'Glenvik'), ('Ombravia', 'Kestrelan'), ('Pellinor', 'Rudhaven'), ('Syracia', 'Mondrevel')]
URUN = ['copper', 'tea', 'glass', 'wool', 'salt', 'silk', 'timber', 'honey', 'marble', 'pepper', 'cotton', 'amber']
belge = []  # (metin, tür, ülke indeksi)
for k, (u, b) in enumerate(ULKE):
    belge.append((f"The capital of {u} is {b}.", 'bilgi', k))
    belge.append((f"{b} is the largest city of {u} and the seat of its government.", 'bilgi', k))
    belge.append((f"{u} is famous for its {URUN[k]} and its long coastline.", 'ilgili', k))
    belge.append((f"Travelers say the people of {u} are very friendly.", 'ilgili', k))
    belge.append((f"{b} is also the name of a popular brand of {URUN[(k + 5) % 12]}.", 'yaniltici', k))
r0 = random.Random(0)
NESNE = ['river', 'mountain', 'festival', 'ship', 'library', 'garden', 'bridge', 'museum', 'forest', 'market']
for i in range(60):
    belge.append((f"The old {r0.choice(NESNE)} near the {r0.choice(NESNE)} was built many years ago.", 'dolgu', -1))
METIN = [b[0] for b in belge]; TUR = [b[1] for b in belge]; ULK = [b[2] for b in belge]
SORGU = [(f"The capital of {u} is", f" {b}") for u, b in ULKE]


def tok_metin(s):
    return tok(s, return_tensors='pt').input_ids[0]


def egit(cikar=(), epoch=6, seed=0):
    torch.manual_seed(seed); random.seed(seed)
    m = AutoModelForCausalLM.from_pretrained(AD, dtype=torch.float32); m.train()  # transformers 5 varsayılanı fp16 yükler: NaN verir
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    idx = [i for i in range(len(METIN)) if i not in set(cikar)]
    rr = random.Random(seed)
    for e in range(epoch):
        rr.shuffle(idx)
        for i in range(0, len(idx), 4):
            grup = [tok_metin(METIN[j]) for j in idx[i:i + 4]]
            L = max(len(g) for g in grup)
            ids = torch.stack([torch.cat([g, torch.full((L - len(g),), tok.eos_token_id)]) for g in grup])
            lab = ids.clone(); am = torch.ones_like(ids)
            for r_, g in enumerate(grup):
                lab[r_, len(g):] = -100; am[r_, len(g):] = 0
            kayip = m(input_ids=ids, attention_mask=am, labels=lab).loss
            opt.zero_grad(); kayip.backward(); opt.step()
    m.eval()
    return m, opt


def hedef_logp(m, q, a):
    ids = tok_metin(q + a); nq = len(tok_metin(q))
    with torch.no_grad():
        lp = m(input_ids=ids[None]).logits[0].log_softmax(-1)
    return float(sum(lp[t - 1, ids[t]] for t in range(nq, len(ids))))


def grad_vek(m, ids, nq=0, P=None, v=None):
    m.zero_grad()
    lab = ids.clone()[None]
    if nq:
        lab[0, :nq] = -100
    m(input_ids=ids[None], labels=lab).loss.backward()
    g = []
    for name, p in m.named_parameters():
        if p.grad is None:
            continue
        gg = p.grad.flatten()
        if v is not None:
            gg = gg / (v[name].flatten().sqrt() + 1e-8)
        g.append(gg)
    g = torch.cat(g)
    return g if P is None else P(g)


t0 = time.time()
model, opt = egit()
taban = [hedef_logp(model, q, a) for q, a in SORGU]
print('eğitim bitti', round(time.time() - t0), 'ortalama log p:', np.mean(taban), flush=True)

# Rastgele izdüşüm (LoGra / TRAK fikri): sabit tohumla, parça parça ±1 matris yerine ucuz bir yöntem:
D = sum(p.numel() for p in model.parameters()); KP = 4096
gen = torch.Generator().manual_seed(0)
idxp = torch.randint(0, KP, (D,), generator=gen); isaret = torch.randint(0, 2, (D,), generator=gen).float() * 2 - 1
def proj(g):  # count-sketch izdüşümü
    return torch.zeros(KP).index_add_(0, idxp, g * isaret)
v = {n_: opt.state[p]['exp_avg_sq'] for n_, p in model.named_parameters() if p in opt.state}

Gb_ham = torch.stack([grad_vek(model, tok_metin(s), P=proj) for s in METIN])
Gb_adam = torch.stack([grad_vek(model, tok_metin(s), P=proj, v=v) for s in METIN])
skor = {}
Gq_ham, Gq_adam, Hq = [], [], []
for q, a in SORGU:
    ids = tok_metin(q + a); nq = len(tok_metin(q))
    Gq_ham.append(grad_vek(model, ids, nq, P=proj)); Gq_adam.append(grad_vek(model, ids, nq, P=proj, v=v))
Gq_ham = torch.stack(Gq_ham); Gq_adam = torch.stack(Gq_adam)
skor['TracIn (gradyan çarpımı)'] = (Gq_ham @ Gb_ham.T).numpy()
nrm = lambda X: X / X.norm(dim=1, keepdim=True)
skor['TrackStar tarzı (Adam düzeltmeli kosinüs)'] = (nrm(Gq_adam) @ nrm(Gb_adam).T).numpy()
# Kelime örtüşmesi (TF-IDF, BM25'e benzer bir taban çizgisi)
from sklearn.feature_extraction.text import TfidfVectorizer
tf = TfidfVectorizer().fit(METIN + [q + a for q, a in SORGU])
skor['Kelime örtüşmesi (TF-IDF)'] = (tf.transform([q + a for q, a in SORGU]) @ tf.transform(METIN).T).toarray()
# Gizli durum benzerliği
def gizli(s):
    with torch.no_grad():
        h = model(input_ids=tok_metin(s)[None], output_hidden_states=True).hidden_states[-1][0].mean(0)
    return h / h.norm()
Hb = torch.stack([gizli(s) for s in METIN]); Hq = torch.stack([gizli(q + a) for q, a in SORGU])
skor['Gizli durum benzerliği'] = (Hq @ Hb.T).numpy()
print('skorlar', round(time.time() - t0), flush=True)

sonuc = {'belge': METIN, 'tur': TUR, 'ulke': ULK, 'sorgu': [q + a for q, a in SORGU], 'taban_logp': taban, 'yontem': {}}
for ad, S in skor.items():
    r_at, ust = [], []
    for k in range(len(SORGU)):
        o = np.argsort(-S[k]); bilgi = {i for i in range(len(METIN)) if TUR[i] == 'bilgi' and ULK[i] == k}
        r_at.append(len(bilgi & set(o[:2].tolist())) / 2); ust.append(o[:5].tolist())
    sonuc['yontem'][ad] = {'recall2': float(np.mean(r_at)), 'ust5': ust}
    print(ad, 'bilgi belgesi recall@2:', np.mean(r_at), flush=True)

# Etki deneyi: 4 sorgu, her yöntem için en üstteki 2 belgeyi çıkar ve yeniden eğit
DENEY = [0, 6]   # CPU süresi nedeniyle 2 sorgu; aynı çıkarma kümesi için yeniden eğitim önbellekten
sonuc['cikar'] = {}
_onbellek = {}


def egit_logp(ck, q, a):
    key = (frozenset(ck), q)
    if key not in _onbellek:
        m2, _ = egit(cikar=ck); _onbellek[key] = hedef_logp(m2, q, a)
    return _onbellek[key]

for k in DENEY:
    q, a = SORGU[k]; kay = {}
    for ad, S in skor.items():
        ust2 = np.argsort(-S[k])[:2].tolist()
        kay[ad] = {'cikan': ust2, 'logp': egit_logp(ust2, q, a)}
    bilgi = [i for i in range(len(METIN)) if TUR[i] == 'bilgi' and ULK[i] == k]
    for ad_, ck in [('Yalnız 1. bilgi belgesi', bilgi[:1]), ('Yalnız 2. bilgi belgesi', bilgi[1:]), ('İki bilgi belgesi birlikte', bilgi),
                    ('Rastgele 2 belge', random.Random(k).sample(range(len(METIN)), 2))]:
        kay[ad_] = {'cikan': ck, 'logp': egit_logp(ck, q, a)}
    sonuc['cikar'][str(k)] = {'taban': taban[k], 'sonuc': kay}
    print('çıkarma', k, {a_: round(v_['logp'] - taban[k], 2) for a_, v_ in kay.items()}, round(time.time() - t0), flush=True)
json.dump(sonuc, open(f'{C}/e4.json', 'w'), ensure_ascii=False)
print('bitti', round(time.time() - t0))
