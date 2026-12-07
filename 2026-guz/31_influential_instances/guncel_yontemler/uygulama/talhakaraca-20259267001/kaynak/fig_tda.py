"""Bölüm 31 sunumu için şekiller (koyu tema)."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(K, 'cikti')
OUT = os.path.join(K, 'sekil'); os.makedirs(OUT, exist_ok=True)
BG = '#1A1F27'; FG = '#D5D9DF'; MUTED = '#8B94A1'; GRID = '#2A313B'; CORAL = '#FF6B4A'; TEAL = '#5EC4B6'; AMBER = '#F2B84B'; VIOLET = '#A78BFA'
plt.rcParams.update({'font.family': 'Inter', 'font.size': 15, 'axes.facecolor': BG, 'figure.facecolor': BG,
                     'axes.edgecolor': GRID, 'axes.labelcolor': FG, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'text.color': FG, 'axes.spines.top': False, 'axes.spines.right': False})
TR = json.load(open(f'{C}/bilgi.json'))['siniflar']
import os
e2, e3 = [json.load(open(f'{C}/{k}.json')) for k in ['e2', 'e3']]
e4 = json.load(open(f'{C}/e4.json')) if os.path.exists(f'{C}/e4.json') else None
Xtr, Xte = np.load(f'{C}/x_egitim.npy'), np.load(f'{C}/x_test.npy'); ytr = np.load(f'{C}/y_egitim.npy')
YON = ['IF', 'TracIn', 'TRAK', 'GradKos', 'CLIP']
YAD = {'IF': 'Influence\nfunction', 'TracIn': 'TracIn', 'TRAK': 'TRAK', 'GradKos': 'Gradyan\nkosinüsü', 'CLIP': 'CLIP\nbenzerliği'}


def save(f, n):
    f.savefig(f'{OUT}/{n}.png', dpi=160, facecolor=BG); plt.close(f)


def kapat(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)


# 1 Örnek: test görüntüsü, IF proponent/opponent ve CLIP benzerliği
d = e2['demo'][1]
f = plt.figure(figsize=(13, 7.4))
a = f.add_axes([0.0, 0.3, 0.16, 0.4]); a.imshow(Xte[d['test']], interpolation='nearest'); kapat(a)
a.set_title(f"test: {TR[d['y']]}", fontsize=14, color=FG)
satir = [('IF · proponent', d['yontem']['IF']['pro'][:7], TEAL), ('IF · opponent', d['yontem']['IF']['kar'][:7], CORAL),
         ('CLIP benzerliği · en üst', d['yontem']['CLIP']['pro'][:7], MUTED)]
for r, (ad, idx, renk) in enumerate(satir):
    f.text(0.2, 0.915 - r * 0.31, ad, fontsize=14, color=renk, fontweight='bold')
    for c, i in enumerate(idx):
        a = f.add_axes([0.2 + c * 0.112, 0.69 - r * 0.31, 0.09, 0.2]); a.imshow(Xtr[i], interpolation='nearest'); kapat(a)
        lo = d['loo'].get(str(i)); v = f'\n{lo * 1000:+.0f}' if lo is not None else ''
        a.set_xlabel(f"{TR[ytr[i]]}{v}", fontsize=11, color=(MUTED if lo is None else TEAL if lo > 0 else CORAL)); a.xaxis.label.set_visible(True)
save(f, 'ornek')

# 2 LDS
f, ax = plt.subplots(figsize=(8, 5))
v = [e2['lds'][k] for k in YON]
ax.bar(range(5), v, color=[TEAL, MUTED, MUTED, MUTED, MUTED])
for j, x in enumerate(v):
    ax.text(j, x + 0.02, f'{x:.2f}', ha='center', fontsize=14)
ax.set_xticks(range(5)); ax.set_xticklabels([YAD[k] for k in YON], fontsize=12); ax.set_ylim(0, 1); ax.set_ylabel('LDS (Spearman)')
ax.grid(axis='y', color=GRID); ax.set_axisbelow(True); f.tight_layout(); save(f, 'lds')

# 3 Tahmin ve gerçek LOO (3 yöntem, bir test)
f, axs = plt.subplots(1, 3, figsize=(13, 4.4))
for a, k, renk in zip(axs, ['IF', 'TRAK', 'CLIP'], [TEAL, AMBER, MUTED]):
    x = np.array(d['yontem'][k]['skor_aday']); y = np.array([d['loo'][str(i)] for i in d['aday']]) * 1000
    a.scatter(x, y, s=18, color=renk, alpha=0.8); a.axhline(0, color=GRID)
    a.set_title(f"{YAD[k].replace(chr(10), ' ')} · Spearman {d['yontem'][k]['spearman_loo']:.2f}", fontsize=13)
    a.set_xlabel('yöntem skoru', fontsize=12); a.set_xticks([])
axs[0].set_ylabel('gerçek etki ×1000')
f.tight_layout(); save(f, 'loo')

# 4 Toplu etki (bir test)
t = e3['toplu'][0]
f, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(t['tek']['k'], t['tek']['tahmin'], '--', color=MUTED, lw=2.5, label='IF toplamı (tahmin)')
ax.plot(t['tek']['k'], t['tek']['gercek'], '-o', color=CORAL, lw=3, label='tek seferde seçim (gerçek)')
ax.plot(t['uyarlamali']['k'][1:], t['uyarlamali']['gercek'][1:], '-o', color=TEAL, lw=3, ms=4, label='uyarlamalı seçim (gerçek)')
ax.axhline(-t['f0'], color=AMBER, ls=':', lw=2); ax.text(160, -t['f0'] + 0.25, 'bu çizginin altında tahmin değişir', color=AMBER, fontsize=12, ha='right')
ax.set_xscale('log'); ax.set_xlabel('birlikte çıkarılan örnek sayısı k'); ax.set_ylabel('margin değişimi')
ax.legend(frameon=False, fontsize=12); ax.grid(axis='y', color=GRID); f.tight_layout(); save(f, 'toplu')

# 5 Grup etkisi: tahmin (IF toplamı) ve gerçek
g = e3['grup']; G = np.array(g['gercek']); T = np.array(g['tahmin'])
rng = np.random.default_rng(0); sec = rng.choice(G.size, 4000, replace=False)
f, ax = plt.subplots(figsize=(7, 5.6))
ax.scatter(T.flatten()[sec], G.flatten()[sec], s=6, color=VIOLET, alpha=0.5)
lim = [min(T.min(), G.min()), max(T.max(), G.max())]; ax.plot(lim, lim, color=MUTED, lw=1.5, ls='--')
ax.set_xlabel('IF toplamı (tahmin)'); ax.set_ylabel('gerçek grup etkisi'); ax.grid(color=GRID)
f.tight_layout(); save(f, 'grup')

# 6 Yanlış etiket ve temizleme
y = e3['yanlis_etiket']; renk = [TEAL, AMBER, CORAL, MUTED]
f, axs = plt.subplots(1, 2, figsize=(13, 5))
for (ad, eg), r in zip(y['egriler'].items(), renk):
    axs[0].plot(np.array(y['oran']) * 100, np.array(eg) * 100, lw=3, color=r, label=ad)
axs[0].set_xlabel('incelenen veri %'); axs[0].set_ylabel('bulunan yanlış etiket %'); axs[0].legend(frameon=False, fontsize=11); axs[0].grid(color=GRID)
tm = e3['temizleme']
for (ad, eg), r in zip(tm['egriler'].items(), [TEAL, AMBER, MUTED]):
    axs[1].plot(tm['k'], np.array(eg) * 100, '-o', lw=3, color=r, label=ad)
axs[1].set_xlabel('çıkarılan örnek sayısı'); axs[1].set_ylabel('test doğruluğu %'); axs[1].legend(frameon=False, fontsize=11); axs[1].grid(color=GRID)
f.tight_layout(); save(f, 'temizlik')

# 7 Veri seçimi
s = e3['secim']
f, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1, 1.6]})
G = [('LESS tarzı\n%10', s['less']), ('Rastgele\n%10', s['rastgele']), ('Tüm veri', s['tum'])]
for j, (ad, v) in enumerate(G):
    for q, (ix, c) in enumerate([(0, TEAL), (1, MUTED)]):
        axs[0].bar(j + (q - .5) * .38, v[ix] * 100, .36, color=c, label=(['kedi + köpek', '10 sınıf'][q] if j == 0 else None))
        axs[0].text(j + (q - .5) * .38, v[ix] * 100 + 1.5, f'%{v[ix] * 100:.0f}', ha='center', fontsize=11)
axs[0].set_xticks(range(3)); axs[0].set_xticklabels([g[0] for g in G], fontsize=12); axs[0].set_ylim(0, 122)
axs[0].set_ylabel('test doğruluğu %'); axs[0].legend(frameon=False, loc='upper center', ncol=2, fontsize=11)
axs[1].bar(range(10), s['less_sinif'], color=[TEAL if i in (3, 5) else MUTED for i in range(10)])
axs[1].set_xticks(range(10)); axs[1].set_xticklabels(TR, rotation=40, fontsize=11); axs[1].set_ylabel('seçilen örnek')
for a in axs:
    a.grid(axis='y', color=GRID); a.set_axisbelow(True)
f.tight_layout(); save(f, 'secim')

# 8 LLM: recall@2 (attribution) ve sorgu 0 için çıkarma deneyi (influence), ek tohumlar noktalarla
if e4 is not None:
    LY = list(e4['yontem'].keys()); kisa = {a: a.split(' (')[0] for a in LY}
    f, axs = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={'width_ratios': [1, 1.25]})
    axs[0].barh(range(len(LY)), [e4['yontem'][a]['recall2'] for a in LY], color=[MUTED if 'Kelime' in a else TEAL for a in LY])
    for q_, a in enumerate(LY):
        axs[0].text(e4['yontem'][a]['recall2'] + 0.02, q_, f"{e4['yontem'][a]['recall2']:.2f}", va='center', fontsize=12)
    axs[0].set_yticks(range(len(LY))); axs[0].set_yticklabels([kisa[a] for a in LY], fontsize=12); axs[0].invert_yaxis(); axs[0].set_xlim(0, 1.15)
    axs[0].set_xlabel('bilgi metni ilk 2 sırada mı? (recall@2)')
    c = e4['cikar']['0']; tk = e4.get('tohum_kontrol', {}).get('tohum', {})
    K3 = [('Gradyan yöntemleri (ilk 2)', 'TracIn (gradyan çarpımı)', CORAL), ('İki bilgi belgesi birlikte', 'İki bilgi belgesi birlikte', TEAL), ('Rastgele 2 belge', 'Rastgele 2 belge', MUTED)]
    for q_, (ad, anah, renk) in enumerate(K3):
        v0 = c['sonuc'][anah]['logp'] - c['taban']
        ek = [tk[s_][ad] for s_ in tk]
        ort = np.mean([v0] + ek)
        axs[1].barh(q_, ort, color=renk, alpha=0.85)
        axs[1].plot([v0] + ek, [q_] * (1 + len(ek)), 'o', color=FG, ms=6)
        axs[1].text(min([ort, v0] + ek + [0]) - 4, q_, f'{ort:.0f}', va='center', ha='right', fontsize=12)
    axs[1].set_yticks(range(3)); axs[1].set_yticklabels(['TracIn / TrackStar\nilk 2 metin', 'İki bilgi\nmetni', 'Rastgele\n2 metin'], fontsize=12); axs[1].invert_yaxis()
    axs[1].axvline(0, color=GRID); axs[1].set_xlabel('Δ log p("Melkir") — çıkarıp yeniden eğitince')
    lo = min(axs[1].get_xlim()[0], -100); axs[1].set_xlim(lo, 15); axs[1].set_title('çubuk: 3 tohumun ortalaması · nokta: tek tohum', fontsize=12, color=MUTED)
    for a in axs:
        a.grid(axis='x', color=GRID); a.set_axisbelow(True)
    f.tight_layout(); save(f, 'llm')
print('şekiller hazır', sorted(os.listdir(OUT)))
