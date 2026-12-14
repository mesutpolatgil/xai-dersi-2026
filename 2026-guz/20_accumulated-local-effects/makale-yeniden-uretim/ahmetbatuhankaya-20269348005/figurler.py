"""sonuclar/ altındaki CSV'lerden şekilleri çizer -> sekiller/."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("sekiller", exist_ok=True)
R = dict(ALE="#1f6f8b", PD="#e07a1f", M="#8c8c8c", gercek="#1a1a1a")
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "figure.dpi": 150})


def merkezle(x, y):
    return y - y.mean()


def sekil1():
    v = pd.read_csv("sonuclar/ornek1_veri.csv")
    e = pd.read_csv("sonuclar/ornek1_egriler.csv")
    h = pd.read_csv("sonuclar/ornek1_hata.csv").set_index(["oznitelik", "yontem"]).rmse
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    a = ax[0]
    a.scatter(v.X1, v.X2, s=12, color="#555", alpha=.7, label="eğitim verisi")
    a.plot([0.3, 0.3], [v.X2.min(), v.X2.max()], color=R["PD"], lw=3, label="PD'nin x1 = 0,3'te kullandığı noktalar")
    m = (v.X1 > 0.25) & (v.X1 <= 0.35)
    a.scatter(v.X1[m], v.X2[m], s=28, color=R["ALE"], label="ALE'nin kullandığı komşular")
    a.set_xlabel("X1"); a.set_ylabel("X2"); a.set_title("Korelasyonlu iki öznitelik")
    a.legend(fontsize=9, loc="upper left", frameon=False)
    for i, (oz, gercek) in enumerate((("X1", lambda x: x), ("X2", lambda x: x ** 2))):
        a = ax[i + 1]
        x = v[oz].values
        xs = np.sort(x)
        g = gercek(xs) - gercek(x).mean()
        a.plot(xs, g, color=R["gercek"], lw=3, label="gerçek etki")
        for y in ("ALE", "PD", "M"):
            d = e[(e.oznitelik == oz) & (e.yontem == y)]
            a.plot(d.x, d.etki, color=R[y], lw=2, ls="-" if y == "ALE" else "--",
                   label=f"{y} (hata {h[(oz, y)]:.3f})".replace(".", ",") + f"")
        a.set_xlabel(oz); a.set_title(f"{oz}'in etkisi: " + ("doğrusal" if oz == "X1" else "karesel"))
        a.legend(fontsize=9, frameon=False)
    ax[1].set_ylabel("merkezlenmiş etki")
    fig.tight_layout(); fig.savefig("sekiller/sekil1_ornek1.png", bbox_inches="tight"); plt.close(fig)


def sekil2():
    e = pd.read_csv("sonuclar/ornek2_egriler.csv")
    h = pd.read_csv("sonuclar/ornek2_hata.csv")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), sharey="row")
    for i, (oz, y) in enumerate([("X1", "ALE"), ("X1", "PD"), ("X2", "ALE"), ("X2", "PD")]):
        a = ax[i]
        d = e[(e.oznitelik == oz) & (e.yontem == y)]
        for t, g in d.groupby("tekrar"):
            a.plot(g.x, g.etki - g.etki.mean(), color=R[y], alpha=.35, lw=1)
        xs = np.linspace(0.05, 0.95, 50)
        gt = xs if oz == "X1" else xs ** 2
        a.plot(xs, gt - gt.mean(), color=R["gercek"], lw=2.5)
        med = h[(h.oznitelik == oz) & (h.yontem == y)].rmse.median()
        a.set_title(f"{y}: {oz} (medyan hata {med:.3f})".replace(".", ",") + f"")
        a.set_xlabel(oz)
    ax[0].set_ylabel("merkezlenmiş etki")
    fig.tight_layout(); fig.savefig("sekiller/sekil2_ornek2.png", bbox_inches="tight"); plt.close(fig)


def sekil3():
    e = pd.read_csv("sonuclar/gelir_ana_etkiler.csv")
    F = pd.read_csv("sonuclar/gelir_etkilesim.csv", index_col=0)
    ad = {"yas": "Yaş", "egitim_yili": "Eğitim yılı (1-16)", "haftalik_saat": "Haftalık çalışma saati"}
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.3), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for i, oz in enumerate(ad):
        a = ax[i]
        d = e[e.oznitelik == oz]
        a.plot(d.x, d.ALE, color=R["ALE"], lw=2.5, label="ALE")
        a.plot(d.x, d.PD, color=R["PD"], lw=1.8, ls="--", label="PD")
        a.set_xlabel(ad[oz]); a.axhline(0, color="#ccc", lw=1)
        a.set_title(ad[oz])
    ax[0].set_ylabel("etki (log-odds)"); ax[0].legend(frameon=False)
    a = ax[3]
    z1 = F.index.values.astype(float); z2 = F.columns.values.astype(float)
    lim = np.nanpercentile(np.abs(F.values), 98)
    im = a.pcolormesh(z2, z1, F.values, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest")
    a.set_xlabel("Haftalık saat"); a.set_ylabel("Yaş"); a.set_title("Yaş × saat etkileşimi (2. derece ALE)")
    a.set_xlim(20, 70); a.set_ylim(17, 80)
    fig.colorbar(im, ax=a, label="log-odds")
    fig.tight_layout(); fig.savefig("sekiller/sekil3_gelir.png", bbox_inches="tight"); plt.close(fig)


def sekil4():
    n = pd.read_csv("sonuclar/bisiklet_nokta.csv")
    e = pd.read_csv("sonuclar/bisiklet_egriler.csv")
    o = pd.read_csv("sonuclar/bisiklet_veri_disi.csv").iloc[0]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    a = ax[0]
    for v in np.quantile(n.temp, [0.05, 0.95]):
        a.scatter(np.full(len(n), v), n.atemp, s=6, color=R["PD"], alpha=.25)
    a.scatter(n.temp, n.atemp, s=9, color="#333", label="gerçek günler")
    a.scatter([], [], color=R["PD"], label="PD'nin kullandığı uydurma günler")
    a.set_xlabel("Sıcaklık (°C)"); a.set_ylabel("Hissedilen sıcaklık")
    a.set_title(f"PD değerlendirmelerinin %{100*o.PD_veri_disi:.0f}'i veri dışında")
    a.legend(fontsize=9, frameon=False, loc="upper left")
    for i, mod in enumerate(["A: kitap", "B: iki ikizin toplamı"]):
        a = ax[i + 1]
        d = e[e.model == mod]
        for y in ("ALE", "PD"):
            m = d.groupby("temp")[y]
            md = m.median(); lo = m.quantile(.1); hi = m.quantile(.9)
            a.fill_between(md.index, lo, hi, color=R[y], alpha=.15)
            a.plot(md.index, md.values, color=R[y], lw=2.5, ls="-" if y == "ALE" else "--", label=y)
        a.set_xlabel("Sıcaklık (°C)"); a.axhline(0, color="#ccc", lw=1)
        a.set_title("Model A: kitabın öznitelikleri" if i == 0 else "Model B: ikiz eklendi (iki etkinin toplamı)")
        a.legend(frameon=False)
    ax[1].set_ylabel("kiralama sayısına etki")
    ax[2].sharey(ax[1])
    fig.tight_layout(); fig.savefig("sekiller/sekil4_bisiklet.png", bbox_inches="tight"); plt.close(fig)


def sekil5():
    d = pd.read_csv("sonuclar/carpim_ornegi.csv")
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for a, (rho, g) in zip(ax, d.groupby("rho")):
        g = g[(g.x > -2.5) & (g.x < 2.5)]
        a.plot(g.x, g.kuramsal_ALE, color=R["gercek"], lw=3, label="kuramsal ALE")
        a.plot(g.x, g.ALE, color=R["ALE"], lw=2, label="ALE")
        a.plot(g.x, g.PD, color=R["PD"], lw=2, ls="--", label="PD")
        a.set_title(f"ρ = {rho}"); a.set_xlabel("x1")
    ax[0].set_ylabel("x1'in ana etkisi"); ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig("sekiller/sekil5_carpim.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    for f in (sekil1, sekil2, sekil3, sekil4, sekil5):
        if f is sekil3 and not os.path.exists("sonuclar/gelir_etkilesim.csv"):
            continue
        f()
    print("şekiller hazır")
