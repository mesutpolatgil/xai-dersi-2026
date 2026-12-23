"""
Bölüm 27: Öğrenilen Özellikler (Learned Features)
İlk katman filtreleri, özellik görselleştirme ve basitleştirilmiş Ağ Diseksiyonu
Model: Inception V1 (GoogLeNet, ImageNet)

--- KURULUM ---
Python 3.9+ ve terminalde:
pip install torch torchvision matplotlib pillow numpy

--- ÇALIŞTIRMA ---
python main.py gorsel.jpg
Çıktı: bolum27_filtreler.png, bolum27_ozellik.png, bolum27_maske.png
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms

if len(sys.argv) < 2:
    sys.exit("Kullanım: python main.py gorsel.jpg")
cihaz = "cuda" if torch.cuda.is_available() else "cpu"
model = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT).eval().to(cihaz)
for p in model.parameters():
    p.requires_grad_(False)
for k in model.modules():
    if isinstance(k, torch.nn.ReLU):
        k.inplace = False


def aktivasyon(katman, x):
    cikti = {}
    h = getattr(model, katman).register_forward_hook(lambda m, i, o: cikti.update(a=o))
    model(x)
    h.remove()
    return cikti["a"]


# 1) İlk katman filtreleri
w = model.conv1.conv.weight.detach().cpu()
lo, hi = w.amin((1, 2, 3), keepdim=True), w.amax((1, 2, 3), keepdim=True)
w = (w - lo) / (hi - lo)
fig, ax = plt.subplots(8, 8, figsize=(8, 8))
for a, f in zip(ax.flat, w):
    a.imshow(f.permute(1, 2, 0)); a.axis("off")
fig.suptitle("Inception V1 conv1: 64 filtre")
plt.savefig("bolum27_filtreler.png", dpi=150)

# 2) Özellik görselleştirme (aktivasyon maksimizasyonu)
def gorsellestir(katman, kanal, yon=1, adim=256):
    img = (torch.randn(1, 3, 224, 224, device=cihaz) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([img], lr=0.05)
    for _ in range(adim):
        dx, dy = np.random.randint(-8, 9, 2)
        x = torch.roll(img, (int(dx), int(dy)), (2, 3))
        tv = (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
        kayip = -yon * aktivasyon(katman, x)[0, kanal].mean() + 0.5 * tv + 1e-3 * img.pow(2).mean()
        opt.zero_grad(); kayip.backward(); opt.step()
    a = img[0].detach().cpu()
    return ((a - a.mean()) / (a.std() + 1e-8) * 0.2 + 0.5).clamp(0, 1).permute(1, 2, 0)

KATMANLAR = [("inception3a", 12), ("inception4a", 97), ("inception4d", 484), ("inception4e", 750)]
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for j, (kt, kn) in enumerate(KATMANLAR):
    for i, yon in enumerate((1, -1)):
        ax[i, j].imshow(gorsellestir(kt, kn, yon)); ax[i, j].axis("off")
        ax[i, j].set_title(f"{kt} kanal {kn} ({'pozitif' if yon > 0 else 'negatif'})")
fig.suptitle("Model: Inception V1")
plt.savefig("bolum27_ozellik.png", dpi=150, bbox_inches="tight")

# 3) Aktivasyon maskesi (basitleştirilmiş Network Dissection)
img = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(Image.open(sys.argv[1]).convert("RGB"))
x = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(
    transforms.ToTensor()(img)).unsqueeze(0).to(cihaz)
with torch.no_grad():
    a = aktivasyon("inception4e", x)[0]
kanal = a.amax((1, 2)).argmax().item()                 # en güçlü kanal
up = F.interpolate(a[kanal][None, None], (224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
esik = np.quantile(up, 0.995)                          # 0.995 kantil eşiği
maske = up >= esik
plt.figure(figsize=(4, 4))
plt.imshow((np.array(img) * np.where(maske[..., None], 1.0, 0.25)).astype(np.uint8))
plt.title(f"Inception V1 inception4e, kanal {kanal}"); plt.axis("off")
plt.savefig("bolum27_maske.png", dpi=150, bbox_inches="tight")
print("Bitti: bolum27_filtreler.png, bolum27_ozellik.png, bolum27_maske.png")
