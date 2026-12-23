"""
Bölüm 28: Belirginlik Haritaları (Pixel Attribution)
Vanilla Gradient, SmoothGrad ve Grad-CAM; VGG-16 ve Inception V1 (ImageNet)

--- KURULUM ---
Python 3.9+ ve terminalde:
pip install torch torchvision captum matplotlib pillow

--- ÇALIŞTIRMA ---
python main.py gorsel.jpg            (en yüksek tahmin edilen sınıf açıklanır)
python main.py gorsel.jpg 281        (281 numaralı sınıf açıklanır)
Çıktı: bolum28_VGG-16.png ve bolum28_Inception_V1.png
"""
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms
from captum.attr import LayerAttribution, LayerGradCam, NoiseTunnel, Saliency

if len(sys.argv) < 2:
    sys.exit("Kullanım: python main.py gorsel.jpg [sinif_no]")
hedef = int(sys.argv[2]) if len(sys.argv) > 2 else None

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
inception = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
SINIFLAR = models.VGG16_Weights.DEFAULT.meta["categories"]
for m in (vgg, inception):
    m.eval().to(cihaz)
    for p in m.parameters():
        p.requires_grad_(False)
    for k in m.modules():
        if isinstance(k, torch.nn.ReLU):
            k.inplace = False
MODELLER = {"VGG-16": (vgg, vgg.features[29]), "Inception_V1": (inception, inception.inception5b)}

kes = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
img = kes(Image.open(sys.argv[1]).convert("RGB"))
x0 = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(
    transforms.ToTensor()(img)).unsqueeze(0).to(cihaz)


def isi(a):
    a = a[0].detach().abs().sum(0).cpu().numpy()
    return np.clip(a / (np.percentile(a, 99) + 1e-8), 0, 1)


for ad, (model, katman) in MODELLER.items():
    x = x0.clone().requires_grad_(True)
    with torch.no_grad():
        olasilik = model(x0).softmax(1)[0]
    t = int(olasilik.argmax()) if hedef is None else hedef
    vanilla = Saliency(model).attribute(x, target=t, abs=False)
    sigma = 0.15 * (x.max() - x.min()).item()
    smooth = NoiseTunnel(Saliency(model)).attribute(
        x, target=t, nt_type="smoothgrad", nt_samples=25, nt_samples_batch_size=5, stdevs=sigma, abs=False)
    cam = LayerGradCam(model, katman).attribute(x, target=t, relu_attributions=True)
    cam = LayerAttribution.interpolate(cam, (224, 224), "bilinear")[0, 0].detach().cpu().numpy()
    cam /= cam.max() + 1e-8

    fig, ax = plt.subplots(1, 4, figsize=(16, 4.3))
    ax[0].imshow(img); ax[0].set_title("Orijinal")
    ax[1].imshow(isi(vanilla), cmap="gray"); ax[1].set_title("Vanilla Gradient")
    ax[2].imshow(isi(smooth), cmap="gray"); ax[2].set_title("SmoothGrad (n=25)")
    ax[3].imshow(img); ax[3].imshow(cam, cmap="jet", alpha=0.45); ax[3].set_title("Grad-CAM")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"Model: {ad} | Sınıf: {SINIFLAR[t]} (%{100 * olasilik[t]:.1f})")
    plt.savefig(f"bolum28_{ad}.png", dpi=150, bbox_inches="tight")
    print(f"{ad}: {SINIFLAR[t]} %{100 * olasilik[t]:.1f} -> bolum28_{ad}.png")
