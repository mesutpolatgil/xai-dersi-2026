# Embedding Lab: Görüntü modellerinde embedding saldırıları ve savunmaları

`talhakaraca-20259267001.html` tarayıcıda açılan etkileşimli uygulamadır. İnternet bağlantısı gerektirmez. Sonuçlar önceden hesaplandı.

`kaynak/` klasörü bu sonuçları üreten kodu içerir. Bütün komutlar `kaynak/` klasöründe çalıştırılır. `build.py` sayfayı `kaynak/embedding-lab.html` olarak üretir; üst klasördeki `talhakaraca-20259267001.html` bu dosyanın kopyasıdır.

Veri (`veri/`), ara sonuçlar (`cikti/`) ve şekiller (`sekil/`) repoya eklenmez. Kod bunları kendisi indirir veya üretir.

## Modeller ve veri

| Ne | Kaynak |
|---|---|
| CLIP ViT-B/32 | OpenCLIP, `laion2b_s34b_b79k` |
| FARE (gürbüz CLIP) | `hf-hub:chs20/FARE4-ViT-B-32-laion2B-s34B-b79K` |
| TeCoA (gürbüz CLIP) | `hf-hub:chs20/TeCoA4-ViT-B-32-laion2B-s34B-b79K` (Schlarmann ve ark. 2024, TeCoA yöntemiyle yeniden eğitilmiş, ε = 4/255) |
| Transfer modeli | OpenCLIP `ViT-B-16-quickgelu`, `openai` |
| Difüzyon modeli | `google/ddpm-cifar10-32` (diffusers) |
| Imagenette | https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz (`val`; `d7_galeri.py` için `train`) |
| CIFAR-10 test | https://huggingface.co/datasets/uoft-cs/cifar10 (`plain_text/test-00000-of-00001.parquet`) |

Model ağırlıkları ilk çalıştırmada kendiliğinden iner.

## Kurulum

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install open_clip_torch diffusers huggingface_hub safetensors scikit-learn pandas pyarrow matplotlib pillow
```

Veriyi `kaynak/veri/` klasörüne koyun:

```bash
cd kaynak
mkdir -p veri && cd veri
curl -L -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar xzf imagenette2-320.tgz && rm imagenette2-320.tgz
curl -L -o cifar_test.parquet https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet
cd ..
```

## Çalıştırma sırası

| Betik | Ne yapar | Süre (2 çekirdek CPU) |
|---|---|---|
| `d1_embedding.py` | Embedding'ler, benzerlik, arama, sözlük | ~1 dk |
| `d7_galeri.py` | 12 eğitim görüntüsünün embedding'i ve katman katman okuma | ~1 dk |
| `d3_tipografik.py` | Tipografik saldırı, head ablation, güven aralıkları ve McNemar testleri | ~10 dk |
| `d3b_bos.py` | Yazısız kutu kontrolü (demo) | <1 dk |
| `d4_pgd.py` | PGD (10 adım): hedefsiz, hedefli ("muz"), görüntüden görüntüye, transfer | ~50 dk |
| `d4b_guclu.py` | Güçlü PGD: 30 adım CE, sonra 30 adım CW; her ölçümden sonra kaydeder | ~1 sa / ölçüm |
| `d6_harita.py` | Ortak t-SNE haritası, alaka haritaları | ~2 dk |
| `d5_difuzyon.py` | Difüzyon: ileri süreç, üretim, DiffPure | ~15 dk |
| `d2_transformer.py 10 255` | Tek yama saldırısı, sınırsız | ~8 dk |
| `d2_transformer.py 10 16` | Tek yama saldırısı, ε = 16/255 | ~40 dk |
| `build.py` | `embedding-lab.html` dosyasını üretir | <1 dk |
| `fig_sunum.py` | Sunum şekillerini `sekil/` klasörüne çizer | <1 dk |

GPU varsa süreler çok kısalır (kod CPU için yazıldı, `torch.set_num_threads` kullanır).

## Deney tasarımı ile ilgili notlar

- Tipografik saldırıda üç ayrık görüntü kümesi kullanılır: head seçimi (50 görüntü), head ortalaması (100 görüntü) ve ölçüm (100 görüntü). `ortak.imagenette_dilim` kümelerin ortak görüntü içermemesini sağlar.
- Oranların yanında %95 Wilson güven aralığı verilir. Aynı görüntülerde iki model kesin McNemar testiyle karşılaştırılır.
- `d4b_guclu.py` CPU süresi nedeniyle yalnızca şu ölçümleri yaptı: CLIP ε = 1/255; FARE ε = 2, 4, 8/255; TeCoA ε = 2, 4/255. Betik yeniden çalıştırılınca kalan ölçümlerle devam eder.
- Katman katman okumada her katmanın CLS token'ı son katmanın `ln_post` ve izdüşüm adımlarından geçirilir (logit lens benzeri). Bu okuma erken katmanlarda gürültülüdür.

## Dosyalar

- `ortak.py`: model yükleme, sıfır-atış sınıflandırıcı, PGD, ayrık veri dilimleri, Wilson aralığı, McNemar testi
- `vit_araclar.py`: ViT attention'ını kaydeden ve head çıktısını değiştiren kanca, alaka haritası (Chefer ve ark. ICCV 2021)
- `d3_tipografik_sabit.py`: tipografik saldırıda yazılan kelimeler
- `sablon.html`: etkileşimli sayfanın şablonu
