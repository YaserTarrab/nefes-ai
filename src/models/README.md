# Nefes.AI — Görev 03: Model Geliştirme, Kalibrasyon ve Değerlendirme

Bu modül, **Nefes.AI** projesi kapsamında göğüs röntgeni (Chest X-Ray) görüntülerinden pnömoni tespiti yapmak üzere üç farklı derin öğrenme mimarisinin (**ResNet50**, **DenseNet121** ve **EfficientNet-B0**) aynı koşullar altında transfer learning ile eğitilmesini, **Temperature Scaling** ile olasılık kalibrasyonunu, klinik metriklerle değerlendirilmesini ve karşılaştırılmasını içerir.

---

## 1. Klasör ve Dosya Yapısı

```text
src/
├── train.py                  # Tur 2 eğitim, Balanced Accuracy seçimi ve VAL kalibrasyonu
├── evaluate.py               # Bağımsız VAL değerlendirme/kalibrasyon ve tek seferlik final TEST değerlendirmesi
├── data/
│   └── dataset.py            # 320x320 veri yükleme ve train-only güçlendirilmiş veri artırma
└── models/
    ├── __init__.py
    ├── architectures.py      # ResNet50, DenseNet121 ve EfficientNet-B0 model kurucusu
    ├── metrics.py            # Accuracy, Balanced Accuracy, Sensitivity, Specificity, F1, AUC, ECE ve CM
    └── README.md             # Bu dokümantasyon

results/
├── comparison_report.csv
├── evaluation_val_report.csv
├── evaluation_test_report.csv
├── resnet50_results.json
├── resnet50_curves.png
├── densenet121_results.json
├── densenet121_curves.png
├── efficientnet_b0_results.json
└── efficientnet_b0_curves.png

checkpoints/                  # (GitHub'a yüklenmez - .gitignore kapsamındadır)
├── resnet50_best.pth
├── densenet121_best.pth
└── efficientnet_b0_best.pth
```

---

## 2. Tur 2 Eğitim ve Kalibrasyon Yapılandırması

Adil ve tekrarlanabilir bir karşılaştırma için üç mimari de Görev 02 tarafından hazırlanan ortak `splits/` ve `get_dataloaders` yapısı üzerinde **birebir aynı hiperparametrelerle** eğitilir:

* **Veri Bölümü:** `train` (4.484 görüntü), `val` (748 görüntü), `test` (624 görüntü)
* **Sınıflar:** `0 = NORMAL`, `1 = PNEUMONIA`
* **Görüntü Çözünürlüğü (Tur 2):** `320×320` (varsayılan `--img_size 320`, yapılandırılabilir)
* **Veri Artırma (Yalnızca `train`):**
  * `RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.85, 1.15))`
  * `ColorJitter(brightness=0.2, contrast=0.2)`
  * `RandomApply([GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25)`
  * `RandomErasing(p=0.2, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0)`
  * **KRİTİK:** Yatay veya dikey çevirme (`flip`) kesinlikle uygulanmaz (kalbin sol taraftaki anatomik yönelimi korunur). `val` ve `test` tamamen deterministiktir (`Resize(320, 320)` → 3 kanala çoğaltma → ImageNet normalizasyonu).
* **Ön Eğitim (Transfer Learning):** ImageNet ön eğitimli ağırlıklar (`weights=DEFAULT`), son sınıflandırma katmanı 2 sınıf için güncellenmiştir.
* **Kayıp Fonksiyonu (Loss):** Sınıf dengesizliğini ve yanlış tahminlerde aşırı güven (95–100%) sorununu azaltmak için `CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)` (`--label_smoothing` ile yapılandırılabilir).
* **Optimizasyon:** `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`)
* **Öğrenme Oranı Zamanlayıcı:** `ReduceLROnPlateau` (`mode="min"`, `factor=0.5`, `patience=2`)
* **Epoch / Batch Size / Seed:** `15` epoch, `batch_size = 32`, `seed = 42`
* **En İyi Model Seçim Kriteri:** Her model için `val` setinde en yüksek **Balanced Accuracy** (`(Sensitivity + Specificity) / 2`) değerini veren epoch ağırlıkları `checkpoints/<model>_best.pth` olarak kaydedilir (eşitlik durumunda daha yüksek `val_auc` tercih edilir).
* **Temperature Scaling Kalibrasyonu (`val` only):** Eğitim sonrası en iyi checkpoint yüklenir ve **yalnızca `val` logitleri** üzerinde NLL (cross-entropy) kaybını minimize eden skaler sıcaklık parametresi `T` öğrenilir. Hem ham (`T = 1.0`) hem kalibre edilmiş (`T`) `val` NLL ve ECE (Expected Calibration Error) değerleri raporlanır.
* **Karar Eşiği Optimizasyonu (`val` only):** Kalibre edilmiş `val` olasılıkları üzerinde klinik olarak makul `[0.35, 0.65]` aralığında (`61` adım, `0.005` hassasiyet) Balanced Accuracy'yi maksimize eden karar eşiği (`threshold`) belirlenir.
* **Test İzolasyonu:** `src/train.py` varsayılan olarak `test` setini değerlendirmez. Tüm deney, kalibrasyon ve eşik seçimleri `val` üzerinde kesinleştikten sonra `test` seti `src/evaluate.py --split test` ile **yalnızca bir kez** değerlendirilir.

---

## 3. Çalıştırma Komutları (Tur 2)

Ortamı aktif ettikten sonra proje kök dizininden aşağıdaki komutlarla eğitim, kalibrasyon ve değerlendirme çalıştırılabilir:

```bash
# 1. Tüm modelleri Tur 2 ayarlarıyla eğit (320x320, label smoothing, Balanced Acc seçimi, VAL kalibrasyonu)
python -m src.train --model all --epochs 15 --batch_size 32 --lr 1e-4 --img_size 320 --label_smoothing 0.05

# Tek bir modeli eğitmek için (resnet50 | densenet121 | efficientnet_b0)
python -m src.train --model densenet121 --epochs 15 --batch_size 32 --lr 1e-4 --img_size 320 --label_smoothing 0.05

# 2. Mevcut bir checkpoint'i YALNIZCA VAL üzerinde yeniden kalibre etmek / değerlendirmek için
python -m src.evaluate --model densenet121 --split val --calibrate

# 3. FİNAL ADIM (YALNIZCA BİR KEZ): Tüm VAL deneyleri, kalibrasyon ve eşik seçimi bittikten sonra TEST değerlendirmesi
python -m src.evaluate --model all --split test
```

> Not: `python -m src.evaluate --split test --calibrate` çağrısı veri sızıntısını önlemek için kod tarafından engellenmiştir; kalibrasyon ve eşik seçimi yalnızca `--split val` üzerinde çalıştırılabilir.

---

## 4. Tur 1 Baseline Sonuçları (224×224, Kalibrasyonsuz)

### A. Doğrulama Seti (`Validation` — 748 Görüntü, Hasta Bazlı Ayrılmış)

| Model | En İyi Epoch | Accuracy | Sensitivity | Specificity | F1-Score | AUC | Loss | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 7 | 0.9799 | 0.9766 | 0.9896 | 0.9864 | 0.9986 | 0.0562 | 2 / 13 |
| **DenseNet121** | 13 | **0.9866** | **0.9838** | **0.9948** | **0.9909** | **0.9993** | **0.0476** | **1 / 9** |
| **EfficientNet-B0** | 14 | 0.9759 | 0.9730 | 0.9845 | 0.9836 | 0.9986 | 0.0742 | 3 / 15 |

### B. Resmi Test Seti (`Test` — 624 Görüntü)

| Model | Accuracy | Sensitivity | Specificity | F1-Score | AUC | Loss | TP / TN / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 0.8686 | 0.9949 | 0.6581 | 0.9044 | 0.9537 | 0.6487 | 388 / 154 / 80 / 2 |
| **DenseNet121** | 0.8958 | **0.9974** | 0.7265 | 0.9229 | 0.9601 | 0.5321 | 389 / 170 / 64 / 1 |
| **EfficientNet-B0** | **0.9006** | 0.9897 | **0.7521** | **0.9257** | **0.9728** | **0.4238** | 386 / **176** / **58** / 4 |

> Eğitim/doğrulama kayıp ve metrik eğrileri `results/` klasöründe `*_curves.png` olarak kayıtlıdır.

---

## 5. Tur 2 Final Sonuçları (320×320, Label Smoothing 0.05, Kalibrasyon ve `[0.35, 0.65]` Eşik)

### A. Doğrulama Seti (`Validation` — 748 Görüntü, `results/evaluation_val_report.csv`)

| Model | En İyi Epoch | Balanced Acc | Accuracy | Sensitivity | Specificity | F1-Score | AUC | NLL | ECE | T | Eşik (`th`) | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 15 | **0.9849** | 0.9826 | 0.9802 | 0.9896 | 0.9882 | 0.9978 | 0.0733 | 0.0096 | 0.5844 | 0.4100 | 2 / 11 |
| **DenseNet121** | 13 | 0.9841 | **0.9840** | **0.9838** | 0.9845 | **0.9891** | 0.9933 | **0.0513** | **0.0079** | 0.4829 | 0.6500 | 3 / **9** |
| **EfficientNet-B0** | 15 | 0.9848 | 0.9799 | 0.9748 | **0.9948** | 0.9863 | **0.9989** | 0.0855 | 0.0113 | 0.6672 | 0.4200 | **1** / 14 |

### B. Kalibrasyon Bulguları (`Temperature Scaling`: NLL / ECE / T)

Temperature Scaling parametresi `T`, **yalnızca `val` logitleri** üzerinde NLL'yi minimize ederek öğrenilmiş ve aynı sabit `T` değeri tek seferlik `test` değerlendirmesinde kullanılmıştır (`results/*_results.json`):

| Model | Öğrenilen `T` (`val`) | VAL NLL (Ham → Kalibre) | VAL ECE (Ham → Kalibre) | TEST NLL (Ham → Kalibre) | TEST ECE (Ham → Kalibre) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 0.5844 | 0.1037 → **0.0733** | 0.0478 → **0.0096** | **0.2319** → 0.2656 | **0.0462** → 0.0599 |
| **DenseNet121** | 0.4829 | 0.1003 → **0.0513** | 0.0646 → **0.0079** | **0.2628** → 0.3576 | **0.0392** → 0.0775 |
| **EfficientNet-B0** | 0.6672 | 0.1051 → **0.0855** | 0.0439 → **0.0113** | **0.2422** → 0.2764 | **0.0177** → 0.0541 |

* **Neden tüm modellerde `T < 1` öğrenildi?** Eğitimde kullanılan `label_smoothing=0.05`, aşırı güveni (overconfidence) başarıyla engelleyerek `val` setinde hafifçe temkinli (underconfident) olasılıklar üretmiştir. `val` üzerinde NLL'yi minimize eden Temperature Scaling bu nedenle `T < 1` (`0.4829 – 0.6672`) ile olasılıkları keskinleştirmiş ve `val` ECE'sini `%4.4–6.5` bandından **`%0.79–1.13`** bandına düşürmüştür.
* **Dağılım kayması altında TEST kalibrasyonu:** `train` (%74.2 pnömoni) ile `test` (%62.5 pnömoni) arasındaki sınıf/dağılım farkı nedeniyle, `val` setinde öğrenilen `T < 1` keskinleştirmesi `test` setinde ham Tur 2 logitlerine (`T = 1.0`) kıyasla NLL ve ECE'yi bir miktar artırmıştır (örneğin `EfficientNet-B0` ham TEST ECE `0.0177` iken kalibre `0.0541`). Buna karşın, `label_smoothing=0.05` ve `320×320` eğitimi sayesinde Tur 2 TEST NLL değerleri (`0.2656 – 0.3576`) Tur 1 test kayıplarına (`0.4238 – 0.6487`) göre **dramatik ölçüde iyileşmiştir**.

### C. Final Resmi Test Seti (`Test` — 624 Görüntü, Tek Seferlik Değerlendirme, `results/evaluation_test_report.csv`)

Tüm modeller, `val` üzerinde sabitlenen `T` ve `[0.35, 0.65]` aralığındaki `threshold` değerleriyle değerlendirilmiştir:

| Model | Balanced Acc | Accuracy | Sensitivity | Specificity | F1-Score | AUC | NLL | ECE | T | Eşik (`th`) | TP / TN / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | 0.8671 | 0.8990 | 0.9949 | 0.7393 | 0.9249 | **0.9654** | **0.2656** | 0.0599 | 0.5844 | 0.4100 | 388 / 173 / 61 / 2 |
| **DenseNet121** | 0.8812 | **0.9103** | **0.9974** | 0.7650 | **0.9329** | 0.9572 | 0.3576 | 0.0775 | 0.4829 | 0.6500 | **389** / 179 / 55 / **1** |
| **EfficientNet-B0** | **0.8821** | **0.9103** | 0.9949 | **0.7692** | 0.9327 | 0.9444 | 0.2764 | **0.0541** | 0.6672 | 0.4200 | 388 / **180** / **54** / 2 |

> Referans notu (`results/*_results.json`): Varsayılan `th = 0.50` ile ham Tur 2 test sonuçları `ResNet50` için Acc `0.9054` / BalAcc `0.8756` / Spec `0.7564`, `DenseNet121` için Acc `0.9038` / BalAcc `0.8726` / Spec `0.7479`, `EfficientNet-B0` için Acc `0.9151` / BalAcc `0.8885` / Spec `0.7821` olarak gerçekleşmiştir. `val` üzerinde seçilen eşik `DenseNet121` test performansını belirgin biçimde artırırken (`th=0.65`), `ResNet50` ve `EfficientNet-B0` modellerinde `th < 0.50` seçimi test Specificity'sini hafifçe düşürmüştür.

### D. Tur 1 vs Tur 2 Karşılaştırma Tablosu (`Test` Seti — 624 Görüntü)

| Model | Tur | Accuracy | Balanced Acc | Sensitivity | Specificity | F1-Score | AUC | Loss / NLL | FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | Tur 1 | 0.8686 | 0.8265 | 0.9949 | 0.6581 | 0.9044 | 0.9537 | 0.6487 | 80 / 2 |
| **ResNet50** | **Tur 2** | **0.8990** (+3.04%) | **0.8671** (+4.06%) | 0.9949 (0.00%) | **0.7393** (+8.12%) | **0.9249** (+2.05%) | **0.9654** (+1.17%) | **0.2656** (-0.3831) | **61 / 2** (-19 FP) |
| **DenseNet121** | Tur 1 | 0.8958 | 0.8620 | 0.9974 | 0.7265 | 0.9229 | **0.9601** | 0.5321 | 64 / 1 |
| **DenseNet121** | **Tur 2** | **0.9103** (+1.45%) | **0.8812** (+1.92%) | **0.9974** (0.00%) | **0.7650** (+3.85%) | **0.9329** (+1.00%) | 0.9572 (-0.29%) | **0.3576** (-0.1745) | **55 / 1** (-9 FP) |
| **EfficientNet-B0** | Tur 1 | 0.9006 | 0.8709 | 0.9897 | 0.7521 | 0.9257 | **0.9728** | 0.4238 | 58 / 4 |
| **EfficientNet-B0** | **Tur 2** | **0.9103** (+0.97%) | **0.8821** (+1.12%) | **0.9949** (+0.52%) | **0.7692** (+1.71%) | **0.9327** (+0.70%) | 0.9444 (-2.84%) | **0.2764** (-0.1474) | **54 / 2** (-4 FP, -2 FN) |

---

## 6. Sonuç Analizi ve Klinik Değerlendirme Notları

1. **Tur 2 Kazanımları (Tüm Mimarilerde Genelleme ve Specificity Artışı):**
   `320×320` çözünürlük, anatomik yöne duyarlı güçlendirilmiş veri artırma, `label_smoothing=0.05` ve `val_balanced_accuracy` tabanlı checkpoint seçimi, üç mimarinin tamamında test **Accuracy**, **Balanced Accuracy**, **Specificity**, **F1-Score** ve **NLL** metriklerini kayda değer biçimde iyileştirmiştir. Özellikle yanlış pozitif (FP) sayıları `ResNet50`'de `80 → 61`, `DenseNet121`'de `64 → 55`, `EfficientNet-B0`'da `58 → 54` seviyesine düşürülmüştür.
2. **En Dengeli Final Test Performansı — `EfficientNet-B0` ve `DenseNet121`:**
   * **`EfficientNet-B0`** en yüksek **Balanced Accuracy (0.8821)**, en yüksek **Specificity (%76.92)**, en düşük **FP (54)** ve en düşük kalibre **TEST ECE (0.0541)** değerlerine ulaşmış; ayrıca Tur 1'e kıyasla FN sayısını yarıya indirmiştir (`4 → 2`, Sensitivity `%99.49`).
   * **`DenseNet121`** aynı **%91.03 Accuracy** ile en yüksek **F1-Score (0.9329)** ve **%99.74 Sensitivity** değerini koruyarak 390 pnömoni vakasının **389'unu doğru tespit etmiş**, yalnızca **1 vakayı** kaçırmıştır (`TP = 389`, `TN = 179`, `FP = 55`, `FN = 1`). Klinik tarama (yüksek duyarlılık / minimum FN) önceliğinde `DenseNet121`, hafif mimari ve düşük kalibrasyon hatası önceliğinde ise `EfficientNet-B0` öne çıkmaktadır.
   * **`ResNet50`** Tur 2'de en büyük sıçramayı yaparak Specificity'sini **+8.12 puan** (`%65.81 → %73.93`), Test Accuracy'sini **+3.04 puan** (`%86.86 → %89.90`) artırmış ve en yüksek final **TEST AUC (0.9654)** ile en düşük kalibre **TEST NLL (0.2656)** değerlerini elde etmiştir.
3. **Kalibrasyon ve Eşik Kuralı:**
   Temperature Scaling ve `[0.35, 0.65]` aralığındaki karar eşiği optimizasyonu **yalnızca `val` seti üzerinde** yapılmış, `test` setine yalnızca tek seferlik final değerlendirmede uygulanmıştır. `label_smoothing=0.05` sayesinde ham olasılıklar zaten iyi düzenlileştirildiği için, dağıtım (production) arayüzünde kalibre edilmiş olasılıklarla birlikte ham/kalibre güven davranışının izlenmesi önerilir.
4. **Veri Sızıntısı Notu (Görev 02 Bulgusu):**
   `train` ve `val` setleri hasta bazlı ayrıldığı için aralarında **0 ortak hasta** bulunmaktadır. Ancak resmi referans olarak korunan orijinal `test` seti ile `train/val` arasında yaklaşık **170 ortak hasta ID'si** mevcuttur. Raporlama ve klinik yorumlamalarda bu durum göz önünde bulundurulmalıdır.

---

## 7. Görev 04 (Grad-CAM & Web Arayüzü) İçin Entegrasyon Rehberi

Eğitilmiş model ağırlıkları (`.pth`) proje kuralları gereği GitHub deposuna yüklenmemiştir; ekip içi paylaşım bağlantısı üzerinden indirilip proje kökündeki `checkpoints/` klasörüne yerleştirilmelidir.

Tur 2 checkpoint dosyaları (`checkpoints/<model>_best.pth`), model ağırlıklarına ek olarak **kalibre edilmiş sıcaklık (`temperature`)**, **`val`-seçili karar eşiği (`threshold`)** ve **görüntü boyutu (`img_size`)** bilgilerini de içerir.

### Modeli Yükleme ve Kalibre Edilmiş Tahmin Alma

```python
import torch
from PIL import Image
from src.data.dataset import get_transforms
from src.models.architectures import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "densenet121"  # veya "efficientnet_b0" / "resnet50"

ckpt = torch.load(f"checkpoints/{model_name}_best.pth", map_location=device, weights_only=False)
img_size = int(ckpt.get("img_size", 320))
temperature = float(ckpt.get("temperature", 1.0))
threshold = float(ckpt.get("threshold", 0.5))

model = build_model(model_name, num_classes=2, pretrained=False)
model.load_state_dict(ckpt["state_dict"])
model.to(device)
model.eval()

# Deterministik ön işleme (320x320, gri tonlama -> 3 kanal, ImageNet normalizasyonu)
transform = get_transforms(img_size=img_size, train=False)
image = Image.open("ornek_rontgen.jpeg").convert("L")
input_tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    logits = model(input_tensor)
    calibrated_probs = torch.softmax(logits / temperature, dim=1)
    pneumonia_prob = calibrated_probs[0, 1].item()
    pred_class = "PNEUMONIA" if pneumonia_prob >= threshold else "NORMAL"
    confidence = pneumonia_prob if pred_class == "PNEUMONIA" else (1.0 - pneumonia_prob)
```

> Alternatif olarak `temperature` ve `val_selected_threshold` değerleri `results/<model>_results.json` dosyasındaki `calibration.temperature` ve `val_selected_threshold` alanlarından da okunabilir.

### Grad-CAM İçin Hedef Katmanlar (`target_layers`)

| Model | Önerilen Grad-CAM Hedef Katmanı |
| :--- | :--- |
| **EfficientNet-B0** | `[model.features[-1]]` |
| **DenseNet121** | `[model.features[-1]]` |
| **ResNet50** | `[model.layer4[-1]]` |

> Not: Grad-CAM ısı haritası ham logitler üzerinden (`model(input_tensor)`) hesaplanır; ekranda kullanıcıya gösterilen güven skoru ise `torch.softmax(logits / temperature, dim=1)` ile kalibre edilmiş olasılık olmalıdır.

---

## 8. Çalışma Kurallarına Uyum

* `splits/` klasöründe herhangi bir değişiklik yapılmamıştır.
* Veri seti, `checkpoints/` klasörü ve `*.pth` ağırlık dosyaları `.gitignore` ile hariç tutulmuştur.
* Eğitim, en iyi epoch seçimi, Temperature Scaling ve eşik optimizasyonu yalnızca `train`/`val` üzerinde yürütülür; `test` seti izole tutulur.
* Geliştirme ayrı bir `feature/model-training` dalında yapılmış ve Pull Request ile birleştirilmeye hazır hale getirilmiştir.
