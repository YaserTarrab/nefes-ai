# Nefes.AI — Görev 03: Model Geliştirme ve Değerlendirme

Bu modül, **Nefes.AI** projesi kapsamında göğüs röntgeni (Chest X-Ray) görüntülerinden pnömoni tespiti yapmak üzere üç farklı derin öğrenme mimarisinin (**ResNet50**, **DenseNet121** ve **EfficientNet-B0**) aynı koşullar altında transfer learning ile eğitilmesini, klinik metriklerle değerlendirilmesini ve karşılaştırılmasını içerir.

---

## 1. Klasör ve Dosya Yapısı

```text
src/models/
├── __init__.py
├── architectures.py   # ResNet50, DenseNet121 ve EfficientNet-B0 model kurucusu
├── metrics.py         # Accuracy, Sensitivity, Specificity, F1, AUC ve Confusion Matrix hesaplama
├── train.py           # Eğitim, doğrulama, test, grafik çizimi ve karşılaştırma raporu
└── README.md          # Bu dokümantasyon

results/
├── comparison_report.csv
├── resnet50_results.json
├── resnet50_curves.png
├── densenet121_results.json
├── densenet121_curves.png
├── efficientnet_b0_results.json
└── efficientnet_b0_curves.png

checkpoints/           # (GitHub'a yüklenmez - .gitignore kapsamındadır)
├── resnet50_best.pth
├── densenet121_best.pth
└── efficientnet_b0_best.pth
```

---

## 2. Eğitim Yapılandırması (Tüm Modeller İçin Ortak)

Adil ve tekrarlanabilir bir karşılaştırma için üç mimari de Görev 02 tarafından hazırlanan ortak `splits/` ve `get_dataloaders` yapısı üzerinde **birebir aynı hiperparametrelerle** eğitilmiştir:

* **Veri Bölümü:** `train` (4.484 görüntü), `val` (748 görüntü), `test` (624 görüntü)
* **Sınıflar:** `0 = NORMAL`, `1 = PNEUMONIA`
* **Ön Eğitim (Transfer Learning):** ImageNet ön eğitimli ağırlıklar (`weights=DEFAULT`), son sınıflandırma katmanı 2 sınıf için güncellenmiştir.
* **Kayıp Fonksiyonu (Loss):** Sınıf dengesizliğini telafi etmek için `CrossEntropyLoss(weight=class_weights)`
* **Optimizasyon:** `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`)
* **Öğrenme Oranı Zamanlayıcı:** `ReduceLROnPlateau` (`mode="min"`, `factor=0.5`, `patience=2`)
* **Epoch / Batch Size / Seed:** `15` epoch, `batch_size = 32`, `seed = 42`
* **En İyi Model Seçimi:** Her model için en yüksek **Validation AUC** değerini veren epoch ağırlıkları `checkpoints/<model>_best.pth` olarak kaydedilmiştir.

---

## 3. Çalıştırma Komutları

Ortamı aktif ettikten sonra proje kök dizininden aşağıdaki komutlarla eğitim başlatılabilir:

```bash
# Tüm modelleri sırayla eğit ve karşılaştırma raporu oluştur
python -m src.models.train --model all --epochs 15 --batch_size 32 --lr 1e-4

# Tek bir modeli eğitmek için (resnet50 | densenet121 | efficientnet_b0)
python -m src.models.train --model densenet121 --epochs 15 --batch_size 32 --lr 1e-4
```

---

## 4. Model Karşılaştırma Sonuçları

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
| **DenseNet121** | 0.8958 | **0.9974** | 0.7265 | 0.9229 | 0.9601 | 0.5321 | 389 / 170 / 64 / **1** |
| **EfficientNet-B0** | **0.9006** | 0.9897 | **0.7521** | **0.9257** | **0.9728** | **0.4238** | 386 / **176** / **58** / 4 |

> Eğitim/doğrulama kayıp ve AUC eğrileri `results/` klasöründe `*_curves.png` olarak kayıtlıdır.

---

## 5. Sonuç Analizi ve Klinik Değerlendirme Notları

1. **En İyi Genel Test Performansı — `EfficientNet-B0`:**
   Daha hafif mimariye sahip olmasına rağmen resmi test setinde en yüksek **Accuracy (%90.06)**, **F1-Score (0.9257)**, **AUC (0.9728)**, **Specificity (%75.21)** ve en düşük **Test Loss (0.4238)** değerlerine ulaşarak en iyi genelleme performansını göstermiştir.
2. **En Yüksek Duyarlılık ve Doğrulama Başarısı — `DenseNet121`:**
   Doğrulama setinde tüm metriklerde lider olmuştur (**AUC: 0.9993**, **Accuracy: %98.66**, yalnızca 1 FP). Test setinde ise **%99.74 Sensitivity** ile 390 pnömoni vakasının **389'unu doğru tespit etmiş**, yalnızca 1 vakayı kaçırmıştır (`FN = 1`). Klinik tarama senaryolarında hasta kaçırmamak (düşük FN) kritik olduğundan `DenseNet121` güçlü bir klinik alternatif sunmaktadır.
3. **Test Setinde Specificity Düşüşü:**
   Tüm modeller doğrulama setinde `%98+` Specificity elde ederken, resmi test setinde bu değer `%65.8 – %75.2` aralığına düşmüştür. Bunun temel nedenleri, `train` (%74.2 pnömoni) ile `test` (%62.5 pnömoni) arasındaki dağılım farkı ve varsayılan `0.5` karar eşiğinin kullanılmasıdır. İlerleyen aşamalarda karar eşiği optimizasyonu (Threshold Tuning) ile Specificity artırılabilir.
4. **Veri Sızıntısı Notu (Görev 02 Bulgusu):**
   `train` ve `val` setleri hasta bazlı ayrıldığı için aralarında **0 ortak hasta** bulunmaktadır. Ancak resmi referans olarak korunan orijinal `test` seti ile `train/val` arasında yaklaşık **170 ortak hasta ID'si** mevcuttur. Raporlama ve klinik yorumlamalarda bu durum göz önünde bulundurulmalıdır.

---

## 6. Görev 04 (Grad-CAM & Web Arayüzü) İçin Entegrasyon Rehberi

Eğitilmiş model ağırlıkları (`.pth`) proje kuralları gereği GitHub deposuna yüklenmemiştir; ekip içi paylaşım bağlantısı (Google Drive) üzerinden indirilip proje kökündeki `checkpoints/` klasörüne yerleştirilmelidir.

### Modeli Yükleme ve Tahmin Alma

```python
import torch
from src.models.architectures import build_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "efficientnet_b0"  # veya "densenet121" / "resnet50"

model = build_model(model_name, num_classes=2, pretrained=False)
ckpt = torch.load(f"checkpoints/{model_name}_best.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["state_dict"])
model.to(device)
model.eval()

# Örnek tahmin (input_tensor: [1, 3, 224, 224], ImageNet normalize edilmiş)
with torch.no_grad():
    logits = model(input_tensor.to(device))
    probs = torch.softmax(logits, dim=1)
    pneumonia_prob = probs[0, 1].item()
    pred_class = "PNEUMONIA" if pneumonia_prob >= 0.5 else "NORMAL"
```

### Grad-CAM İçin Hedef Katmanlar (`target_layers`)

| Model | Önerilen Grad-CAM Hedef Katmanı |
| :--- | :--- |
| **EfficientNet-B0** | `[model.features[-1]]` |
| **DenseNet121** | `[model.features[-1]]` |
| **ResNet50** | `[model.layer4[-1]]` |

---

## 7. Çalışma Kurallarına Uyum

* `splits/` klasöründe herhangi bir değişiklik yapılmamıştır.
* Veri seti ve `.pth` ağırlık dosyaları `.gitignore` ile hariç tutulmuştur.
* Geliştirme ayrı bir `feature/model-training` dalında yapılmış ve Pull Request ile birleştirilmeye hazır hale getirilmiştir.
