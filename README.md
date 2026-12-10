# Nefes AI

Göğüs röntgeninden pnömoni tespiti ve açıklanabilir yapay zekâ.
Teknofest Sağlıkta Yapay Zekâ hazırlık projesi.

## Proje

Göğüs röntgeni görüntülerini **Normal** ve **Pnömoni** olarak sınıflandıran, modelin kararını Grad-CAM ısı haritasıyla gösteren ve sonuçları bir web arayüzünde sunan bir sistem.

- **Veri seti:** Chest X-Ray Pneumonia — Kermany ve ark., *Cell*, 2018
- **Modeller:** ResNet50 · DenseNet121 · EfficientNet-B0
- **Altyapı:** Python · PyTorch · scikit-learn · OpenCV · Grad-CAM · Streamlit / FastAPI

## Ekip

| # | Görev | Sorumlu |
|---|---|---|
| 01 | Klinik analiz ve veri doğrulama | — |
| 02 | Veri mühendisliği | Yaser Tarrab |
| 03 | Model geliştirme ve değerlendirme | — |
| 04 | Açıklanabilirlik ve entegrasyon | Yaser Tarrab |

## Klasör yapısı

```
nefes-ai/
├── data/          # Veri seti (yerelde tutulur, depoya yüklenmez)
├── notebooks/     # Analiz ve deney notebook'ları
├── splits/        # Sabit train / val / test ayrımı (CSV)
├── src/
│   ├── data/      # İndirme, ayrım, Dataset ve DataLoader
│   ├── models/    # Model tanımları
│   ├── train.py
│   ├── evaluate.py
│   └── gradcam.py     # Grad-CAM ısı haritası
├── app/           # Streamlit arayüzü
└── docs/          # Dokümantasyon ve tıbbi arka plan
```

## Kurulum

```bash
git clone https://github.com/<kullanici>/nefes-ai.git
cd nefes-ai
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.download   # Veri setini indirir (~2,3 GB, ilk seferde)
```

## Modüller

| Klasör | İçerik |
|---|---|
| [`src/data`](src/data/README.md) | Veri indirme, ayrım, Dataset ve DataLoader |
| [`splits`](splits/README.md) | Sabit train / val / test ayrımı |
| [`notebooks`](notebooks/README.md) | Veri analizi ve deneyler |
| [`app`](app/README.md) | Streamlit arayüzü ve Grad-CAM |

## Çalışma kuralları

1. Her görev için bir **Issue** açılır ve sahibine atanır.
2. Herkes kendi branch'inde çalışır (`feature/<görev-adı>`); `main` dalına doğrudan push yapılmaz.
3. Değişiklikler **Pull Request** ile, bir ekip arkadaşının incelemesinden sonra birleştirilir.
4. Veri seti ve model ağırlıkları depoya yüklenmez; `splits/` dosyaları değiştirilmez.
5. Yeni bir kütüphane eklendiğinde `requirements.txt` güncellenir.

## Sonuçlar

_Model sonuçları burada paylaşılacak._
