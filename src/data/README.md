# src/data

Veri setinin indirilmesi, hasta bazlı ayrımı ve PyTorch ile yüklenmesi.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `download.py` | `get_data_root()` — veri setini `kagglehub` ile indirir, `chest_xray` klasörünün yolunu döndürür |
| `catalog.py` | `build_catalog(root)` — tüm görüntüleri yol, etiket, hasta kimliği ve türle birlikte bir DataFrame'de toplar |
| `split.py` | Hasta bazlı train/val ayrımını üretir ve `splits/` altına yazar |
| `dataset.py` | `PneumoniaDataset`, dönüşümler, sınıf ağırlıkları ve `get_dataloaders()` |

## Kullanım

```python
from src.data.dataset import get_dataloaders

train_loader, val_loader, test_loader, class_weights = get_dataloaders(
    splits_dir="splits", img_size=320, batch_size=32, num_workers=0
)
```

| Çıktı | Açıklama |
|---|---|
| `images` | `float32`, `[B, 3, 320, 320]`, ImageNet normalizasyonlu |
| `labels` | `int64`, `[B]` — `0` NORMAL, `1` PNEUMONIA |
| `class_weights` | `[2]` — `CrossEntropyLoss(weight=...)` için |

`num_workers`: Windows'ta `0`, Kaggle/Colab'da `2`.

## Ön işleme

| Adım | Train | Val / Test |
|---|---|---|
| Gri tonlama | ✓ | ✓ |
| 320×320 boyutlandırma | ✓ | ✓ |
| Döndürme ±15°, kaydırma %8, ölçek 0.85–1.15 | ✓ | |
| Parlaklık / kontrast ±%20 | ✓ | |
| Hafif Gaussian Blur (`p=0.25`, `kernel=3`) | ✓ | |
| 3 kanala çoğaltma + ImageNet normalizasyonu | ✓ | ✓ |
| Hafif Random Erasing (`p=0.2`, alan %2–8) | ✓ | |

Yatay veya dikey çevirme kullanılmaz; göğüs röntgeninde kalbin anatomik yönelimini bozar.

## Komutlar

```powershell
python -m src.data.download   # veri setini indirir (~2,3 GB, önbelleğe)
python -m src.data.dataset    # DataLoader'ları kontrol eder
python -m src.data.split      # splits/ dosyalarını yeniden üretir
```

`split.py` yalnızca ayrım bilinçli olarak değiştirilecekse çalıştırılır; tüm modeller aynı ayrımla değerlendirilir.
