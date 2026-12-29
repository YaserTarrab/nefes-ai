# app

Streamlit web arayüzü: göğüs röntgeni yüklenir, model tahmini ve Grad-CAM ısı haritası gösterilir.

## Çalıştırma

```powershell
python -m pip install -r requirements.txt
streamlit run app/app.py
```

Model dosyaları `checkpoints/` klasöründe olmalıdır (`<model>_best.pth`, Görev 03). Varsayılan model `efficientnet_b0_best.pth`; kenar çubuğundan değiştirilebilir.

## Ekran

| Alan | İçerik |
|---|---|
| Röntgen | Yüklenen görüntü |
| Grad-CAM | Modelin kararında etkili bölgeler (kırmızı = yüksek etki) |
| Sonuç | Tahmin edilen sınıf ve pnömoni olasılığı |

## Komut satırından Grad-CAM (`src/gradcam.py`)

```powershell
# Tek görüntü
python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --image ornek.jpeg

# Klinik inceleme seti: test bölümünden sınıf başına dengeli 24 görüntü
python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --split test --n 24 --out results/gradcam/round2

# Yanlış sınıflandırılan test görüntüleri (FP / FN)
python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --split test --mode errors --n 24 --out results/gradcam/round2
```

Çıktılar `results/gradcam/round2/balanced/` ve `results/gradcam/round2/errors/` altına yazılır: her görüntü için yan yana röntgen + ısı haritası ve `gradcam_review.csv` (gerçek sınıf, tahmin, olasılık, boş `clinical_note` sütunu). Bu set Görev 01'in klinik değerlendirmesi içindir.

| Model | Hedef katman |
|---|---|
| ResNet50 | `layer4[-1]` |
| DenseNet121 | `features[-1]` |
| EfficientNet-B0 | `features[-1]` |

Kenar çubuğu: model seçimi, ısı haritasının hangi sınıf için çizileceği, ısı haritası opaklığı.

Görüntü boyutu, sıcaklık ve karar eşiği checkpoint dosyasından okunur.

Isı haritası modelin nereye baktığını gösterir; kararın tıbben doğru olduğunu kanıtlamaz.
