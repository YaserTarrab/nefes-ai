# app

Web arayüzü: göğüs röntgeni yüklenir, üç modelin tahmini ve Grad-CAM ısı haritaları gösterilir.

## Çalıştırma

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.server:app
```

Tarayıcıda http://127.0.0.1:8000 adresi açılır. Model dosyaları `checkpoints/` klasöründe olmalıdır (`<model>_best.pth`, Görev 03); eksik model listede gösterilmez.

| Dosya | İçerik |
|---|---|
| `server.py` | FastAPI sunucusu: tahmin ve Grad-CAM |
| `xray_check.py` | Görüntü göğüs röntgeni mi denetimi; değilse okunmaz |
| `xray_reference.npz` | Denetimin eğitim röntgenlerinden çıkarılan referansı |
| `config.json` | Model dosyaları, varsayılan model ve test sonuçları |
| `static/` | Arayüz (HTML, CSS, JavaScript) |
| `static/ornekler/` | Deneme için dört röntgen (Kermany ve ark., 2018, CC BY 4.0) |

Model değişince `config.json` içindeki dosya adı ve test sayıları (`test_fp`, `test_normal`) güncellenir. Görüntüler sunucuda saklanmaz.

Röntgen denetimi 624 test röntgeninin 618'ini kabul etti; denenen 551 ilgisiz görüntünün (logo, yüz, fotoğraf, metin, gürültü) hiçbirini kabul etmedi. Yanlış reddedilen röntgen "Yine de oku" ile okunabilir.

## Streamlit sürümü (`app.py`)

```powershell
streamlit run app/app.py
```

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
