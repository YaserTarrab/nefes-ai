# splits

Modellerin eğitim ve değerlendirmesinde kullanılan sabit veri ayrımı. Dosyalar `src/data/split.py` ile üretilmiştir ve elle değiştirilmez.

## Biçim

| Sütun | Açıklama |
|---|---|
| `path` | Görüntünün `chest_xray/` klasörüne göre yolu |
| `label` | `0` NORMAL, `1` PNEUMONIA |
| `patient_id` | Dosya adından çıkarılan hasta kimliği |

## Dağılım

| Dosya | Görüntü | NORMAL | PNEUMONIA | Hasta |
|---|---|---|---|---|
| `train.csv` | 4484 | 1156 | 3328 | 2452 |
| `val.csv` | 748 | 193 | 555 | 409 |
| `test.csv` | 624 | 234 | 390 | 427 |

## Yöntem

- Orijinal `train` ve `val` (16 görüntü) birleştirildi, `StratifiedGroupKFold` ile yeniden bölündü (`SEED = 42`, yaklaşık %14 doğrulama).
- Gruplama hasta kimliğine göre yapıldı; aynı hastanın görüntüleri hem `train` hem `val` içinde yer almaz.
- Sınıf oranı `train` ve `val` arasında korunur (%74,2 pnömoni).
- `test.csv` orijinal test klasörüdür. Yaklaşık 170 hasta kimliği `train`/`val` ile ortaktır; test sonuçları yorumlanırken dikkate alınmalıdır.
