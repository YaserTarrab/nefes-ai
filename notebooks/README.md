# notebooks

Analiz ve deney notebook'ları. Dosyalar sıra numarasıyla adlandırılır; yeniden kullanılacak kod `src/` altına taşınır.

| Notebook | İçerik |
|---|---|
| `01_eda.ipynb` | Sınıf dağılımı, görüntü boyutları ve renk kanalları, hasta başına görüntü sayısı, örnek görüntüler |

## Temel bulgular (`01_eda`)

| Bulgu | Değer |
|---|---|
| Train sınıf dağılımı | %74,3 PNEUMONIA (3875 / 1341) |
| Orijinal `val` | 16 görüntü |
| Renk kanalı | 5573 gri tonlamalı, 283 RGB |
| Görüntü boyutu | 384–2916 px genişlik, 127–2713 px yükseklik |
| Hasta başına görüntü (PNEUMONIA) | Ortalama 2,55, en fazla 31 |

Notebook'lar projenin `.venv` çekirdeğiyle çalıştırılır.
