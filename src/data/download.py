

from pathlib import Path

import kagglehub

DATASET = "paultimothymooney/chest-xray-pneumonia"


def get_data_root() -> Path:
    """`train/`, `val/` ve `test/` klasörlerini içeren `chest_xray` yolunu döndürür."""
    base = Path(kagglehub.dataset_download(DATASET))
    root = base / "chest_xray"
    # Arşivde iç içe ikinci bir chest_xray klasörü olabilir
    if not (root / "train").exists() and (root / "chest_xray" / "train").exists():
        root = root / "chest_xray"
    if not (root / "train").exists():
        raise FileNotFoundError(f"'train' klasörü bulunamadı: {root}")
    return root


if __name__ == "__main__":
    print("Veri kök klasörü:", get_data_root())
