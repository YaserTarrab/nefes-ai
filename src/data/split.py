"""Hasta bazlı eğitim / doğrulama ayrımı yapar ve splits/ klasörüne yazar.

Orijinal `val` klasöründe yalnızca 16 görüntü olduğu için train + val
birleştirilir ve hasta bazlı, sınıf oranını koruyan yeni bir ayrım yapılır.
Orijinal `test` klasörü olduğu gibi korunur.

Kullanım:  python -m src.data.split
"""

from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from src.data.catalog import build_catalog
from src.data.download import get_data_root

SEED = 42
VAL_FOLDS = 7          # 1/7 ≈ %14 doğrulama
OUT_DIR = Path("splits")
COLUMNS = ["path", "label", "patient_id"]


def main() -> None:
    df = build_catalog(get_data_root())
    pool = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    test = df[df["split"] == "test"]

    sgkf = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(pool, pool["label"], groups=pool["patient_id"]))
    train, val = pool.iloc[train_idx], pool.iloc[val_idx]

    # Kontrol: aynı hasta iki tarafta olmamalı
    overlap = set(train["patient_id"]) & set(val["patient_id"])
    assert not overlap, f"Hasta sızıntısı: {len(overlap)} hasta"

    OUT_DIR.mkdir(exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[COLUMNS].to_csv(OUT_DIR / f"{name}.csv", index=False)
        n = len(part)
        p = int(part["label"].sum())
        print(f"{name:5s}: {n:5d} görüntü | NORMAL {n - p:4d} | PNEUMONIA {p:4d} "
              f"| oran %{100 * p / n:.1f} | hasta {part['patient_id'].nunique()}")


if __name__ == "__main__":
    main()
