"""Veri setindeki tüm görüntüleri bir tabloda (DataFrame) toplar."""

import re
from pathlib import Path

import pandas as pd

LABELS = {"NORMAL": 0, "PNEUMONIA": 1}


def patient_id(filename: str) -> str:
    """Dosya adından hasta kimliğini çıkarır.

    PNEUMONIA: person123_bacteria_456.jpeg -> P123
    NORMAL:    IM-0115-0001.jpeg -> N0115, NORMAL2-IM-0372-0001.jpeg -> N2_0372
    """
    m = re.match(r"person(\d+)_", filename)
    if m:
        return f"P{m.group(1)}"
    m = re.match(r"(NORMAL2-)?IM-(\d+)-", filename)
    if m:
        return f"N2_{m.group(2)}" if m.group(1) else f"N{m.group(2)}"
    return f"U_{Path(filename).stem}"


def build_catalog(root: Path) -> pd.DataFrame:
    """`root` altındaki train/val/test görüntülerini listeler.

    Sütunlar: path (root'a göre göreli), split, class_name, label, patient_id, kind
    """
    rows = []
    for split in ("train", "val", "test"):
        for class_name, label in LABELS.items():
            folder = root / split / class_name
            for f in sorted(folder.glob("*.jpeg")):
                name = f.name
                kind = "bacteria" if "bacteria" in name else "virus" if "virus" in name else "normal"
                rows.append({
                    "path": f.relative_to(root).as_posix(),
                    "split": split,
                    "class_name": class_name,
                    "label": label,
                    "patient_id": patient_id(name),
                    "kind": kind,
                })
    return pd.DataFrame(rows)
