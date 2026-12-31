"""Yüklenen görüntünün göğüs röntgenine benzeyip benzemediğini denetler.

Eğitim röntgenlerinin ortak yapısı (PCA) çıkarılır; bu yapıyla iyi açıklanamayan
görüntü reddedilir. Tahmin modellerinden bağımsızdır, model değişince yenilenmez.

Referansı yeniden üretmek için (yalnızca train ve val kullanılır):
    python -m app.xray_check --data <chest_xray klasörü>
"""

import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "app" / "xray_reference.npz"
KEEP = 0.995          # Doğrulama röntgenlerinin kabul edilmesi istenen oranı
MIN_CONTRAST = 8      # Düz, boş görüntüler
COLOR_LIMIT = 12      # Kanallar arası ortalama fark; üstü renkli fotoğraf sayılır
COMPONENTS = {"shape": 40, "edges": 60}


def shape_features(gray: Image.Image) -> np.ndarray:
    """Genel açık-koyu dağılımı."""
    x = np.asarray(gray.resize((32, 32), Image.BOX), dtype=np.float32).ravel()
    return (x - x.mean()) / x.std()


def edge_features(gray: Image.Image) -> np.ndarray:
    """8x8 hücrede kenar yönleri ve doku miktarı (kaburga, omurga, kalp sınırı)."""
    x = np.asarray(gray.resize((128, 128), Image.BOX), dtype=np.float32)
    x = (x - x.mean()) / x.std()
    gy, gx = np.gradient(x)
    size, angle = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.minimum((angle / np.pi * 8).astype(int), 7)
    cells = np.stack([(size * (bins == b)).reshape(8, 16, 8, 16).sum(axis=(1, 3)) for b in range(8)], axis=-1)
    total = cells.sum(axis=-1, keepdims=True)
    return np.concatenate([np.sqrt(cells / (total + 1)).ravel(), np.log(total + .5).ravel()]).astype(np.float32)


FEATURES = {"shape": shape_features, "edges": edge_features}


def is_colored(image: Image.Image) -> bool:
    rgb = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.int16)
    return float((rgb.max(axis=2) - rgb.min(axis=2)).mean()) > COLOR_LIMIT


def fit(x: np.ndarray, k: int) -> dict:
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-3
    _, s, axes = np.linalg.svd((x - mean) / std, full_matrices=False)
    return {"mean": mean, "std": std, "axes": axes[:k], "var": s[:k] ** 2 / len(x)}


def distances(x: np.ndarray, ref: dict) -> np.ndarray:
    """Her görüntü için: yapının dışında kalan pay, yapı içindeki uzaklık."""
    d = (np.atleast_2d(x) - ref["mean"]) / ref["std"]
    c = d @ ref["axes"].T
    outside = np.sqrt(((d - c @ ref["axes"]) ** 2).mean(axis=1))
    inside = np.sqrt((c ** 2 / ref["var"]).mean(axis=1))
    return np.stack([outside, inside], axis=1)


class XrayCheck:
    def __init__(self, path: Path = REFERENCE):
        with np.load(path) as f:
            self.limits = f["limits"]
            self.refs = {n: {k: f[f"{n}_{k}"] for k in ("mean", "std", "axes", "var")} for n in FEATURES}

    def scores(self, image: Image.Image) -> np.ndarray:
        """Sınıra oranlanmış uzaklıklar; 1'in üstü reddedilir."""
        gray = image.convert("L")
        if np.asarray(gray.resize((32, 32), Image.BOX)).std() < MIN_CONTRAST:
            return np.full(len(self.limits), np.inf)
        return np.concatenate([distances(f(gray), self.refs[n])[0] for n, f in FEATURES.items()]) / self.limits

    def __call__(self, image: Image.Image) -> bool:
        return not is_colored(image) and bool((self.scores(image) <= 1).all())


def build(data: Path, n_train: int = 2000) -> None:
    def load(split, limit=None):
        with open(ROOT / "splits" / f"{split}.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        random.Random(0).shuffle(rows)

        def read(row):
            image = Image.open(data / row["path"])
            image.draft("L", (512, 512))
            gray = image.convert("L")
            return [f(gray) for f in FEATURES.values()]

        with ThreadPoolExecutor(8) as pool:
            return [np.stack(v) for v in zip(*pool.map(read, rows[:limit]))]

    train, val = load("train", n_train), load("val")
    refs = {n: fit(x, COMPONENTS[n]) for n, x in zip(FEATURES, train)}
    scores = np.concatenate([distances(x, refs[n]) for n, x in zip(FEATURES, val)], axis=1)
    limits = np.quantile(scores, 1 - (1 - KEEP) / scores.shape[1], axis=0)
    arrays = {f"{n}_{k}": v for n, ref in refs.items() for k, v in ref.items()}
    np.savez_compressed(REFERENCE, **{k: v.astype(np.float32) for k, v in {**arrays, "limits": limits}.items()})
    ok = (scores <= limits).all(axis=1).mean()
    print(f"{len(train[0])} train, {len(val[0])} val, kabul: {ok:.2%}, sınırlar: {limits.round(3)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    build(parser.parse_args().data)
