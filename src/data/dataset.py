"""PyTorch Dataset ve DataLoader'lar.

Ekibin ortak kullanacağı giriş noktası `get_dataloaders()` fonksiyonudur:

    from src.data.dataset import get_dataloaders
    train_loader, val_loader, test_loader, class_weights = get_dataloaders()

Her batch `(images, labels)` döndürür:
    images: float tensör [B, 3, img_size, img_size] (varsayılan 320x320), ImageNet normalizasyonlu
    labels: long tensör [B], 0 = NORMAL, 1 = PNEUMONIA
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.download import get_data_root

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PneumoniaDataset(Dataset):
    """`splits/*.csv` dosyasındaki görüntüleri okur."""

    def __init__(self, csv_path: str | Path, root: Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.root = Path(root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        # Veri setinde hem L hem RGB görüntüler var: hepsi gri tonlamaya çevrilir
        image = Image.open(self.root / row["path"]).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])

    @property
    def labels(self) -> pd.Series:
        return self.df["label"]


def get_transforms(img_size: int = 320, train: bool = False):
    """Eğitim için güçlendirilmiş veri artırma; doğrulama/test için yalnızca deterministik ön işleme.

    KRİTİK: Yatay veya dikey çevirme (flip) kesinlikle kullanılmaz;
    göğüs röntgeninde kalbin sol taraftaki anatomik yönelimi korunmalıdır.
    """
    common_end = [
        transforms.Grayscale(num_output_channels=3),   # ImageNet modelleri 3 kanal bekler
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.85, 1.15)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                p=0.25,
            ),
            *common_end,
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0),
        ])
    return transforms.Compose([transforms.Resize((img_size, img_size)), *common_end])


def compute_class_weights(labels: pd.Series) -> torch.Tensor:
    """Sınıf dengesizliği için ağırlıklar: n_toplam / (n_sınıf * n_c)."""
    counts = labels.value_counts().sort_index()
    weights = len(labels) / (len(counts) * counts.values)
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    splits_dir: str | Path = "splits",
    img_size: int = 320,
    batch_size: int = 32,
    num_workers: int = 0,
):
    """Train / val / test DataLoader'larını ve sınıf ağırlıklarını döndürür.

    Windows'ta sorun çıkmaması için varsayılan num_workers=0'dır;
    Kaggle/Colab'da 2–4 kullanılabilir.
    """
    root = get_data_root()
    splits_dir = Path(splits_dir)

    train_ds = PneumoniaDataset(splits_dir / "train.csv", root, get_transforms(img_size, train=True))
    val_ds = PneumoniaDataset(splits_dir / "val.csv", root, get_transforms(img_size))
    test_ds = PneumoniaDataset(splits_dir / "test.csv", root, get_transforms(img_size))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader, compute_class_weights(train_ds.labels)


if __name__ == "__main__":
    # Hızlı kontrol:  python -m src.data.dataset
    train_loader, val_loader, test_loader, class_weights = get_dataloaders()
    for name, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
        print(f"{name:5s}: {len(loader.dataset):5d} görüntü, {len(loader):4d} batch")
    print("Sınıf ağırlıkları:", class_weights.tolist())

    images, labels = next(iter(train_loader))
    print("Batch:", tuple(images.shape), images.dtype, "| etiketler:", labels.tolist()[:8], "...")
    print(f"Piksel aralığı: {images.min():.2f} – {images.max():.2f}")
