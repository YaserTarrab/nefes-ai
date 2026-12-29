"""Grad-CAM ile model kararlarının görselleştirilmesi.

Eğitilmiş bir modelin (Görev 03) bir röntgen görüntüsü için tahminini ve
kararında etkili olan bölgeleri gösteren ısı haritasını üretir.

    from src.gradcam import load_model, explain

    model, name = load_model("checkpoints/efficientnet_b0_best.pth")
    result = explain(model, name, Image.open("xray.jpeg"))
    result["overlay"].save("gradcam.png")

Komut satırı:
    python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --image xray.jpeg
    python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --split test --n 24
    python -m src.gradcam --checkpoint checkpoints/efficientnet_b0_best.pth --split test --mode errors
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from src.data.dataset import CLASS_NAMES, get_transforms
from src.models.architectures import build_model

DISPLAY_MAX = 512   # Görselleştirmede uzun kenar (px)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def load_model(checkpoint_path: str | Path, device: str | None = None):
    """Görev 03 checkpoint'ini yükler. (model, model_adı) döndürür.

    Görüntü boyutu, sıcaklık ve karar eşiği checkpoint'ten okunup modele eklenir.
    Bu alanları içermeyen Tur 1 dosyaları 224 px, T = 1 ve 0,5 eşiği ile çalışır.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    name = ckpt["model_name"]
    model = build_model(name, num_classes=2, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.img_size = int(ckpt.get("img_size", 224))
    model.temperature = float(ckpt.get("temperature", 1.0))
    model.threshold = float(ckpt.get("threshold", 0.5))
    return model.to(device).eval(), name


def target_layer(model: torch.nn.Module, name: str) -> torch.nn.Module:
    """Grad-CAM için son evrişim bloğu."""
    if name == "resnet50":
        return model.layer4[-1]
    if name in ("densenet121", "efficientnet_b0"):
        return model.features[-1]
    raise ValueError(f"Desteklenmeyen model: {name}")


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
class GradCAM:
    """Hedef katmanın aktivasyonlarını ve gradyanlarını kullanarak ısı haritası üretir."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(lambda grad: setattr(self, "gradients", grad))
        # DenseNet sonraki adımda yerinde (in-place) ReLU uygular; kaydedilen
        # aktivasyonun değişmemesi için akışa bir kopya verilir.
        return output.clone()

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # [1, C, 1, 1]
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def remove(self):
        self._handle.remove()


def fit(image: Image.Image, max_side: int = DISPLAY_MAX) -> Image.Image:
    """En-boy oranını koruyarak uzun kenarı max_side'a küçültür."""
    image = image.copy()
    image.thumbnail((max_side, max_side))
    return image


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Isı haritasını görüntünün kendi boyutunda (en-boy oranı korunarak) bindirir."""
    base = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    base = np.stack([base] * 3, axis=-1)
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img, dtype=np.float32) / 255.0)[..., :3]
    mixed = (1 - alpha) * base + alpha * heat
    return Image.fromarray((mixed * 255).astype(np.uint8))


def predict(model: torch.nn.Module, image: Image.Image) -> np.ndarray:
    """Sınıf olasılıkları: [p_normal, p_pneumonia]."""
    device = next(model.parameters()).device
    x = get_transforms(model.img_size, train=False)(image.convert("L")).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(model(x) / model.temperature, dim=1)[0].cpu().numpy()


def explain(model: torch.nn.Module, name: str, image: Image.Image, class_idx: int | None = None) -> dict:
    """Tek görüntü için tahmin ve Grad-CAM üretir.

    class_idx verilmezse tahmin edilen sınıf için ısı haritası çıkarılır.
    Dönüş: label, probs, cam (model giriş boyutunda, 0–1), overlay (PIL, orijinal en-boy oranında)
    """
    device = next(model.parameters()).device
    image = image.convert("L")
    x = get_transforms(model.img_size, train=False)(image).unsqueeze(0).to(device)

    probs = predict(model, image)
    pred = int(probs[1] >= model.threshold)
    class_idx = pred if class_idx is None else class_idx

    cam_fn = GradCAM(model, target_layer(model, name))
    try:
        cam = cam_fn(x, class_idx)
    finally:
        cam_fn.remove()

    return {
        "label": CLASS_NAMES[pred],
        "pred": pred,
        "probs": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
        "cam_class": CLASS_NAMES[class_idx],
        "cam": cam,
        "overlay": overlay_heatmap(fit(image), cam),
    }


# --------------------------------------------------------------------------- #
# Komut satırı
# --------------------------------------------------------------------------- #
def _side_by_side(image: Image.Image, overlay: Image.Image) -> Image.Image:
    """Solda röntgen, sağda Grad-CAM."""
    original = image.convert("RGB").resize(overlay.size)
    canvas = Image.new("RGB", (overlay.width * 2, overlay.height))
    canvas.paste(original, (0, 0))
    canvas.paste(overlay, (overlay.width, 0))
    return canvas


def run_split(model, name, split: str, n: int, out_dir: Path, mode: str = "balanced", seed: int = 42):
    """Bir bölümden örnek seçip Grad-CAM üretir (klinik inceleme için).

    mode="balanced": sınıf başına n/2 rastgele görüntü
    mode="errors":   yanlış sınıflandırılan görüntüler (FP ve FN, en fazla n)
    """
    from src.data.download import get_data_root

    root = get_data_root()
    df = pd.read_csv(Path("splits") / f"{split}.csv")

    if mode == "errors":
        probs = [predict(model, Image.open(root / p))[1] for p in df["path"]]
        df = df.assign(p_pneumonia=probs, pred=(np.array(probs) >= model.threshold).astype(int))
        wrong = df[df["pred"] != df["label"]]
        print(f"{split}: {len(wrong)} hatalı tahmin "
              f"(FP {int(((wrong.label == 0)).sum())}, FN {int(((wrong.label == 1)).sum())})")
        sample = wrong.sample(min(len(wrong), n), random_state=seed) if len(wrong) else wrong
    else:
        sample = pd.concat(
            g.sample(min(len(g), n // 2), random_state=seed) for _, g in df.groupby("label")
        )
    if sample.empty:
        print("Seçilecek görüntü yok.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in sample.iterrows():
        image = Image.open(root / r["path"])
        res = explain(model, name, image)
        fname = Path(r["path"]).stem + ".png"
        _side_by_side(fit(image), res["overlay"]).save(out_dir / fname)
        rows.append({
            "file": fname,
            "path": r["path"],
            "true": CLASS_NAMES[int(r["label"])],
            "pred": res["label"],
            "p_pneumonia": round(res["probs"]["PNEUMONIA"], 4),
            "correct": CLASS_NAMES[int(r["label"])] == res["label"],
            "clinical_note": "",
        })

    with open(out_dir / "gradcam_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} görüntü → {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nefes AI — Grad-CAM")
    parser.add_argument("--checkpoint", required=True, help="checkpoints/<model>_best.pth")
    parser.add_argument("--image", help="Tek bir röntgen görüntüsü")
    parser.add_argument("--split", choices=["train", "val", "test"], help="splits/ bölümünden örnekler")
    parser.add_argument("--n", type=int, default=24, help="--split ile örnek sayısı")
    parser.add_argument("--mode", choices=["balanced", "errors"], default="balanced",
                        help="balanced: sınıf başına dengeli, errors: yanlış tahminler")
    parser.add_argument("--out", default="results/gradcam", help="Çıktı klasörü")
    args = parser.parse_args()

    model, name = load_model(args.checkpoint)
    out = Path(args.out)

    if args.image:
        image = Image.open(args.image)
        res = explain(model, name, image)
        out.mkdir(parents=True, exist_ok=True)
        target = out / (Path(args.image).stem + "_gradcam.png")
        _side_by_side(fit(image), res["overlay"]).save(target)
        print(f"{name}: {res['label']}  {res['probs']}  →  {target}")
    elif args.split:
        run_split(model, name, args.split, args.n, out / args.mode, mode=args.mode)
    else:
        parser.error("--image veya --split verilmelidir")
