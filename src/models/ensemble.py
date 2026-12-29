"""Eğitilmiş modellerin olasılık ortalaması ile topluluk (ensemble) değerlendirmesi.

Her model PNEUMONIA olasılığı üretir; topluluk tahmini bu olasılıkların
ortalamasıdır (eşik 0,5). Tekil modeller checkpoint'teki sıcaklık ve eşikle ölçülür.

Kullanım:
    python -m src.models.ensemble                 # val üzerinde
    python -m src.models.ensemble --split test    # yalnızca son değerlendirmede, bir kez

Çıktılar:
    results/ensemble_<split>.json       model ve topluluk metrikleri
    results/ensemble_<split>_probs.csv  görüntü başına olasılıklar
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import get_dataloaders
from src.gradcam import load_model
from src.models.metrics import compute_metrics

THRESHOLD = 0.5


@torch.no_grad()
def predict_loader(model, loader, device) -> np.ndarray:
    """Bölümdeki tüm görüntüler için PNEUMONIA olasılıkları."""
    probs = []
    for images, _ in loader:
        logits = model(images.to(device)) / model.temperature
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def main():
    parser = argparse.ArgumentParser(description="Nefes AI — topluluk değerlendirmesi")
    parser.add_argument("--checkpoints", nargs="+",
                        default=sorted(str(p) for p in Path("checkpoints").glob("*_best.pth")))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if len(args.checkpoints) < 2:
        parser.error("Topluluk için en az iki checkpoint gerekir (checkpoints/*_best.pth).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df, y_true = None, None
    results, prob_cols = {}, []
    for ckpt in args.checkpoints:
        model, name = load_model(ckpt, device)
        _, val_loader, test_loader, _ = get_dataloaders(
            img_size=model.img_size, batch_size=args.batch_size, num_workers=args.num_workers
        )
        loader = val_loader if args.split == "val" else test_loader
        if df is None:
            df = loader.dataset.df[["path", "label"]].copy()
            y_true = df["label"].to_numpy()
        p = predict_loader(model, loader, device)
        df[name] = p.round(5)
        prob_cols.append(name)
        results[name] = compute_metrics(y_true, (p >= model.threshold).astype(int), p)
        print(f"{name:16s} tamamlandı")
        del model

    p_ens = df[prob_cols].mean(axis=1).to_numpy()
    df["ensemble"] = p_ens.round(5)
    results["ensemble"] = compute_metrics(y_true, (p_ens >= THRESHOLD).astype(int), p_ens)

    out = Path("results")
    out.mkdir(exist_ok=True)
    with open(out / f"ensemble_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "threshold": THRESHOLD, "models": prob_cols,
                   "metrics": results}, f, indent=2)
    df.to_csv(out / f"ensemble_{args.split}_probs.csv", index=False)

    table = pd.DataFrame(results).T[["accuracy", "sensitivity", "specificity", "f1", "auc", "fp", "fn"]]
    table = table.astype({"fp": int, "fn": int})
    table.insert(0, "balanced_acc", ((table["sensitivity"] + table["specificity"]) / 2).round(4))
    print(f"\n{args.split} ({len(df)} görüntü)\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
