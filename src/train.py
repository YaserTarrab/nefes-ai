"""Model eğitimi, Balanced Accuracy seçimi ve VAL kalibrasyonu — Görev 03 (Tur 2).

Kullanım:
    python -m src.train --model all --epochs 15 --batch_size 32 --lr 1e-4 --img_size 320 --label_smoothing 0.05

Not:
    Varsayılan olarak eğitim, en iyi epoch seçimi (Balanced Accuracy), Temperature Scaling (T)
    ve karar eşiği optimizasyonu YALNIZCA `train` ve `val` setleri üzerinde çalışır.
    `test` seti deneyler tamamen bittikten sonra YALNIZCA BİR KEZ `src.evaluate --split test`
    (veya bu scriptte açıkça `--eval_test` verilerek) değerlendirilir.
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import get_dataloaders
from src.evaluate import (
    MODELS_LIST,
    collect_logits,
    evaluate_logits,
    evaluate_model,
    fit_temperature,
    tune_threshold_on_val,
)
from src.models.architectures import build_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_curves(history: dict, model_name: str, save_dir: Path):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_balanced_accuracy"], label="Val Balanced Acc")
    axes[1].plot(epochs, history["val_auc"], label="Val AUC")
    axes[1].plot(epochs, history["val_f1"], label="Val F1")
    axes[1].set_title(f"{model_name} - Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_curves.png", dpi=150)
    plt.close()


def train_single_model(
    model_name: str,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    img_size: int = 320,
    label_smoothing: float = 0.05,
    num_workers: int = 0,
    seed: int = 42,
    eval_test: bool = False,
) -> dict:
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoints_dir = Path("checkpoints")
    results_dir = Path("results")
    checkpoints_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    model = build_model(model_name, num_classes=2, pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=label_smoothing,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_balanced_accuracy": [],
        "val_auc": [],
        "val_f1": [],
        "val_ece": [],
    }
    best_score = (-1.0, -1.0)  # (balanced_accuracy, auc)
    best_ckpt_path = checkpoints_dir / f"{model_name}_best.pth"

    print(
        f"\n{'=' * 72}\n"
        f"Training {model_name} on {device} | "
        f"ImgSize={img_size}, Epochs={epochs}, BS={batch_size}, LR={lr}, "
        f"LabelSmoothing={label_smoothing}\n"
        f"{'=' * 72}"
    )
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        val_metrics = evaluate_model(model, val_loader, device, criterion=criterion)
        scheduler.step(val_metrics["loss"])

        history["train_loss"].append(round(float(train_loss), 4))
        history["val_loss"].append(val_metrics["loss"])
        history["val_balanced_accuracy"].append(val_metrics["balanced_accuracy"])
        history["val_auc"].append(val_metrics["auc"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_ece"].append(val_metrics["ece"])

        score = (val_metrics["balanced_accuracy"], val_metrics["auc"])
        marker = ""
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "img_size": img_size,
                    "label_smoothing": label_smoothing,
                    "state_dict": model.state_dict(),
                    "temperature": 1.0,
                    "threshold": 0.5,
                    "val_metrics_raw": val_metrics,
                },
                best_ckpt_path,
            )
            marker = " <-- BEST (BalAcc)"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"BalAcc: {val_metrics['balanced_accuracy']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"Sens: {val_metrics['sensitivity']:.4f} | "
            f"Spec: {val_metrics['specificity']:.4f} | "
            f"F1: {val_metrics['f1']:.4f} | "
            f"AUC: {val_metrics['auc']:.4f} | "
            f"ECE: {val_metrics['ece']:.4f}{marker}"
        )

    elapsed = round(time.time() - start_time, 1)

    # En iyi checkpoint'i yükle ve YALNIZCA VAL üzerinde Temperature Scaling + eşik seçimi yap
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    val_logits, val_labels = collect_logits(model, val_loader, device)
    val_metrics_raw = evaluate_logits(
        val_logits, val_labels, temperature=1.0, threshold=0.5, criterion=criterion
    )
    calibration = fit_temperature(val_logits, val_labels)
    best_temp = calibration["temperature"]

    val_metrics_cal_05 = evaluate_logits(
        val_logits, val_labels, temperature=best_temp, threshold=0.5, criterion=criterion
    )
    best_threshold, val_metrics_cal = tune_threshold_on_val(
        val_logits, val_labels, temperature=best_temp
    )
    # Criterion loss bilgisini val_metrics_cal içine ekle
    val_metrics_cal["loss"] = val_metrics_cal_05["loss"]

    # Kalibre edilmiş sıcaklık T ve val-seçili eşiği checkpoint içine kaydet
    ckpt["temperature"] = best_temp
    ckpt["threshold"] = best_threshold
    ckpt["calibration"] = calibration
    ckpt["val_metrics_raw"] = val_metrics_raw
    ckpt["val_metrics_calibrated_05"] = val_metrics_cal_05
    ckpt["val_metrics"] = val_metrics_cal
    torch.save(ckpt, best_ckpt_path)

    plot_curves(history, model_name, results_dir)

    test_metrics_raw = None
    test_metrics_cal_05 = None
    test_metrics_final = None
    if eval_test:
        test_logits, test_labels = collect_logits(model, test_loader, device)
        test_metrics_raw = evaluate_logits(
            test_logits, test_labels, temperature=1.0, threshold=0.5, criterion=criterion
        )
        test_metrics_cal_05 = evaluate_logits(
            test_logits, test_labels, temperature=best_temp, threshold=0.5, criterion=criterion
        )
        test_metrics_final = evaluate_logits(
            test_logits, test_labels, temperature=best_temp, threshold=best_threshold, criterion=criterion
        )

    summary = {
        "model": model_name,
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "img_size": img_size,
            "label_smoothing": label_smoothing,
            "seed": seed,
            "selection_metric": "val_balanced_accuracy",
        },
        "training_time_sec": elapsed,
        "best_epoch": ckpt["epoch"],
        "calibration": calibration,
        "val_selected_threshold": best_threshold,
        "val_metrics_raw": val_metrics_raw,
        "val_metrics_calibrated_05": val_metrics_cal_05,
        "val_metrics": val_metrics_cal,
        "test_metrics_raw": test_metrics_raw,
        "test_metrics_calibrated_05": test_metrics_cal_05,
        "test_metrics": test_metrics_final,
        "history": history,
    }

    with open(results_dir / f"{model_name}_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{model_name}] Finished in {elapsed}s (Best Epoch by Val BalAcc: {ckpt['epoch']})")
    print(
        f"  VAL Calibration -> T={best_temp:.4f} | "
        f"NLL: {calibration['raw_nll']:.4f} -> {calibration['calibrated_nll']:.4f} | "
        f"ECE: {calibration['raw_ece']:.4f} -> {calibration['calibrated_ece']:.4f}"
    )
    print(f"  VAL Raw (T=1.0, th=0.50)              -> {val_metrics_raw}")
    print(f"  VAL Calibrated (T={best_temp:.4f}, th={best_threshold:.4f}) -> {val_metrics_cal}")
    if eval_test:
        print(f"  TEST Final (frozen val T & th)        -> {test_metrics_final}")
    else:
        print(
            "  TEST split skipped (isolated). Run ONCE after all val experiments are finalized:\n"
            f"    python -m src.evaluate --model {model_name} --split test"
        )
    return summary


def save_comparison_csv(summaries: list, save_path: Path):
    fieldnames = [
        "model",
        "split",
        "balanced_accuracy",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1",
        "auc",
        "nll",
        "ece",
        "temperature",
        "threshold",
        "loss",
        "training_time_sec",
    ]
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            for split_name, key in [("val", "val_metrics"), ("test", "test_metrics")]:
                m = s.get(key)
                if m is None:
                    continue
                writer.writerow(
                    {
                        "model": s["model"],
                        "split": split_name,
                        "balanced_accuracy": m["balanced_accuracy"],
                        "accuracy": m["accuracy"],
                        "sensitivity": m["sensitivity"],
                        "specificity": m["specificity"],
                        "f1": m["f1"],
                        "auc": m["auc"],
                        "nll": m["nll"],
                        "ece": m["ece"],
                        "temperature": m["temperature"],
                        "threshold": m["threshold"],
                        "loss": m["loss"],
                        "training_time_sec": s["training_time_sec"],
                    }
                )


def main():
    parser = argparse.ArgumentParser(description="Train and calibrate Nefes.AI models (Round 2)")
    parser.add_argument("--model", type=str, default="all", choices=MODELS_LIST + ["all"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval_test",
        action="store_true",
        help="YALNIZCA tüm val deneyleri kesinleştikten sonra tek seferlik final test değerlendirmesi için kullanın.",
    )
    args = parser.parse_args()

    models_to_run = MODELS_LIST if args.model == "all" else [args.model]
    all_summaries = []

    for m in models_to_run:
        res = train_single_model(
            model_name=m,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            img_size=args.img_size,
            label_smoothing=args.label_smoothing,
            num_workers=args.num_workers,
            seed=args.seed,
            eval_test=args.eval_test,
        )
        all_summaries.append(res)

    if len(all_summaries) > 1:
        save_comparison_csv(all_summaries, Path("results/comparison_report.csv"))
        print("\nSaved comparison report to results/comparison_report.csv")


if __name__ == "__main__":
    main()
