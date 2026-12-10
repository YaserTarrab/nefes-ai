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
from src.models.architectures import build_model
from src.models.metrics import compute_metrics

MODELS_LIST = ["resnet50", "densenet121", "efficientnet_b0"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    y_true, y_pred, y_prob = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = round(float(avg_loss), 4)
    return metrics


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

    axes[1].plot(epochs, history["val_auc"], label="Val AUC")
    axes[1].plot(epochs, history["val_f1"], label="Val F1")
    axes[1].set_title(f"{model_name} - Validation AUC & F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / f"{model_name}_curves.png", dpi=150)
    plt.close()


def train_single_model(model_name: str, epochs: int, batch_size: int, lr: float, seed: int):
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoints_dir = Path("checkpoints")
    results_dir = Path("results")
    checkpoints_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader, class_weights = get_dataloaders(batch_size=batch_size)
    model = build_model(model_name, num_classes=2, pretrained=True).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    history = {"train_loss": [], "val_loss": [], "val_auc": [], "val_f1": []}
    best_val_auc = -1.0
    best_ckpt_path = checkpoints_dir / f"{model_name}_best.pth"

    print(f"\n{'='*60}\nTraining {model_name} on {device} | Epochs={epochs}, BS={batch_size}, LR={lr}\n{'='*60}")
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
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["loss"])

        history["train_loss"].append(round(float(train_loss), 4))
        history["val_loss"].append(val_metrics["loss"])
        history["val_auc"].append(val_metrics["auc"])
        history["val_f1"].append(val_metrics["f1"])

        marker = ""
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
            marker = " <-- BEST"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"Sens: {val_metrics['sensitivity']:.4f} | "
            f"Spec: {val_metrics['specificity']:.4f} | "
            f"F1: {val_metrics['f1']:.4f} | "
            f"AUC: {val_metrics['auc']:.4f}{marker}"
        )

    elapsed = round(time.time() - start_time, 1)

    # Load best weights for final evaluation on Val & Test
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])

    best_val = evaluate(model, val_loader, criterion, device)
    best_test = evaluate(model, test_loader, criterion, device)

    plot_curves(history, model_name, results_dir)

    summary = {
        "model": model_name,
        "config": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed},
        "training_time_sec": elapsed,
        "best_epoch": ckpt["epoch"],
        "val_metrics": best_val,
        "test_metrics": best_test,
        "history": history,
    }

    with open(results_dir / f"{model_name}_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[{model_name}] Finished in {elapsed}s (Best Epoch: {ckpt['epoch']})")
    print(f"  VAL  -> {best_val}")
    print(f"  TEST -> {best_test}")
    return summary


def save_comparison_csv(summaries: list, save_path: Path):
    fieldnames = [
        "model", "split", "accuracy", "sensitivity", "specificity", "f1", "auc", "loss", "training_time_sec"
    ]
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            for split_name, key in [("val", "val_metrics"), ("test", "test_metrics")]:
                m = s[key]
                writer.writerow({
                    "model": s["model"],
                    "split": split_name,
                    "accuracy": m["accuracy"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "f1": m["f1"],
                    "auc": m["auc"],
                    "loss": m["loss"],
                    "training_time_sec": s["training_time_sec"],
                })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Nefes.AI models")
    parser.add_argument("--model", type=str, default="all", choices=MODELS_LIST + ["all"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models_to_run = MODELS_LIST if args.model == "all" else [args.model]
    all_summaries = []

    for m in models_to_run:
        res = train_single_model(m, args.epochs, args.batch_size, args.lr, args.seed)
        all_summaries.append(res)

    if len(all_summaries) > 1:
        save_comparison_csv(all_summaries, Path("results/comparison_report.csv"))
        print("\nSaved comparison report to results/comparison_report.csv")