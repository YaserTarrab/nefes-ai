"""Model değerlendirme, Temperature Scaling kalibrasyonu ve eşik optimizasyonu — Görev 03.

ÖNEMLİ KURAL:
- Temperature Scaling (T) ve karar eşiği optimizasyonu YALNIZCA `val` seti üzerinde yapılır.
- `test` seti hiçbir ayarlama veya model seçimi için kullanılmaz; tüm deneyler tamamlandıktan
  sonra YALNIZCA BİR KEZ final değerlendirmesi için `--split test` ile çalıştırılır.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.dataset import get_dataloaders
from src.models.architectures import build_model
from src.models.metrics import compute_ece, compute_metrics

MODELS_LIST = ["resnet50", "densenet121", "efficientnet_b0"]


@torch.no_grad()
def collect_logits(model: nn.Module, loader, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Bir DataLoader üzerindeki tüm ham logitleri ve etiketleri (CPU tensörü olarak) toplar."""
    model.eval()
    all_logits = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits = model(images)
        all_logits.append(logits.float().cpu())
        all_labels.append(labels.long().cpu())

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def evaluate_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
    threshold: float = 0.5,
    criterion: nn.Module | None = None,
    n_bins: int = 15,
) -> dict:
    """Verilen logitler üzerinden klinik metrikleri, NLL ve ECE'yi hesaplar."""
    if temperature <= 0:
        raise ValueError(f"temperature pozitif olmalıdır, alınan değer: {temperature}")

    logits_f = logits.float().cpu()
    labels_l = labels.long().cpu()
    scaled_logits = logits_f / float(temperature)

    nll = F.cross_entropy(scaled_logits, labels_l).item()
    if criterion is not None:
        # Criterion GPU'da (class_weights nedeniyle) olabilir; güvenli cihaz eşlemesi
        weight = getattr(criterion, "weight", None)
        crit_device = weight.device if weight is not None else torch.device("cpu")
        loss = criterion(scaled_logits.to(crit_device), labels_l.to(crit_device)).item()
    else:
        loss = nll

    probs_all = torch.softmax(scaled_logits, dim=1).numpy()
    y_prob = probs_all[:, 1]
    y_true = labels_l.numpy()
    y_pred = (y_prob >= threshold).astype(np.int64)

    metrics = compute_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = round(float(loss), 4)
    metrics["nll"] = round(float(nll), 4)
    metrics["ece"] = compute_ece(y_true, probs_all, n_bins=n_bins)
    metrics["temperature"] = round(float(temperature), 4)
    metrics["threshold"] = round(float(threshold), 4)
    return metrics


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: str,
    criterion: nn.Module | None = None,
    temperature: float = 1.0,
    threshold: float = 0.5,
) -> dict:
    """Modeli verilen DataLoader üzerinde değerlendirir."""
    logits, labels = collect_logits(model, loader, device)
    return evaluate_logits(
        logits=logits,
        labels=labels,
        temperature=temperature,
        threshold=threshold,
        criterion=criterion,
    )


def fit_temperature(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    max_iter: int = 100,
    lr: float = 0.05,
    n_bins: int = 15,
) -> dict:
    """YALNIZCA validation logitleri üzerinde NLL'yi minimize eden skaler sıcaklık T'yi öğrenir.

    Returns:
        dict: temperature, raw_nll, calibrated_nll, raw_ece, calibrated_ece
    """
    logits = val_logits.detach().float().cpu()
    labels = val_labels.detach().long().cpu()
    y_true = labels.numpy()

    raw_nll = F.cross_entropy(logits, labels).item()
    raw_probs = torch.softmax(logits, dim=1).numpy()
    raw_ece = compute_ece(y_true, raw_probs, n_bins=n_bins)

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        best_temp = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
        cal_nll = float(F.cross_entropy(logits / best_temp, labels).item())

    # LBFGS yakınsayamazsa veya ham NLL'yi iyileştiremezse deterministik 1D grid araması yap
    if not np.isfinite(cal_nll) or cal_nll > raw_nll:
        grid = np.linspace(0.1, 5.0, 491)
        best_temp = 1.0
        cal_nll = raw_nll
        with torch.no_grad():
            for t in grid:
                nll_t = float(F.cross_entropy(logits / float(t), labels).item())
                if nll_t < cal_nll:
                    cal_nll = nll_t
                    best_temp = float(t)

    cal_probs = torch.softmax(logits / best_temp, dim=1).numpy()
    cal_ece = compute_ece(y_true, cal_probs, n_bins=n_bins)

    return {
        "temperature": round(float(best_temp), 4),
        "raw_nll": round(float(raw_nll), 4),
        "calibrated_nll": round(float(cal_nll), 4),
        "raw_ece": raw_ece,
        "calibrated_ece": cal_ece,
    }


def tune_threshold_on_val(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    temperature: float = 1.0,
    min_threshold: float = 0.35,
    max_threshold: float = 0.65,
    num_steps: int = 61,
) -> tuple[float, dict]:
    """YALNIZCA validation seti üzerinde Balanced Accuracy'yi maksimize eden eşiği
    klinik olarak makul [min_threshold, max_threshold] aralığında (varsayılan [0.35, 0.65]) seçer."""
    thresholds = np.linspace(min_threshold, max_threshold, num_steps)
    best_threshold = 0.5
    best_metrics = None
    best_key = (-1.0, -1.0, -1.0)

    for th in thresholds:
        metrics = evaluate_logits(
            logits=val_logits,
            labels=val_labels,
            temperature=temperature,
            threshold=float(th),
        )
        # Öncelik: Balanced Accuracy -> Sensitivity -> 0.5'e yakınlık
        key = (
            metrics["balanced_accuracy"],
            metrics["sensitivity"],
            -abs(float(th) - 0.5),
        )
        if key > best_key:
            best_key = key
            best_threshold = round(float(th), 4)
            best_metrics = metrics

    return best_threshold, best_metrics


def load_checkpoint_and_model(
    model_name: str,
    checkpoint_path: str | Path,
    device: str,
) -> tuple[nn.Module, dict]:
    """Kaydedilmiş checkpoint'i ve ilgili model mimarisini yükler."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    resolved_name = ckpt.get("model_name", model_name)
    model = build_model(resolved_name, num_classes=2, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _update_results_json(results_path: Path, updates: dict):
    data = {}
    if results_path.exists():
        with open(results_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    data.update(updates)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _save_eval_csv(rows: list[dict], save_path: Path):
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
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Nefes.AI checkpoints (val calibration/thresholding or one-time final test)."
    )
    parser.add_argument("--model", type=str, default="densenet121", choices=MODELS_LIST + ["all"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Özel checkpoint yolu (tek model için).")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Değerlendirilecek veri bölümü. Kalibrasyon/eşik seçimi yalnızca 'val' üzerinde yapılır.",
    )
    parser.add_argument("--img_size", type=int, default=None, help="Görüntü boyutu (varsayılan: checkpoint veya 320).")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="YALNIZCA --split val ile: Temperature Scaling ve eşik optimizasyonu yapıp checkpoint'i günceller.",
    )
    args = parser.parse_args()

    if args.calibrate and args.split != "val":
        raise ValueError(
            "HATA: --calibrate yalnızca --split val ile kullanılabilir! "
            "Test seti kalibrasyon veya eşik seçimi için kesinlikle kullanılamaz."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models_to_eval = MODELS_LIST if args.model == "all" else [args.model]
    if args.checkpoint is not None and len(models_to_eval) > 1:
        raise ValueError("--checkpoint yalnızca tek bir model seçildiğinde kullanılabilir.")

    results_dir = Path("results")
    eval_rows = []

    for model_name in models_to_eval:
        ckpt_path = Path(args.checkpoint) if args.checkpoint else Path("checkpoints") / f"{model_name}_best.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint bulunamadı: {ckpt_path}")

        model, ckpt = load_checkpoint_and_model(model_name, ckpt_path, device)
        img_size = args.img_size if args.img_size is not None else int(ckpt.get("img_size", 320))

        _, val_loader, test_loader, _ = get_dataloaders(
            img_size=img_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

        if args.split == "val":
            val_logits, val_labels = collect_logits(model, val_loader, device)
            raw_metrics = evaluate_logits(val_logits, val_labels, temperature=1.0, threshold=0.5)

            if args.calibrate:
                calibration = fit_temperature(val_logits, val_labels)
                temp = calibration["temperature"]
                best_th, cal_th_metrics = tune_threshold_on_val(val_logits, val_labels, temperature=temp)
                cal_05_metrics = evaluate_logits(val_logits, val_labels, temperature=temp, threshold=0.5)

                ckpt["temperature"] = temp
                ckpt["threshold"] = best_th
                ckpt["img_size"] = img_size
                ckpt["calibration"] = calibration
                ckpt["val_metrics_raw"] = raw_metrics
                ckpt["val_metrics_calibrated_05"] = cal_05_metrics
                ckpt["val_metrics"] = cal_th_metrics
                torch.save(ckpt, ckpt_path)

                _update_results_json(
                    results_dir / f"{model_name}_results.json",
                    {
                        "calibration": calibration,
                        "val_selected_threshold": best_th,
                        "val_metrics_raw": raw_metrics,
                        "val_metrics_calibrated_05": cal_05_metrics,
                        "val_metrics": cal_th_metrics,
                    },
                )
                print(f"\n[{model_name}] VAL Calibration & Threshold Tuning Complete (saved to {ckpt_path})")
                print(
                    f"  Temperature T = {temp:.4f} | "
                    f"NLL: {calibration['raw_nll']:.4f} -> {calibration['calibrated_nll']:.4f} | "
                    f"ECE: {calibration['raw_ece']:.4f} -> {calibration['calibrated_ece']:.4f}"
                )
                print(f"  VAL Raw (T=1.0, th=0.50)       -> {raw_metrics}")
                print(f"  VAL Calibrated (T={temp:.4f}, th={best_th:.4f}) -> {cal_th_metrics}")
                metrics = cal_th_metrics
            else:
                temp = float(ckpt.get("temperature", 1.0))
                threshold = float(ckpt.get("threshold", 0.5))
                metrics = evaluate_logits(val_logits, val_labels, temperature=temp, threshold=threshold)
                print(f"\n[{model_name}] VAL Evaluation (img_size={img_size}, T={temp:.4f}, th={threshold:.4f})")
                print(f"  VAL Raw (T=1.0, th=0.50) -> {raw_metrics}")
                print(f"  VAL Calibrated           -> {metrics}")

            eval_rows.append({"model": model_name, "split": "val", **metrics})

        else:
            # Final ONE-TIME test evaluation using frozen val-fitted temperature & threshold
            temp = float(ckpt.get("temperature", 1.0))
            threshold = float(ckpt.get("threshold", 0.5))
            test_logits, test_labels = collect_logits(model, test_loader, device)
            raw_test = evaluate_logits(test_logits, test_labels, temperature=1.0, threshold=0.5)
            cal_test_05 = evaluate_logits(test_logits, test_labels, temperature=temp, threshold=0.5)
            cal_test = evaluate_logits(test_logits, test_labels, temperature=temp, threshold=threshold)

            _update_results_json(
                results_dir / f"{model_name}_results.json",
                {
                    "test_metrics_raw": raw_test,
                    "test_metrics_calibrated_05": cal_test_05,
                    "test_metrics": cal_test,
                },
            )
            print(
                f"\n[{model_name}] FINAL TEST Evaluation "
                f"(img_size={img_size}, frozen val T={temp:.4f}, frozen val th={threshold:.4f})"
            )
            print(f"  TEST Raw (T=1.0, th=0.50)           -> {raw_test}")
            print(f"  TEST Calibrated (T={temp:.4f}, th=0.50) -> {cal_test_05}")
            print(f"  TEST Final (T={temp:.4f}, th={threshold:.4f})  -> {cal_test}")
            eval_rows.append({"model": model_name, "split": "test", **cal_test})

    if len(eval_rows) > 1:
        csv_name = f"evaluation_{args.split}_report.csv"
        _save_eval_csv(eval_rows, results_dir / csv_name)
        print(f"\nSaved evaluation report to {results_dir / csv_name}")


if __name__ == "__main__":
    main()
