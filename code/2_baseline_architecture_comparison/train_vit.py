"""ViT-B/16 arm of Table 2 (PyTorch + timm).

Shares the settings of every other stage-2 arm (docs/METHODOLOGY.md):
ImageNet-pretrained backbone fine-tuned end to end, 224 px, up to 300 epochs
with early stopping at patience 100, Equation 2 class weights, and one seed
reaching every source of randomness. AdamW at 1e-4 with weight decay 0.05,
batch 8, mixed precision.

The checkpoint is pinned by tag (`vit_base_patch16_224.augreg2_in21k_ft_in1k`)
and read from models/, so a timm upgrade cannot change the pretraining under the
benchmark. Input normalisation is taken from that checkpoint's own configuration
(mean = std = 0.5 for this tag), not assumed to be the ImageNet statistics.

    python train_vit.py --train-dir <fold>/train --val-dir <fold>/val --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from protocol import dataset as ds
from protocol import determinism, metrics, paths, weighted_loss

IMG_SIZE = 224
VIT_TAG = "vit_base_patch16_224.augreg2_in21k_ft_in1k"
VIT_FILE = f"{VIT_TAG}.safetensors"


def build_transforms(mean, std):
    train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    evaluate = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train, evaluate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", default="quaternary", choices=["quaternary", "binary"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=paths.seed())
    parser.add_argument("--no-weighted", action="store_true")
    args = parser.parse_args()

    import timm

    generator = determinism.seed_torch(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class_names = ds.BINARY_CLASS_NAMES if args.task == "binary" else ds.CLASS_NAMES
    args.out.mkdir(parents=True, exist_ok=True)

    model = timm.create_model(
        VIT_TAG, pretrained=True, num_classes=len(class_names),
        pretrained_cfg_overlay={"file": str(paths.model(VIT_FILE))},
    ).to(device)
    mean, std = model.pretrained_cfg["mean"], model.pretrained_cfg["std"]

    train_tf, eval_tf = build_transforms(mean, std)
    train_set = ImageFolder(args.train_dir, transform=train_tf)
    val_set = ImageFolder(args.val_dir, transform=eval_tf)
    if train_set.classes != class_names:
        raise SystemExit(f"class order mismatch: {train_set.classes} vs {class_names}")

    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True, generator=generator,
                              worker_init_fn=determinism.seed_worker)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False,
                            num_workers=4, pin_memory=True)

    counts = [sum(1 for _, y in train_set.samples if y == i) for i in range(len(class_names))]
    weight = None
    if not args.no_weighted:
        weight = torch.tensor(weighted_loss.equation_2(counts), dtype=torch.float32, device=device)
        print(f"class weights (Eq. 2): { {c: round(float(w), 3) for c, w in zip(class_names, weight)} }")

    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device)

    history_path = args.out / "history_vitb16.csv"
    history = open(history_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(history)
    writer.writerow(["epoch", "train_loss", "val_accuracy"])

    best_acc, best_state, stale = 0.0, None, 0
    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        loss_sum, seen = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss) * labels.numel()
            seen += labels.numel()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                with torch.amp.autocast(device):
                    predicted = model(images).argmax(dim=1)
                correct += (predicted == labels).sum().item()
                total += labels.numel()
        accuracy = correct / max(total, 1)
        writer.writerow([epoch + 1, f"{loss_sum / max(seen, 1):.8f}", f"{accuracy:.8f}"])
        history.flush()

        if accuracy > best_acc:
            best_acc, stale = accuracy, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        print(f"ep {epoch + 1:03d}/{args.epochs} | val acc {accuracy:.4f} "
              f"| best {best_acc:.4f} | {time.time() - started:.0f}s", flush=True)

        if stale >= args.patience:
            print(f"early stop at epoch {epoch + 1} ({args.patience} without improvement)")
            break
    history.close()

    epochs_run = epoch + 1
    if best_state is not None:
        model.load_state_dict(best_state)

    # --- predict the held-out fold -----------------------------------------
    model.eval()
    probs_all = []
    with torch.no_grad():
        for images, _ in val_loader:
            with torch.amp.autocast(device):
                logits = model(images.to(device))
            probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    probs = np.concatenate(probs_all)

    true_idx = np.array([y for _, y in val_set.samples], dtype=np.int16)
    subjects = np.array([ds.case_id(Path(p).name) for p, _ in val_set.samples], dtype=object)
    np.savez_compressed(
        args.out / "oof_vitb16.npz",
        true_idx=true_idx, subject=subjects, probs=probs,
        class_names=np.array(class_names, dtype=object),
    )

    n = len(class_names)
    confusion = np.zeros((n, n), dtype=int)
    for t, p in zip(true_idx, probs.argmax(axis=1)):
        confusion[t, int(p)] += 1
    summary = metrics.summarize(confusion, class_names)

    (args.out / "metrics_vitb16.json").write_text(json.dumps({
        "arch": "vitb16",
        "task": args.task,
        "seed": args.seed,
        "batch": args.batch,
        "learning_rate": args.lr,
        "optimizer": "AdamW",
        "weight_decay": args.weight_decay,
        "backbone": "fine-tuned end to end",
        "pretrained_weights": VIT_FILE,
        "normalisation": {"mean": list(mean), "std": list(std)},
        "weighted": not args.no_weighted,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "epochs_declared": args.epochs,
        "epochs_run": epochs_run,
        "patience": args.patience,
        "best_val_accuracy": best_acc,
        "image_level": summary,
        "confusion": confusion.tolist(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nvitb16: image-level {summary['correct']}/{summary['total']} = "
          f"{summary['accuracy']:.4f}, macro F1 {summary['macro_f1']:.4f}, {epochs_run} epochs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
