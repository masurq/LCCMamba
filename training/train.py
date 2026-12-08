#!/usr/bin/env python3
"""Train LCCMamba with the released SHAS + CHS objective."""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from training.dataset import PairedSegmentationDataset
from training.losses import LCCMambaLoss
from training.model import TrainingLCCMamba


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def confusion_matrix(prediction: torch.Tensor, target: torch.Tensor, classes: int, ignore: int) -> torch.Tensor:
    prediction, target = prediction.reshape(-1), target.reshape(-1)
    valid = (target != ignore) & (target >= 0) & (target < classes)
    index = target[valid] * classes + prediction[valid]
    return torch.bincount(index, minlength=classes * classes).reshape(classes, classes).cpu()


def scores(matrix: torch.Tensor, metric_classes: list[int]) -> dict[str, float]:
    matrix = matrix.double()
    true_positive = matrix.diag()
    union = matrix.sum(0) + matrix.sum(1) - true_positive
    iou = true_positive / union.clamp_min(1)
    return {
        "oa": float(true_positive.sum() / matrix.sum().clamp_min(1)),
        "miou": float(iou[metric_classes].mean()),
    }


def save_state_dict(model: torch.nn.Module, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save({key: value.detach().cpu() for key, value in state.items()}, temporary)
    os.replace(temporary, destination)


def validate(model, loader, device, classes, metric_classes, ignore_index):
    model.eval()
    matrix = torch.zeros((classes, classes), dtype=torch.int64)
    with torch.inference_mode():
        for optical, sar, target, _ in loader:
            optical, sar, target = optical.to(device), sar.to(device), target.to(device)
            _, logits = model(optical, sar)
            matrix += confusion_matrix(logits["logits"].argmax(1), target, classes, ignore_index)
    return scores(matrix, metric_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train-root", type=Path, required=True, help="Folder containing opt/, sar/, and lbl/")
    parser.add_argument("--val-root", type=Path, required=True, help="Folder containing opt/, sar/, and lbl/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--backbone-checkpoint", type=Path, help="VMamba-Tiny initialization checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_config = config["training"]
    sampling = config["sampling"]
    contrastive = config["contrastive"]
    ignore_index = int(train_config.get("ignore_index", 255))
    seed_everything(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "num_workers": int(train_config.get("num_workers", 4)),
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }
    train_dataset = PairedSegmentationDataset(args.train_root, config["dataset"], augment=True)
    val_dataset = PairedSegmentationDataset(args.val_root, config["dataset"], augment=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        drop_last=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, batch_size=int(train_config.get("val_batch_size", 1)), **loader_options)

    device = torch.device(args.device)
    model = TrainingLCCMamba(config).to(device)
    if args.backbone_checkpoint:
        model.load_backbone_checkpoint(args.backbone_checkpoint)
    if torch.cuda.device_count() > 1 and device.type == "cuda":
        model = torch.nn.DataParallel(model)
    objective = LCCMambaLoss(
        ignore_index=ignore_index,
        contrastive_weight=float(contrastive["loss_weights"]["overall"]),
        temperature=float(contrastive["temperature"]),
        base_temperature=float(contrastive["base_temperature"]),
        max_samples=int(sampling["sampling_budget"]),
        shas_max_views=int(sampling["SHAS"]["max_views"]),
        chs_max_views=int(sampling["CHS"]["max_views"]),
        shas_enabled=bool(sampling["SHAS"]["enabled"]),
        chs_enabled=bool(sampling["CHS"]["enabled"]),
        shas_hard_mode=str(sampling["SHAS"]["hard_mode"]),
        branch_weights=tuple(float(contrastive["loss_weights"]["branches"][name]) for name in ("SHAS_A", "SHAS_B", "CHS")),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    epochs = int(train_config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best_miou = 0, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        target_model = model.module if hasattr(model, "module") else model
        target_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_miou = float(checkpoint["best_miou"])

    history_file = args.output / "history.jsonl"
    for epoch in range(start_epoch, epochs):
        model.train()
        totals, batches = {}, 0
        for optical, sar, target, _ in train_loader:
            optical, sar, target = optical.to(device), sar.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                features, logits = model(optical, sar)
                loss, components = objective(features, logits, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batches += 1
            for name, value in components.items():
                totals[name] = totals.get(name, 0.0) + float(value)
        scheduler.step()
        validation = validate(
            model,
            val_loader,
            device,
            int(config["dataset"]["num_classes"]),
            list(config["dataset"]["metric_classes"]),
            ignore_index,
        )
        record = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"train_{name}": value / max(batches, 1) for name, value in totals.items()},
            **{f"val_{name}": value for name, value in validation.items()},
        }
        with history_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record))
        if validation["miou"] > best_miou:
            best_miou = validation["miou"]
            save_state_dict(model, args.output / "best_model.pth")
        target_model = model.module if hasattr(model, "module") else model
        torch.save(
            {
                "epoch": epoch,
                "best_miou": best_miou,
                "model": target_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            args.output / "last_checkpoint.pth",
        )


if __name__ == "__main__":
    main()
