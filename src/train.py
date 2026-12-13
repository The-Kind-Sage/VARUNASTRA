"""Train a flood segmentation model on Sen1Floods11.

    python -m src.train --config configs/sen1floods11.yaml

Prints one JSON line per epoch, writes history.json and saves best.pt (best val water IoU)
in train.out_dir. From a notebook: ``from src.train import main; main(["--config", "..."])``.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import Sen1Floods11, seed_worker
from .evaluate import resolve, run_eval
from .model import FloodLoss, build_model
from .preprocess import in_channels


def load_config(path: str | Path) -> dict:
    with open(resolve(path)) as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cudnn.benchmark picks the fastest kernels; runs are seeded but not bit-exact.
    torch.backends.cudnn.benchmark = True


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Train flood segmentation on Sen1Floods11")
    p.add_argument("--config", default="configs/sen1floods11.yaml")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    dc, mc, tc = cfg["data"], cfg["model"], cfg["train"]
    seed_everything(tc["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"[train] device={device} ({gpu}) amp={use_amp} torch={torch.__version__}", flush=True)

    out_dir = resolve(tc["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # ---- data (all chips cached in RAM) ----
    root = resolve(dc["root"])
    train_ds = Sen1Floods11(root, "train", dc["modality"], train=True,
                            crop_size=dc["crop_size"], seed=tc["seed"],
                            optical_dropout=dc.get("optical_dropout", 0.0))
    val_ds = Sen1Floods11(root, "valid", dc["modality"], train=False)
    nw = int(dc.get("num_workers", 0))
    g = torch.Generator().manual_seed(tc["seed"])
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, drop_last=True,
                              num_workers=nw, worker_init_fn=seed_worker, generator=g,
                              pin_memory=pin, persistent_workers=nw > 0)
    # Validation uses full 512x512 chips (4x the pixels of a 256 crop), so use a smaller batch.
    val_loader = DataLoader(val_ds, batch_size=max(1, tc["batch_size"] // 4), shuffle=False,
                            num_workers=nw, pin_memory=pin, persistent_workers=nw > 0)

    # ---- model / optimisation ----
    model = build_model(mc["arch"], mc["encoder"], mc["encoder_weights"],
                        in_channels(dc["modality"]), mc["num_classes"]).to(device)
    criterion = FloodLoss(tc["water_class_weight"], tc["dice_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    history, best_iou, bad_epochs = [], -1.0, 0
    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = criterion(logits, y)  # computed in fp32 inside FloodLoss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * x.shape[0]
            n += x.shape[0]
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val = run_eval(model, val_loader, device, use_amp, criterion, mc["num_classes"])
        record = {"epoch": epoch, "lr": lr, "train_loss": loss_sum / max(n, 1),
                  **{f"val_{k}": v for k, v in val.items() if k != "n_pixels"},
                  "time_s": round(time.time() - t0, 1)}
        if device.type == "cuda":
            record["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

        if val["water_iou"] > best_iou:
            best_iou, bad_epochs = val["water_iou"], 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                        "val_metrics": val}, out_dir / "best.pt")
            record["saved_best"] = True
        else:
            bad_epochs += 1
        print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()}),
              flush=True)
        if bad_epochs >= tc["patience"]:
            print(f"[train] early stop: no val water IoU gain for {tc['patience']} epochs", flush=True)
            break

    print(f"[train] best val water IoU {best_iou:.4f} -> {out_dir / 'best.pt'}", flush=True)
    return {"out_dir": str(out_dir), "best_val_water_iou": best_iou, "history": history}


if __name__ == "__main__":
    main()
