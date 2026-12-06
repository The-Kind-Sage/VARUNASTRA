"""Train a flood segmentation model.

    python -m src.train --config configs/sen1floods11.yaml
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import Sen1Floods11
from .metrics import SegMetrics
from .model import CEDiceLoss, build_model
from .preprocess import in_channels


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32 + wid)


@torch.no_grad()
def evaluate(model, loader, device, num_classes=2):
    model.eval()
    m = SegMetrics(num_classes)
    for x, y in loader:
        x = x.to(device)
        pred = model(x).argmax(1).cpu().numpy()
        m.update(pred, y.numpy())
    return m.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(open(ap.parse_args().config))
    d, mc, t = cfg["data"], cfg["model"], cfg["train"]
    seed_all(t["seed"])
    os.makedirs(t["out_dir"], exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = Sen1Floods11(d["root"], "train", d["modality"], d["crop_size"], train=True)
    val_ds = Sen1Floods11(d["root"], "valid", d["modality"], train=False)
    train_dl = DataLoader(train_ds, t["batch_size"], shuffle=True, drop_last=True,
                          num_workers=d["num_workers"], worker_init_fn=worker_init, pin_memory=True)
    val_dl = DataLoader(val_ds, 4, num_workers=d["num_workers"])
    print(f"train chips: {len(train_ds)}  val chips: {len(val_ds)}  device: {device}")

    model = build_model(mc["arch"], mc["encoder"], mc["encoder_weights"],
                        in_channels(d["modality"]), mc["num_classes"]).to(device)
    loss_fn = CEDiceLoss(t["water_class_weight"], t["dice_weight"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    use_amp = t["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, bad, history = -1.0, 0, []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item()
        sched.step()

        val = evaluate(model, val_dl, device, mc["num_classes"])
        row = {"epoch": epoch, "loss": running / max(len(train_dl), 1), **val}
        history.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))

        if val["water_iou"] > best:
            best, bad = val["water_iou"], 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val": val},
                       os.path.join(t["out_dir"], "best.pt"))
        else:
            bad += 1
            if bad >= t["patience"]:
                print(f"early stopping at epoch {epoch}")
                break

    json.dump(history, open(os.path.join(t["out_dir"], "history.json"), "w"), indent=2)
    print(f"best val water IoU: {best:.4f}  -> {t['out_dir']}/best.pt")


if __name__ == "__main__":
    main()
