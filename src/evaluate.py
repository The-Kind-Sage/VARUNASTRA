"""Evaluate a checkpoint on the test split and the held-out Bolivia split.

    python -m src.evaluate --ckpt runs/s1_unet_r34/best.pt

The model is rebuilt from the config stored inside the checkpoint, so no --config is needed.
Results are printed and saved next to the checkpoint as <ckpt stem>_eval.json (best_eval.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import Sen1Floods11
from .metrics import MetricAccumulator
from .model import build_model
from .preprocess import in_channels

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str | Path) -> Path:
    """Relative paths in configs are relative to the project root, not the current directory."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


@torch.no_grad()
def run_eval(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool = True,
             criterion: torch.nn.Module | None = None, num_classes: int = 2) -> dict:
    """Metrics over a loader (argmax prediction). Adds 'loss' when a criterion is given."""
    model.eval()
    acc = MetricAccumulator(num_classes)
    loss_sum, n = 0.0, 0
    use_amp = amp and device.type == "cuda"
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * x.shape[0]
            n += x.shape[0]
        acc.update(logits.argmax(1).cpu().numpy(), y.cpu().numpy())
    out = acc.compute()
    if criterion is not None:
        out["loss"] = loss_sum / max(n, 1)
    return out


def build_model_from_cfg(cfg: dict) -> torch.nn.Module:
    m = cfg["model"]
    return build_model(m["arch"], m["encoder"], None,  # weights come from the checkpoint
                       in_channels(cfg["data"]["modality"]), m["num_classes"])


def load_checkpoint(path: str | Path, device: torch.device):
    """Return (model on device in eval mode, config dict, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)  # holds a config dict, not only tensors
    model = build_model_from_cfg(ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["config"], ckpt


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Evaluate a flood segmentation checkpoint")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--splits", nargs="+", default=["test", "bolivia"])
    p.add_argument("--batch_size", type=int, default=4)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ckpt = load_checkpoint(args.ckpt, device)
    print(f"[eval] {args.ckpt} (epoch {ckpt.get('epoch')}) on {device}", flush=True)

    results = {"ckpt": str(args.ckpt), "epoch": ckpt.get("epoch")}
    root = resolve(cfg["data"]["root"])
    for split in args.splits:
        ds = Sen1Floods11(root, split, cfg["data"]["modality"], train=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
        results[split] = run_eval(model, loader, device, cfg["train"].get("amp", True),
                                  num_classes=cfg["model"]["num_classes"])
        print(json.dumps({"split": split, **{k: round(v, 4) if isinstance(v, float) else v
                                              for k, v in results[split].items()}}), flush=True)

    out = args.ckpt.with_name(f"{args.ckpt.stem}_eval.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"[eval] saved {out}")
    return results


if __name__ == "__main__":
    main()
