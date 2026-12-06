"""Evaluate a checkpoint on the test split and on the unseen-country Bolivia split.

    python -m src.evaluate --ckpt runs/s1_unet_r34/best.pt
"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from .data import Sen1Floods11
from .model import build_model
from .preprocess import in_channels
from .train import evaluate


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    d, mc = cfg["data"], cfg["model"]
    model = build_model(mc["arch"], mc["encoder"], None, in_channels(d["modality"]), mc["num_classes"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", nargs="+", default=["test", "bolivia"])
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(a.ckpt, device)
    d = cfg["data"]
    results = {}
    for split in a.splits:
        ds = Sen1Floods11(d["root"], split, d["modality"], train=False)
        results[split] = evaluate(model, DataLoader(ds, 4), device, cfg["model"]["num_classes"])
        print(split, json.dumps({k: round(v, 4) for k, v in results[split].items()}))
    json.dump(results, open(a.ckpt.replace(".pt", "_eval.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
