"""Export the trained SteelCNN's fused evaluation weights for the static web demo."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vision import SteelCNN


def export(checkpoint_path, destination):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["architecture"] == "SteelCNN" and checkpoint["size"] == 96
    net = SteelCNN(len(checkpoint["labels"])).eval()
    net.load_state_dict(checkpoint["state_dict"])
    buffer = bytearray()

    def pack(parameter):
        values = parameter.detach().contiguous().numpy().astype("<f4", copy=False)
        item = {"offset": len(buffer) // 4, "length": values.size}
        buffer.extend(values.tobytes())
        return item

    layers = []
    for i, module in enumerate(net.features):
        if isinstance(module, torch.nn.Conv2d):
            fused = fuse_conv_bn_eval(module, net.features[i + 1])
            layers.append({
                "inChannels": fused.in_channels, "outChannels": fused.out_channels,
                "weight": pack(fused.weight), "bias": pack(fused.bias),
                "pool": isinstance(net.features[i + 3], torch.nn.MaxPool2d),
            })
    linear = net.head[1]
    metadata = {
        "format": "steel-cnn-f32-v1", "size": 96, "labels": checkpoint["labels"], "layers": layers,
        "linear": {"weight": pack(linear.weight), "bias": pack(linear.bias)},
        "checkpointSHA256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "weightsSHA256": hashlib.sha256(buffer).hexdigest(),
    }
    destination.mkdir(exist_ok=True, parents=True)
    (destination / "weights.bin").write_bytes(buffer)
    (destination / "model.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(buffer):,} bytes to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "expanded/results/model.pt")
    site = ROOT / "site" if (ROOT / "site/index.html").exists() else ROOT.parent
    parser.add_argument("--destination", type=Path, default=site / "model")
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
