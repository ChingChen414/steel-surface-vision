"""Train a steel defect classifier on labeled images, or predict one image."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


class SteelCNN(nn.Module):
    """Learn local texture and shape features from grayscale pixels."""

    def __init__(self, class_count):
        super().__init__()
        layers = []
        channels = 1
        for width in (16, 32, 64):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers)
        self.average = nn.AdaptiveAvgPool2d((2, 2))
        self.maximum = nn.AdaptiveMaxPool2d((1, 1))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64 * 5, class_count))

    def forward(self, pixels):
        features = self.features(pixels)
        # Regional averages capture texture; strongest responses retain small defects.
        pooled = torch.cat((self.average(features).flatten(1), self.maximum(features).flatten(1)), dim=1)
        return self.head(pooled)


def read_image(path, size):
    with Image.open(path) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        # Resizing the whole field keeps every region available to the classifier.
        resized = gray.resize((size, size), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(resized, dtype=np.uint8, copy=True)).unsqueeze(0)


def read_manifest(path):
    by_split = {split: [] for split in SPLITS}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label", "split"} <= set(reader.fieldnames or []):
            raise ValueError("The manifest must have path,label,split columns.")
        for number, row in enumerate(reader, 2):
            split, label, name = (row[key].strip() for key in ("split", "label", "path"))
            if not name or not label or split not in by_split:
                raise ValueError(f"Invalid path, label, or split on manifest line {number}.")
            resolved = (ROOT / name).resolve()
            if resolved in seen:
                raise ValueError(f"Repeated image path on manifest line {number}: {name}")
            seen.add(resolved)
            by_split[split].append((name, label))
    if any(not records for records in by_split.values()):
        raise ValueError("The train, val and test splits each need at least one image.")
    labels = sorted({label for _, label in by_split["train"]})
    if len(labels) < 2:
        raise ValueError("Training needs at least two defect classes.")
    for split, rows in by_split.items():
        unseen = {label for _, label in rows} - set(labels)
        if unseen:
            raise ValueError(f"{split} includes classes absent from training: {sorted(unseen)}")
    return by_split, labels


def load_split(records, labels, size):
    index = {label: i for i, label in enumerate(labels)}
    pixels = torch.stack([read_image(ROOT / name, size) for name, _ in records])
    targets = torch.tensor([index[label] for _, label in records], dtype=torch.long)
    return pixels, targets


def model_input(raw, device):
    # Scale fixed 8-bit grayscale intensities to [-1, 1] in training and inference.
    return raw.to(device=device, dtype=torch.float32).div_(127.5).sub_(1)


@torch.inference_mode()
def evaluate(model, data, device, batch_size):
    model.eval()
    pixels, targets = data
    outputs = []
    for start in range(0, len(targets), batch_size):
        outputs.append(model(model_input(pixels[start:start + batch_size], device)).cpu())
    logits = torch.cat(outputs)
    loss = nn.functional.cross_entropy(logits, targets).item()
    accuracy = (logits.argmax(1) == targets).float().mean().item()
    return loss, accuracy, logits.softmax(1)


def write_table(path, keys, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def choose_device(choice):
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this Python environment. Use --device cpu.")
    return torch.device(choice)


def train(args):
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.size < 16:
        raise ValueError("Use positive epochs, batch size and threads, and image size >= 16.")
    device = choose_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows, labels = read_manifest(args.manifest)
    print(f"{device}: {len(labels)} classes, " +
          ", ".join(f"{len(rows[key])} {key}" for key in SPLITS), flush=True)
    train_x, train_y = load_split(rows["train"], labels, args.size)
    val_data = load_split(rows["val"], labels, args.size)
    model = SteelCNN(len(labels)).to(device)
    # Mild balancing for unequal class frequencies; the weights use training labels only.
    weights = train_y.bincount().float().rsqrt().to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00005)
    rng = torch.Generator().manual_seed(args.seed)
    best_key = None
    history = []
    start_time = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_y), generator=rng)
        for indices in order.split(args.batch_size):
            pixels = model_input(train_x[indices], device)
            # Flips keep axis orientation and apply to training images only.
            for axis in (2, 3):
                if torch.rand((), generator=rng).item() < 0.5:
                    pixels = pixels.flip((axis,))
            targets = train_y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(pixels), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        val_loss, val_accuracy, _ = evaluate(model, val_data, device, args.batch_size)
        history.append(dict(epoch=epoch, val_loss=val_loss, val_accuracy=val_accuracy))
        # Prefer highest validation accuracy, then smallest unweighted validation loss.
        candidate = (val_accuracy, -val_loss)
        if best_key is None or candidate > best_key:
            best_key = candidate
            best_epoch = epoch
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(f"epoch {epoch:02d}/{args.epochs} | val accuracy {val_accuracy:.3f} | loss {val_loss:.4f}", flush=True)

    # Use the untouched test images once, after the validation-selected weights are frozen.
    model.load_state_dict(best_weights)
    test_data = load_split(rows["test"], labels, args.size)
    _, _, scores = evaluate(model, test_data, device, args.batch_size)
    predicted = scores.argmax(1)
    actual = test_data[1]
    n = len(labels)
    confusion = torch.bincount(actual * n + predicted, minlength=n*n).reshape(n, n)
    correct = confusion.diag().sum().item()
    support = confusion.sum(1)
    recalls = {label: (confusion[i, i].item() / support[i].item() if support[i] else None)
               for i, label in enumerate(labels)}
    majority_idx = train_y.bincount().argmax().item()
    args.output.mkdir(exist_ok=True, parents=True)
    checkpoint = dict(format_version=1, architecture="SteelCNN", labels=labels, size=args.size, state_dict=best_weights)
    temp_model = args.output / "model.pt.tmp"
    torch.save(checkpoint, temp_model)
    os.replace(temp_model, args.output / "model.pt")
    write_table(args.output / "history.csv", history[0].keys(), history)
    write_table(args.output / "confusion.csv", ["actual", *labels],
                [dict(actual=label, **dict(zip(labels, confusion[i].tolist()))) for i, label in enumerate(labels)])
    write_table(args.output / "test_predictions.csv", ["path", "actual", "predicted", "top_score"],
                [dict(path=name, actual=label, predicted=labels[idx], top_score=scores[i, idx].item())
                 for i, ((name, label), idx) in enumerate(zip(rows["test"], predicted.tolist()))])
    metrics = dict(seed=args.seed, torch_version=str(torch.__version__), device=str(device),
                   image_size=args.size, epochs=args.epochs, batch_size=args.batch_size,
                   training_seconds=round(perf_counter()-start_time, 2), best_epoch=best_epoch,
                   validation_accuracy=best_key[0], validation_loss=-best_key[1],
                   split_class_counts={s: dict(Counter(y for _, y in rows[s])) for s in SPLITS},
                   labels=labels, test_rows=len(actual), test_correct=correct, test_accuracy=correct / len(actual),
                   per_class_recall=recalls, majority_label=labels[majority_idx],
                   majority_test_accuracy=(actual == majority_idx).sum().item() / len(actual))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Selected epoch {best_epoch}; test accuracy {correct}/{len(actual)} = {correct / len(actual):.2%}", flush=True)


def predict(args):
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1 or checkpoint["architecture"] != "SteelCNN":
        raise ValueError("This checkpoint does not match the SteelCNN image classifier.")
    labels = checkpoint["labels"]
    model = SteelCNN(len(labels)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.inference_mode():
        pixels = read_image(args.image, checkpoint["size"]).unsqueeze(0)
        scores = model(model_input(pixels, device)).softmax(1)[0].cpu().tolist()
    ordered = sorted(zip(labels, scores), key=lambda pair: pair[1], reverse=True)
    print(json.dumps(dict(image=str(args.image), prediction=ordered[0][0], scores=dict(ordered)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="Train on a project-relative image manifest.")
    trainer.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.csv")
    trainer.add_argument("--output", type=Path, default=ROOT / "results")
    trainer.add_argument("--size", type=int, default=96)
    trainer.add_argument("--epochs", type=int, default=30)
    trainer.add_argument("--batch-size", type=int, default=32)
    trainer.add_argument("--threads", type=int, default=4)
    trainer.add_argument("--seed", type=int, default=42)
    inference = commands.add_parser("predict", help="Predict one JPG, PNG or BMP image.")
    inference.add_argument("image", type=Path)
    inference.add_argument("--checkpoint", type=Path, default=ROOT / "expanded/results/model.pt",
                           help="Defaults to the released eleven-class checkpoint.")
    for command in (trainer, inference):
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
