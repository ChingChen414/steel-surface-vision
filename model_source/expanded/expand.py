"""Fit an eleven-output image CNN, select on validation, then test the frozen winner."""

import argparse
import csv
import hashlib
import io
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from data_sources import XSDD_SHA256, verify_archive
from improved.experiment import augment, load, probabilities, thumb_from, write_csv, write_json
from vision import SteelCNN, model_input, choose_device

OUT = HERE / "results"
BASE = ROOT / "improved/results/model.pt"
BASE_LABELS = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
NEW_CLASSES = {
    "finishing roll printing": "finishing_roll_printing",
    "iron sheet ash": "iron_sheet_ash",
    "oxide scale of plate system": "oxide_scale_plate_system",
    "oxide scale of temperature system": "oxide_scale_temperature_system",
    "red iron": "red_iron",
}
EPOCHS = 30
SEED = 673


def prepare():
    # Preserve every old split. Add only the five categories previously omitted.
    with (ROOT / "improved/results/manifest.csv").open(newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    original_n = len(rows)
    archive_path = ROOT / "data/raw/x_sdd.zip"
    verify_archive(archive_path, XSDD_SHA256)
    with zipfile.ZipFile(archive_path) as archive:
        for dirname, label in NEW_CLASSES.items():
            members = [PurePosixPath(n) for n in archive.namelist()
                       if PurePosixPath(n).parent.name == dirname and PurePosixPath(n).suffix.lower() in {".png", ".jpg"}]
            members.sort(key=lambda p: int(p.stem))
            for i, member in enumerate(members):
                split = "train" if i < int(.65 * len(members)) else "val" if i < int(.8 * len(members)) else "test"
                rows.append(dict(source="X-SDD", path=member.as_posix(), label=label,
                                 split=split, planned_split=split, exclusion=""))
        thumbs = []
        for row in rows:
            path = ROOT / row["path"] if row["source"] == "NEU" else io.BytesIO(archive.read(row["path"]))
            with Image.open(path) as im:
                thumbs.append(thumb_from(im))
    thumbnails = np.stack(thumbs)
    flattened = thumbnails.reshape(len(rows), -1)
    new = thumbnails[original_n:]
    corr = np.maximum.reduce([np.ascontiguousarray(view).reshape(len(new), -1) @ flattened.T
                              for view in (new, new[:, ::-1], new[:, :, ::-1], new[:, ::-1, ::-1])])
    keep = {i for i in range(original_n) if rows[i]["split"] != "excluded"}
    for idx in sorted(range(original_n, len(rows)),
                      key=lambda i: ("test", "val", "train").index(rows[i]["planned_split"])):
        matches = [i for i in np.flatnonzero(corr[idx - original_n] >= .985) if i in keep]
        if matches:
            rows[idx]["split"] = "excluded"
            rows[idx]["exclusion"] = "matches " + rows[matches[0]]["path"]
        else:
            keep.add(idx)
    write_csv(OUT / "manifest.csv", rows)
    print("Partition sizes", Counter(r["split"] for r in rows), flush=True)
    return rows


def initial_model(base, labels):
    model = SteelCNN(len(labels))
    state = model.state_dict()
    for key, value in base["state_dict"].items():
        if key.startswith("head.1."):
            state[key][:len(base["labels"])].copy_(value)
        else:
            state[key].copy_(value)
    model.load_state_dict(state)
    return model


def validation(rows, pred, truth):
    # Balance two sources and give each represented class equal weight within its source.
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row["source"], row["label"]), []).append(i)
    recalls = {k: float((pred[ix] == truth[ix]).float().mean()) for k, ix in groups.items()}
    return {s: float(np.mean([v for (src, _), v in recalls.items() if src == s]))
            for s in ("NEU", "X-SDD")}


def train(rows, base, labels, device):
    _, px, target = load(rows, "train", labels)
    vrows, vx, vy = load(rows, "val", labels)
    history, best = [], None
    for scheme in ("natural", "class_balanced"):
        torch.manual_seed(SEED)
        rng = torch.Generator().manual_seed(SEED)
        model = initial_model(base, labels).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=.000035)
        weights = 1.0 / target.bincount().float()[target]
        for epoch in range(1, EPOCHS + 1):
            model.train()
            if scheme == "natural":
                order = torch.randperm(len(target), generator=rng)
            else:
                order = torch.multinomial(weights, len(target), replacement=True, generator=rng)
            for idx in order.split(32):
                batch = augment(model_input(px[idx], device), strong=False)
                optim.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(batch), target[idx].to(device))
                loss.backward()
                optim.step()
            schedule.step()
            prob = probabilities(model, vx, device)
            source_scores = validation(vrows, prob.argmax(1), vy)
            score = float(np.mean(list(source_scores.values())))
            val_loss = nn.functional.nll_loss(prob.clamp_min(1e-12).log(), vy).item()
            history.append(dict(scheme=scheme, epoch=epoch, score=score, val_loss=val_loss, **source_scores))
            key = (score, -val_loss)
            if best is None or key > best:
                best = key
                checkpoint = dict(architecture="SteelCNN", format_version=1, size=96, labels=labels,
                                  scheme=scheme, epoch=epoch, selection_score=score,
                                  state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                torch.save(checkpoint, OUT / "pending.pt")
                os.replace(OUT / "pending.pt", OUT / "model.pt")
            if epoch % 5 == 0:
                print(scheme, epoch, "validation", round(score, 4), flush=True)
    write_csv(OUT / "validation.csv", history)


def evaluate(rows, base, device):
    new = torch.load(OUT / "model.pt", map_location="cpu", weights_only=True)
    labels = new["labels"]
    samples, x, truth = load(rows, "test", labels)
    pairs = [dict(source=r["source"], path=r["path"], actual=r["label"]) for r in samples]
    for name, checkpoint in (("current_6", base), ("expanded_11", new)):
        model = SteelCNN(len(checkpoint["labels"])).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        prob = probabilities(model, x, device)
        for record, values in zip(pairs, prob):
            idx = values.argmax().item()
            record[name] = checkpoint["labels"][idx]
            record[name + "_score"] = float(values[idx])
    write_csv(OUT / "test_predictions.csv", pairs)
    confusion = Counter((r["actual"], r["expanded_11"]) for r in pairs)
    write_csv(OUT / "confusion.csv", [dict(actual=l, **{k: confusion[l, k] for k in labels}) for l in labels])
    groups = {"all": pairs, "NEU": [r for r in pairs if r["source"] == "NEU"],
              "X-SDD_all": [r for r in pairs if r["source"] == "X-SDD"],
              "X-SDD_original_two": [r for r in pairs if r["source"] == "X-SDD" and r["actual"] in base["labels"]],
              "five_new_classes": [r for r in pairs if r["actual"] not in base["labels"]]}
    groups.update({f"{s}/{l}": [r for r in pairs if (r["source"], r["actual"]) == (s, l)]
                   for s, l in sorted({(r["source"], r["actual"]) for r in pairs})})
    table = {}
    for name, group in groups.items():
        compatible = all(r["actual"] in base["labels"] for r in group)
        table[name] = dict(n=len(group), expanded_correct=sum(r["actual"] == r["expanded_11"] for r in group),
                           website_correct=sum(r["actual"] == r["current_6"] for r in group) if compatible else None)
    report = dict(selected_epoch=new["epoch"], selected_scheme=new["scheme"],
                  selected_validation_score=new["selection_score"], seed=SEED,
                  train_epochs_per_candidate=EPOCHS, device=str(device), labels=labels,
                  checkpoint_sha256=hashlib.sha256((OUT / "model.pt").read_bytes()).hexdigest(), table=table)
    write_json(OUT / "metrics.json", report)
    print(report["table"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["all", "prepare", "train", "test"], default="all", nargs="?")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.action in ("all", "prepare"):
        rows = prepare()
        if args.action == "prepare":
            return
    else:
        with (OUT / "manifest.csv").open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    # A local retrain may produce different weights. The semantic order must still match.
    if base["labels"] != BASE_LABELS or base["architecture"] != "SteelCNN" or base["size"] != 96:
        raise ValueError("Expansion requires the adapted 96-pixel six-class SteelCNN in the original label order.")
    labels = base["labels"] + list(NEW_CLASSES.values())
    device = choose_device(args.device)
    if args.action in ("all", "train"):
        train(rows, base, labels, device)
    if args.action in ("all", "test"):
        evaluate(rows, base, device)


if __name__ == "__main__":
    main()
