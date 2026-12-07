"""Adapt the original six-class CNN. Fit/select on train/val, then score frozen checkpoints."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import zipfile
from collections import Counter
from shutil import copyfile

import numpy as np
from PIL import Image
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from data_sources import XSDD_SHA256, SHARED_LABELS, verify_archive
from vision import SteelCNN, read_image, model_input, choose_device

OUT = HERE / "results"
OLD = ROOT / "results/model.pt"
SEED = 73
EPOCHS = 18
# All three controls start at the original checkpoint and run the same number of optimizer updates.
RUNS = ("neu_aug", "mixed_basic", "mixed_aug")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def thumb_from(image):
    # Normalized thumbnail correlation catches near-copies despite brightness changes.
    arr = np.asarray(image.convert("L").resize((24, 24), Image.Resampling.BOX), dtype=np.float32)
    arr -= np.mean(arr)
    return arr / max(float(np.linalg.norm(arr)), 1e-6)


def build_manifest():
    rows, thumbs = [], []
    with (ROOT / "data/manifest.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            with Image.open(ROOT / row["path"]) as im:
                thumbs.append(thumb_from(im))
            rows.append(dict(source="NEU", path=row["path"], label=row["label"], split=row["split"],
                             planned_split=row["split"], exclusion=""))
    neu_n = len(rows)
    path = ROOT / "data/raw/x_sdd.zip"
    verify_archive(path, XSDD_SHA256)
    with zipfile.ZipFile(path) as archive:
        for source_class, label in SHARED_LABELS.items():
            members = [name for name in archive.namelist() if PurePosixPath(name).parent.name == source_class
                       and PurePosixPath(name).suffix.lower() in {".png", ".jpg"}]
            members.sort(key=lambda name: int(PurePosixPath(name).stem))
            for idx, member in enumerate(members):
                # Consecutive filename ranges stay together. Source IDs are not verified coil IDs.
                split = "train" if idx < int(.65*len(members)) else "val" if idx < int(.8*len(members)) else "test"
                with Image.open(io.BytesIO(archive.read(member))) as im:
                    thumbs.append(thumb_from(im))
                rows.append(dict(source="X-SDD", path=member, label=label, split=split,
                                 planned_split=split, exclusion=""))

    # Highest-priority rows: all NEU rows (their division was already frozen), followed by X-SDD
    # test, val and train. Drop a near-duplicate X-SDD row in a lower-priority split. Whole-image
    # checks cover identical layouts and flips but cannot prove that plates/batches are independent.
    order = list(range(neu_n)) + sorted(range(neu_n, len(rows)),
                                        key=lambda i: ("test", "val", "train").index(rows[i]["split"]))
    all_thumbs = np.stack(thumbs)
    forward = all_thumbs.reshape(len(rows), -1)
    similarities = np.full((len(rows)-neu_n, len(rows)), -1.0, dtype=np.float32)
    for x in (all_thumbs[neu_n:], all_thumbs[neu_n:, ::-1], all_thumbs[neu_n:, :, ::-1], all_thumbs[neu_n:, ::-1, ::-1]):
        similarities = np.maximum(similarities, x.reshape(len(x), -1) @ forward.T)
    kept_set = set()
    for idx in order:
        if idx >= neu_n:
            copies = [k for k in np.flatnonzero(similarities[idx-neu_n] >= .985) if k in kept_set]
            if copies:
                rows[idx]["split"] = "excluded"
                rows[idx]["exclusion"] = "near duplicate: " + rows[copies[0]]["path"]
                continue
        kept_set.add(idx)
    return rows


def load(rows, subset, labels):
    selected = [row for row in rows if row["split"] == subset]
    pixels = []
    with zipfile.ZipFile(ROOT / "data/raw/x_sdd.zip") as archive:
        for row in selected:
            path = ROOT / row["path"] if row["source"] == "NEU" else io.BytesIO(archive.read(row["path"]))
            pixels.append(read_image(path, 96))
    targets = torch.tensor([labels.index(r["label"]) for r in selected], dtype=torch.long)
    return selected, torch.stack(pixels), targets


def augment(pixels, strong):
    # Geometry is label preserving for the selected defect types. Work on images only.
    if torch.rand(()).item() < .5:
        pixels = pixels.flip((2,))
    if torch.rand(()).item() < .5:
        pixels = pixels.flip((3,))
    if strong:
        if torch.rand(()).item() < .5:
            pixels = pixels.transpose(2, 3)
        shape = (len(pixels), 1, 1, 1)
        draws = lambda: torch.rand(shape, device=pixels.device)
        mean = pixels.mean(dim=(2, 3), keepdim=True)
        pixels = (pixels - mean) * (0.55 + 1.15 * draws()) + mean + 0.45*(draws() - .5)
        # Some source photos show a dark scratch, others a bright streak.
        pixels = torch.where(draws() < .30, -pixels, pixels)
    return pixels.clamp(-1, 1)


@torch.inference_mode()
def probabilities(model, pixels, device):
    model.eval()
    return torch.cat([model(model_input(batch, device)).softmax(dim=1).cpu() for batch in pixels.split(64)])


def validation_scores(samples, labels, prob, truth):
    correct = prob.argmax(1).eq(truth).numpy()
    is_neu = np.array([r["source"] == "NEU" for r in samples])
    x_recalls = [correct[(~is_neu) & (truth.numpy() == labels.index(label))].mean() for label in SHARED_LABELS.values()]
    return float(correct[is_neu].mean()), float(np.mean(x_recalls))


def fit(rows, original, device, variant):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = SteelCNN(len(original["labels"])).to(device)
    model.load_state_dict(original["state_dict"])
    samples, px, target = load(rows, "train", original["labels"])
    valrows, valpx, valtarget = load(rows, "val", original["labels"])
    neu_idx = torch.tensor([i for i, s in enumerate(samples) if s["source"] == "NEU"])
    x_idx = {label: torch.tensor([i for i, s in enumerate(samples) if s["source"] == "X-SDD" and s["label"] == label])
             for label in SHARED_LABELS.values()}
    # Each update sees 32 inputs. The mixed versions replace 8 NEU inputs with 4 from each
    # target class. Oversampling is from training rows only.
    generator = torch.Generator().manual_seed(SEED)
    steps = (len(neu_idx) + 23) // 24
    opt = torch.optim.AdamW(model.parameters(), lr=.00035, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.000025)
    best, history = None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        for _ in range(steps):
            n = 32 if variant == "neu_aug" else 24
            ids = [neu_idx[torch.randint(len(neu_idx), (n,), generator=generator)]]
            if variant != "neu_aug":
                ids.extend(indices[torch.randint(len(indices), (4,), generator=generator)] for indices in x_idx.values())
            idx = torch.cat(ids)
            batch = augment(model_input(px[idx], device), variant != "mixed_basic")
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch), target[idx].to(device))
            loss.backward()
            opt.step()
        scheduler.step()
        neu, external = validation_scores(valrows, original["labels"], probabilities(model, valpx, device), valtarget)
        # Same selection criterion for adaptation and controls; no test rows are ever loaded here.
        key = (round((neu + external)/2., 10), round(neu, 10))
        history.append(dict(epoch=epoch, neu_accuracy=neu, xsdd_two_class_mean_recall=external, selection_score=key[0]))
        if best is None or key > best:
            best = key
            checkpoint = {k:v for k,v in original.items() if k != "state_dict"}
            checkpoint["state_dict"] = {k:w.detach().cpu().clone() for k,w in model.state_dict().items()}
            checkpoint["adaptation"] = dict(variant=variant, epoch=epoch, seed=SEED, selection_score=key[0])
        print(f"{variant} {epoch:2d}/{EPOCHS}  NEU val {neu:.3f}  X-SDD val mean recall {external:.3f}", flush=True)
    dest = OUT / f"{variant}.pt"
    temp = dest.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    os.replace(temp, dest)
    write_csv(OUT / f"{variant}_history.csv", history)


def evaluate(rows, original, device):
    labels = original["labels"]
    samples, px, truth = load(rows, "test", labels)
    scored = [{k:r[k] for k in ("source", "path", "label")} for r in samples]
    results = {}
    for name in ("original", *RUNS):
        ck = original if name == "original" else torch.load(
            OUT / f"{name}.pt", map_location="cpu", weights_only=True)
        model = SteelCNN(len(labels)).to(device)
        model.load_state_dict(ck["state_dict"])
        prob = probabilities(model, px, device)
        pred = prob.argmax(1)
        result = {}
        for source in ("NEU", "X-SDD"):
            ids = [i for i,r in enumerate(samples) if r["source"] == source]
            cm = torch.bincount(truth[ids]*len(labels) + pred[ids], minlength=len(labels)**2).reshape(len(labels),len(labels))
            result[source] = dict(correct=int(cm.diag().sum()), total=len(ids), accuracy=float(cm.diag().sum())/len(ids),
                                  confusion=cm.tolist(), class_order=labels,
                                  correct_by_label={l:[int(cm[j,j]),int(cm[j].sum())] for j,l in enumerate(labels) if cm[j].sum()})
        for i, r in enumerate(scored):
            r[name] = labels[int(pred[i])]
            r[name+"_score"] = round(float(prob[i,pred[i]]),7)
        results[name] = result
    write_json(OUT / "test_metrics.json", results)
    write_csv(OUT / "paired_test_predictions.csv", scored)
    for name,r in results.items():
        print(name, {s:v["correct_by_label"] for s,v in r.items()}, flush=True)


def release():
    # Original planned scientific candidate: mixed_aug. For the website, rank the two
    # mixed-source fits using validation only. Preserve both checkpoints and all evaluations.
    summaries = {}
    for variant in ("mixed_basic", "mixed_aug"):
        with (OUT / f"{variant}_history.csv").open(encoding="utf-8",newline="") as handle:
            best = max(csv.DictReader(handle), key=lambda r:(float(r["selection_score"]),float(r["neu_accuracy"])))
        summaries[variant] = dict(epoch=int(best["epoch"]), neu_accuracy=float(best["neu_accuracy"]),
                                  xsdd_mean_recall=float(best["xsdd_two_class_mean_recall"]),
                                  score=float(best["selection_score"]))
    winner = max(summaries,key=lambda k:(summaries[k]["score"], summaries[k]["neu_accuracy"], k=="mixed_basic"))
    path = OUT / f"{winner}.pt"
    staged = OUT / "model.pt.tmp"
    copyfile(path, staged)
    os.replace(staged, OUT / "model.pt")
    write_json(OUT / "release.json", dict(
        deployed=winner, prespecified_experiment="mixed_aug", validation=summaries,
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        decision_timing="The first NEU/X-SDD held-out results had been viewed when deployment was chosen. "
                        "The separate MVTec check occurred after the deployment choice."))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "train", "test", "release", "all"], default="all", nargs="?")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = choose_device(args.device)
    manifest = OUT / "manifest.csv"
    if args.action in ("prepare","all"):
        rows = build_manifest()
        write_csv(manifest, rows)
        print(sorted(Counter((r["source"],r["label"],r["split"]) for r in rows if r["source"]=="X-SDD").items()), flush=True)
        if args.action == "prepare":
            return
    else:
        with manifest.open(encoding="utf-8",newline="") as handle:
            rows = list(csv.DictReader(handle))
    ck = torch.load(OLD, map_location="cpu", weights_only=True)
    if args.action in ("train","all"):
        for name in RUNS:
            fit(rows,ck,device,name)
    if args.action in ("train","release","all"):
        release()
    if args.action in ("test","all"):
        evaluate(rows,ck,device)


if __name__ == "__main__":
    main()
