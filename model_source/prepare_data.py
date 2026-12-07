"""Fetch both image archives and prepare NEU-DET labels and splits."""

import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from data_sources import NEU_URL, NEU_SHA256, XSDD_URL, XSDD_SHA256, get_archive

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARCHIVE = DATA / "raw" / "neu_det.zip"
SEED = 42


def write_csv(name, rows, fields):
    with (DATA / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_records():
    images = DATA / "images"
    images.mkdir(exist_ok=True)
    records, excluded, seen = [], [], {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for path in sorted(k for k in archive.namelist() if k.endswith(".jpg")):
            stem = Path(path).stem
            payload = archive.read(path)
            with Image.open(io.BytesIO(payload)) as image:
                gray = image.convert("L")
                assert gray.size == (200, 200)
                digest = hashlib.sha256(gray.tobytes()).hexdigest()
                thumb = np.asarray(gray.resize((16, 16), Image.Resampling.BOX), dtype=np.int16)
            if digest in seen:
                excluded.append([stem, seen[digest]])
                continue
            seen[digest] = stem
            annotation = ET.fromstring(archive.read(f"NEU-DET/ANNOTATIONS/{stem}.xml"))
            boxes, difficult = [], []
            for obj in annotation.findall("object"):
                label = obj.findtext("name")
                x, y, xmax, ymax = [int(obj.findtext("bndbox/" + key))
                                    for key in ("xmin", "ymin", "xmax", "ymax")]
                assert 1 <= x < xmax <= 200 and 1 <= y < ymax <= 200
                boxes.append([x-1, y-1, xmax, ymax, label])
                difficult.append(obj.findtext("difficult") == "1")
            labels = {box[-1] for box in boxes}
            primary = stem.rsplit("_", 1)[0]
            assert primary in labels
            dest = images / (stem + ".jpg")
            dest.write_bytes(payload)
            records.append(dict(path=dest.relative_to(ROOT).as_posix(), label=primary,
                                single=len(labels) == 1, thumbnail=thumb, sha256=digest,
                                boxes_json=json.dumps(boxes), difficult_json=json.dumps(difficult)))
    return records, excluded


def assign_splits(records):
    # Group extremely similar thumbnails before splitting. Identical pixels were removed above.
    # This guards against obvious copies; the source does not give plate/batch identifiers.
    parents = list(range(len(records)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    thumbs = np.stack([r["thumbnail"] for r in records])
    for i in range(1, len(records)):
        deltas = np.abs(thumbs[:i] - thumbs[i]).mean(axis=(1, 2))
        for j in np.flatnonzero(deltas <= 2.0):
            parents[root(i)] = root(int(j))
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[root(i)].append(record)
    strata = defaultdict(list)
    for cluster in groups.values():
        key = Counter((r["label"], r["single"]) for r in cluster).most_common(1)[0][0]
        strata[key].append(cluster)
    rng = random.Random(SEED)
    for key in sorted(strata):
        clusters = strata[key]
        rng.shuffle(clusters)
        total = sum(map(len, clusters))
        counts = Counter()
        for cluster in sorted(clusters, key=len, reverse=True):
            targets = {"train": .70 * total, "val": .15 * total, "test": .15 * total}
            split = max(targets, key=lambda s: targets[s] - counts[s])
            for r in cluster:
                r["split"] = split
            counts[split] += len(cluster)
    return sum(len(v) > 1 for v in groups.values())


def main():
    get_archive(ARCHIVE, NEU_URL, NEU_SHA256)
    get_archive(DATA / "raw/x_sdd.zip", XSDD_URL, XSDD_SHA256)
    records, excluded = load_records()
    near_groups = assign_splits(records)
    single = [r for r in records if r["single"]]
    write_csv("manifest.csv", single, ["path", "label", "split", "sha256"])
    write_csv("detection_manifest.csv", records, ["path", "split", "boxes_json", "difficult_json"])
    summary = dict(archive_sha256=NEU_SHA256, download=NEU_URL, split_seed=SEED,
                   removed_pixel_duplicates=excluded, near_duplicate_groups=near_groups,
                   mixed_label_images=len(records)-len(single),
                   classification=dict(Counter(r["split"] for r in single)),
                   detection=dict(Counter(r["split"] for r in records)),
                   boxes=sum(len(json.loads(r["boxes_json"])) for r in records))
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
