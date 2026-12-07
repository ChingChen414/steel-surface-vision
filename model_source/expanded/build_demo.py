"""Export the eleven-class PyTorch checkpoint and build a standalone offline classifier."""

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE / "improved"))
from export_browser import export


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}; check the current site template.")
    return text.replace(old, new)


def data_url(mime, content):
    return "data:" + mime + ";base64," + base64.b64encode(content).decode("ascii")


def build_offline(site):
    def read(name):
        return (site / name).read_text(encoding="utf-8-sig")

    page = read("index.html")
    policy = ("default-src 'none'; img-src data: blob:; style-src 'unsafe-inline'; "
              "script-src 'unsafe-inline'; worker-src blob:; connect-src 'none'; "
              "base-uri 'none'; form-action 'none'")
    page = replace_once(page, '<meta charset="utf-8">', '<meta charset="utf-8">\n  '
                        + f'<meta http-equiv="Content-Security-Policy" content="{policy}">')
    page = replace_once(page, '<link rel="stylesheet" href="./styles.css">',
                        '<style>\n' + read("styles.css") + '</style>')
    sample_images = re.findall(r'src="(\./assets/[a-zA-Z0-9_-]+\.jpg)"', page)
    if not sample_images:
        raise ValueError("The site template has no sample photos.")
    for name in sample_images:
        page = replace_once(page, f'src="{name}"', 'src="' + data_url("image/jpeg", (site / name).read_bytes()) + '"')
    credits = read("assets/CREDITS.txt") + "\n\n" + read("assets/X-SDD-LICENSE.txt")
    page = replace_once(page, 'href="./assets/CREDITS.txt"', 'download="X-SDD-credits-and-license.txt" href="'
                        + data_url("text/plain;charset=utf-8", credits.encode()) + '"')

    # Keep inference identical: only the online asset loader is replaced with embedded weights.
    model = json.loads(read("model/model.json"))
    weights = (site / "model/weights.bin").read_bytes()
    if hashlib.sha256(weights).hexdigest() != model["weightsSHA256"]:
        raise ValueError("Exported weights do not match model/model.json.")
    kernel = read("model/kernel.mjs").replace("export function ", "function ")
    loader = ("let cachedModel;\nasync function loadModel() {\n"
              + "  const model = " + json.dumps(model, separators=(",", ":")) + ";\n"
              + '  const bytes = Uint8Array.from(atob("' + base64.b64encode(weights).decode("ascii")
              + '"), c => c.charCodeAt(0));\n'
              + "  return {model, weights: new Float32Array(bytes.buffer)};\n}\n")
    worker_parts = read("model/worker.mjs").split("self.onmessage =")
    if len(worker_parts) != 2:
        raise ValueError("Cannot find the shared worker inference handler.")
    worker = kernel + "\n" + loader + "\nself.onmessage =" + worker_parts[1]
    adapter = read("inference.js").replace("export async function ", "async function ")
    adapter = replace_once(adapter,
                           'worker = new Worker(new URL("./model/worker.mjs", import.meta.url), { type: "module" });',
                           'const url = URL.createObjectURL(new Blob([document.getElementById("embedded-worker").textContent], {type: "text/javascript"}));\n'
                           '  worker = new Worker(url);\n  URL.revokeObjectURL(url);')
    app = replace_once(read("app.js"), 'import { predictImage } from "./inference.js";', "")
    if "</script" in (worker + adapter + app).lower():
        raise ValueError("The site contains a script terminator that cannot be safely inlined.")
    scripts = ('<script id="embedded-worker" type="text/plain">' + worker + '</script>\n'
               '<script type="module">' + adapter + "\n" + app + '</script>')
    return replace_once(page, '<script type="module" src="./app.js"></script>', scripts)


def main():
    # The local workspace keeps the site under site/; the public repository serves its root.
    default_site = SOURCE / "site" if (SOURCE / "site/index.html").is_file() else SOURCE.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, default=default_site,
                        help="Directory containing the English site template and sample assets")
    args = parser.parse_args()
    site = args.site_dir.resolve()
    checkpoint = HERE / "results/model.pt"
    metrics = json.loads((HERE / "results/metrics.json").read_text(encoding="utf-8"))
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if len(metrics["labels"]) != 11 or checkpoint_sha != metrics["checkpoint_sha256"]:
        raise ValueError("Expected the eleven-class checkpoint evaluated in expanded/results/metrics.json.")
    export(checkpoint, site / "model")
    config = json.loads((site / "model/model.json").read_text(encoding="utf-8"))
    if config["checkpointSHA256"] != checkpoint_sha or config["labels"] != metrics["labels"]:
        raise ValueError("Export class order or checkpoint hash differs from the evaluation record.")
    page = build_offline(site)
    standalone = site / "offline/Steel_Vision_Offline.html"
    standalone.parent.mkdir(parents=True, exist_ok=True)
    standalone.write_text(page, encoding="utf-8", newline="\n")
    if site == SOURCE / "site":
        (HERE / "Steel_Vision_11_Offline.html").write_bytes(standalone.read_bytes())
    print(f"Built {standalone} ({standalone.stat().st_size:,} bytes). Checkpoint SHA-256 {checkpoint_sha}")


if __name__ == "__main__":
    main()
