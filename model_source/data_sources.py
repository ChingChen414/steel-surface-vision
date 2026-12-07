"""Download the two author-distributed archives, or validate local copies."""

from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


NEU_URL = "https://drive.usercontent.google.com/download?id=1qrdZlaDi272eA79b0uCwwqPrm2Q_WI3k&export=download&confirm=t"
NEU_SHA256 = "cf04bb0b05d364f23e05031b191b20b908a0e5eb11466df74ee7fba98ec835d5"
XSDD_URL = "https://codeload.github.com/Fighter20092392/X-SDD-A-New-benchmark/zip/adf880814dbd365c73fc3643019272b5637fecc2"
XSDD_SHA256 = "7ddbb1168e406a03aace6e62558026b89da214dce15aa714af5fbc1a06fd7e07"
SHARED_LABELS = {"slag inclusion": "inclusion", "surface scratch": "scratches"}


def verify_archive(path, expected_sha256):
    with path.open("rb") as archive:
        digest = sha256()
        for block in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Archive checksum mismatch at {path}. Expected SHA-256 {expected_sha256}.")


def get_archive(path, url, expected_sha256):
    if path.is_file():
        verify_archive(path, expected_sha256)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        pending = Path(output.name)
    try:
        print(f"Downloading {path.name} from {url}", flush=True)
        with urlopen(url, timeout=120) as response, pending.open("wb") as output:
            copyfileobj(response, output)
        verify_archive(pending, expected_sha256)
        pending.replace(path)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Could not obtain {path.name}. Manually place the author's original ZIP at {path} "
                           f"and run preparation again. See the dataset links in README.md.") from error
    finally:
        pending.unlink(missing_ok=True)
