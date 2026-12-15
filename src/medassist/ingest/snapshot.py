import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import requests

RAW_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw"
CHUNK = 1024 * 1024


def snapshot_dir(source, day):
    path = RAW_ROOT / source / day
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def load_manifest(folder):
    path = folder / "MANIFEST.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"files": {}}


def save_manifest(folder, manifest):
    (folder / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def download(url, folder, source_updated=None, expected_size=None):
    """Download url into folder, resuming a partial file. Records it in MANIFEST.json."""
    name = url.rsplit("/", 1)[-1]
    target = folder / name
    manifest = load_manifest(folder)
    entry = manifest["files"].get(name)
    if entry and target.exists() and target.stat().st_size == entry["size"]:
        return target

    part = target.with_suffix(target.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code == 416:  # partial file is already complete
            start = 0
            part.unlink()
            return download(url, folder, source_updated, expected_size)
        r.raise_for_status()
        if start and r.status_code != 206:
            start = 0
        with open(part, "ab" if start else "wb") as f:
            for block in r.iter_content(CHUNK):
                f.write(block)
    part.replace(target)

    size = target.stat().st_size
    if expected_size and abs(size - expected_size) > 0.05 * expected_size:
        raise ValueError(f"{name}: got {size} bytes, expected about {expected_size}")
    manifest["files"][name] = {
        "url": url,
        "size": size,
        "sha256": sha256_of(target),
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_updated": source_updated,
    }
    save_manifest(folder, manifest)
    return target
