import json
import zipfile
from pathlib import Path

import requests

from medassist.ingest.snapshot import download, snapshot_dir

INDEX_URL = "https://api.fda.gov/download.json"


def list_partitions():
    """Return (export_date, partitions) for the drug label endpoint."""
    info = requests.get(INDEX_URL, timeout=60).json()["results"]["drug"]["label"]
    return info["export_date"], info["partitions"]


def download_labels(day=None):
    export_date, parts = list_partitions()
    folder = snapshot_dir("openfda_label", day or export_date)
    for p in parts:
        print("fetching", p["file"], flush=True)
        download(
            p["file"], folder, source_updated=export_date, expected_size=float(p["size_mb"]) * 2**20
        )
    return folder


def iter_records(folder):
    """Yield label records one at a time from the zipped partitions."""
    for path in sorted(Path(folder).glob("drug-label-*.json.zip")):
        with zipfile.ZipFile(path) as z:
            with z.open(z.namelist()[0]) as f:
                yield from json.load(f)["results"]


if __name__ == "__main__":
    print(download_labels())
