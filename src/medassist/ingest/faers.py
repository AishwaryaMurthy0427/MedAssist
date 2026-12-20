"""Download the FDA quarterly adverse event report files (ASCII, $-separated tables)."""

import sys
from datetime import date

from medassist.ingest.snapshot import download, snapshot_dir

BASE = "https://fis.fda.gov/content/Exports/faers_ascii_{}.zip"
# The letter case of the quarter marker differs between files on the download page.
QUARTERS = {
    "2023q1": "2023q1", "2023q2": "2023q2", "2023q3": "2023Q3", "2023q4": "2023Q4",
    "2024q1": "2024q1", "2024q2": "2024q2", "2024q3": "2024q3", "2024q4": "2024Q4",
    "2025q1": "2025q1", "2025q2": "2025q2", "2025q3": "2025q3", "2025q4": "2025Q4",
}  # fmt: skip


def download_faers(day=None, quarters=None):
    folder = snapshot_dir("faers", day or date.today().isoformat())
    for key in quarters or QUARTERS:
        download(BASE.format(QUARTERS[key]), folder)
        print("done", key, flush=True)
    return folder


if __name__ == "__main__":
    print(download_faers(quarters=sys.argv[1:] or None))
