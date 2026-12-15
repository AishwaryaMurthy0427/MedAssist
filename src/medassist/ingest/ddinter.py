from datetime import date

from medassist.ingest.snapshot import download, snapshot_dir

BASE = "https://ddinter2.scbdd.com/static/media/download/ddinter_downloads_code_{}.csv"
CODES = "ABDHLPRV"  # the ATC letters the download page offers
SITE_UPDATED = "2024-05-14"  # release date shown on the site


def download_ddinter(day=None):
    folder = snapshot_dir("ddinter", day or date.today().isoformat())
    for code in CODES:
        download(BASE.format(code), folder, source_updated=SITE_UPDATED)
    return folder


if __name__ == "__main__":
    print(download_ddinter())
