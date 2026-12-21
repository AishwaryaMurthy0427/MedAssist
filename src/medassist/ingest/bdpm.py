"""Download the French public medicine database files used for the brand-name bridge."""

from datetime import date

from medassist.ingest.snapshot import download, snapshot_dir

BASE = "https://base-donnees-publique.medicaments.gouv.fr/download/file/"
FILES = {
    "CIS_bdpm.txt": 3100 * 1024,  # products: code, name, form, route, status
    "CIS_COMPO_bdpm.txt": 2661 * 1024,  # composition: code, substance, strength, role
}
SITE_UPDATED = "2026-11-30"  # "Derniere mise a jour" shown on the download page


def download_bdpm(day=None):
    folder = snapshot_dir("bdpm", day or date.today().isoformat())
    for name, size in FILES.items():
        download(BASE + name, folder, source_updated=SITE_UPDATED, expected_size=size)
    return folder


if __name__ == "__main__":
    print(download_bdpm())
