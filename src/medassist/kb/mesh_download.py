from datetime import date

from medassist.ingest.snapshot import download, snapshot_dir

URL = "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2027.xml"
SOURCE_UPDATED = "2026-12-01"  # last-modified date of the file on the NLM server


def download_mesh(day=None):
    folder = snapshot_dir("mesh", day or date.today().isoformat())
    return download(URL, folder, source_updated=SOURCE_UPDATED)


if __name__ == "__main__":
    print(download_mesh())
