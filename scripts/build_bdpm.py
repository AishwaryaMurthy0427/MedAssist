"""Build the French brand bridge from the downloaded files.

uv run python scripts/build_bdpm.py [snapshot folder]

Writes data/processed/kb/bdpm_brands.parquet and bdpm_report.json, and prints the French
substance names that could not be matched, most frequent first.
"""

import json
import sys
from pathlib import Path

from medassist.ingest.snapshot import RAW_ROOT, load_manifest
from medassist.kb.bdpm import build_bridge, load_seed, read_composition, read_products
from medassist.kb.ingredients import KB_DIR
from medassist.kb.match import NameIndex


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((RAW_ROOT / "bdpm").iterdir())[-1]
    products = read_products(folder / "CIS_bdpm.txt")
    compo = read_composition(folder / "CIS_COMPO_bdpm.txt")
    index = NameIndex.load(KB_DIR)
    aliases, report, unmatched = build_bridge(products, compo, index, load_seed())
    manifest = load_manifest(folder)["files"]
    report["snapshot"] = folder.name
    report["source_updated"] = next(iter(manifest.values()))["source_updated"]
    report["sha256"] = {k: v["sha256"] for k, v in manifest.items()}
    aliases.to_parquet(KB_DIR / "bdpm_brands.parquet", index=False)
    (KB_DIR / "bdpm_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    print(json.dumps(report, indent=1))
    print("most frequent unmatched substances (products):")
    for name, n in unmatched[:40]:
        print(f"  {n:5d}  {name}")


if __name__ == "__main__":
    main()
