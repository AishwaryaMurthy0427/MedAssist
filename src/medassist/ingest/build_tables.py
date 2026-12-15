"""Turn the raw label partitions into Parquet files and a field statistics file."""

import gc
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
INTERIM = ROOT / "data" / "interim"

CLASS_KEYS = ["pharm_class_epc", "pharm_class_moa", "pharm_class_cs", "pharm_class_pe"]
NAMED_SECTIONS = [
    "boxed_warning",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "precautions",
]


def as_text(value):
    if isinstance(value, list):
        return "\n\n".join(str(v) for v in value if v)
    return str(value or "")


def label_row(rec):
    o = rec.get("openfda", {})
    row = {
        "set_id": rec["set_id"],
        "id": rec["id"],
        "version": rec.get("version"),
        "effective_time": rec.get("effective_time"),
        "has_openfda": bool(o),
        "product_type": "; ".join(o.get("product_type", [])),
        "generic_name": "; ".join(o.get("generic_name", [])),
        "brand_name": "; ".join(o.get("brand_name", [])),
        "substance_name": "; ".join(o.get("substance_name", [])),
        "rxcui": json.dumps(o.get("rxcui", [])),
        "route": "; ".join(o.get("route", [])),
    }
    for key in CLASS_KEYS:
        row[key] = json.dumps(o.get(key, []))
    return row


def build(folder):
    folder = Path(folder)
    out = INTERIM / "labels" / folder.name
    out.mkdir(parents=True, exist_ok=True)

    top = Counter()
    open_fields = Counter()
    types = Counter()
    lengths = defaultdict(list)
    n = no_named = legacy = 0
    seen_ids = Counter()

    for path in sorted(folder.glob("drug-label-*.json.zip")):
        with zipfile.ZipFile(path) as z:
            records = json.load(z.open(z.namelist()[0]))["results"]
        labels, sections, names = [], [], []
        for rec in records:
            n += 1
            seen_ids[rec["set_id"]] += 1
            o = rec.get("openfda", {})
            top.update(k for k, v in rec.items() if k != "openfda" and v)
            open_fields.update(k for k, v in o.items() if v)
            types[(o.get("product_type") or ["(no openfda)"])[0]] += 1
            if not any(rec.get(k) for k in NAMED_SECTIONS):
                no_named += 1
                if rec.get("spl_unclassified_section"):
                    legacy += 1
            labels.append(label_row(rec))
            for key, value in rec.items():
                if key == "openfda" or key.endswith("_table") or not isinstance(value, list):
                    continue
                if key in ("set_id", "id", "version", "effective_time"):
                    continue
                text = as_text(value)
                if text:
                    sections.append({"set_id": rec["set_id"], "section": key, "text": text})
                    if key in (
                        "boxed_warning",
                        "contraindications",
                        "drug_interactions",
                        "warnings",
                    ):
                        lengths[key].append(len(text))
            for kind in ("generic_name", "brand_name", "substance_name"):
                for name in o.get(kind, []):
                    names.append({"set_id": rec["set_id"], "name_type": kind, "name": name})
        tag = path.name.split("-")[2]
        pq.write_table(pa.Table.from_pylist(labels), out / f"labels-{tag}.parquet")
        pq.write_table(pa.Table.from_pylist(sections), out / f"sections-{tag}.parquet")
        if names:
            pq.write_table(pa.Table.from_pylist(names), out / f"names-{tag}.parquet")
        print("done", path.name, n, flush=True)
        del records, labels, sections, names
        gc.collect()

    stats = {
        "records": n,
        "unique_set_ids": len(seen_ids),
        "duplicate_set_ids": sum(1 for c in seen_ids.values() if c > 1),
        "top_level_presence": dict(top),
        "openfda_presence": dict(open_fields),
        "product_types": dict(types),
        "no_named_safety_section": no_named,
        "legacy_unclassified_only": legacy,
        "length_percentiles": {
            k: [sorted(v)[int(len(v) * q)] for q in (0.1, 0.5, 0.9)]
            for k, v in lengths.items()
            if v
        },
    }
    (out / "field_stats.json").write_text(json.dumps(stats, indent=2))
    return out


if __name__ == "__main__":
    import sys

    print(build(sys.argv[1]))
