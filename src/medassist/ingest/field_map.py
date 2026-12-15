"""Render docs/data_field_map.md from field_stats.json (written by build_tables)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

KEY_FIELDS = [
    "boxed_warning", "contraindications", "drug_interactions", "warnings", "warnings_and_cautions",
    "precautions", "pregnancy", "nursing_mothers", "pediatric_use", "geriatric_use",
    "use_in_specific_populations", "adverse_reactions", "indications_and_usage",
    "dosage_and_administration", "active_ingredient", "spl_unclassified_section",
    "spl_product_data_elements",
]  # fmt: skip
OPENFDA_FIELDS = [
    "generic_name", "brand_name", "substance_name", "rxcui", "unii", "product_type", "route",
    "pharm_class_epc", "pharm_class_moa", "pharm_class_cs", "pharm_class_pe",
]  # fmt: skip


def table(rows, header):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def render(stats_path, snapshot, ddi_levels):
    s = json.loads(Path(stats_path).read_text())
    n = s["records"]
    pct = lambda c: f"{c / n:.1%}"  # noqa: E731
    top = s["top_level_presence"]
    of = s["openfda_presence"]
    no_of = s["product_types"].get("(no openfda)", 0)

    out = [f"# Data field map\n\nMeasured on the openFDA drug label snapshot {snapshot}: {n:,} records, "
           f"{s['unique_set_ids']:,} distinct set_id values.\n"]  # fmt: skip
    out.append("## Label fields the engines care about\n")
    out.append(table([(k, f"{top.get(k, 0):,}", pct(top.get(k, 0))) for k in KEY_FIELDS],
                     ["field", "records with text", "share"]))  # fmt: skip
    out.append("\n## The openfda block\n")
    out.append(f"{no_of:,} records ({pct(no_of)}) have no `openfda` block at all, so they have no "
               "generic name, brand name, RxCUI or pharmacologic class from that source. They still "
               "carry label text (see the table above), so ingredient names for them have to come "
               "from `active_ingredient` or `spl_product_data_elements`.\n")  # fmt: skip
    out.append(table([(k, f"{of.get(k, 0):,}", pct(of.get(k, 0))) for k in OPENFDA_FIELDS],
                     ["openfda field", "records", "share of all records"]))  # fmt: skip
    out.append("\n## Product types\n")
    out.append(table([(k, f"{v:,}", pct(v)) for k, v in sorted(s["product_types"].items(), key=lambda x: -x[1])],
                     ["product_type", "records", "share"]))  # fmt: skip
    out.append("\n## Old-format labels\n")
    out.append(f"{s['no_named_safety_section']:,} records ({pct(s['no_named_safety_section'])}) have none of "
               "boxed_warning, contraindications, warnings, warnings_and_cautions or precautions. "
               f"Of these, {s['legacy_unclassified_only']:,} have text only in `spl_unclassified_section`.\n")  # fmt: skip
    out.append("## Text length (characters, 10th / 50th / 90th percentile, non-empty sections)\n")
    out.append(
        table([(k, *v) for k, v in s["length_percentiles"].items()], ["field", "p10", "p50", "p90"])
    )
    out.append("\n## Other notes\n")
    out.append("- Every text field is a list of strings; they are joined with a blank line.\n"
               "- Fields ending in `_table` hold table text and are not loaded.\n"
               "- `effective_time` is YYYYMMDD in all but a handful of records (see the ingest log).\n"
               "- There are no duplicate set_id values in the snapshot, so each label appears once.\n")  # fmt: skip
    out.append("## DDInter 2.0 CSV files\n")
    out.append("Five columns: `DDInterID_A`, `Drug_A`, `DDInterID_B`, `Drug_B`, `Level`. There are no "
               "mechanism or management columns in the downloadable files. The download page offers "
               "eight files, one per ATC letter (A, B, D, H, L, P, R, V). The same pair appears in "
               "either order and under both drugs' files, so pairs are de-duplicated on the unordered "
               "pair of DDInter ids.\n")  # fmt: skip
    out.append(table(ddi_levels, ["Level", "pairs after de-duplication"]))
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    stats, snap = sys.argv[1], sys.argv[2]
    levels = json.loads(sys.argv[3])
    path = ROOT / "docs" / "data_field_map.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(stats, snap, levels))
    print(path)
