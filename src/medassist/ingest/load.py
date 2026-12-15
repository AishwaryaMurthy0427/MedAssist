"""Build data/processed/medassist.duckdb from the interim Parquet and the DDInter CSVs."""

import glob
import sys
from pathlib import Path

import duckdb
import pandas as pd

from medassist.ingest.schemas import (
    check_date_rate,
    check_text_rate,
    ddi_schema,
    labels_schema,
    sections_schema,
)

ROOT = Path(__file__).resolve().parents[3]
DB = ROOT / "data" / "processed" / "medassist.duckdb"


def read_ddinter(folder):
    frames = [
        pd.read_csv(f)
        for f in sorted(glob.glob(str(Path(folder) / "ddinter_downloads_code_*.csv")))
    ]
    df = pd.concat(frames, ignore_index=True)
    df.columns = ["id_a", "drug_a", "id_b", "drug_b", "level"]
    # the same pair shows up under both drugs' ATC files, in either order
    swap = df["id_a"] > df["id_b"]
    df.loc[swap, ["id_a", "drug_a", "id_b", "drug_b"]] = df.loc[
        swap, ["id_b", "drug_b", "id_a", "drug_a"]
    ].to_numpy()
    return df.drop_duplicates(["id_a", "id_b"]).reset_index(drop=True)


def load(label_dir, ddinter_dir, db=DB):
    label_dir = Path(label_dir)
    folder = label_dir.as_posix()
    db = Path(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    con.execute(f"CREATE TABLE labels AS SELECT * FROM read_parquet('{folder}/labels-*.parquet')")
    con.execute(
        f"CREATE TABLE label_sections AS SELECT * FROM read_parquet('{folder}/sections-*.parquet')"
    )
    con.execute(
        f"CREATE TABLE ingredients_raw AS SELECT * FROM read_parquet('{folder}/names-*.parquet')"
    )
    ddi = read_ddinter(ddinter_dir)
    ddi_schema.validate(ddi, lazy=True)
    con.register("ddi_df", ddi)
    con.execute("CREATE TABLE ddi_pairs AS SELECT * FROM ddi_df")

    labels = con.execute(
        "SELECT set_id, id, effective_time, has_openfda, generic_name FROM labels"
    ).df()
    labels_schema.validate(labels, lazy=True)
    print("labels with a non-8-digit effective_time:", len(check_date_rate(labels)))
    sections = con.execute(
        "SELECT set_id, section, length(trim(text)) AS n_chars FROM label_sections"
    ).df()
    sections_schema.validate(sections, lazy=True)
    for section, minimum in (("indications_and_usage", 0.8), ("contraindications", 0.2)):
        print(section, f"{check_text_rate(sections, section, minimum, len(labels)):.1%}")
    con.close()
    return db


if __name__ == "__main__":
    print(load(*sys.argv[1:3]))
