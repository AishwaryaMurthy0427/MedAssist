"""Read the FAERS quarterly ASCII tables into Parquet, keeping the latest version of each case.

Files are `$`-separated with a header row. Only the columns the project uses are kept. Cases in
the Deleted lists of the loaded quarters are dropped. Duplicate reports of the same event under
different case ids cannot be found from these files and stay in.
"""

import re
import zipfile
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "faers"
OUT = ROOT / "data" / "processed" / "faers"
TABLES = ("DEMO", "DRUG", "REAC", "OUTC", "INDI")
SERIOUS_CODES = ("DE", "LT", "HO", "DS", "CA", "RI", "OT")  # every code in the outcome table


def newest_snapshot(root=RAW):
    days = sorted(p for p in Path(root).glob("*") if p.is_dir() and not p.name.startswith("_"))
    return days[-1]


def quarter_span(snapshot=None):
    """'2023 Q1 to 2025 Q4' from the quarter files in a snapshot, or None if there are none."""
    try:
        folder = Path(snapshot) if snapshot else newest_snapshot()
    except IndexError:
        return None
    found = sorted(
        (int(m.group(1)), int(m.group(2)))
        for p in folder.glob("faers_ascii_*.zip")
        if (m := re.search(r"(\d{4})q(\d)", p.name, re.IGNORECASE))
    )
    if not found:
        return None
    (y1, q1), (y2, q2) = found[0], found[-1]
    return f"{y1} Q{q1} to {y2} Q{q2}"


def extract(zip_path, folder):
    """Unpack the tables and the delete list of one quarter into folder; return its tag (23Q1)."""
    with zipfile.ZipFile(zip_path) as z:
        tag = None
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            upper = base.upper()
            if upper.endswith(".TXT") and (upper[:4] in TABLES or upper.startswith("DELETE")):
                (folder / base.upper()).write_bytes(z.read(name))
                if upper[:4] == "DEMO":
                    tag = upper[4:-4]
        return tag


def read(con, path, columns):
    cols = ", ".join(f"{c}" for c in columns)
    return con.sql(
        f"select {cols} from read_csv('{Path(path).as_posix()}', delim='$', header=true, "
        "quote='', escape='', all_varchar=true, encoding='latin-1', strict_mode=false, "
        "ignore_errors=true, null_padding=true)"
    )


def build(snapshot=None, out=OUT, scratch=None, keep_files=False):
    """Write demo, drug, reac, outc and indi Parquet files for every quarter in the snapshot."""
    snapshot = Path(snapshot) if snapshot else newest_snapshot()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scratch = Path(scratch or ROOT / "data" / "interim" / "faers")
    con = duckdb.connect()
    parts = {t: [] for t in (*TABLES, "DELETE")}
    for zip_path in sorted(snapshot.glob("faers_ascii_*.zip")):
        folder = scratch / zip_path.stem
        folder.mkdir(parents=True, exist_ok=True)
        extract(zip_path, folder)
        for file in sorted(folder.glob("*.TXT")):
            kind = "DELETE" if file.name.startswith("DELETE") else file.name[:4]
            parts[kind].append(file)
    demo_cols = ["primaryid", "caseid", "caseversion", "i_f_code", "fda_dt", "rept_cod", "age",
                 "age_cod", "sex", "wt", "wt_cod", "occp_cod", "reporter_country",
                 "occr_country"]  # fmt: skip
    q = lambda files, cols: " union all by name ".join(  # noqa: E731
        read(con, f, cols).sql_query() for f in files
    )
    con.sql(f"create table demo_all as {q(parts['DEMO'], demo_cols)}")
    if parts["DELETE"]:
        con.sql(
            "create table deleted as "
            f"select * from read_csv([{', '.join(repr(f.as_posix()) for f in parts['DELETE'])}], "
            "header=false, all_varchar=true, names=['caseid'], ignore_errors=true)"
        )
    else:
        con.sql("create table deleted (caseid varchar)")
    # latest version of each case; the quarter file with the later receipt date wins a tie
    con.sql("""
        create table demo as
        select * exclude (rn) from (
          select *, row_number() over (
            partition by caseid
            order by try_cast(caseversion as integer) desc, fda_dt desc) as rn
          from demo_all where caseid not in (select caseid from deleted)
        ) where rn = 1""")
    con.sql("create table keep as select primaryid from demo")
    tables = {
        "drug": ["primaryid", "drug_seq", "role_cod", "drugname", "prod_ai", "route"],
        "reac": ["primaryid", "pt"], "outc": ["primaryid", "outc_cod"],
        "indi": ["primaryid", "indi_drug_seq", "indi_pt"],
    }  # fmt: skip
    counts = {"reports_read": con.sql("select count(*) from demo_all").fetchall()[0][0],
              "reports_kept": con.sql("select count(*) from demo").fetchall()[0][0]}  # fmt: skip
    con.sql(f"copy demo to '{(out / 'demo.parquet').as_posix()}' (format parquet)")
    for name, cols in tables.items():
        files = parts[name.upper()]
        con.sql(f"create table {name}_all as {q(files, cols)}")
        con.sql(f"copy (select * from {name}_all where primaryid in (select primaryid from keep)) "
                f"to '{(out / (name + '.parquet')).as_posix()}' (format parquet)")  # fmt: skip
        counts[name] = con.sql(
            f"select count(*) from {name}_all where primaryid in (select primaryid from keep)"
        ).fetchall()[0][0]
    if not keep_files:
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)
    return counts
