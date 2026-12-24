"""Build the signal table and the report-level table from the loaded FAERS Parquet files."""

import json
from pathlib import Path

import duckdb
import pandas as pd

from medassist.signals import disproportionality, ingredients, load
from medassist.signals.load import OUT

SUSPECT_ROLES = ("PS", "SS", "I")  # primary suspect, secondary suspect, interacting


def ingredient_events(con, folder, normalizer):
    """Tables events_drug (report, ingredient) and events_pt (report, reaction), no repeats."""
    folder = Path(folder).as_posix()
    rows = con.sql(
        f"select distinct upper(trim(prod_ai)) from '{folder}/drug.parquet' "
        f"where role_cod in {SUSPECT_ROLES} and prod_ai is not null"
    ).fetchall()
    names = sorted({t for (p,) in rows for t in ingredients.tokens(p)})
    mapping = pd.DataFrame(ingredients.map_tokens(names, normalizer), columns=["token", "ing"])
    con.register("token_map", mapping)
    con.sql(f"""
        create table events_drug as
        select distinct d.primaryid, m.ing as ingredient
        from (select primaryid, unnest(string_split(upper(trim(prod_ai)), '\\')) as token
              from '{folder}/drug.parquet'
              where role_cod in {SUSPECT_ROLES} and prod_ai is not null) d
        join token_map m on trim(d.token) = m.token""")
    con.sql(f"""
        create table events_pt as
        select distinct primaryid, lower(trim(pt)) as pt
        from '{folder}/reac.parquet' where pt is not null""")
    con.sql(f"create table reports as select distinct primaryid from '{folder}/demo.parquet'")
    return {"token_rows": len(names), "tokens_mapped": mapping.token.nunique()}


def build_signals(folder=OUT, normalizer=None, out=None, snapshot=None):
    """Write signals.parquet (every ingredient and reaction pair with at least 3 reports)."""
    folder, out = Path(folder), Path(out or folder)
    con = duckdb.connect()
    info = ingredient_events(con, folder, normalizer)
    con.sql(f"copy (select * from ({disproportionality.QUERY.strip()}) order by prr desc) "
            f"to '{(out / 'signals.parquet').as_posix()}' (format parquet)")  # fmt: skip
    info["signals"] = con.sql(
        f"select count(*), sum(screened::int) from '{(out / 'signals.parquet').as_posix()}'"
    ).fetchall()[0]
    info["reports"] = con.sql("select count(*) from reports").fetchall()[0][0]
    demo = (folder / "demo.parquet").as_posix()
    span = con.sql(f"select min(left(fda_dt, 4)), max(left(fda_dt, 4)) from '{demo}'").fetchall()[0]
    quarters = load.quarter_span(snapshot) if snapshot else None
    meta = {"period": quarters or f"{span[0]} to {span[1]}", "reports": info["reports"],
            "snapshot": Path(snapshot).name if snapshot else None}  # fmt: skip
    (out / "signals_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return info
