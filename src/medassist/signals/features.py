"""One row per report with features known when the report arrives, and the outcome labels.

Labels come from the outcome table (outc_cod). A report with no outcome row has no recorded
serious outcome; that includes reports where the outcome is simply unknown. Reaction terms are
kept apart from the other features so the leakage audit can leave them out.
"""

from pathlib import Path

import duckdb
import pandas as pd

from medassist.signals import ingredients
from medassist.signals.load import OUT

NARROW = ("DE", "LT", "HO")  # death, life-threatening, hospitalisation

AGE_YEARS = """case age_cod when 'YR' then try_cast(age as double)
  when 'DEC' then try_cast(age as double) * 10 when 'MON' then try_cast(age as double) / 12
  when 'WK' then try_cast(age as double) / 52 when 'DY' then try_cast(age as double) / 365
  else null end"""


def build_features(folder=OUT, normalizer=None, out=None, years=(2023, 2025)):
    """Write reports_model.parquet and reaction_terms.parquet, return counts."""
    folder, out = Path(folder), Path(out or folder)
    f = folder.as_posix()
    con = duckdb.connect()
    ps = con.sql(
        f"select distinct upper(trim(prod_ai)) from '{f}/drug.parquet' "
        "where role_cod = 'PS' and prod_ai is not null"
    ).fetchall()
    names = sorted({t for (p,) in ps for t in ingredients.tokens(p)})
    mapping = pd.DataFrame(ingredients.map_tokens(names, normalizer), columns=["token", "ing"])
    mapping = mapping.drop_duplicates("token", keep="first")  # a combination keeps its first part
    con.register("token_map", mapping)
    con.sql(f"""
        create table ps as
        select d.primaryid, m.ing as ps_ingredient, d.route as ps_route, d.drug_seq
        from (select primaryid, drug_seq, route,
                     trim(split_part(upper(trim(prod_ai)), '\\', 1)) as token,
                     row_number() over (partition by primaryid order by try_cast(drug_seq as int))
                       as rn
              from '{f}/drug.parquet' where role_cod = 'PS' and prod_ai is not null) d
        join token_map m on d.token = m.token where d.rn = 1""")
    con.sql(f"""
        create table counts as
        select primaryid,
          sum((role_cod in ('PS', 'SS', 'I'))::int) as n_suspect,
          sum((role_cod = 'C')::int) as n_concomitant
        from '{f}/drug.parquet' group by 1""")
    con.sql(f"""
        create table indi as
        select i.primaryid, any_value(lower(trim(i.indi_pt))) as ps_indication
        from '{f}/indi.parquet' i join ps on ps.primaryid = i.primaryid
          and try_cast(i.indi_drug_seq as int) = try_cast(ps.drug_seq as int)
        group by 1""")
    con.sql(f"""
        create table outcomes as
        select primaryid, bool_or(true) as serious_any,
               bool_or(outc_cod in {NARROW}) as serious_narrow,
               bool_or(outc_cod = 'DE') as death
        from '{f}/outc.parquet' group by 1""")
    con.sql(f"""
        create table nreac as select primaryid, count(distinct pt) as n_reactions
        from '{f}/reac.parquet' group by 1""")
    con.sql(f"""
        create table model as
        select d.primaryid, d.caseid, d.fda_dt, try_cast(left(d.fda_dt, 4) as int) as year,
          try_cast(left(d.fda_dt, 4) as int) * 10
            + (try_cast(substr(d.fda_dt, 5, 2) as int) + 2) // 3 as quarter,
          coalesce(o.serious_any, false) as serious_any,
          coalesce(o.serious_narrow, false) as serious_narrow, coalesce(o.death, false) as death,
          case when {AGE_YEARS} between 0 and 110 then {AGE_YEARS} end as age_years,
          case when d.sex in ('F', 'M') then d.sex else 'unknown' end as sex,
          case when d.wt_cod = 'KG' and try_cast(d.wt as double) between 1 and 300
                 then try_cast(d.wt as double)
               when d.wt_cod = 'LBS' and try_cast(d.wt as double) between 2 and 660
                 then try_cast(d.wt as double) * 0.45359237 end as weight_kg,
          coalesce(nullif(d.occp_cod, ''), 'unknown') as reporter_type,
          coalesce(nullif(d.rept_cod, ''), 'unknown') as report_type,
          case when d.occr_country = 'US' then 'US' when d.occr_country is null
                 or d.occr_country = '' then 'unknown' else 'other' end as country_group,
          d.i_f_code,
          c.n_suspect, c.n_concomitant, coalesce(r.n_reactions, 0) as n_reactions,
          ps.ps_ingredient, coalesce(nullif(ps.ps_route, ''), 'unknown') as ps_route,
          coalesce(i.ps_indication, 'unknown') as ps_indication
        from '{f}/demo.parquet' d
        join ps on ps.primaryid = d.primaryid
        join counts c on c.primaryid = d.primaryid
        left join outcomes o on o.primaryid = d.primaryid
        left join nreac r on r.primaryid = d.primaryid
        left join indi i on i.primaryid = d.primaryid
        where try_cast(left(d.fda_dt, 4) as int) between {years[0]} and {years[1]}""")
    con.sql(f"copy model to '{(out / 'reports_model.parquet').as_posix()}' (format parquet)")
    con.sql(f"""
        copy (select r.primaryid, lower(trim(r.pt)) as pt from '{f}/reac.parquet' r
              where r.primaryid in (select primaryid from model))
        to '{(out / "reaction_terms.parquet").as_posix()}' (format parquet)""")
    n = con.sql(
        "select count(*), avg(serious_any::int), avg(serious_narrow::int), "
        "avg(death::int) from model"
    ).fetchall()[0]
    return {"reports": n[0], "serious_any": n[1], "serious_narrow": n[2], "death": n[3]}
