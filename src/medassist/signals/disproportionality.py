"""Reported-event statistics per ingredient and reaction, computed in SQL.

For one ingredient and one reaction term, over all reports:
  a = reports naming the ingredient and the reaction      b = ingredient, other reactions
  c = other ingredients, the reaction                     d = other ingredients, other reactions
  PRR = (a / (a + b)) / (c / (c + d))        ROR = (a / b) / (c / d)
Intervals are 95% on the log scale (standard error of ln PRR and ln ROR).

Screening rule used here: a >= 3, PRR >= 2 and the lower bound of the ROR interval above 1.
This is a screening aid only. Reports are not incidence and do not show that a medicine
caused a reaction.
"""

MIN_REPORTS = 3
MIN_PRR = 2.0
Z = 1.96

QUERY = f"""
with n as (select count(distinct primaryid) as total from reports),
drug_n as (select ingredient, count(distinct primaryid) as n_drug from events_drug group by 1),
pt_n as (select pt, count(distinct primaryid) as n_pt from events_pt group by 1),
cells as (
  select d.ingredient, p.pt, count(distinct d.primaryid) as a
  from events_drug d join events_pt p using (primaryid)
  group by 1, 2 having count(distinct d.primaryid) >= {MIN_REPORTS}
),
t as (
  select c.ingredient, c.pt, c.a::double as a,
         (dn.n_drug - c.a)::double as b, (pn.n_pt - c.a)::double as c,
         (n.total - dn.n_drug - pn.n_pt + c.a)::double as d,
         dn.n_drug, pn.n_pt, n.total
  from cells c join drug_n dn using (ingredient) join pt_n pn using (pt), n
),
s as (
  select *,
    (a / (a + b)) / (c / (c + d)) as prr,
    (a / b) / (c / d) as ror,
    sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d)) as se_ln_prr,
    sqrt(1 / a + 1 / b + 1 / c + 1 / d) as se_ln_ror
  from t where b > 0 and c > 0 and d > 0
)
select ingredient, pt, a::bigint as reports, n_drug::bigint as drug_reports,
  n_pt::bigint as pt_reports, total::bigint as all_reports,
  prr, exp(ln(prr) - {Z} * se_ln_prr) as prr_low, exp(ln(prr) + {Z} * se_ln_prr) as prr_high,
  ror, exp(ln(ror) - {Z} * se_ln_ror) as ror_low, exp(ln(ror) + {Z} * se_ln_ror) as ror_high,
  (a >= {MIN_REPORTS} and prr >= {MIN_PRR}
     and exp(ln(ror) - {Z} * se_ln_ror) > 1) as screened
from s
"""


def signal_table(con):
    """Relation with one row per ingredient and reaction. con needs the tables reports(primaryid),
    events_drug(primaryid, ingredient) and events_pt(primaryid, pt)."""
    return con.sql(QUERY)
