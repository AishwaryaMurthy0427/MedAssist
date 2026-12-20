"""Read access to the signal table, for the API and the response line."""

import json
from pathlib import Path

import duckdb

from medassist.signals.load import OUT

CAVEAT = "Reports are not incidence and do not show that the medicine caused the reaction."
COLUMNS = ("ingredient", "pt", "reports", "drug_reports", "pt_reports", "all_reports", "prr",
           "prr_low", "prr_high", "ror", "ror_low", "ror_high", "screened")  # fmt: skip


class SignalStore:
    def __init__(self, folder=OUT):
        folder = Path(folder)
        self.con = duckdb.connect()
        self.con.sql(
            f"create table signals as select * from '{(folder / 'signals.parquet').as_posix()}'"
        )
        meta = folder / "signals_meta.json"
        self.meta = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}

    @classmethod
    def load(cls, folder=OUT):
        """The store, or None when the signal table has not been built."""
        return cls(folder) if (Path(folder) / "signals.parquet").exists() else None

    def rows(self, where, params, limit):
        rel = self.con.execute(
            f"select {', '.join(COLUMNS)} from signals where {where} "
            "order by reports desc limit ?", [*params, limit])  # fmt: skip
        return [dict(zip(COLUMNS, r, strict=True)) for r in rel.fetchall()]

    def top(self, ingredient, limit=10, screened_only=True):
        where = "ingredient = ?" + (" and screened" if screened_only else "")
        return self.rows(where, [ingredient.lower()], limit)

    def pair(self, ingredient, reaction):
        rows = self.rows("ingredient = ? and pt = ?", [ingredient.lower(), reaction.lower()], 1)
        return rows[0] if rows else None

    def line(self, ingredient, limit=3):
        """One sentence on the reaction terms most reported with the ingredient, or None."""
        top = self.top(ingredient, limit)
        if not top:
            return None
        first = top[0]
        terms = ", ".join(f"{r['pt']} ({r['reports']:,})" for r in top)
        period = self.meta.get("period", "the loaded period")
        return (
            f"FAERS reports, {period}: {ingredient} was named as a suspect or interacting drug "
            f"in {first['drug_reports']:,} of {first['all_reports']:,} reports. Reaction terms "
            f"most often reported with it and passing the screen: {terms}. {CAVEAT}"
        )
