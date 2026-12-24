import duckdb
import pytest

from medassist.safety import language
from medassist.signals import disproportionality, ingredients, lookup


def toy():
    """100 reports. Drug X is named in 20 of them, the reaction 'rash' in 10, both in 6.

    Table: a = 6, b = 14, c = 4, d = 76.
    PRR = (6 / 20) / (4 / 80) = 6.0           ROR = (6 / 14) / (4 / 76) = 8.142857
    ln PRR standard error = sqrt(1/6 - 1/20 + 1/4 - 1/80) = 0.5951
    ln ROR standard error = sqrt(1/6 + 1/14 + 1/4 + 1/76) = 0.7080
    PRR interval 1.8689 to 19.2631, ROR interval 2.0329 to 32.6161.
    """
    con = duckdb.connect()
    con.sql("create table reports as select range as primaryid from range(100)")
    # reports 0-19 name X; 0-5 also have rash; 20-23 have rash without X; the rest have neither
    drug = [(i, "x") for i in range(20)] + [(i, "y") for i in range(30, 60)]
    pt = [(i, "rash") for i in range(6)] + [(i, "rash") for i in range(20, 24)]
    pt += [(i, "other") for i in range(60, 100)]
    con.sql("create table events_drug(primaryid bigint, ingredient varchar)")
    con.sql("create table events_pt(primaryid bigint, pt varchar)")
    con.executemany("insert into events_drug values (?, ?)", drug)
    con.executemany("insert into events_pt values (?, ?)", pt)
    return con


def row(con, ingredient="x", pt="rash"):
    rel = disproportionality.signal_table(con)
    got = rel.filter(f"ingredient = '{ingredient}' and pt = '{pt}'").fetchall()
    cols = rel.columns
    return dict(zip(cols, got[0], strict=True)) if got else None


def test_counts_and_ratios_match_the_hand_computed_table():
    r = row(toy())
    assert (r["reports"], r["drug_reports"], r["pt_reports"], r["all_reports"]) == (6, 20, 10, 100)
    assert r["prr"] == pytest.approx(6.0)
    assert r["ror"] == pytest.approx(8.142857, rel=1e-5)


def test_intervals_match_the_hand_computed_table():
    r = row(toy())
    assert (r["prr_low"], r["prr_high"]) == pytest.approx((1.8689, 19.2631), rel=1e-4)
    assert (r["ror_low"], r["ror_high"]) == pytest.approx((2.0329, 32.6161), rel=1e-4)


def test_screen_needs_three_reports_prr_two_and_ror_interval_above_one():
    assert row(toy())["screened"] is True


def test_pairs_with_fewer_than_three_reports_are_not_listed():
    con = toy()
    con.sql("delete from events_pt where primaryid in (2, 3, 4, 5) and pt = 'rash'")
    assert row(con) is None


def test_a_reaction_as_common_for_the_drug_as_for_others_is_not_screened():
    con = duckdb.connect()
    con.sql("create table reports as select range as primaryid from range(100)")
    con.sql("create table events_drug as select range as primaryid, 'x' as ingredient "
            "from range(50)")  # fmt: skip
    con.sql("create table events_pt as select range as primaryid, 'rash' as pt from range(100) "
            "where range % 2 = 0")  # fmt: skip
    r = row(con)
    assert r["prr"] == pytest.approx(1.0) and r["screened"] is False


class FakeNormalizer:
    def __init__(self, table):
        self.table = table

    def drug(self, text):
        from types import SimpleNamespace

        from medassist.nlu.schemas import UnresolvedItem

        if text in self.table:
            key, match = self.table[text]
            return SimpleNamespace(set_key=key, match=match)
        return UnresolvedItem(kind="drug", input=text, reason="unknown", candidates=[], question="")


def test_tokens_split_combinations_and_ignore_blanks():
    assert ingredients.tokens("amoxicillin\\clavulanate potassium") == [
        "AMOXICILLIN", "CLAVULANATE POTASSIUM"]  # fmt: skip
    assert ingredients.tokens(None) == []


def test_map_tokens_keeps_sure_matches_only_and_splits_combination_sets():
    n = FakeNormalizer({
        "warfarin": ("warfarin", "exact"), "norco": ("acetaminophen + hydrocodone", "alias"),
        "warfrin": ("warfarin", "fuzzy"),
    })  # fmt: skip
    got = ingredients.map_tokens(["WARFARIN", "NORCO", "WARFRIN", "NOPE"], n)
    assert got == [("WARFARIN", "warfarin"), ("NORCO", "acetaminophen"), ("NORCO", "hydrocodone")]


def stored(tmp_path):
    con = toy()
    path = (tmp_path / "signals.parquet").as_posix()
    con.sql(f"copy ({disproportionality.QUERY.strip()}) to '{path}' (format parquet)")
    (tmp_path / "signals_meta.json").write_text('{"period": "2023 to 2025"}')
    return lookup.SignalStore.load(tmp_path)


def test_store_missing_table_is_none(tmp_path):
    assert lookup.SignalStore.load(tmp_path) is None


def test_store_top_and_pair(tmp_path):
    s = stored(tmp_path)
    assert [r["pt"] for r in s.top("X")] == ["rash"]
    assert s.pair("x", "RASH")["reports"] == 6
    assert s.pair("x", "nothing") is None and s.top("zzz") == []


def test_line_has_counts_period_and_the_caveat(tmp_path):
    line = stored(tmp_path).line("x")
    assert "2023 to 2025" in line and "20 of 100 reports" in line and "rash (6)" in line
    assert "not incidence" in line and "do not show" in line
    assert language.is_clean(line)
    assert stored(tmp_path).line("zzz") is None


def test_period_comes_from_the_quarter_files(tmp_path):
    from medassist.signals.load import quarter_span

    for name in ["faers_ascii_2024Q4.zip", "faers_ascii_2023q1.zip", "faers_ascii_2025q3.zip"]:
        (tmp_path / name).write_bytes(b"")
    assert quarter_span(tmp_path) == "2023 Q1 to 2025 Q3"
    assert quarter_span(tmp_path / "missing") is None
