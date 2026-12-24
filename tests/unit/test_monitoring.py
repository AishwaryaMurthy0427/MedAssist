import datetime as dt
import json

from medassist.monitoring import feedback, freshness, request_log

D = dt.date


def test_fresh_snapshot_is_ok():
    r = freshness.check(D(2026, 12, 14), D(2026, 12, 15), D(2026, 12, 14), today=D(2026, 12, 20))
    assert r["status"] == "ok" and r["reasons"] == []


def test_newer_source_export_is_stale():
    r = freshness.check(D(2026, 12, 14), D(2026, 12, 15), D(2026, 12, 18), today=D(2026, 12, 20))
    assert r["status"] == "stale" and "newer export" in r["reasons"][0]


def test_old_snapshot_is_stale_by_age():
    r = freshness.check(D(2026, 1, 1), D(2026, 1, 2), D(2026, 1, 1), today=D(2026, 12, 20))
    assert r["status"] == "stale" and "days old" in r["reasons"][0]


def test_index_older_than_snapshot_is_reported():
    r = freshness.check(D(2026, 12, 14), D(2026, 12, 1), D(2026, 12, 14), today=D(2026, 12, 15))
    assert r["status"] == "stale" and any("index" in x for x in r["reasons"])


def test_unreachable_source_is_unknown_not_ok():
    r = freshness.check(D(2026, 12, 14), D(2026, 12, 15), None, today=D(2026, 12, 15))
    assert r["status"] == "unknown"


def test_missing_snapshot_is_stale():
    assert freshness.check(None, None, D(2026, 1, 1))["status"] == "stale"


def write_log(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_request_log_summary(tmp_path):
    rows = [
        {"intent": "CHECK_COMBINATION", "verdict": "SERIOUS_CONCERN", "latency_ms": 10,
         "n_unresolved": 0, "n_flags": 1},
        {"intent": "CHECK_COMBINATION", "verdict": "UNABLE_TO_ASSESS", "latency_ms": 30,
         "n_unresolved": 1, "n_flags": 0},
    ]  # fmt: skip
    write_log(tmp_path / "l.jsonl", rows)
    s = request_log.summarise(request_log.read(tmp_path / "l.jsonl"))
    assert s["n"] == 2 and s["unresolved_rate"] == 0.5 and s["flag_rate"] == 0.5
    assert s["verdict_mix"]["SERIOUS_CONCERN"] == 0.5


def test_empty_or_missing_log_summarises_to_zero(tmp_path):
    assert request_log.summarise(request_log.read(tmp_path / "none.jsonl")) == {"n": 0}


def test_feedback_candidates_only_from_thumbs_down_and_join_the_log(tmp_path):
    fb = [{"request_id": "a", "rating": "down", "comment": "wrong"},
          {"request_id": "b", "rating": "up", "comment": ""}]  # fmt: skip
    log = [{"request_id": "a", "intent": "X", "verdict": "CAUTION", "flag_types": ["DRUG_DRUG"],
            "mode": "llm", "query_hash": "h"}]  # fmt: skip
    out = feedback.candidates(fb, log)
    assert len(out) == 1 and out[0]["verdict"] == "CAUTION" and out[0]["comment"] == "wrong"
    assert "query_hash" not in out[0] and "never added automatically" in out[0]["status"]


def test_feedback_for_an_unlogged_request_still_exported(tmp_path):
    out = feedback.candidates([{"request_id": "z", "rating": "down"}], [])
    assert out[0]["verdict"] is None


def test_export_writes_a_file(tmp_path):
    write_log(tmp_path / "f.jsonl", [{"request_id": "a", "rating": "down", "comment": "c"}])
    write_log(tmp_path / "l.jsonl", [])
    feedback.export(tmp_path / "f.jsonl", tmp_path / "l.jsonl", tmp_path / "o.jsonl")
    assert json.loads((tmp_path / "o.jsonl").read_text().splitlines()[0])["request_id"] == "a"


def test_injury_copy_reports_its_age_against_the_nhs_refresh_period(tmp_path):
    assert "none saved" in freshness.injury_copy(tmp_path)["injury_pages"]
    day = tmp_path / "data" / "raw" / "injury" / "2026-12-10"
    day.mkdir(parents=True)
    (day / "MANIFEST.json").write_text("{}")
    fresh = freshness.injury_copy(tmp_path, today=D(2026, 12, 14))
    old = freshness.injury_copy(tmp_path, today=D(2026, 12, 23))
    assert fresh["injury_pages_age_days"] == 4 and "within" in fresh["injury_pages_note"]
    assert old["injury_pages_age_days"] == 13 and "older than 7 days" in old["injury_pages_note"]
