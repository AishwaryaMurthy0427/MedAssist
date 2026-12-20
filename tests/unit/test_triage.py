"""Report triage: features, calibration, drift, serving and the professional-only endpoint."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from medassist.api.app import create_app
from medassist.eval import gates
from medassist.signals import drift, serving, train, triage
from tests.unit.test_api import FakePipeline
from tests.unit.test_nlu import parser  # noqa: F401  (fixture)


def synthetic(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    age = rng.normal(55, 18, n).clip(1, 100)
    p = 1 / (1 + np.exp(-(age - 55) / 12 - 1.0))
    df = pd.DataFrame({
        "primaryid": np.arange(n), "age_years": age,
        "weight_kg": rng.normal(75, 15, n), "n_suspect": rng.integers(1, 4, n),
        "n_concomitant": rng.integers(0, 6, n),
        "sex": rng.choice(["F", "M", "unknown"], n),
        "reporter_type": rng.choice(["MD", "CN", "LW"], n),
        "report_type": rng.choice(["EXP", "DIR"], n),
        "country_group": rng.choice(["US", "other"], n),
        "ps_ingredient": rng.choice(["warfarin", "aspirin", "ibuprofen"], n),
        "ps_route": rng.choice(["ORAL", "IV"], n),
        "ps_indication": rng.choice(["pain", "afib"], n),
        "quarter": rng.choice([20231, 20232, 20233, 20234], n),
    })  # fmt: skip
    df[triage.TARGET] = (rng.random(n) < p).astype(int)
    return df


def test_psi_is_zero_for_the_same_data_and_large_for_a_shift():
    df = synthetic()
    assert triage.psi(df["age_years"], df["age_years"]) == pytest.approx(0.0, abs=1e-9)
    assert triage.psi(df["age_years"], df["age_years"] + 30) > drift.ALERT


def test_injected_shift_fires_the_alert_and_unshifted_data_does_not():
    df = synthetic()
    a, b = df.iloc[:2000], df.iloc[2000:]
    clean = drift.feature_psi(a, b)
    assert all(drift.status(v) == "ok" for v in clean.values())
    shifted = drift.feature_psi(a, drift.inject_shift(b))
    assert drift.status(shifted["age_years"]) == "alert"
    assert drift.status(shifted["reporter_type"]) == "alert"
    assert drift.status(shifted["weight_kg"]) == "ok"


def test_calibration_table_has_ten_deciles_and_the_error_is_small_for_true_probabilities():
    rng = np.random.default_rng(3)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(int)
    assert len(triage.ece_table(y, p)) == 10
    assert triage.expected_calibration_error(y, p) < 0.02


def test_prepare_keeps_training_levels_and_maps_unseen_to_missing():
    df = synthetic()
    levels = triage.top_levels(df)
    x = triage.prepare(df, levels)
    cats = triage.category_map(x)
    new = df.head(3).copy()
    new["sex"] = "never seen"
    y = triage.prepare(new, levels, cats)
    assert list(y["sex"].cat.categories) == cats["sex"]
    assert y["sex"].isna().all()


def test_models_train_calibrate_and_beat_the_base_rate_on_a_later_period():
    df = synthetic()
    tr, va, te = (df[df.quarter == q].reset_index(drop=True) for q in (20231, 20232, 20233))
    tr = pd.concat([tr, df[df.quarter == 20234]]).reset_index(drop=True)
    res = train.evaluate_models(tr, va, te, split_column="quarter")
    for name in ("logistic", "lightgbm"):
        assert res[name]["calibrated"]["pr_auc"] > res[name]["calibrated"]["prevalence"]
    assert len(res["calibration_table"]) == 10


@pytest.fixture
def trained(tmp_path):
    df = synthetic()
    tr, va, te = (df[df.quarter == q].reset_index(drop=True) for q in (20231, 20232, 20233))
    res = train.evaluate_models(tr, va, te, split_column="quarter")
    cats = triage.category_map(res["x"]["train"])
    for alias, name in (("champion", "lightgbm"), ("challenger", "logistic")):
        m = res["models"][name]
        meta = {"algorithm": name, "trained": "test"}
        serving.save_bundle(
            tmp_path / f"{alias}.joblib", m["model"], m["calibrator"], res["levels"], cats, meta
        )
    return tmp_path


def test_bundle_scores_one_report_between_zero_and_one(trained):
    model = serving.TriageModel.load(trained / "champion.joblib")
    old = model.score([{"age_years": 90, "ps_ingredient": "warfarin"}])[0]
    young = model.score([{"age_years": 5, "ps_ingredient": "warfarin"}])[0]
    assert 0 <= young <= 1 and 0 <= old <= 1
    assert old > young


def test_endpoint_is_hidden_unless_professional_mode_is_on(parser, trained, monkeypatch):  # noqa: F811
    app = create_app(FakePipeline(parser.n), {"mode": "deterministic", "model": None},
                     triage_dir=trained)  # fmt: skip
    monkeypatch.delenv("MEDASSIST_PROFESSIONAL", raising=False)
    with TestClient(app) as c:
        assert c.post("/triage", json={"age_years": 60}).status_code == 404


def test_endpoint_returns_champion_score_and_logs_challenger_without_returning_it(
    parser,  # noqa: F811
    trained,
    monkeypatch,
):
    monkeypatch.setenv("MEDASSIST_PROFESSIONAL", "1")
    app = create_app(FakePipeline(parser.n), {"mode": "deterministic", "model": None},
                     triage_dir=trained)  # fmt: skip
    with TestClient(app) as c:
        r = c.post("/triage", json={"age_years": 70, "ps_ingredient": "warfarin"})
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["report_priority"] <= 1
        assert "not a risk estimate for any person" in body["meaning"]
        assert "challenger" not in json.dumps(body)
        assert c.post("/triage", json={"age_years": 999}).status_code == 422
    log = [json.loads(x) for x in (trained / "shadow.jsonl").read_text().splitlines()]
    assert len(log) == 1 and set(log[0]) == {"time", "champion", "challenger"}


def test_endpoint_without_a_trained_model_is_503(parser, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MEDASSIST_PROFESSIONAL", "1")
    app = create_app(FakePipeline(parser.n), {"mode": "deterministic", "model": None},
                     triage_dir=tmp_path)  # fmt: skip
    with TestClient(app) as c:
        assert c.post("/triage", json={}).status_code == 503


def test_pr_auc_gate_fails_below_the_minimum_and_when_missing():
    rule = {"triage_pr_auc": {"min": 0.6}}
    assert not gates.check({"triage_pr_auc": 0.65}, rule)
    assert gates.check({"triage_pr_auc": 0.55}, rule)
    assert gates.check({}, rule)
