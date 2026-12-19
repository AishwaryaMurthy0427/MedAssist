"""Weekly drift report on the request log: an Evidently report plus a short summary.

Evidently does not import with the pandas version of the project environment, so run this in a
separate environment (make drift does that):

    uv run --no-project --isolated --with evidently --with "pandas<3" python scripts/drift_report.py

The log holds no message text. Reference = rows before the last N days, current = the last N days.
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_ROWS = 20
CATEGORICAL = ["intent", "verdict", "top_severity", "explanation_source", "mode"]
NUMERIC = ["latency_ms", "n_drugs", "n_unresolved", "n_flags"]


def read(path):
    rows = [json.loads(x) for x in Path(path).read_text("utf-8").splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    for col in [*CATEGORICAL, *NUMERIC, "date"]:
        if col not in df:
            df[col] = None
    df["top_severity"] = df["top_severity"].fillna("NONE")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df


def split(df, days, today):
    cut = (today - dt.timedelta(days=days)).isoformat()
    dated = df["date"].fillna("")
    return df[dated < cut], df[dated >= cut]


def summary(df):
    if df.empty:
        return {"n": 0}
    return {
        "n": len(df),
        "intent_mix": df["intent"].value_counts(normalize=True).round(3).to_dict(),
        "verdict_mix": df["verdict"].value_counts(normalize=True).round(3).to_dict(),
        "unresolved_rate": round(float((df["n_unresolved"] > 0).mean()), 3),
        "flag_rate": round(float((df["n_flags"] > 0).mean()), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / "data" / "logs" / "requests.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not Path(a.log).exists():
        print(json.dumps({"status": "no log file", "log": a.log}))
        return
    ref, cur = split(read(a.log), a.days, dt.date.today())
    result = {"reference": summary(ref), "current": summary(cur), "status": "ok"}
    if len(ref) < MIN_ROWS or len(cur) < MIN_ROWS:
        result["status"] = f"not enough rows for a drift test (need {MIN_ROWS} in each window)"
    else:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
        make = lambda df: Dataset.from_pandas(  # noqa: E731
            df[[*NUMERIC, *CATEGORICAL]], data_definition=definition
        )
        report = Report([DataDriftPreset()]).run(make(cur), make(ref))
        report.save_html(str(out / "drift.html"))
        result["report"] = str(out / "drift.html")
    (out / "drift_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
