"""Feature drift of the triage inputs: training year against the latest year, and against a
labelled, artificial shift that must raise the alert. Evidently report plus the PSI table.

Evidently needs pandas<3, so run it in a separate environment (make drift-triage does that):

    uv run --no-project --isolated --with evidently --with "pandas<3" --with pyarrow \
        python scripts/drift_triage.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAERS = ROOT / "data" / "processed" / "faers"
NUMERIC = ["age_years", "weight_kg", "n_suspect", "n_concomitant"]
CATEGORICAL = ["sex", "reporter_type", "report_type", "country_group", "ps_ingredient",
               "ps_route", "ps_indication"]  # fmt: skip
SAMPLE = 100_000


def inject_shift(df, seed=7):
    """Same artificial shift as medassist.signals.drift.inject_shift."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["age_years"] = out["age_years"] + 25
    swap = rng.random(len(out)) < 0.6
    out.loc[swap, "reporter_type"] = "LW"
    return out


def run(reference, current, name, out):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    make = lambda df: Dataset.from_pandas(  # noqa: E731
        df[[*NUMERIC, *CATEGORICAL]], data_definition=definition
    )
    Report([DataDriftPreset()]).run(make(current), make(reference)).save_html(str(out / name))


def main():
    df = pd.read_parquet(FAERS / "reports_model.parquet")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    ref = df[df.year == 2023].sample(SAMPLE, random_state=7)
    cur = df[df.year == 2025].sample(SAMPLE, random_state=7)
    out = ROOT / "data" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    run(ref, cur, "triage_drift_2023_vs_2025.html", out)
    run(ref, inject_shift(cur), "triage_drift_injected_shift.html", out)
    print(json.dumps({"reports": [str(p) for p in sorted(out.glob("triage_drift_*.html"))]}))


if __name__ == "__main__":
    main()
