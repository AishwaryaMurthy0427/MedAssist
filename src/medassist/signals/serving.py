"""Load a saved triage model and score one report. Also the shadow-mode log.

The bundle is a joblib file with the fitted model, its isotonic calibrator and the category
levels used in training. Bundles live in data/models/triage/ and are not part of the repository.
"""

import datetime as dt
import json
from pathlib import Path

import joblib
import pandas as pd

from medassist.signals import triage

MODELS = Path(__file__).resolve().parents[3] / "data" / "models" / "triage"
SHADOW_LOG = MODELS / "shadow.jsonl"
INPUTS = [*triage.NUMERIC, *triage.CATEGORICAL]
NOTE = (
    "Ranks incoming FAERS-style reports for a reviewer by how often similar past reports "
    "recorded death, a life-threatening event or hospitalisation. It is not a risk estimate "
    "for any person and says nothing about whether a drug caused anything."
)


def save_bundle(path, model, calibrator, levels, categories, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "calibrator": calibrator, "levels": levels,
                 "categories": categories, "meta": meta}, path)  # fmt: skip


class TriageModel:
    def __init__(self, bundle):
        self.model = bundle["model"]
        self.calibrator = bundle["calibrator"]
        self.levels = bundle["levels"]
        self.categories = bundle["categories"]
        self.meta = bundle["meta"]

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(joblib.load(path)) if path.exists() else None

    def frame(self, records):
        df = pd.DataFrame(records)
        for col in INPUTS:
            if col not in df:
                df[col] = None
        return triage.prepare(df, self.levels, self.categories)

    def score(self, records):
        raw = self.model.predict_proba(self.frame(records))[:, 1]
        return [float(v) for v in self.calibrator.predict(raw)]


def load_pair(folder=MODELS):
    return TriageModel.load(Path(folder) / "champion.joblib"), TriageModel.load(
        Path(folder) / "challenger.joblib"
    )


def shadow_log(champion_p, challenger_p, path=SHADOW_LOG):
    """Append the two predictions, numbers only. No report content is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
           "champion": round(champion_p, 6), "challenger": round(challenger_p, 6)}  # fmt: skip
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
