"""Feature drift between the training years and a later period (population stability index)."""

import numpy as np

from medassist.signals import triage

# 0.1 and 0.25 are the usual rule-of-thumb cut-offs for a small and a large shift. They are a
# convention, not a result measured on this data.
WATCH = 0.10
ALERT = 0.25


def feature_psi(reference, current, columns=None):
    columns = columns or [*triage.NUMERIC, *triage.CATEGORICAL]
    return {c: triage.psi(reference[c], current[c]) for c in columns}


def status(value):
    return "alert" if value >= ALERT else "watch" if value >= WATCH else "ok"


def inject_shift(df, seed=7):
    """A labelled, artificial shift for testing the alert: older patients, one reporter type."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["age_years"] = out["age_years"] + 25
    swap = rng.random(len(out)) < 0.6
    out.loc[swap, "reporter_type"] = "LW"
    return out
