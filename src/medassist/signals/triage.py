"""Report triage: how likely is a report to record death, a life-threatening event or a
hospitalisation, from what is known when the report arrives.

This ranks incoming reports for a reviewer. It is not a risk estimate for any person.
"""

import numpy as np
import pandas as pd

TARGET = "serious_narrow"
NUMERIC = ["age_years", "weight_kg", "n_suspect", "n_concomitant"]
CATEGORICAL = ["sex", "reporter_type", "report_type", "country_group", "ps_ingredient",
               "ps_route", "ps_indication"]  # fmt: skip
HIGH_CARDINALITY = {"ps_ingredient": 150, "ps_indication": 100, "ps_route": 15}
OTHER = "other"


def top_levels(train, limits=HIGH_CARDINALITY):
    """The most frequent levels of each high-cardinality column in the training years."""
    return {col: train[col].value_counts().head(k).index.tolist() for col, k in limits.items()}


def prepare(df, levels, categories=None, extra_numeric=(), extra_categorical=()):
    """Feature frame: numerics as floats, categoricals as pandas categories with fixed levels."""
    cats = [*CATEGORICAL, *extra_categorical]
    out = df[[*NUMERIC, *extra_numeric]].astype(float).copy()
    for col in cats:
        values = df[col].astype(str)
        if col in levels:
            values = values.where(values.isin(levels[col]), OTHER)
        known = (categories or {}).get(col)
        if known is None:
            known = sorted(values.unique())
        out[col] = pd.Categorical(values, categories=known)
    return out


def category_map(frame):
    return {
        c: list(frame[c].cat.categories) for c in frame.columns if str(frame[c].dtype) == "category"
    }


def split_by(df, column, train, val, test):
    """Time-based split: whole periods, earlier for training, later for validation and test."""
    part = lambda values: df[df[column].isin(values)].reset_index(drop=True)  # noqa: E731
    return part(train), part(val), part(test)


def ece_table(y, p, bins=10):
    """Calibration by decile of predicted probability: mean predicted, observed rate, count."""
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    t = d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    t["gap"] = (t["predicted"] - t["observed"]).abs()
    return t.reset_index()


def expected_calibration_error(y, p, bins=10):
    t = ece_table(y, p, bins)
    return float((t["gap"] * t["n"]).sum() / t["n"].sum())


def psi(expected, actual, bins=10):
    """Population stability index of a numeric or categorical column, expected vs actual."""
    e, a = pd.Series(expected).dropna(), pd.Series(actual).dropna()
    if e.dtype.kind in "fi" and e.nunique() > bins:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e_share = pd.cut(e, edges).value_counts(normalize=True, sort=False)
        a_share = pd.cut(a, edges).value_counts(normalize=True, sort=False)
    else:
        e_share = e.value_counts(normalize=True)
        a_share = a.value_counts(normalize=True).reindex(e_share.index).fillna(0)
    e_share, a_share = e_share.clip(lower=1e-4), a_share.clip(lower=1e-4)
    return float(((a_share - e_share) * np.log(a_share / e_share)).sum())
