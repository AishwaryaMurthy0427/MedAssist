"""Train and evaluate the report-triage models on a time-based split."""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from medassist.signals import triage

SEED = 7
LGB_PARAMS = dict(n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  random_state=SEED, n_jobs=4, verbose=-1)  # fmt: skip
REACTION_TERMS = 100


def metrics(y, p):
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "ece": triage.expected_calibration_error(y, p), "n": int(len(y)),
            "prevalence": float(np.mean(y))}  # fmt: skip


def reaction_matrix(df, terms_long, vocabulary):
    """Sparse 0/1 matrix, one column per reaction term in vocabulary."""
    index = {t: i for i, t in enumerate(vocabulary)}
    rows = pd.Series(np.arange(len(df)), index=df["primaryid"].to_numpy())
    use = terms_long[terms_long["pt"].isin(index) & terms_long["primaryid"].isin(rows.index)]
    r = rows.loc[use["primaryid"].to_numpy()].to_numpy()
    c = use["pt"].map(index).to_numpy()
    return sparse.csr_matrix((np.ones(len(use), dtype=np.float32), (r, c)),
                             shape=(len(df), len(vocabulary)))  # fmt: skip


def logistic_pipeline(frame):
    num = [c for c in frame.columns if str(frame[c].dtype) != "category"]
    cat = [c for c in frame.columns if str(frame[c].dtype) == "category"]
    cats = [list(frame[c].cat.categories) for c in cat]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(categories=cats, handle_unknown="ignore"), cat),
    ])  # fmt: skip
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=300,
                                                             random_state=SEED))])  # fmt: skip


def fit_lightgbm(x_train, y_train, x_stop, y_stop):
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(x_train, y_train, eval_set=[(x_stop, y_stop)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])  # fmt: skip
    return model


def calibrate(p, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p, y)
    return iso


def evaluate_models(train, val, test, terms_long=None, split_column="year"):
    """Fit the baseline and the boosted model, calibrate on the later half of the validation
    period, and score the test period. Returns a dict with everything the report needs."""
    levels = triage.top_levels(train)
    v_cut = sorted(val["quarter"].unique())[len(val["quarter"].unique()) // 2]
    val_a, val_b = val[val["quarter"] < v_cut], val[val["quarter"] >= v_cut]
    if val_a.empty:
        val_a, val_b = val, val
    out = {"levels": levels, "split_column": split_column, "sizes": {
        "train": len(train), "val_stop": len(val_a), "val_calibrate": len(val_b),
        "test": len(test)}}  # fmt: skip
    x = {
        n: triage.prepare(d, levels)
        for n, d in (("train", train), ("stop", val_a), ("cal", val_b), ("test", test))
    }
    cats = triage.category_map(x["train"])
    for name in ("stop", "cal", "test"):
        x[name] = triage.prepare({"stop": val_a, "cal": val_b, "test": test}[name], levels, cats)
    y = {
        n: d[triage.TARGET].astype(int).to_numpy()
        for n, d in (("train", train), ("stop", val_a), ("cal", val_b), ("test", test))
    }
    models, preds = {}, {}
    t0 = time.time()
    lr = logistic_pipeline(x["train"]).fit(x["train"], y["train"])
    out["time_logistic_s"] = time.time() - t0
    t0 = time.time()
    gbm = fit_lightgbm(x["train"], y["train"], x["stop"], y["stop"])
    out["time_lightgbm_s"] = time.time() - t0
    out["lightgbm_trees"] = int(gbm.best_iteration_ or LGB_PARAMS["n_estimators"])
    for name, model in (("logistic", lr), ("lightgbm", gbm)):
        raw_cal, raw_test = (
            model.predict_proba(x["cal"])[:, 1],
            model.predict_proba(x["test"])[:, 1],
        )
        iso = calibrate(raw_cal, y["cal"])
        models[name] = {"model": model, "calibrator": iso}
        preds[name] = {"raw": raw_test, "calibrated": iso.predict(raw_test)}
        out[name] = {
            "raw": metrics(y["test"], raw_test),
            "calibrated": metrics(y["test"], preds[name]["calibrated"]),
            "val_calibrate_raw": metrics(y["cal"], model.predict_proba(x["cal"])[:, 1]),
        }
    out["prevalence_pr_auc"] = float(np.mean(y["test"]))
    out["calibration_table"] = triage.ece_table(y["test"], preds["lightgbm"]["calibrated"]).to_dict(
        "records"
    )
    out["per_period"] = per_period(test, y["test"], preds, split_column)
    out["models"], out["x"], out["y"], out["test"] = models, x, y, test
    return out


def per_period(test, y, preds, column):
    rows = []
    for period, idx in test.groupby(column).groups.items():
        idx = np.asarray(idx)
        row = {column: int(period), "n": int(len(idx)), "prevalence": float(np.mean(y[idx]))}
        for name, p in preds.items():
            row[f"{name}_pr_auc"] = float(average_precision_score(y[idx], p["calibrated"][idx]))
        rows.append(row)
    return rows


def leakage_audit(train, val, test, terms_long):
    """Same boosted model with and without information that is not known at receipt."""
    levels = triage.top_levels(train)
    vocab = terms_long[terms_long["primaryid"].isin(train["primaryid"])]["pt"]
    vocab = vocab.value_counts().head(REACTION_TERMS).index.tolist()

    def frame(df, extra_numeric=(), extra_categorical=(), terms=False, categories=None, drop=()):
        x = triage.prepare(df, levels, categories, extra_numeric, extra_categorical)
        x = x.drop(columns=list(drop))
        if terms:
            m = reaction_matrix(df, terms_long, vocab).toarray()
            x = pd.concat([x.reset_index(drop=True), pd.DataFrame(
                m, columns=[f"rx_{i}" for i in range(len(vocab))])], axis=1)  # fmt: skip
        return x

    sets = {
        "base (known at receipt)": {},
        "base + number of reaction terms": {"extra_numeric": ["n_reactions"]},
        f"base + top {REACTION_TERMS} reaction terms": {"terms": True},
        "base without report type": {"drop": ["report_type"]},
        "base + follow-up flag": {"extra_categorical": ["i_f_code"]},
    }
    rows = []
    for label, kw in sets.items():
        x_tr = frame(train, **kw)
        cats = triage.category_map(x_tr)
        x_va, x_te = frame(val, **kw, categories=cats), frame(test, **kw, categories=cats)
        y_tr, y_va = train[triage.TARGET].astype(int), val[triage.TARGET].astype(int)
        y_te = test[triage.TARGET].astype(int).to_numpy()
        model = fit_lightgbm(x_tr, y_tr, x_va, y_va)
        m = metrics(y_te, model.predict_proba(x_te)[:, 1])
        rows.append({"features": label, "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                     "brier": m["brier"], "n_features": x_tr.shape[1]})  # fmt: skip
    return rows


def shap_importance(model, x, sample=20000):
    """Mean absolute SHAP value per feature on a random sample (log-odds scale)."""
    import shap

    s = x.sample(min(sample, len(x)), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(s)
    values = values[1] if isinstance(values, list) else values
    imp = np.abs(values).mean(axis=0)
    rows = [{"feature": c, "mean_abs_shap": float(v)} for c, v in zip(s.columns, imp, strict=True)]
    return sorted(rows, key=lambda r: -r["mean_abs_shap"])
