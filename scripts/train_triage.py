"""Train, audit and register the report-triage models (make triage).

Needs the FAERS tables from make faers. Writes data/processed/faers/triage_results.json,
model bundles in data/models/triage/ and logs to MLflow (data/mlflow.db).

    uv run python scripts/train_triage.py [--folder DIR] [--split quarter] [--no-mlflow]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from medassist.signals import drift, serving, train, triage
from medassist.signals.load import OUT

ROOT = Path(__file__).resolve().parents[1]


def parts(df, split):
    if split == "year":
        sel = (df.year == 2023, df.year == 2024, df.year == 2025)
    else:
        q = sorted(df.quarter.unique())
        sel = (df.quarter.isin(q[:-2]), df.quarter == q[-2], df.quarter == q[-1])
    return [df[s].reset_index(drop=True) for s in sel]


def register(results, bundles, run_id, tracking):
    from mlflow import MlflowClient

    client = MlflowClient(tracking)
    name = "medassist-triage"
    try:
        client.create_registered_model(name)
    except Exception:  # already exists
        pass
    for alias, path in bundles.items():
        run = client.get_run(run_id)
        version = client.create_model_version(
            name, f"{run.info.artifact_uri}/{path.name}", run_id
        ).version
        client.set_registered_model_alias(name, alias, version)
    return name


def periods(df, folder):
    """PR-AUC and calibration error of the saved models by quarter, 2024 onward."""
    from sklearn.metrics import average_precision_score

    path = folder / "triage_results.json"
    out = json.loads(path.read_text("utf-8"))
    models = {a: serving.TriageModel.load(serving.MODELS / f"{a}.joblib")
              for a in ("champion", "challenger")}  # fmt: skip
    rows = []
    for q, d in df[df.year >= 2024].groupby("quarter"):
        y = d[triage.TARGET].astype(int).to_numpy()
        row = {"quarter": int(q), "n": len(d), "prevalence": float(y.mean())}
        for alias, m in models.items():
            p = np.asarray(m.score(d.to_dict("records")))
            row[f"{alias}_pr_auc"] = float(average_precision_score(y, p))
            row[f"{alias}_ece"] = triage.expected_calibration_error(y, p)
        rows.append(row)
    out["per_quarter"] = rows
    path.write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(OUT))
    ap.add_argument("--split", default="year", choices=["year", "quarter"])
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument(
        "--periods-only",
        action="store_true",
        help="score the saved bundles by quarter and add it to the results file",
    )
    args = ap.parse_args()
    folder = Path(args.folder)
    df = pd.read_parquet(folder / "reports_model.parquet")
    terms = pd.read_parquet(folder / "reaction_terms.parquet")
    if args.periods_only:
        return periods(df, folder)
    tr, va, te = parts(df, args.split)
    print({"train": len(tr), "val": len(va), "test": len(te)}, flush=True)

    res = train.evaluate_models(tr, va, te, split_column=args.split)
    out = {k: v for k, v in res.items() if k not in ("models", "x", "y", "test")}
    out["split"] = {"by": args.split, "train": sorted(map(int, tr[args.split].unique())),
                    "validation": sorted(map(int, va[args.split].unique())),
                    "test": sorted(map(int, te[args.split].unique()))}  # fmt: skip
    out["target"] = triage.TARGET
    out["class_balance"] = {
        t: float(df[t].mean()) for t in ("serious_any", "serious_narrow", "death")
    }
    print("models done", flush=True)

    gbm = res["models"]["lightgbm"]["model"]
    out["shap"] = train.shap_importance(gbm, res["x"]["test"])
    if not args.no_audit:
        out["leakage_audit"] = train.leakage_audit(tr, va, te, terms)
        print("audit done", flush=True)

    ref, cur = tr, te
    out["psi"] = drift.feature_psi(ref, cur)
    out["psi_injected"] = drift.feature_psi(ref, drift.inject_shift(cur))
    out["psi_thresholds"] = {"watch": drift.WATCH, "alert": drift.ALERT}

    cats = triage.category_map(res["x"]["train"])
    bundles = {}
    for alias, name in (("champion", "lightgbm"), ("challenger", "logistic")):
        m = res["models"][name]
        path = serving.MODELS / f"{alias}.joblib"
        meta = {"algorithm": name, "target": triage.TARGET, "split": out["split"],
                "test_pr_auc": out[name]["calibrated"]["pr_auc"],
                "trained": time.strftime("%Y-%m-%d")}  # fmt: skip
        serving.save_bundle(path, m["model"], m["calibrator"], res["levels"], cats, meta)
        bundles[alias] = path
    out["bundles"] = {a: p.name for a, p in bundles.items()}

    (folder / "triage_results.json").write_text(json.dumps(out, indent=1), "utf-8")
    if not args.no_mlflow:
        try:
            import mlflow
        except ImportError:
            print("mlflow is not installed; nothing logged")
        else:
            uri = f"sqlite:///{(ROOT / 'data' / 'mlflow.db').as_posix()}"
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment("medassist-triage")
            with mlflow.start_run(run_name=f"triage-{time.strftime('%Y%m%d')}") as run:
                mlflow.log_params({"target": triage.TARGET, "split": args.split,
                                   "train_rows": len(tr), "test_rows": len(te),
                                   "lgb_trees": out["lightgbm_trees"]})  # fmt: skip
                for name in ("logistic", "lightgbm"):
                    for k in ("pr_auc", "roc_auc", "brier", "ece"):
                        mlflow.log_metric(f"{name}_{k}", out[name]["calibrated"][k])
                mlflow.log_artifact(str(folder / "triage_results.json"))
                for path in bundles.values():
                    mlflow.log_artifact(str(path))
                print("registered", register(out, bundles, run.info.run_id, uri))
    brief = {k: out[k] for k in ("sizes", "class_balance", "lightgbm", "logistic")}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
