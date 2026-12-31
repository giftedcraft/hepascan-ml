"""Compare liver stiffness with reported heart-failure history in two NHANES releases."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


def load_cycle(year, suffix, folder):
    columns = {"LUX": ["SEQN", "LUAXSTAT", "LUXSMED"], "MCQ": ["SEQN", "MCQ160B"],
               "DEMO": ["SEQN", "RIDAGEYR"]}
    frames, sources = [], []
    for component, fields in columns.items():
        name = f"{component}_{suffix}.xpt"
        url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}"
        path = folder / name
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen(url, timeout=35) as response:
                raw = response.read()
        frame = pd.read_sas(BytesIO(raw), format="xport")
        frame.columns = frame.columns.str.upper()
        frames.append(frame[fields])
        if not path.exists():
            path.write_bytes(raw)
        sources.append({"url": url, "sha256": hashlib.sha256(raw).hexdigest()})
    data = frames[0].merge(frames[1], on="SEQN", validate="one_to_one")
    data = data.merge(frames[2], on="SEQN", validate="one_to_one")
    complete = data["LUAXSTAT"].eq(1) & data["MCQ160B"].isin([1, 2]) & data["RIDAGEYR"].ge(20)
    complete &= np.isfinite(data["LUXSMED"]) & data["LUXSMED"].gt(0)
    return data.loc[complete], sources


def score(train, test, fields):
    y = train["MCQ160B"].eq(1).to_numpy()
    target = test["MCQ160B"].eq(1).to_numpy()
    x, holdout = (table[fields].to_numpy(dtype=float) for table in (train, test))
    mean, scale = x.mean(axis=0), x.std(axis=0)
    x = np.column_stack((np.ones(len(x)), (x - mean) / scale))
    holdout = np.column_stack((np.ones(len(holdout)), (holdout - mean) / scale))

    def loss(beta):
        logits = x @ beta
        return np.mean(np.logaddexp(0, logits) - y * logits), (expit(logits) - y) @ x / len(y)

    fitted = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not fitted.success:
        raise RuntimeError(fitted.message)
    p = expit(holdout @ fitted.x)
    n_yes, n_no = int(target.sum()), int((~target).sum())
    auc = (rankdata(p)[target].sum() - n_yes * (n_yes + 1) / 2) / (n_yes * n_no)
    return {
        "holdout_roc_auc": float(auc), "holdout_brier": float(np.mean((p - target)**2)),
        "research_fit": {"fields": fields, "training_mean": mean.tolist(), "training_sd": scale.tolist(),
                         "intercept": float(fitted.x[0]), "coefficients": fitted.x[1:].tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, a = load_cycle(2017, "J", args.output)
    test, b = load_cycle(2021, "L", args.output)
    if set(train["SEQN"]) & set(test["SEQN"]):
        raise ValueError("NHANES releases overlap.")
    train["log_kpa"], test["log_kpa"] = np.log(train["LUXSMED"]), np.log(test["LUXSMED"])
    summary = {
        "target": "Self-reported history of being told by a health professional of congestive heart failure",
        "analysis": "Unweighted, cross-sectional research comparison in adults with complete exams",
        "train": {"release": "2017–2018", "count": len(train), "yes": int(train["MCQ160B"].eq(1).sum())},
        "test": {"release": "August 2021–August 2023", "count": len(test), "yes": int(test["MCQ160B"].eq(1).sum())},
        "stiffness_only": score(train, test, ["log_kpa"]),
        "age_only_research_comparator": score(train, test, ["RIDAGEYR"]),
        "age_and_stiffness_research_comparator": score(train, test, ["RIDAGEYR", "log_kpa"]),
        "sources": a + b,
    }
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (args.output / "summary.json").write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
