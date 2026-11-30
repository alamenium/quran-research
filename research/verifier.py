"""Phase IV/V: learn when the identifier's answer should not be shown.

Task: binary classification, y = 1 when the final system's answer is wrong
(after allowing word-for-word identical locations). A good verifier lets the
app say "not sure, keep reciting" instead of showing a wrong verse.

Split (no speaker appears in two splits)
  train/validation  stress_train + hard_train: clips from the 5 dev reciters.
                    Hyperparameters: grid search with leave-one-reciter-out
                    cross-validation (5 folds), scored by average precision.
  test              stress_test and hard_test (15 unseen reciters) and the
                    real-recording corpora (RetaSy, TLOG, user, Neana; v3 Husary
                    clips and duplicate files removed).

Models: logistic regression, random forest, histogram gradient boosting,
compared with the decoder's own confidence score as a baseline.

    ./.venv/bin/python research/verifier.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, dev_reciters, write_json  # noqa: E402

FEATURES = [
    "gate_open", "passage", "base_score", "base_span", "text_margin", "log_candidates",
    "pred_span", "same_text_locations", "transcript_words", "chars_per_sec",
    "chosen_loss_per_token", "chosen_loss_per_frame", "tokens_per_frame", "ctc_margin",
    "transcript_vs_answer", "len_ratio", "blank_frac", "conf_nonblank",
    "conf_min_decile", "entropy_mean", "duration_s",
]
SEED = 0


def load():
    df = pd.read_csv(RESULTS / "verifier_features.csv")
    meta = {}
    for c in df["corpus"].unique():
        p = Path(__file__).resolve().parent / "cache" / "nemo" / c / "_meta.json"
        if p.exists():
            meta[c] = json.load(open(p))
    df["sha256"] = [meta.get(c, {}).get(i, {}).get("sha256") for c, i in zip(df.corpus, df.id)]
    return df


def split(df):
    df = df[df["no_answer"] == 0].copy()
    train = df[df.corpus.isin(["stress_train", "hard_train"])].copy()
    dev = set(dev_reciters())
    test = df[~df.corpus.isin(["stress_train", "hard_train", "stress_dev", "set_a"])].copy()
    # (v1 and stress_dev were used to tune the decoder, so they are not test data)
    test = test[~test.speaker.isin(dev)]
    test = test.drop_duplicates("sha256")             # mixed100 repeats personal193 files
    test = test[~test.sha256.isin(set(train.sha256))]
    test["group"] = np.select([test.corpus == "stress_test", test.corpus == "hard_test"],
                              ["held-out reciters", "hard conditions"], "real recordings")
    return train, test


def models():
    num = FEATURES
    pre_lin = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler())]), num)])
    pre_tree = ColumnTransformer([("num", SimpleImputer(strategy="median", add_indicator=True), num)])
    return {
        "Logistic regression": (
            Pipeline([("pre", pre_lin), ("clf", LogisticRegression(max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
        "Random forest": (
            Pipeline([("pre", pre_tree), ("clf", RandomForestClassifier(
                n_estimators=300, random_state=SEED, n_jobs=4))]),
            {"clf__max_depth": [3, 6, None], "clf__min_samples_leaf": [1, 5, 20],
             "clf__max_features": ["sqrt", 0.5], "clf__class_weight": [None, "balanced"]}),
        "Gradient boosting": (
            Pipeline([("pre", pre_tree), ("clf", HistGradientBoostingClassifier(random_state=SEED))]),
            {"clf__learning_rate": [0.03, 0.1], "clf__max_depth": [2, 3, None],
             "clf__max_iter": [100, 300], "clf__l2_regularization": [0.0, 1.0]}),
    }


def best_f1_threshold(y, p):
    best = (0.0, 0.5)
    for t in np.unique(np.round(p, 4)):
        f = f1_score(y, p >= t, zero_division=0)
        if f > best[0]:
            best = (f, float(t))
    return best[1]


def risk_coverage(y, p):
    """Answer the most trustworthy clips first; error rate among answered."""
    order = np.argsort(p)                    # low predicted error first
    ys = np.asarray(y)[order]
    n = len(ys)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(ys) / np.arange(1, n + 1)
    return cov, risk


def main():
    df = load()
    train, test = split(df)
    X, y, g = train[FEATURES], train["error"].values, train["speaker"].values
    cv = LeaveOneGroupOut()
    report = {"n_train": int(len(train)), "train_errors": int(y.sum()),
              "train_reciters": sorted(set(g)), "n_test": int(len(test)),
              "test_errors": int(test["error"].sum()),
              "test_by_group": test.groupby("group")["error"].agg(["sum", "count"]).to_dict(),
              "models": {}}
    print(f"train {len(train)} clips, {y.sum()} errors; test {len(test)}, {test.error.sum()} errors")
    fitted = {}
    for name, (est, grid) in models().items():
        gs = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
        gs.fit(X, y, groups=g)
        oof = cross_val_predict(clone(gs.best_estimator_), X, y, groups=g, cv=cv,
                                method="predict_proba")[:, 1]
        thr = best_f1_threshold(y, oof)
        pt = gs.best_estimator_.predict_proba(test[FEATURES])[:, 1]
        yt = test["error"].values
        res = {
            "best_params": {k: (v if not isinstance(v, float) or np.isfinite(v) else None)
                            for k, v in gs.best_params_.items()},
            "cv_average_precision": float(gs.best_score_),
            "cv_roc_auc": float(roc_auc_score(y, oof)),
            "threshold": thr,
            "test_roc_auc": float(roc_auc_score(yt, pt)),
            "test_average_precision": float(average_precision_score(yt, pt)),
            "test_f1": float(f1_score(yt, pt >= thr, zero_division=0)),
            "test_precision": float(precision_score(yt, pt >= thr, zero_division=0)),
            "test_recall": float(recall_score(yt, pt >= thr, zero_division=0)),
            "test_brier": float(brier_score_loss(yt, pt)),
            "flagged": int((pt >= thr).sum()),
            "by_group": {},
        }
        for grp, sub in test.groupby("group"):
            ps = gs.best_estimator_.predict_proba(sub[FEATURES])[:, 1]
            ys = sub["error"].values
            res["by_group"][grp] = {
                "n": int(len(sub)), "errors": int(ys.sum()),
                "roc_auc": float(roc_auc_score(ys, ps)) if 0 < ys.sum() < len(ys) else None,
                "average_precision": float(average_precision_score(ys, ps)) if ys.sum() else None,
            }
        report["models"][name] = res
        fitted[name] = (gs.best_estimator_, pt)
        print(f"{name:20s} cvAP={res['cv_average_precision']:.3f} testAUC={res['test_roc_auc']:.3f} "
              f"testAP={res['test_average_precision']:.3f} F1={res['test_f1']:.3f} {gs.best_params_}")

    # baselines: signals the decoder already exposes (higher = more likely wrong)
    yt = test["error"].values
    proxies = {
        "CTC loss per token": test["chosen_loss_per_token"].fillna(test["chosen_loss_per_token"].max()).values,
        "Text match score": -test["base_score"].values,
    }
    report["baselines"] = {k: {"test_roc_auc": float(roc_auc_score(yt, v)),
                               "test_average_precision": float(average_precision_score(yt, v))}
                           for k, v in proxies.items()}
    for k, v in report["baselines"].items():
        print(f"baseline {k:20s} testAUC={v['test_roc_auc']:.3f} testAP={v['test_average_precision']:.3f}")

    # selection by cross-validated average precision (never by test)
    chosen = max(report["models"], key=lambda k: report["models"][k]["cv_average_precision"])
    report["selected"] = chosen
    est, pt = fitted[chosen]
    thr = report["models"][chosen]["threshold"]
    answered = pt < thr
    report["operating_point"] = {
        "threshold": thr,
        "coverage": float(answered.mean()),
        "error_rate_all": float(yt.mean()),
        "error_rate_answered": float(yt[answered].mean()) if answered.any() else None,
        "errors_caught": int(yt[~answered].sum()),
        "correct_withheld": int((1 - yt[~answered]).sum()),
    }
    cov, risk = risk_coverage(yt, pt)
    cov_b, risk_b = risk_coverage(yt, proxies["CTC loss per token"])
    curves = {"coverage": cov.tolist(), "risk": risk.tolist(),
              "coverage_baseline": cov_b.tolist(), "risk_baseline": risk_b.tolist()}
    for target in (0.90, 0.95):
        k = int(target * len(cov)) - 1
        report["operating_point"][f"risk_at_{int(target*100)}"] = float(risk[k])
        report["operating_point"][f"risk_at_{int(target*100)}_baseline"] = float(risk_b[k])

    # permutation importance on the test set (drop in average precision)
    pi = permutation_importance(est, test[FEATURES], yt, scoring="average_precision",
                                n_repeats=30, random_state=SEED, n_jobs=1)
    report["permutation_importance"] = sorted(
        [{"feature": f, "mean": float(m), "std": float(s)}
         for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)],
        key=lambda x: -x["mean"])
    lr = fitted["Logistic regression"][0]
    names = lr.named_steps["pre"].get_feature_names_out()
    report["lr_coefficients"] = sorted(
        [{"feature": n.replace("num__", ""), "coef": float(c)}
         for n, c in zip(names, lr.named_steps["clf"].coef_[0])], key=lambda x: -abs(x["coef"]))
    import joblib
    joblib.dump({"model": est, "features": FEATURES, "threshold": thr, "selected": chosen},
                RESULTS / "verifier_model.joblib")
    write_json(RESULTS / "verifier_report.json", report)
    write_json(RESULTS / "verifier_curves.json", curves)
    test.assign(p_error=pt).to_csv(RESULTS / "verifier_test_predictions.csv", index=False)
    print("selected", chosen, json.dumps(report["operating_point"], indent=1))
    print("top features", report["permutation_importance"][:6])


if __name__ == "__main__":
    main()
