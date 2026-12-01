"""Train and evaluate three CAN intrusion detectors on the HCRL Car-Hacking data.

Usage:
    python scripts/run_experiment.py --data-dir data --rows 400000

Setup
-----
* Rule-based baseline and Isolation Forest are *unsupervised*: they are
  fitted only on the attack-free capture (normal_run_data.txt). They never
  see an attack during training.
* Random Forest is *supervised*: it is trained on the labelled first 60 % of
  an attack capture and tested on the last 40 % (chronological split, no
  shuffling, so neighbouring frames don't leak from train into test).
* Unseen-attack test: the Random Forest trained on DoS is evaluated on the
  Fuzzy capture, to show what happens when the attack type is new.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_hcrl_csv, load_hcrl_normal_txt  # noqa: E402
from features import NormalProfile, build_features  # noqa: E402
from models import (ISO_FEATURES, RuleBasedDetector,  # noqa: E402
                    isolation_forest_predict, make_isolation_forest,
                    make_random_forest)

CAPTURES = {"DoS": "DoS_dataset.csv", "Fuzzy": "Fuzzy_dataset.csv"}
TRAIN_SHARE = 0.6


def scores(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)), 5),
        "false_positives": int(fp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--rows", type=int, default=400_000)
    ap.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = ap.parse_args()

    # 1) Unsupervised detectors: fit on attack-free traffic only
    t0 = time.time()
    normal = load_hcrl_normal_txt(args.data_dir / "normal_run_data.txt",
                                  max_rows=args.rows)
    X_normal, _ = build_features(normal)
    profile = NormalProfile().fit(X_normal)
    X_normal = profile.transform(X_normal)
    rule = RuleBasedDetector().fit(X_normal)
    iso = make_isolation_forest(contamination=0.005).fit(X_normal[ISO_FEATURES])
    print(f"[normal] {len(X_normal):,} attack-free frames, fitted in "
          f"{time.time() - t0:.0f}s")

    # 2) Evaluate on each attack capture
    results, test_sets, rfs = {}, {}, {}
    for name, fname in CAPTURES.items():
        df = load_hcrl_csv(args.data_dir / fname, max_rows=args.rows)
        X, y = build_features(df)
        X = profile.transform(X)
        split = int(TRAIN_SHARE * len(X))
        X_tr, X_te, y_tr, y_te = X[:split], X[split:], y[:split], y[split:]
        test_sets[name] = (X_te, y_te)

        rfs[name] = make_random_forest().fit(X_tr, y_tr)
        results[name] = {
            "test_frames": len(X_te),
            "attack_share_in_test": round(float(y_te.mean()), 4),
            "rule_based": scores(y_te, rule.predict(X_te)),
            "isolation_forest": scores(
                y_te, isolation_forest_predict(iso, X_te[ISO_FEATURES])),
            "random_forest": scores(y_te, rfs[name].predict(X_te)),
            "rf_top_features": dict(sorted(
                zip(X.columns, rfs[name].feature_importances_.round(4).tolist()),
                key=lambda kv: -kv[1])[:5]),
        }
        print(f"[{name}] {len(X_te):,} test frames "
              f"({y_te.mean():.1%} attack)")
        for model in ("rule_based", "isolation_forest", "random_forest"):
            print(f"   {model:17s} {results[name][model]}")

    # 3) Unseen attack: supervised model trained on DoS, tested on Fuzzy
    X_te, y_te = test_sets["Fuzzy"]
    results["rf_trained_on_DoS_tested_on_Fuzzy"] = scores(
        y_te, rfs["DoS"].predict(X_te))
    print("[RF DoS -> Fuzzy]", results["rf_trained_on_DoS_tested_on_Fuzzy"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
