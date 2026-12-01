"""Detectors: a rule-based baseline, Isolation Forest and Random Forest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier


class RuleBasedDetector:
    """Classic IDS rules learned from normal traffic only.

    A frame is flagged if
      1. its CAN ID never appeared in normal traffic (ID whitelist), or
      2. it arrives much faster than that ID's normal period
         (dt_same_id < RATIO * 5th-percentile period of that ID).
    """
    RATIO = 0.5

    def fit(self, X: pd.DataFrame):
        self.min_period = (X.groupby("can_id")["dt_same_id"]
                           .quantile(0.05).to_dict())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        known = X["can_id"].isin(self.min_period.keys()).to_numpy()
        period = X["can_id"].map(self.min_period).fillna(0).to_numpy()
        too_fast = X["dt_same_id"].to_numpy() < self.RATIO * period
        return (~known | too_fast).astype(int)


def make_isolation_forest(contamination: float, seed: int = 42):
    return IsolationForest(n_estimators=200, contamination=contamination,
                           random_state=seed, n_jobs=-1)


# Isolation Forest works on two features: the frame's CAN ID and how far its
# timing deviates from that ID's normal period (see features.NormalProfile).
# Adding window features (id_rate, unique_ids) raised false positives,
# because during an attack the *normal* frames around it shift too.
ISO_FEATURES = ["can_id", "log_period_ratio"]


def isolation_forest_predict(model, X) -> np.ndarray:
    # sklearn returns -1 for anomalies, +1 for normal
    return (model.predict(X) == -1).astype(int)


def make_random_forest(seed: int = 42):
    return RandomForestClassifier(n_estimators=200, max_depth=20,
                                  class_weight="balanced",
                                  random_state=seed, n_jobs=-1)
