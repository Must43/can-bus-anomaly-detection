"""Feature engineering for per-frame CAN intrusion detection.

The idea: injection attacks change *timing* and *ID statistics* on the bus
more than they change individual payloads. So besides the raw frame fields
we compute:
  - dt_same_id   : time since the previous frame with the same CAN ID
                   (periodic ECU messages have a stable period; injected
                   copies break it)
  - dt_prev      : time since the previous frame on the bus
                   (a DoS flood makes this tiny)
  - id_rate      : how often this ID appeared in the last WINDOW frames
  - unique_ids   : number of distinct IDs in the last WINDOW frames
                   (fuzzing sends many random IDs)
  - payload_entropy : Shannon entropy of the 8 data bytes
"""
import numpy as np
import pandas as pd

WINDOW = 100  # frames


def _byte_entropy(payload: np.ndarray) -> np.ndarray:
    ent = np.zeros(len(payload))
    for i, row in enumerate(payload):
        _, counts = np.unique(row, return_counts=True)
        p = counts / counts.sum()
        ent[i] = -(p * np.log2(p)).sum()
    return ent


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)
    feats = pd.DataFrame(index=df.index)

    feats["can_id"] = df["can_id"]
    feats["dlc"] = df["dlc"]
    for k in range(8):
        feats[f"b{k}"] = df[f"b{k}"]

    # Timing features on a log scale: CAN periods span 0.1 ms .. 1 s, and on a
    # linear scale tree-based splits almost never land near the tiny values
    # that a flood attack produces.
    dt_prev = df["timestamp"].diff().fillna(0.0)
    dt_same = df.groupby("can_id")["timestamp"].diff().fillna(1.0)
    feats["dt_prev"] = dt_prev
    feats["dt_same_id"] = dt_same
    feats["log_dt_prev"] = np.log10(dt_prev + 1e-6)
    feats["log_dt_same_id"] = np.log10(dt_same + 1e-6)

    # Rolling ID statistics over the last WINDOW frames
    ids = df["can_id"].to_numpy()
    id_rate = np.zeros(len(df))
    unique_ids = np.zeros(len(df))
    for i in range(len(df)):
        window = ids[max(0, i - WINDOW + 1): i + 1]
        id_rate[i] = np.count_nonzero(window == ids[i]) / len(window)
        unique_ids[i] = len(np.unique(window))
    feats["id_rate"] = id_rate
    feats["unique_ids"] = unique_ids

    payload = df[[f"b{k}" for k in range(8)]].to_numpy()
    feats["payload_entropy"] = _byte_entropy(payload)

    return feats, df["label"].to_numpy()


class NormalProfile:
    """Per-ID statistics learned from attack-free traffic.

    Raw timing differs a lot between IDs (one ECU sends every 10 ms, another
    every 1 s), so "normal" is very spread out and point-based anomaly
    detectors struggle. Expressing each frame relative to *its own ID's*
    normal behaviour makes normal traffic tight around 0 and attacks stand out.
    """

    def fit(self, X: pd.DataFrame):
        g = X.groupby("can_id")
        self.period = g["dt_same_id"].median().to_dict()
        self.rate = g["id_rate"].median().to_dict()
        self.global_period = float(X["dt_same_id"].median())
        self.global_rate = float(X["id_rate"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        period = X["can_id"].map(self.period).fillna(self.global_period)
        rate = X["can_id"].map(self.rate).fillna(self.global_rate)
        X["log_period_ratio"] = np.log10((X["dt_same_id"] + 1e-6) / period)
        X["log_rate_ratio"] = np.log10((X["id_rate"] + 1e-3) / rate)
        X["id_known"] = X["can_id"].isin(self.period.keys()).astype(int)
        return X
