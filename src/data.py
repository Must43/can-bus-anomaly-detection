"""Load the HCRL Car-Hacking dataset into a pandas DataFrame.

Each line of the attack CSVs looks like:
    timestamp, CAN ID (hex), DLC, data bytes (hex, DLC of them), flag
where flag is 'R' (regular message) or 'T' (injected attack message).
Frames with DLC < 8 have fewer byte columns, so we parse line by line.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_hcrl_csv(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    timestamps, ids, dlcs, payloads, labels = [], [], [], [], []

    with open(path) as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            parts = line.strip().split(",")
            dlc = int(parts[2])
            data_bytes = [int(b, 16) for b in parts[3:3 + dlc]]
            data_bytes += [0] * (8 - dlc)  # pad short frames to 8 bytes

            timestamps.append(float(parts[0]))
            ids.append(int(parts[1], 16))
            dlcs.append(dlc)
            payloads.append(data_bytes)
            labels.append(1 if parts[-1] == "T" else 0)

    df = pd.DataFrame(np.array(payloads, dtype=np.uint8),
                      columns=[f"b{k}" for k in range(8)])
    df.insert(0, "timestamp", timestamps)
    df.insert(1, "can_id", ids)
    df.insert(2, "dlc", dlcs)
    df["label"] = labels
    return df


def load_hcrl_normal_txt(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Parse the attack-free capture (normal_run_data.txt), e.g.
    'Timestamp: 1479121434.850202  ID: 0350  000  DLC: 8  05 28 84 66 6d 00 00 a2'
    All frames are normal, so label = 0.
    """
    timestamps, ids, dlcs, payloads = [], [], [], []
    with open(path) as f:
        for i, line in enumerate(f):
            if max_rows is not None and i >= max_rows:
                break
            tok = line.split()
            if len(tok) < 7:
                continue
            dlc = int(tok[6])
            data_bytes = [int(b, 16) for b in tok[7:7 + dlc]]
            data_bytes += [0] * (8 - dlc)
            timestamps.append(float(tok[1]))
            ids.append(int(tok[3], 16))
            dlcs.append(dlc)
            payloads.append(data_bytes)

    df = pd.DataFrame(np.array(payloads, dtype=np.uint8),
                      columns=[f"b{k}" for k in range(8)])
    df.insert(0, "timestamp", timestamps)
    df.insert(1, "can_id", ids)
    df.insert(2, "dlc", dlcs)
    df["label"] = 0
    return df
