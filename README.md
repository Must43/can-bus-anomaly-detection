# CAN-Bus Intrusion Detection: Rules vs. Isolation Forest vs. Random Forest

Detecting injected messages on a vehicle's CAN bus, frame by frame, using the
public **HCRL Car-Hacking dataset** (real vehicle, DoS and Fuzzy injection attacks).

The goal is not to get the highest score on one dataset. It is to compare three types of detector
that an in-vehicle IDS could use and show where each one breaks.

## Approach

**Features per CAN frame** (`src/features.py`)
- Raw frame: CAN ID, DLC, 8 payload bytes, payload entropy
- Timing: time since the previous frame, time since the previous frame *with the same ID*
- Bus context over the last 100 frames: share of this ID, number of distinct IDs
- Per-ID profile learned from attack-free traffic: how far the frame's period and rate deviate from that ID's normal values (log ratio), and whether the ID is known

**Detectors** (`src/models.py`)

| Detector | Training data | Idea |
|---|---|---|
| Rule-based | attack-free capture only | ID whitelist + "arrives faster than half the ID's normal minimum period" |
| Isolation Forest | attack-free capture only | unsupervised anomaly score on CAN ID + per-ID timing deviation |
| Random Forest | labelled attack capture (first 60 %) | supervised classifier on all features |

**Evaluation:** chronological 60/40 split of each attack capture (no shuffling), 400,000 frames per capture, 160,000 test frames each.

## Results

| Capture | Detector | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|---|
| DoS | Rule-based | 0.998 | 1.000 | 0.999 | 0.05 % |
| DoS | Isolation Forest | 0.732 | 0.922 | 0.816 | 7.4 % |
| DoS | Random Forest | 1.000 | 1.000 | 1.000 | 0.00 % |
| Fuzzy | Rule-based | 0.996 | 0.990 | 0.993 | 0.10 % |
| Fuzzy | Isolation Forest | 0.657 | 0.669 | 0.663 | 7.5 % |
| Fuzzy | Random Forest | 1.000 | 1.000 | 1.000 | 0.002 % |
| **Fuzzy, RF trained on DoS** | Random Forest | 1.000 | **0.001** | 0.002 | 0.00 % |

Full metrics: [`results/metrics.json`](results/metrics.json)

## What I learned

1. **The supervised model only knows the attacks it was shown.** Random Forest is perfect on DoS and Fuzzy when it was trained on that same attack. Trained on DoS and tested on Fuzzy, it detects 0.1 % of attacks. Real vehicles see attacks nobody has labelled yet, so a perfect in-distribution score says little about that.
2. **Simple timing rules are a strong baseline.** Periodic ECU messages have a stable cycle time. "Unknown ID or arrives too early" catches both attack types with a false-positive rate around 0.1 %, without seeing any attack data.
3. **Isolation Forest needed per-ID features to work at all.** On raw timing features it missed almost all DoS frames, because normal traffic varies so much between IDs (10 ms vs. 1 s periods). Measuring each frame against its own ID's normal period brought DoS F1 from ~0 to 0.82. Its false-positive rate (~7 %) is still too high for in-vehicle use. During an attack the bus is congested, so *normal* frames also arrive off-schedule.
4. **The HCRL attacks are easy to separate.** DoS floods the bus with ID `0x000`. Results on this dataset overstate how a detector would do against a stealthy attacker who copies a real ID's timing.

## Run it

```bash
pip install -r requirements.txt
# Download the Car-Hacking dataset from HCRL:
#   https://ocslab.hksecurity.net/Datasets/car-hacking-dataset
# and put DoS_dataset.csv, Fuzzy_dataset.csv, normal_run_data.txt in ./data
python scripts/run_experiment.py --data-dir data --rows 400000
```

Runtime is about 1 minute on a laptop.

## Next steps
- Add the gear and RPM spoofing captures (same ID, forged payload). Timing rules should miss these, so it's the interesting case for payload-based models.
- Window-level detection (flag a 100 ms window instead of single frames) to cut false positives.
- Sequence model (LSTM / autoencoder) on per-ID payload sequences.

## Dataset
Seo, E., Song, H. M., & Kim, H. K. (2018). *GIDS: GAN based Intrusion Detection System for In-Vehicle Network.* PST 2018. Hacking and Countermeasure Research Lab (HCRL). The data is not redistributed here.
