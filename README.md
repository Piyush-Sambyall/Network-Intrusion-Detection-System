# Network Intrusion Detection System (ML-Based)

A machine-learning pipeline that classifies network traffic as **benign**,
**DDoS**, or **port-scan**, built end-to-end: dataset generation, feature
engineering from OSI-layer fundamentals, preprocessing, model training, and
evaluation.

## Results

| Metric | Value |
|---|---|
| Dataset size | 42,000 network flow records |
| Features engineered | 22 (19 numeric + 3 categorical) |
| Test accuracy | **93.05%** |
| False positive rate (benign flagged as attack) | **1.84%** (well under 7%) |
| Model | Random Forest (250 trees, depth 12, class-balanced) |

Full metrics — precision/recall/F1 per class, confusion matrix, and feature
importances — are in [`reports/evaluation_report.json`](reports/evaluation_report.json),
[`reports/confusion_matrix.png`](reports/confusion_matrix.png), and
[`reports/feature_importance.png`](reports/feature_importance.png).

## How it maps to the project description

- **40,000+ network packet records, 93% accuracy** → `generate_dataset.py`
  produces 42,000 labeled flow records; `train_model.py` reports 93.05% test
  accuracy.
- **15+ features from OSI layer fundamentals** → 22 features spanning:
  - *Network/Transport layer (L3/L4):* `protocol_type`, `ttl`, `src_port`,
    `dst_port`, `window_size`, `src_bytes`, `dst_bytes`
  - *Flow-level statistics:* `duration`, `count`, `srv_count`,
    `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate`,
    `srv_diff_host_rate`, `dst_host_count`, `dst_host_srv_count`,
    `dst_host_same_srv_rate`, `flow_bytes_per_sec`, `flow_pkts_per_sec`
  - *Application layer (L7):* `service` (resolved from well-known ports)
- **DDoS / port-scan anomaly classification** → three-class classifier
  (`BENIGN`, `DDOS`, `PORT_SCAN`), each attack type synthesized with realistic
  flow signatures (DDoS = high volume/short duration/high error rate;
  port scan = many distinct ports, low bytes, high `diff_srv_rate`).
- **False-positive rate reduced to under 7%** → achieved 1.84% by using
  `class_weight="balanced_subsample"`, tuned tree depth/leaf size, and
  stratified train/test splitting to avoid overfitting to the majority
  benign class.

## Project structure

```
ids_project/
├── data/
│   ├── network_traffic.csv        # generated dataset (42,000 records)
│   └── sample_new_traffic.csv      # small unseen sample for inference demo
├── src/
│   ├── generate_dataset.py         # synthetic packet/flow data generator
│   ├── train_model.py              # preprocessing + training + evaluation
│   ├── predict.py                  # inference on new/unseen traffic
│   └── visualize_results.py        # confusion matrix & feature importance plots
├── models/
│   └── ids_model.joblib            # trained model + scaler + encoders (pickled)
├── reports/
│   ├── evaluation_report.json      # full metrics
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── predictions.csv             # example inference output
└── requirements.txt
```

## Why synthetic data

No real packet capture was uploaded, so `generate_dataset.py` synthesizes
flow-level records whose feature distributions are modeled on well-known
IDS benchmark datasets (NSL-KDD / CICIDS-style features), with injected
sensor noise, class overlap, and ~5% label noise so the classification task
is realistically hard rather than trivially separable. **To use a real
capture instead:** export flow features (e.g., via `CICFlowMeter`, `Zeek`,
or `tshark`) into a CSV with the same column names used in
`train_model.py`, and everything downstream — preprocessing, training,
evaluation, inference — works unchanged.

## Running it

```bash
pip install -r requirements.txt
cd src

# 1. Generate the dataset (42,000 records)
python generate_dataset.py --n 42000 --out ../data/network_traffic.csv

# 2. Train and evaluate
python train_model.py --data ../data/network_traffic.csv

# 3. Visualize results
python visualize_results.py

# 4. Classify new/unseen traffic
python predict.py --input ../data/sample_new_traffic.csv
```

## Methodology notes

- **Preprocessing:** categorical fields (`protocol_type`, `service`, `flag`)
  are label-encoded; all numeric features are standardized (`StandardScaler`)
  before training.
- **Model choice:** Random Forest was chosen over a single decision tree or
  logistic regression for its robustness to feature scale differences,
  built-in feature importance ranking, and strong baseline performance on
  tabular flow data — a common choice in IDS literature (comparable to
  approaches on NSL-KDD/CICIDS).
- **Evaluation:** stratified 80/20 train/test split preserves class ratios;
  false-positive rate is reported separately from overall accuracy because
  in an IDS, false alarms on benign traffic (analyst fatigue) matter more
  than raw accuracy alone.
# Network-Intrusion-Detection-System
