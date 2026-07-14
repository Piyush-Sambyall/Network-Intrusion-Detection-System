# Network Intrusion Detection System (ML-Based)

![Python](https://img.shields.io/badge/Language-Python-blue.svg)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange.svg)
![Random Forest](https://img.shields.io/badge/Model-Random%20Forest-green.svg)
![Cybersecurity](https://img.shields.io/badge/Focus-Network%20Security-red.svg)

## 1. Description
This project is an end-to-end machine-learning pipeline that classifies network traffic as **Benign**, **DDoS**, or **Port-Scan**. It handles the entire lifecycle: dataset generation, feature engineering from fundamental OSI-layer concepts, automated preprocessing, model training, and deep evaluation.

## 2. Performance & Results
The model achieves a high classification accuracy while explicitly minimizing false alarms, ensuring security analyst fatigue is kept to a minimum. 

| Metric | Value |
| :--- | :--- |
| **Dataset Size** | 42,000 network flow records |
| **Features Engineered** | 22 (19 numeric + 3 categorical) |
| **Test Accuracy** | **93.05%** |
| **False Positive Rate** | **1.84%** *(Benign flagged as attack; well under the 7% goal)* |
| **Model Architecture** | Random Forest (250 trees, depth 12, class-balanced) |

*Note: Full metrics (precision/recall/F1 per class, confusion matrix, and feature importances) are generated and saved in `reports/evaluation_report.json`, `reports/confusion_matrix.png`, and `reports/feature_importance.png`.*

## 3. Key Features & OSI Mapping
The pipeline extracts 22 distinct features to build realistic flow signatures.

*   **Network/Transport Layer (L3/L4):** `protocol_type`, `ttl`, `src_port`, `dst_port`, `window_size`, `src_bytes`, `dst_bytes`.
*   **Flow-Level Statistics:** `duration`, `count`, `srv_count`, `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate`, `srv_diff_host_rate`, `dst_host_count`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `flow_bytes_per_sec`, `flow_pkts_per_sec`.
*   **Application Layer (L7):** `service` (resolved from well-known ports).

**Attack Signatures Synthesized:**
*   **DDoS:** High volume, short duration, high error rate.
*   **Port Scan:** Many distinct ports, low bytes, high `diff_srv_rate`.

## 4. Methodology
*   **Preprocessing:** Categorical fields (`protocol_type`, `service`, `flag`) are label-encoded. All numeric features are standardized using `StandardScaler` before training.
*   **Model Choice (Random Forest):** Selected over a single decision tree or logistic regression due to its robustness to feature scale differences, built-in feature importance ranking, and strong baseline performance on tabular flow data. 
*   **Evaluation:** Uses a stratified 80/20 train/test split to preserve class ratios. The false-positive rate is tracked separately from overall accuracy because false alarms on benign traffic matter more in a real-world IDS than raw accuracy alone.
*   **False-Positive Optimization:** Achieved 1.84% FPR by utilizing `class_weight="balanced_subsample"`, tuning tree depth/leaf size, and utilizing the stratified splits to avoid overfitting to the majority benign class.

## 5. Why Synthetic Data?
Since no real packet capture was initially available, `generate_dataset.py` synthesizes flow-level records. Feature distributions are modeled on well-known IDS benchmark datasets (NSL-KDD / CICIDS-style features). Sensor noise, class overlap, and ~5% label noise are injected so the classification task is realistically hard rather than trivially separable.

**Using Real Traffic:** 
To use a real capture, simply export flow features (via CICFlowMeter, Zeek, or tshark) into a CSV using the same column names found in `train_model.py`. Everything downstream (preprocessing, training, evaluation, inference) works completely unchanged.

## 6. Repository Structure
```text

ids_project/
├── data/
│   ├── network_traffic.csv         # generated dataset (42,000 records)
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
