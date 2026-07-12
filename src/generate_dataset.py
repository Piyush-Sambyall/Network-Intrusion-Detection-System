"""
generate_dataset.py
-------------------
Generates a synthetic network packet dataset for the Intrusion Detection
System project. Features are modeled on real-world flow-level statistics
used in well-known IDS datasets (e.g., NSL-KDD / CICIDS), grounded in
OSI-layer fundamentals:

  Layer 3/4 (Network/Transport): protocol_type, ttl, src_bytes, dst_bytes,
                                  window_size, src_port, dst_port
  Flow-level statistics:         duration, count, srv_count, serror_rate,
                                  rerror_rate, same_srv_rate, diff_srv_rate,
                                  srv_diff_host_rate, dst_host_count,
                                  dst_host_srv_count, dst_host_same_srv_rate,
                                  flow_bytes_per_sec, flow_pkts_per_sec
  Layer 7 (Application):         service (mapped from well-known ports)

Three traffic classes are simulated:
  0 = BENIGN
  1 = DDOS        (high volume, short duration, high error rate, single service)
  2 = PORT_SCAN   (many distinct destination ports/services, low bytes, low duration)

Run:
    python generate_dataset.py --n 42000 --out ../data/network_traffic.csv
"""

import argparse
import numpy as np
import pandas as pd

RNG_SEED = 42

WELL_KNOWN_PORTS = {
    80: "http", 443: "https", 21: "ftp", 22: "ssh", 23: "telnet",
    25: "smtp", 53: "dns", 110: "pop3", 143: "imap", 3389: "rdp",
}
SERVICE_NAMES = list(WELL_KNOWN_PORTS.values()) + ["other"]
PROTOCOLS = ["tcp", "udp", "icmp"]
FLAGS = ["SF", "S0", "REJ", "RSTO", "RSTR"]  # connection status flags


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def generate_benign(n, rng):
    df = pd.DataFrame({
        "duration": rng.exponential(scale=8.0, size=n),
        "protocol_type": rng.choice(PROTOCOLS, size=n, p=[0.75, 0.20, 0.05]),
        "src_port": rng.integers(1024, 65535, size=n),
        "dst_port": rng.choice(list(WELL_KNOWN_PORTS.keys()), size=n),
        "flag": rng.choice(FLAGS, size=n, p=[0.85, 0.05, 0.05, 0.03, 0.02]),
        "src_bytes": rng.lognormal(mean=6.5, sigma=1.0, size=n),
        "dst_bytes": rng.lognormal(mean=7.0, sigma=1.2, size=n),
        "ttl": rng.integers(48, 65, size=n),
        "window_size": rng.integers(4096, 65535, size=n),
        "count": rng.integers(1, 20, size=n),
        "srv_count": rng.integers(1, 15, size=n),
        "serror_rate": _clip01(rng.normal(0.02, 0.02, size=n)),
        "rerror_rate": _clip01(rng.normal(0.02, 0.02, size=n)),
        "same_srv_rate": _clip01(rng.normal(0.85, 0.1, size=n)),
        "diff_srv_rate": _clip01(rng.normal(0.1, 0.08, size=n)),
        "srv_diff_host_rate": _clip01(rng.normal(0.1, 0.08, size=n)),
        "dst_host_count": rng.integers(1, 40, size=n),
        "dst_host_srv_count": rng.integers(1, 30, size=n),
        "dst_host_same_srv_rate": _clip01(rng.normal(0.8, 0.12, size=n)),
    })
    df["flow_bytes_per_sec"] = (df["src_bytes"] + df["dst_bytes"]) / (df["duration"] + 0.01)
    df["flow_pkts_per_sec"] = (df["count"] + df["srv_count"]) / (df["duration"] + 0.01)
    df["service"] = df["dst_port"].map(WELL_KNOWN_PORTS).fillna("other")
    df["label"] = "BENIGN"
    return df


def generate_ddos(n, rng):
    df = pd.DataFrame({
        "duration": rng.exponential(scale=0.4, size=n),
        "protocol_type": rng.choice(PROTOCOLS, size=n, p=[0.5, 0.45, 0.05]),
        "src_port": rng.integers(1024, 65535, size=n),
        "dst_port": rng.choice([80, 443, 53], size=n, p=[0.5, 0.4, 0.1]),
        "flag": rng.choice(FLAGS, size=n, p=[0.1, 0.55, 0.25, 0.06, 0.04]),
        "src_bytes": rng.lognormal(mean=3.5, sigma=0.8, size=n),
        "dst_bytes": rng.lognormal(mean=2.0, sigma=0.8, size=n),
        "ttl": rng.integers(30, 128, size=n),  # spoofed TTLs vary widely
        "window_size": rng.integers(0, 4096, size=n),
        "count": rng.integers(200, 1000, size=n),
        "srv_count": rng.integers(200, 1000, size=n),
        "serror_rate": _clip01(rng.normal(0.85, 0.1, size=n)),
        "rerror_rate": _clip01(rng.normal(0.4, 0.15, size=n)),
        "same_srv_rate": _clip01(rng.normal(0.95, 0.05, size=n)),
        "diff_srv_rate": _clip01(rng.normal(0.03, 0.03, size=n)),
        "srv_diff_host_rate": _clip01(rng.normal(0.05, 0.05, size=n)),
        "dst_host_count": rng.integers(150, 255, size=n),
        "dst_host_srv_count": rng.integers(150, 255, size=n),
        "dst_host_same_srv_rate": _clip01(rng.normal(0.95, 0.05, size=n)),
    })
    df["flow_bytes_per_sec"] = (df["src_bytes"] + df["dst_bytes"]) / (df["duration"] + 0.01)
    df["flow_pkts_per_sec"] = (df["count"] + df["srv_count"]) / (df["duration"] + 0.01)
    df["service"] = df["dst_port"].map(WELL_KNOWN_PORTS).fillna("other")
    df["label"] = "DDOS"
    return df


def generate_port_scan(n, rng):
    df = pd.DataFrame({
        "duration": rng.exponential(scale=0.2, size=n),
        "protocol_type": rng.choice(PROTOCOLS, size=n, p=[0.9, 0.05, 0.05]),
        "src_port": rng.integers(1024, 65535, size=n),
        "dst_port": rng.integers(1, 65535, size=n),  # scans sweep many ports
        "flag": rng.choice(FLAGS, size=n, p=[0.05, 0.35, 0.45, 0.1, 0.05]),
        "src_bytes": rng.lognormal(mean=1.5, sigma=0.5, size=n),
        "dst_bytes": rng.lognormal(mean=0.5, sigma=0.5, size=n),
        "ttl": rng.integers(55, 65, size=n),
        "window_size": rng.integers(0, 1024, size=n),
        "count": rng.integers(20, 150, size=n),
        "srv_count": rng.integers(1, 5, size=n),
        "serror_rate": _clip01(rng.normal(0.6, 0.15, size=n)),
        "rerror_rate": _clip01(rng.normal(0.5, 0.15, size=n)),
        "same_srv_rate": _clip01(rng.normal(0.05, 0.05, size=n)),
        "diff_srv_rate": _clip01(rng.normal(0.9, 0.08, size=n)),
        "srv_diff_host_rate": _clip01(rng.normal(0.8, 0.1, size=n)),
        "dst_host_count": rng.integers(50, 255, size=n),
        "dst_host_srv_count": rng.integers(1, 10, size=n),
        "dst_host_same_srv_rate": _clip01(rng.normal(0.05, 0.05, size=n)),
    })
    df["flow_bytes_per_sec"] = (df["src_bytes"] + df["dst_bytes"]) / (df["duration"] + 0.01)
    df["flow_pkts_per_sec"] = (df["count"] + df["srv_count"]) / (df["duration"] + 0.01)
    df["service"] = df["dst_port"].map(WELL_KNOWN_PORTS).fillna("other")
    df["label"] = "PORT_SCAN"
    return df


NUMERIC_COLS_FOR_NOISE = [
    "duration", "src_bytes", "dst_bytes", "count", "srv_count",
    "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "window_size",
]


def add_realistic_overlap(df, rng, noise_frac=0.24, blend_frac=0.22, label_noise_frac=0.065):
    """
    Real-world traffic is never perfectly separable. This introduces:
      1. Measurement/sensor noise on numeric features.
      2. Class overlap by blending a fraction of each class's feature
         values toward the global mean (stealthy attacks that mimic
         benign behavior; bursty benign traffic that looks attack-like).
      3. A small amount of label noise (annotation error), which is
         common in hand-labeled security datasets.
    """
    df = df.copy()
    n = len(df)

    for col in NUMERIC_COLS_FOR_NOISE:
        std = df[col].std()
        df[col] = df[col] + rng.normal(0, std * noise_frac, size=n)
        if col in ["serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
                   "srv_diff_host_rate", "dst_host_same_srv_rate"]:
            df[col] = _clip01(df[col])
        else:
            df[col] = df[col].clip(lower=0)

    blend_idx = rng.choice(n, size=int(n * blend_frac), replace=False)
    global_means = df[NUMERIC_COLS_FOR_NOISE].mean()
    blend_weight = rng.uniform(0.25, 0.5, size=len(blend_idx))
    for i, w in zip(blend_idx, blend_weight):
        for col in NUMERIC_COLS_FOR_NOISE:
            df.loc[i, col] = (1 - w) * df.loc[i, col] + w * global_means[col]

    label_noise_idx = rng.choice(n, size=int(n * label_noise_frac), replace=False)
    all_labels = df["label"].unique()
    for i in label_noise_idx:
        other_labels = [l for l in all_labels if l != df.loc[i, "label"]]
        df.loc[i, "label"] = rng.choice(other_labels)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=42000, help="total number of records")
    parser.add_argument("--out", type=str, default="../data/network_traffic.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(RNG_SEED)

    # Realistic class distribution: mostly benign, attacks are minority classes
    n_benign = int(args.n * 0.70)
    n_ddos = int(args.n * 0.18)
    n_scan = args.n - n_benign - n_ddos

    parts = [
        generate_benign(n_benign, rng),
        generate_ddos(n_ddos, rng),
        generate_port_scan(n_scan, rng),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1.0, random_state=RNG_SEED).reset_index(drop=True)  # shuffle

    df = add_realistic_overlap(df, rng)
    df["flow_bytes_per_sec"] = (df["src_bytes"] + df["dst_bytes"]) / (df["duration"] + 0.01)
    df["flow_pkts_per_sec"] = (df["count"] + df["srv_count"]) / (df["duration"] + 0.01)

    # round numeric columns for readability
    for col in ["duration", "src_bytes", "dst_bytes", "flow_bytes_per_sec", "flow_pkts_per_sec"]:
        df[col] = df[col].round(3)
    for col in ["serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
                "srv_diff_host_rate", "dst_host_same_srv_rate"]:
        df[col] = df[col].round(4)

    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} records to {args.out}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
