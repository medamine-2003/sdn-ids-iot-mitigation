#!/usr/bin/env python3
"""Dataset loading/generation and multi-class ML training pipeline for SDN IDS.

Supports:
1. Automatically loading real InSDN CSV files placed in `data/` (e.g. Normal_data.csv,
   OVS.csv, metasploitable-2.csv, or a merged InSDN CSV).
2. Generating a realistic ~15,000-row synthetic SDN/IoT flow dataset (`data/sdn_flows.csv`)
   when no InSDN CSV files are present.

Exact 7-feature schema (1:1 with Ryu OpenFlow 1.3 flow stats):
    ["packet_count", "byte_count", "duration_sec", "packets_per_sec",
     "bytes_per_sec", "protocol", "dst_port"]

Trains and compares Decision Tree, Random Forest, KNN, and SVM, then persists:
    - models/best_sdn_ids.joblib
    - models/label_encoder.joblib
"""

from __future__ import annotations

import glob
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SYNTHETIC_CSV_PATH = DATA_DIR / "sdn_flows.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_sdn_ids.joblib"
LABEL_ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"

FEATURE_COLUMNS: List[str] = [
    "packet_count",
    "byte_count",
    "duration_sec",
    "packets_per_sec",
    "bytes_per_sec",
    "protocol",
    "dst_port",
]

TARGET_CLASSES: List[str] = ["Normal", "DoS", "DDoS", "Probe", "BruteForce"]

# Standard IP protocol numbers
PROTO_ICMP = 1
PROTO_TCP = 6
PROTO_UDP = 17


def normalize_insdn_label(raw_label: str) -> Optional[str]:
    """Map raw InSDN dataset labels into the 5 canonical SDN IDS classes."""
    text = str(raw_label).strip().lower()
    if text in {"normal", "benign"}:
        return "Normal"
    if "ddos" in text:
        return "DDoS"
    if "dos" in text:
        return "DoS"
    if "probe" in text or "scan" in text:
        return "Probe"
    if "bfa" in text or "brute" in text:
        return "BruteForce"
    return None


def find_insdn_csv_files(data_dir: Path) -> List[Path]:
    """Find candidate InSDN CSV files in data/ (excluding auto-generated sdn_flows.csv)."""
    candidates: List[Path] = []
    for path_str in sorted(glob.glob(str(data_dir / "*.csv"))):
        path = Path(path_str)
        if path.name == SYNTHETIC_CSV_PATH.name:
            continue
        candidates.append(path)
    return candidates


def load_insdn_dataset(csv_files: List[Path], max_rows: int = 50000) -> Optional[pd.DataFrame]:
    """Load and transform InSDN CSV file(s) into the exact 7-feature schema + label."""
    frames: List[pd.DataFrame] = []
    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, low_memory=False)
        except Exception as exc:
            print(f"[WARN] Could not read {csv_path.name}: {exc}")
            continue

        df.columns = [str(c).strip() for c in df.columns]

        # Case A: CSV already matches our 7-feature schema
        if all(col in df.columns for col in FEATURE_COLUMNS) and "label" in df.columns:
            sub = df[FEATURE_COLUMNS + ["label"]].copy()
            sub["label"] = sub["label"].map(normalize_insdn_label)
            sub = sub.dropna(subset=["label"])
            frames.append(sub)
            continue

        # Case B: Standard InSDN / CICFlowMeter column names
        label_col = next((c for c in df.columns if c.lower() == "label"), None)
        if label_col is None:
            print(f"[WARN] Skipping {csv_path.name}: missing 'Label' column.")
            continue

        required_cic = {"Tot Fwd Pkts", "TotLen Fwd Pkts", "Flow Duration", "Protocol", "Dst Port"}
        if not required_cic.issubset(df.columns):
            print(f"[WARN] Skipping {csv_path.name}: unrecognized schema.")
            continue

        fwd_pkts = pd.to_numeric(df["Tot Fwd Pkts"], errors="coerce").fillna(0.0)
        bwd_pkts = (
            pd.to_numeric(df["Tot Bwd Pkts"], errors="coerce").fillna(0.0)
            if "Tot Bwd Pkts" in df.columns
            else 0.0
        )
        fwd_bytes = pd.to_numeric(df["TotLen Fwd Pkts"], errors="coerce").fillna(0.0)
        bwd_bytes = (
            pd.to_numeric(df["TotLen Bwd Pkts"], errors="coerce").fillna(0.0)
            if "TotLen Bwd Pkts" in df.columns
            else 0.0
        )
        raw_duration = pd.to_numeric(df["Flow Duration"], errors="coerce").fillna(0.0)

        # InSDN / CICFlowMeter stores Flow Duration in microseconds
        duration_sec = np.where(raw_duration > 1000.0, raw_duration / 1e6, raw_duration)
        duration_sec = np.clip(duration_sec, 0.001, None)

        packet_count = np.clip(fwd_pkts + bwd_pkts, 1.0, None)
        byte_count = np.clip(fwd_bytes + bwd_bytes, 0.0, None)
        packets_per_sec = packet_count / duration_sec
        bytes_per_sec = byte_count / duration_sec

        protocol = pd.to_numeric(df["Protocol"], errors="coerce").fillna(0).astype(int)
        dst_port = pd.to_numeric(df["Dst Port"], errors="coerce").fillna(0).astype(int)

        mapped = pd.DataFrame(
            {
                "packet_count": packet_count,
                "byte_count": byte_count,
                "duration_sec": duration_sec,
                "packets_per_sec": packets_per_sec,
                "bytes_per_sec": bytes_per_sec,
                "protocol": protocol,
                "dst_port": dst_port,
                "label": df[label_col].map(normalize_insdn_label),
            }
        )
        mapped = mapped.replace([np.inf, -np.inf], np.nan).dropna()
        frames.append(mapped)

    if not frames:
        return None

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty or combined["label"].nunique() < 2:
        return None

    # Cap extremely large InSDN datasets while preserving class balance for fast training
    if len(combined) > max_rows:
        combined, _ = train_test_split(
            combined,
            train_size=max_rows,
            stratify=combined["label"],
            random_state=42,
        )
        combined = combined.reset_index(drop=True)

    return combined


def _build_flow_rows(
    rng: np.random.Generator,
    n: int,
    duration_range: Tuple[float, float],
    pps_range: Tuple[float, float],
    pkt_size_range: Tuple[float, float],
    protocols: np.ndarray,
    dst_ports: np.ndarray,
    label: str,
    packet_count_override: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Create mathematically consistent OpenFlow-style flow rows."""
    duration_sec = rng.uniform(duration_range[0], duration_range[1], size=n)
    duration_sec = np.clip(duration_sec, 0.001, None)

    if packet_count_override is not None:
        packet_count = np.clip(packet_count_override.astype(np.float64), 1.0, None)
    else:
        target_pps = rng.uniform(pps_range[0], pps_range[1], size=n)
        packet_count = np.clip(np.round(target_pps * duration_sec), 1.0, None)

    avg_pkt_size = rng.uniform(pkt_size_range[0], pkt_size_range[1], size=n)
    byte_count = np.round(packet_count * avg_pkt_size)

    packets_per_sec = packet_count / duration_sec
    bytes_per_sec = byte_count / duration_sec

    return pd.DataFrame(
        {
            "packet_count": packet_count.astype(int),
            "byte_count": byte_count.astype(int),
            "duration_sec": np.round(duration_sec, 4),
            "packets_per_sec": np.round(packets_per_sec, 4),
            "bytes_per_sec": np.round(bytes_per_sec, 4),
            "protocol": protocols.astype(int),
            "dst_port": dst_ports.astype(int),
            "label": label,
        }
    )


def generate_synthetic_dataset(output_path: Path, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 15,000-row SDN/IoT flow dataset matching OpenFlow 1.3 stats."""
    rng = np.random.default_rng(seed)
    parts: List[pd.DataFrame] = []

    # ------------------------------------------------------------------
    # 1. Normal traffic (6,000 rows: HTTP/HTTPS, MQTT/IoT, ICMP ping)
    # ------------------------------------------------------------------
    # 1a. Normal HTTP / Web traffic (2,400)
    n_http = 2400
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_http,
            duration_range=(0.5, 58.0),
            pps_range=(0.8, 35.0),
            pkt_size_range=(180.0, 1250.0),
            protocols=np.full(n_http, PROTO_TCP),
            dst_ports=rng.choice([80, 443, 8000, 8080], size=n_http, p=[0.35, 0.30, 0.20, 0.15]),
            label="Normal",
        )
    )

    # 1b. Normal MQTT / IoT telemetry traffic (2,200)
    n_mqtt = 2200
    mqtt_protos = rng.choice([PROTO_TCP, PROTO_UDP], size=n_mqtt, p=[0.65, 0.35])
    mqtt_ports = np.where(
        mqtt_protos == PROTO_TCP,
        rng.choice([1883, 8883], size=n_mqtt, p=[0.8, 0.2]),
        rng.choice([1883, 5683, 53, 123], size=n_mqtt, p=[0.4, 0.3, 0.2, 0.1]),
    )
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_mqtt,
            duration_range=(1.5, 60.0),
            pps_range=(0.2, 14.0),
            pkt_size_range=(64.0, 340.0),
            protocols=mqtt_protos,
            dst_ports=mqtt_ports,
            label="Normal",
        )
    )

    # 1c. Normal ICMP ping / health checks (1,400)
    n_icmp = 1400
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_icmp,
            duration_range=(1.0, 60.0),
            pps_range=(0.4, 3.0),
            pkt_size_range=(74.0, 118.0),
            protocols=np.full(n_icmp, PROTO_ICMP),
            dst_ports=np.zeros(n_icmp, dtype=int),
            label="Normal",
        )
    )

    # ------------------------------------------------------------------
    # 2. DoS attacks (2,250 rows: single-source ICMP / TCP SYN / UDP floods)
    # ------------------------------------------------------------------
    # 2a. ICMP flood (750)
    n_dos_icmp = 750
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_dos_icmp,
            duration_range=(0.3, 30.0),
            pps_range=(90.0, 1800.0),
            pkt_size_range=(64.0, 140.0),
            protocols=np.full(n_dos_icmp, PROTO_ICMP),
            dst_ports=np.zeros(n_dos_icmp, dtype=int),
            label="DoS",
        )
    )

    # 2b. TCP SYN flood (800)
    n_dos_syn = 800
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_dos_syn,
            duration_range=(0.3, 28.0),
            pps_range=(100.0, 2200.0),
            pkt_size_range=(54.0, 86.0),
            protocols=np.full(n_dos_syn, PROTO_TCP),
            dst_ports=rng.choice([80, 443, 8000, 8080, 1883], size=n_dos_syn),
            label="DoS",
        )
    )

    # 2c. UDP flood (700)
    n_dos_udp = 700
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_dos_udp,
            duration_range=(0.3, 28.0),
            pps_range=(95.0, 1900.0),
            pkt_size_range=(64.0, 420.0),
            protocols=np.full(n_dos_udp, PROTO_UDP),
            dst_ports=rng.choice([53, 80, 1883, 5683, 8000, 9999], size=n_dos_udp),
            label="DoS",
        )
    )

    # ------------------------------------------------------------------
    # 3. DDoS attacks (2,250 rows: high-volume distributed / amplification floods)
    # ------------------------------------------------------------------
    # 3a. Volumetric UDP amplification / flood (1,050)
    n_ddos_udp = 1050
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_ddos_udp,
            duration_range=(0.2, 20.0),
            pps_range=(1800.0, 11000.0),
            pkt_size_range=(500.0, 1450.0),
            protocols=np.full(n_ddos_udp, PROTO_UDP),
            dst_ports=rng.choice([53, 80, 123, 1883, 5683, 8000], size=n_ddos_udp),
            label="DDoS",
        )
    )

    # 3b. Distributed TCP flood (750)
    n_ddos_tcp = 750
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_ddos_tcp,
            duration_range=(0.2, 20.0),
            pps_range=(2000.0, 12000.0),
            pkt_size_range=(400.0, 1400.0),
            protocols=np.full(n_ddos_tcp, PROTO_TCP),
            dst_ports=rng.choice([80, 443, 8000, 8080, 1883], size=n_ddos_tcp),
            label="DDoS",
        )
    )

    # 3c. Distributed high-rate ICMP flood (450)
    n_ddos_icmp = 450
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_ddos_icmp,
            duration_range=(0.2, 18.0),
            pps_range=(2200.0, 10000.0),
            pkt_size_range=(512.0, 1450.0),
            protocols=np.full(n_ddos_icmp, PROTO_ICMP),
            dst_ports=np.zeros(n_ddos_icmp, dtype=int),
            label="DDoS",
        )
    )

    # ------------------------------------------------------------------
    # 4. Probe / Port Scan (2,250 rows: tiny packet counts across many ports)
    # ------------------------------------------------------------------
    n_probe = 2250
    probe_protos = rng.choice([PROTO_TCP, PROTO_UDP], size=n_probe, p=[0.82, 0.18])
    common_scan_ports = np.array(
        [21, 22, 23, 25, 53, 80, 110, 139, 143, 443, 445, 1433, 1883, 3306, 3389, 5432, 5900, 8000, 8080, 8443]
    )
    use_random_port = rng.random(n_probe) < 0.72
    probe_ports = np.where(
        use_random_port,
        rng.integers(1, 65535, size=n_probe),
        rng.choice(common_scan_ports, size=n_probe),
    )
    probe_pkts = rng.integers(1, 6, size=n_probe)
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_probe,
            duration_range=(0.002, 2.5),
            pps_range=(1.0, 100.0),  # unused due to override
            pkt_size_range=(54.0, 82.0),
            protocols=probe_protos,
            dst_ports=probe_ports,
            label="Probe",
            packet_count_override=probe_pkts,
        )
    )

    # ------------------------------------------------------------------
    # 5. BruteForce (2,250 rows: sustained auth attempts on login/service ports)
    # ------------------------------------------------------------------
    n_bf = 2250
    bf_ports = rng.choice([22, 21, 23, 3389, 1883, 80, 443], size=n_bf, p=[0.35, 0.15, 0.12, 0.10, 0.13, 0.08, 0.07])
    parts.append(
        _build_flow_rows(
            rng=rng,
            n=n_bf,
            duration_range=(1.5, 45.0),
            pps_range=(22.0, 110.0),
            pkt_size_range=(80.0, 210.0),
            protocols=np.full(n_bf, PROTO_TCP),
            dst_ports=bf_ports,
            label="BruteForce",
        )
    )

    df = pd.concat(parts, ignore_index=True)
    # Shuffle rows deterministically
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def load_or_create_dataset() -> Tuple[pd.DataFrame, str]:
    """Load an InSDN CSV from data/ if available, else generate data/sdn_flows.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    insdn_files = find_insdn_csv_files(DATA_DIR)
    if insdn_files:
        print(f"[INFO] Found external CSV file(s) in {DATA_DIR}: {[p.name for p in insdn_files]}")
        df_insdn = load_insdn_dataset(insdn_files)
        if df_insdn is not None:
            return df_insdn, f"InSDN CSV ({', '.join(p.name for p in insdn_files)})"
        print("[WARN] Could not parse external CSV(s) as InSDN format; falling back to synthetic dataset.")

    print(f"[INFO] No InSDN CSV detected in {DATA_DIR}. Generating synthetic SDN/IoT dataset...")
    df_synth = generate_synthetic_dataset(SYNTHETIC_CSV_PATH)
    return df_synth, f"Synthetic SDN/IoT dataset ({SYNTHETIC_CSV_PATH.name})"


def build_models() -> Dict[str, Pipeline]:
    """Return the four multi-class scikit-learn model pipelines to benchmark."""
    return {
        "Decision Tree": Pipeline(
            [
                ("clf", DecisionTreeClassifier(max_depth=16, min_samples_leaf=2, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=20,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)),
            ]
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)),
            ]
        ),
    }


def format_confusion_matrix(cm: np.ndarray, class_names: List[str]) -> str:
    """Format a labeled confusion matrix table for terminal output."""
    col_width = max(11, max(len(c) for c in class_names) + 2)
    header = " " * col_width + "".join(f"{name:>{col_width}}" for name in class_names)
    divider = "-" * len(header)
    lines = [
        "Rows = True Label, Columns = Predicted Label",
        header,
        divider,
    ]
    for idx, name in enumerate(class_names):
        row_vals = "".join(f"{int(val):>{col_width}}" for val in cm[idx])
        lines.append(f"{name:<{col_width}}{row_vals}")
    return "\n".join(lines)


def train_and_evaluate() -> None:
    """Run the end-to-end dataset prep, model comparison, and artifact saving."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df, source_desc = load_or_create_dataset()
    print(f"[INFO] Dataset source : {source_desc}")
    print(f"[INFO] Total samples  : {len(df):,}")
    print("[INFO] Class distribution:")
    for label, count in df["label"].value_counts().items():
        print(f"       - {label:<12}: {count:,}")

    # Convert to float64 NumPy array so inference in Ryu needs no DataFrame/pandas overhead
    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["label"].astype(str))
    class_names = list(label_encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    models = build_models()
    results: List[Dict[str, object]] = []

    print("\n[INFO] Training and evaluating classifiers (80/20 stratified split)...")
    for name, pipeline in models.items():
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        results.append(
            {
                "name": name,
                "pipeline": pipeline,
                "y_pred": y_pred,
                "accuracy": acc,
                "macro_precision": prec,
                "macro_recall": rec,
                "macro_f1": f1,
                "train_sec": train_sec,
            }
        )

    # Sort by Macro F1-Score, tie-break by Accuracy
    results.sort(key=lambda r: (float(r["macro_f1"]), float(r["accuracy"])), reverse=True)

    print("\n" + "=" * 86)
    print(
        f"{'Model':<16} {'Accuracy':>11} {'Macro Prec':>12} "
        f"{'Macro Rec':>12} {'Macro F1':>12} {'Train (s)':>12}"
    )
    print("-" * 86)
    for r in results:
        print(
            f"{str(r['name']):<16} "
            f"{float(r['accuracy']) * 100:>10.2f}% "
            f"{float(r['macro_precision']) * 100:>11.2f}% "
            f"{float(r['macro_recall']) * 100:>11.2f}% "
            f"{float(r['macro_f1']) * 100:>11.2f}% "
            f"{float(r['train_sec']):>11.2f}s"
        )
    print("=" * 86)

    best = results[0]
    best_name = str(best["name"])
    best_pipeline = best["pipeline"]
    best_y_pred = best["y_pred"]

    print(
        f"\n[BEST MODEL] {best_name} "
        f"(Macro F1: {float(best['macro_f1']) * 100:.2f}%, "
        f"Accuracy: {float(best['accuracy']) * 100:.2f}%)"
    )

    cm = confusion_matrix(y_test, best_y_pred)
    print("\nConfusion Matrix (Best Model):")
    print(format_confusion_matrix(cm, class_names))

    print("\nPer-Class Classification Report (Best Model):")
    print(classification_report(y_test, best_y_pred, target_names=class_names, digits=4, zero_division=0))

    joblib.dump(best_pipeline, BEST_MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    print(f"[SAVED] Best model pipeline : {BEST_MODEL_PATH}")
    print(f"[SAVED] Label encoder       : {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    train_and_evaluate()
