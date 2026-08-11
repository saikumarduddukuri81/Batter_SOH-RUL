#!/usr/bin/env python3
"""Train Tier-1 IsolationForest anomaly detector for early-life cells (EFC < 20)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "R_internal",
    "dT_dt",
    "CC_CV_Ratio",
    "Variance",
    "Q_retention",
]
EFC_THRESHOLD = 20.0
CONTAMINATION = 0.03


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_early_life_features(features_dir: Path) -> pd.DataFrame:
    parquet_files = sorted(features_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {features_dir}")

    frames: list[pd.DataFrame] = []
    for path in parquet_files:
        df = pd.read_parquet(path)
        df = df.copy()
        df["cell_id"] = path.stem
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    early = data.loc[data["EFC_k"] < EFC_THRESHOLD].copy()
    logger.info(
        "Loaded %d rows from %d cells; early-life (EFC < %.0f): %d rows across %d cells",
        len(data),
        data["cell_id"].nunique(),
        EFC_THRESHOLD,
        len(early),
        early["cell_id"].nunique(),
    )
    return early


def prepare_anomaly_matrix(early: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    missing = [c for c in ANOMALY_FEATURES + ["cell_id", "EFC_k"] if c not in early.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # MATR dT_dt is often NaN (short charge windows); impute 0 like Tier-2 pipeline
    X = early[ANOMALY_FEATURES].astype(float).fillna(0.0)
    meta = early[["cell_id", "EFC_k"]].copy()
    if "cycle_number" in early.columns:
        meta["cycle_number"] = early["cycle_number"]
    return meta, X.to_numpy(dtype=float)


def build_pipeline(
    n_estimators: int = 100,
    contamination: float = CONTAMINATION,
    random_state: int = 42,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_tier1(
    features_dir: Path,
    model_path: Path,
    n_estimators: int = 100,
    contamination: float = CONTAMINATION,
    random_state: int = 42,
) -> dict:
    early = load_early_life_features(features_dir)
    if early.empty:
        raise SystemExit("No early-life samples found (EFC_k < 20).")

    meta, X = prepare_anomaly_matrix(early)
    pipeline = build_pipeline(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )

    logger.info(
        "Fitting IsolationForest (n_estimators=%d, contamination=%.3f) on %d samples × %d features",
        n_estimators,
        contamination,
        X.shape[0],
        X.shape[1],
    )
    pipeline.fit(X)

    # IsolationForest: -1 = anomaly, 1 = normal
    labels = pipeline.predict(X)
    scores = pipeline.decision_function(X)
    is_anomaly = labels == -1

    meta = meta.copy()
    meta["anomaly_label"] = labels
    meta["anomaly_score"] = scores
    anomalous_cells = sorted(meta.loc[is_anomaly, "cell_id"].unique().tolist())

    n_samples = int(len(meta))
    n_anom_rows = int(is_anomaly.sum())
    n_anom_cells = len(anomalous_cells)

    logger.info("Early-life samples scanned: %d", n_samples)
    logger.info(
        "Anomalous rows flagged: %d (%.2f%%)",
        n_anom_rows,
        100.0 * n_anom_rows / max(n_samples, 1),
    )
    logger.info("Anomalous cells flagged: %d / %d", n_anom_cells, meta["cell_id"].nunique())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "features": list(ANOMALY_FEATURES),
        "efc_threshold": EFC_THRESHOLD,
        "contamination": contamination,
        "n_estimators": n_estimators,
        "random_state": random_state,
    }
    joblib.dump(artifact, model_path)
    logger.info("Saved Tier-1 anomaly pipeline → %s", model_path)

    metrics = {
        "n_early_life_samples": n_samples,
        "n_early_life_cells": int(meta["cell_id"].nunique()),
        "n_anomalous_rows": n_anom_rows,
        "n_anomalous_cells": n_anom_cells,
        "anomalous_cell_ids": anomalous_cells,
        "contamination": contamination,
        "features": list(ANOMALY_FEATURES),
        "model_path": str(model_path),
    }
    metrics_path = model_path.with_name("tier1_anomaly_metrics.json")
    with metrics_path.open("w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote metrics → %s", metrics_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "features",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "tier1_anomaly.pkl",
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--contamination", type=float, default=CONTAMINATION)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    train_tier1(
        features_dir=args.features_dir,
        model_path=args.model_path,
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
