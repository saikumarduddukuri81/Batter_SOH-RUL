#!/usr/bin/env python3
"""Train chained stacked SOH/RUL models with GroupKFold CV and production checkpointing."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stacker import PLSR_FEATURES, XGB_FEATURES, BatteryHealthStacker

logger = logging.getLogger(__name__)

FEATURE_COLS = PLSR_FEATURES + XGB_FEATURES
TARGET_SOH = "SOH"
TARGET_RUL = "RUL"
RUL_CAP = 500  # piecewise RUL target capping (cycles)


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_feature_matrix(features_dir: Path) -> pd.DataFrame:
    """Load all parquet shards and force cell_id from filename to prevent leakage."""
    parquet_files = sorted(features_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {features_dir}")

    frames: list[pd.DataFrame] = []
    for path in parquet_files:
        df = pd.read_parquet(path)
        # CRITICAL: derive cell_id from filename (not embedded column) for grouping
        df = df.copy()
        df["cell_id"] = path.stem
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    logger.info(
        "Loaded %d rows from %d cells (%d parquet files)",
        len(data),
        data["cell_id"].nunique(),
        len(parquet_files),
    )
    return data


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Impute feature NaNs with 0 (safe for always-missing MATR dT_dt) and drop bad targets."""
    required = FEATURE_COLS + [TARGET_SOH, TARGET_RUL, "cell_id"]
    absent = [c for c in required if c not in df.columns]
    if absent:
        raise KeyError(f"Missing required columns: {absent}")

    keep = required + ([c for c in ("cycle_number", "window_size") if c in df.columns])
    out = df[keep].copy()

    # MATR dT_dt is often entirely NaN (~28s charge < 300s window) — impute 0
    feature_nan_before = int(out[FEATURE_COLS].isna().sum().sum())
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0.0)

    target_mask = out[[TARGET_SOH, TARGET_RUL]].notna().all(axis=1)
    dropped = int((~target_mask).sum())
    out = out.loc[target_mask].reset_index(drop=True)

    # Piecewise RUL: cap far-horizon labels so the model focuses on actionable horizon
    n_capped = int((out[TARGET_RUL] > RUL_CAP).sum())
    out[TARGET_RUL] = np.minimum(out[TARGET_RUL].to_numpy(dtype=float), RUL_CAP)

    logger.info(
        "Prepared features: imputed %d feature NaNs with 0; dropped %d rows with NaN targets; "
        "capped RUL at %d for %d rows",
        feature_nan_before,
        dropped,
        RUL_CAP,
        n_capped,
    )
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def run_group_kfold_cv(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, list[dict[str, float]]]:
    """Evaluate architecture with GroupKFold grouped by cell_id."""
    X = df[FEATURE_COLS]
    y_soh = df[TARGET_SOH].to_numpy(dtype=float)
    y_rul = df[TARGET_RUL].to_numpy(dtype=float)
    groups = df["cell_id"].to_numpy()

    n_groups = df["cell_id"].nunique()
    n_splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    fold_metrics: dict[str, list[dict[str, float]]] = {"SOH": [], "RUL": []}

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y_soh, groups), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_soh_train, y_soh_val = y_soh[train_idx], y_soh[val_idx]
        y_rul_train, y_rul_val = y_rul[train_idx], y_rul[val_idx]

        train_cells = df.iloc[train_idx]["cell_id"].nunique()
        val_cells = df.iloc[val_idx]["cell_id"].nunique()
        logger.info(
            "Fold %d/%d | train rows=%d cells=%d | val rows=%d cells=%d",
            fold,
            n_splits,
            len(X_train),
            train_cells,
            len(X_val),
            val_cells,
        )

        model = BatteryHealthStacker()
        model.fit(
            X_train,
            y_soh_train,
            y_rul_train,
            X_val=X_val,
            y_soh_val=y_soh_val,
            y_rul_val=y_rul_val,
        )
        preds = model.predict(X_val)

        soh_m = regression_metrics(y_soh_val, preds["Predicted_SOH"])
        rul_m = regression_metrics(y_rul_val, preds["Predicted_RUL"])
        fold_metrics["SOH"].append(soh_m)
        fold_metrics["RUL"].append(rul_m)

        logger.info(
            "Fold %d SOH  → RMSE=%.5f  MAE=%.5f  R2=%.4f",
            fold,
            soh_m["RMSE"],
            soh_m["MAE"],
            soh_m["R2"],
        )
        logger.info(
            "Fold %d RUL  → RMSE=%.2f  MAE=%.2f  R2=%.4f",
            fold,
            rul_m["RMSE"],
            rul_m["MAE"],
            rul_m["R2"],
        )

    for target, metrics_list in fold_metrics.items():
        mean = {k: float(np.mean([m[k] for m in metrics_list])) for k in ("RMSE", "MAE", "R2")}
        std = {k: float(np.std([m[k] for m in metrics_list])) for k in ("RMSE", "MAE", "R2")}
        logger.info(
            "CV mean %s → RMSE=%.5f±%.5f  MAE=%.5f±%.5f  R2=%.4f±%.4f",
            target,
            mean["RMSE"],
            std["RMSE"],
            mean["MAE"],
            std["MAE"],
            mean["R2"],
            std["R2"],
        )

    return fold_metrics


def train_production_model(
    df: pd.DataFrame,
    model_dir: Path,
    holdout_fraction: float = 0.15,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Final train/holdout split by cell_id; holdout used for XGB early stopping + report."""
    X = df[FEATURE_COLS]
    y_soh = df[TARGET_SOH].to_numpy(dtype=float)
    y_rul = df[TARGET_RUL].to_numpy(dtype=float)
    groups = df["cell_id"].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=holdout_fraction, random_state=random_state
    )
    train_idx, hold_idx = next(splitter.split(X, y_soh, groups))

    X_train, X_hold = X.iloc[train_idx], X.iloc[hold_idx]
    y_soh_train, y_soh_hold = y_soh[train_idx], y_soh[hold_idx]
    y_rul_train, y_rul_hold = y_rul[train_idx], y_rul[hold_idx]

    logger.info(
        "Production split | train rows=%d cells=%d | holdout rows=%d cells=%d",
        len(X_train),
        df.iloc[train_idx]["cell_id"].nunique(),
        len(X_hold),
        df.iloc[hold_idx]["cell_id"].nunique(),
    )

    model = BatteryHealthStacker()
    model.fit(
        X_train,
        y_soh_train,
        y_rul_train,
        X_val=X_hold,
        y_soh_val=y_soh_hold,
        y_rul_val=y_rul_hold,
    )
    preds = model.predict(X_hold)

    holdout_metrics = {
        "SOH": regression_metrics(y_soh_hold, preds["Predicted_SOH"]),
        "RUL": regression_metrics(y_rul_hold, preds["Predicted_RUL"]),
    }
    logger.info(
        "Holdout SOH → RMSE=%.5f MAE=%.5f R2=%.4f",
        holdout_metrics["SOH"]["RMSE"],
        holdout_metrics["SOH"]["MAE"],
        holdout_metrics["SOH"]["R2"],
    )
    logger.info(
        "Holdout RUL → RMSE=%.2f MAE=%.2f R2=%.4f",
        holdout_metrics["RUL"]["RMSE"],
        holdout_metrics["RUL"]["MAE"],
        holdout_metrics["RUL"]["R2"],
    )

    model.save(model_dir)
    metrics_path = model_dir / "holdout_metrics.json"
    with metrics_path.open("w") as f:
        json.dump(holdout_metrics, f, indent=2)
    logger.info("Wrote holdout metrics to %s", metrics_path)
    return holdout_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "features",
        help="Directory of per-cell feature parquet files",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models",
        help="Directory to save production model artifacts",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="GroupKFold splits")
    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.15,
        help="Fraction of cells held out for final early-stopping / report",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-cv", action="store_true", help="Skip GroupKFold CV")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)

    df = prepare_dataframe(load_feature_matrix(args.features_dir))

    cv_metrics = None
    if not args.skip_cv:
        logger.info("=== GroupKFold cross-validation (grouped by cell_id) ===")
        cv_metrics = run_group_kfold_cv(
            df, n_splits=args.n_splits, random_state=args.random_state
        )
        args.model_dir.mkdir(parents=True, exist_ok=True)
        with (args.model_dir / "cv_metrics.json").open("w") as f:
            json.dump(cv_metrics, f, indent=2)

    logger.info("=== Final production training ===")
    train_production_model(
        df,
        model_dir=args.model_dir,
        holdout_fraction=args.holdout_fraction,
        random_state=args.random_state,
    )
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
