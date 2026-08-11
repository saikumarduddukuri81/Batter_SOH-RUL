#!/usr/bin/env python3
"""Train an isolated NMC (BatICM) chained stacker — does not touch models/ (LFP).

Vehicle-level zero-shot split:
  - Train: first 15 vehicles (vehicle_1 … vehicle_15)
  - Holdout: remaining 4 (vehicle_16 … vehicle_19)

RUL training uses teacher-forced actual SOH; holdout RUL uses predicted SOH.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stacker import PLSR_FEATURES, XGB_FEATURES

logger = logging.getLogger(__name__)

PLSR_FEATURES = list(PLSR_FEATURES)
XGB_FEATURES = list(XGB_FEATURES)
FEATURE_COLS = PLSR_FEATURES + XGB_FEATURES

XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "n_jobs": -1,
    "random_state": 42,
}
EARLY_STOPPING_ROUNDS = 30
N_PLSR_COMPONENTS = 3
RIDGE_ALPHA = 1.0
N_TRAIN_VEHICLES = 15


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def vehicle_sort_key(vehicle_id: str) -> int:
    try:
        return int(str(vehicle_id).split("_")[-1])
    except ValueError:
        return 10**9


def load_baticm_matrix(features_dir: Path) -> pd.DataFrame:
    files = sorted(features_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {features_dir}")

    frames: list[pd.DataFrame] = []
    for path in files:
        df = pd.read_parquet(path)
        df = df.copy()
        # Prefer embedded cell_id; fall back to filename stem (vehicle_N_features → vehicle_N)
        if "cell_id" not in df.columns or df["cell_id"].isna().all():
            stem = path.stem.replace("_features", "")
            df["cell_id"] = stem
        df["vehicle_id"] = df["cell_id"].astype(str)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    missing = [c for c in FEATURE_COLS + ["SOH", "RUL", "vehicle_id"] if c not in data.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    data[FEATURE_COLS] = data[FEATURE_COLS].astype(float).fillna(0.0)
    data = data.loc[data[["SOH", "RUL"]].notna().all(axis=1)].reset_index(drop=True)
    logger.info(
        "Loaded %d rows from %d vehicles (%d files)",
        len(data),
        data["vehicle_id"].nunique(),
        len(files),
    )
    return data


def deterministic_vehicle_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    vehicles = sorted(df["vehicle_id"].unique().tolist(), key=vehicle_sort_key)
    if len(vehicles) < N_TRAIN_VEHICLES + 1:
        raise SystemExit(
            f"Need at least {N_TRAIN_VEHICLES + 1} vehicles for train/holdout; found {len(vehicles)}"
        )

    train_vehicles = vehicles[:N_TRAIN_VEHICLES]
    holdout_vehicles = vehicles[N_TRAIN_VEHICLES:]
    train = df.loc[df["vehicle_id"].isin(train_vehicles)].reset_index(drop=True)
    holdout = df.loc[df["vehicle_id"].isin(holdout_vehicles)].reset_index(drop=True)

    # Hard leakage guard
    leak = set(train["vehicle_id"]) & set(holdout["vehicle_id"])
    if leak:
        raise RuntimeError(f"Vehicle leakage detected: {leak}")

    logger.info("Train vehicles (%d): %s", len(train_vehicles), ", ".join(train_vehicles))
    logger.info("Holdout vehicles (%d): %s", len(holdout_vehicles), ", ".join(holdout_vehicles))
    logger.info(
        "Split sizes | train rows=%d | holdout rows=%d",
        len(train),
        len(holdout),
    )
    return train, holdout, train_vehicles, holdout_vehicles


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _fit_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> XGBRegressor:
    model = XGBRegressor(**XGB_PARAMS)
    if X_val is not None and y_val is not None and len(X_val):
        try:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                verbose=False,
            )
        except TypeError:
            model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        best = getattr(model, "best_iteration", None)
        if best is not None:
            logger.info("XGBoost early-stopped at iteration %s", best)
    else:
        model.fit(X_train, y_train)
    return model


def train_soh_stack(
    X_train: pd.DataFrame,
    y_soh: np.ndarray,
    X_val: pd.DataFrame | None = None,
    y_soh_val: np.ndarray | None = None,
) -> dict[str, Any]:
    X_plsr = X_train[PLSR_FEATURES].to_numpy(dtype=float)
    X_xgb = X_train[XGB_FEATURES].to_numpy(dtype=float)

    plsr_scaler = StandardScaler()
    X_plsr_s = plsr_scaler.fit_transform(X_plsr)
    n_comp = min(N_PLSR_COMPONENTS, X_plsr_s.shape[1], max(1, X_plsr_s.shape[0] - 1))
    plsr = PLSRegression(n_components=n_comp)
    plsr.fit(X_plsr_s, y_soh)
    plsr_pred_train = plsr.predict(X_plsr_s).ravel()

    X_xgb_val = None if X_val is None else X_val[XGB_FEATURES].to_numpy(dtype=float)
    xgb = _fit_xgb(X_xgb, y_soh, X_xgb_val, y_soh_val)
    xgb_pred_train = xgb.predict(X_xgb)

    meta_train = np.column_stack([plsr_pred_train, xgb_pred_train])
    meta_scaler = StandardScaler()
    meta_train_s = meta_scaler.fit_transform(meta_train)
    ridge = Ridge(alpha=RIDGE_ALPHA)
    ridge.fit(meta_train_s, y_soh)

    return {
        "plsr_scaler": plsr_scaler,
        "plsr": plsr,
        "xgb": xgb,
        "meta_scaler": meta_scaler,
        "ridge": ridge,
    }


def predict_soh(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    X_plsr_s = bundle["plsr_scaler"].transform(X[PLSR_FEATURES].to_numpy(dtype=float))
    plsr_pred = bundle["plsr"].predict(X_plsr_s).ravel()
    xgb_pred = bundle["xgb"].predict(X[XGB_FEATURES].to_numpy(dtype=float))
    meta = bundle["meta_scaler"].transform(np.column_stack([plsr_pred, xgb_pred]))
    return bundle["ridge"].predict(meta)


def train_rul_stack(
    X_train: pd.DataFrame,
    y_rul: np.ndarray,
    soh_feature_train: np.ndarray,
    X_val: pd.DataFrame | None = None,
    y_rul_val: np.ndarray | None = None,
    soh_feature_val: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train RUL with SOH appended (teacher-forced actual SOH on train)."""
    X_plsr = np.column_stack([X_train[PLSR_FEATURES].to_numpy(dtype=float), soh_feature_train])
    X_xgb = np.column_stack([X_train[XGB_FEATURES].to_numpy(dtype=float), soh_feature_train])

    plsr_scaler = StandardScaler()
    X_plsr_s = plsr_scaler.fit_transform(X_plsr)
    n_comp = min(N_PLSR_COMPONENTS, X_plsr_s.shape[1], max(1, X_plsr_s.shape[0] - 1))
    plsr = PLSRegression(n_components=n_comp)
    plsr.fit(X_plsr_s, y_rul)
    plsr_pred_train = plsr.predict(X_plsr_s).ravel()

    X_xgb_val = None
    if X_val is not None and soh_feature_val is not None:
        X_xgb_val = np.column_stack(
            [X_val[XGB_FEATURES].to_numpy(dtype=float), soh_feature_val]
        )
    xgb = _fit_xgb(X_xgb, y_rul, X_xgb_val, y_rul_val)
    xgb_pred_train = xgb.predict(X_xgb)

    meta_train = np.column_stack([plsr_pred_train, xgb_pred_train])
    meta_scaler = StandardScaler()
    meta_train_s = meta_scaler.fit_transform(meta_train)
    ridge = Ridge(alpha=RIDGE_ALPHA)
    ridge.fit(meta_train_s, y_rul)

    return {
        "plsr_scaler": plsr_scaler,
        "plsr": plsr,
        "xgb": xgb,
        "meta_scaler": meta_scaler,
        "ridge": ridge,
    }


def predict_rul(bundle: dict[str, Any], X: pd.DataFrame, soh_feature: np.ndarray) -> np.ndarray:
    X_plsr = np.column_stack([X[PLSR_FEATURES].to_numpy(dtype=float), soh_feature])
    X_xgb = np.column_stack([X[XGB_FEATURES].to_numpy(dtype=float), soh_feature])
    plsr_pred = bundle["plsr"].predict(bundle["plsr_scaler"].transform(X_plsr)).ravel()
    xgb_pred = bundle["xgb"].predict(X_xgb)
    meta = bundle["meta_scaler"].transform(np.column_stack([plsr_pred, xgb_pred]))
    return bundle["ridge"].predict(meta)


def internal_val_split(
    train_df: pd.DataFrame, n_val_vehicles: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve early-stopping vehicles from the train pool only (holdout untouched)."""
    vehicles = sorted(train_df["vehicle_id"].unique().tolist(), key=vehicle_sort_key)
    n_val = min(n_val_vehicles, max(1, len(vehicles) // 5))
    val_vehicles = vehicles[-n_val:]
    fit_vehicles = vehicles[:-n_val] if len(vehicles) > n_val else vehicles
    if not fit_vehicles:
        fit_vehicles = vehicles
        val_vehicles = vehicles[-1:]

    fit = train_df.loc[train_df["vehicle_id"].isin(fit_vehicles)].reset_index(drop=True)
    val = train_df.loc[train_df["vehicle_id"].isin(val_vehicles)].reset_index(drop=True)
    logger.info(
        "Internal ES split | fit vehicles=%s | val vehicles=%s",
        ", ".join(fit_vehicles),
        ", ".join(val_vehicles),
    )
    return fit, val


def save_nmc_artifacts(
    model_dir: Path,
    soh_bundle: dict[str, Any],
    rul_bundle: dict[str, Any],
    holdout_metrics: dict[str, Any],
    train_vehicles: list[str],
    holdout_vehicles: list[str],
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)

    # BatteryHealthStacker-compatible joblib payload (+ NMC metadata)
    payload = {
        "soh_plsr_scaler": soh_bundle["plsr_scaler"],
        "soh_meta_scaler": soh_bundle["meta_scaler"],
        "soh_plsr": soh_bundle["plsr"],
        "soh_meta": soh_bundle["ridge"],
        "rul_plsr_scaler": rul_bundle["plsr_scaler"],
        "rul_meta_scaler": rul_bundle["meta_scaler"],
        "rul_plsr": rul_bundle["plsr"],
        "rul_meta": rul_bundle["ridge"],
        "plsr_features": PLSR_FEATURES,
        "xgb_features": XGB_FEATURES,
        "n_plsr_components": N_PLSR_COMPONENTS,
        "ridge_alpha": RIDGE_ALPHA,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        "xgb_params": XGB_PARAMS,
        "training_meta": {
            "chemistry": "NMC",
            "dataset": "BatICM",
            "train_vehicles": train_vehicles,
            "holdout_vehicles": holdout_vehicles,
            "rul_train_soh_source": "actual_y_train_soh",
            "rul_infer_soh_source": "predicted_soh",
            "soh_xgb_best_iteration": getattr(soh_bundle["xgb"], "best_iteration", None),
            "rul_xgb_best_iteration": getattr(rul_bundle["xgb"], "best_iteration", None),
        },
    }
    joblib.dump(payload, model_dir / "stacker_sklearn.joblib")
    soh_bundle["xgb"].save_model(model_dir / "soh_xgb.json")
    rul_bundle["xgb"].save_model(model_dir / "rul_xgb.json")

    with (model_dir / "nmc_holdout_metrics.json").open("w") as f:
        json.dump(holdout_metrics, f, indent=2)

    with (model_dir / "manifest.json").open("w") as f:
        json.dump(
            {
                "chemistry": "NMC",
                "plsr_features": PLSR_FEATURES,
                "xgb_features": XGB_FEATURES,
                "train_vehicles": train_vehicles,
                "holdout_vehicles": holdout_vehicles,
                "artifacts": [
                    "stacker_sklearn.joblib",
                    "soh_xgb.json",
                    "rul_xgb.json",
                    "nmc_holdout_metrics.json",
                ],
            },
            f,
            indent=2,
        )

    logger.info("Saved NMC artifacts → %s", model_dir)


def train_nmc_pipeline(features_dir: Path, model_dir: Path) -> dict[str, Any]:
    if model_dir.resolve() == (ROOT / "models").resolve():
        raise SystemExit("Refusing to write NMC models into models/ (LFP). Use models/nmc/")

    df = load_baticm_matrix(features_dir)
    train_df, holdout_df, train_vehicles, holdout_vehicles = deterministic_vehicle_split(df)
    fit_df, val_df = internal_val_split(train_df)

    y_soh_fit = fit_df["SOH"].to_numpy(dtype=float)
    y_rul_fit = fit_df["RUL"].to_numpy(dtype=float)
    y_soh_val = val_df["SOH"].to_numpy(dtype=float)
    y_rul_val = val_df["RUL"].to_numpy(dtype=float)

    logger.info("=== Level 1: SOH stack ===")
    soh_bundle = train_soh_stack(
        fit_df[FEATURE_COLS],
        y_soh_fit,
        X_val=val_df[FEATURE_COLS],
        y_soh_val=y_soh_val,
    )

    logger.info("=== Level 2: RUL stack (teacher-forced actual SOH) ===")
    # Actual SOH on fit/val for RUL training only
    rul_bundle = train_rul_stack(
        fit_df[FEATURE_COLS],
        y_rul_fit,
        soh_feature_train=y_soh_fit,
        X_val=val_df[FEATURE_COLS],
        y_rul_val=y_rul_val,
        soh_feature_val=y_soh_val,
    )

    logger.info("=== Zero-shot holdout evaluation ===")
    X_hold = holdout_df[FEATURE_COLS]
    y_soh_hold = holdout_df["SOH"].to_numpy(dtype=float)
    y_rul_hold = holdout_df["RUL"].to_numpy(dtype=float)

    pred_soh = predict_soh(soh_bundle, X_hold)
    # Chained inference: predicted SOH → RUL (never actual holdout SOH)
    pred_rul = predict_rul(rul_bundle, X_hold, soh_feature=pred_soh)

    soh_m = metrics(y_soh_hold, pred_soh)
    rul_m = metrics(y_rul_hold, pred_rul)
    logger.info(
        "Holdout SOH → RMSE=%.5f  MAE=%.5f  R2=%.4f",
        soh_m["RMSE"],
        soh_m["MAE"],
        soh_m["R2"],
    )
    logger.info(
        "Holdout RUL → RMSE=%.2f  MAE=%.2f  R2=%.4f",
        rul_m["RMSE"],
        rul_m["MAE"],
        rul_m["R2"],
    )

    holdout_metrics = {
        "SOH": soh_m,
        "RUL": rul_m,
        "n_train_rows": int(len(train_df)),
        "n_holdout_rows": int(len(holdout_df)),
        "train_vehicles": train_vehicles,
        "holdout_vehicles": holdout_vehicles,
        "chemistry": "NMC",
        "dataset": "BatICM",
    }
    save_nmc_artifacts(
        model_dir,
        soh_bundle,
        rul_bundle,
        holdout_metrics,
        train_vehicles,
        holdout_vehicles,
    )
    return holdout_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "baticm_features",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models" / "nmc",
        help="Isolated NMC artifact directory (must not be models/)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    train_nmc_pipeline(args.features_dir, args.model_dir)
    logger.info("NMC training complete.")


if __name__ == "__main__":
    main()
