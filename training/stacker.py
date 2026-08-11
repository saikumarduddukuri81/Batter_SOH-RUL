"""Chained stacked regression architecture for SOH → RUL battery prognostics."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

PLSR_FEATURES = ["Q_retention", "Q_window", "deltaQ_Wk", "Variance"]
XGB_FEATURES = [
    "EFC_k",
    "Minimum",
    "Skewness",
    "Kurtosis",
    "Early_Capacity",
    "Capacity_Delta",
    "R_internal",
    "dT_dt",
    "CC_CV_Ratio",
    "Abuse_Flag",
]

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 1000,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "n_jobs": -1,
    "random_state": 42,
}


class BatteryHealthStacker:
    """Chained SOH → RUL stacked ensemble (PLSR + XGBoost → Ridge).

    Head 1 predicts SOH from routed feature groups.
    Head 2 predicts RUL using the same groups plus Predicted_SOH.
    """

    def __init__(
        self,
        n_plsr_components: int = 3,
        ridge_alpha: float = 1.0,
        early_stopping_rounds: int = 30,
        xgb_params: dict[str, Any] | None = None,
    ) -> None:
        self.n_plsr_components = n_plsr_components
        self.ridge_alpha = ridge_alpha
        self.early_stopping_rounds = early_stopping_rounds
        self.xgb_params = {**DEFAULT_XGB_PARAMS, **(xgb_params or {})}

        self.plsr_features = list(PLSR_FEATURES)
        self.xgb_features = list(XGB_FEATURES)

        # SOH head
        self.soh_plsr_scaler: StandardScaler | None = None
        self.soh_meta_scaler: StandardScaler | None = None
        self.soh_plsr: PLSRegression | None = None
        self.soh_xgb: XGBRegressor | None = None
        self.soh_meta: Ridge | None = None

        # RUL head (chained)
        self.rul_plsr_scaler: StandardScaler | None = None
        self.rul_meta_scaler: StandardScaler | None = None
        self.rul_plsr: PLSRegression | None = None
        self.rul_xgb: XGBRegressor | None = None
        self.rul_meta: Ridge | None = None

        self.is_fitted_: bool = False
        self.training_meta_: dict[str, Any] = {}

    def _new_xgb(self) -> XGBRegressor:
        return XGBRegressor(**self.xgb_params)

    def _fit_soh_head(
        self,
        X_train: pd.DataFrame,
        y_soh_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_soh_val: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit SOH stack and return in-sample / train-set SOH predictions."""
        X_plsr_train = X_train[self.plsr_features].to_numpy(dtype=float)
        X_xgb_train = X_train[self.xgb_features].to_numpy(dtype=float)

        self.soh_plsr_scaler = StandardScaler()
        X_plsr_train_s = self.soh_plsr_scaler.fit_transform(X_plsr_train)

        n_comp = min(self.n_plsr_components, X_plsr_train_s.shape[1], max(1, X_plsr_train_s.shape[0] - 1))
        self.soh_plsr = PLSRegression(n_components=n_comp)
        self.soh_plsr.fit(X_plsr_train_s, y_soh_train)
        soh_plsr_train = self.soh_plsr.predict(X_plsr_train_s).ravel()

        self.soh_xgb = self._new_xgb()
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_soh_val is not None:
            X_xgb_val = X_val[self.xgb_features].to_numpy(dtype=float)
            fit_kwargs = {
                "eval_set": [(X_xgb_val, y_soh_val)],
                "verbose": False,
            }
            # XGBoost >= 2.0 supports early_stopping_rounds on fit
            try:
                self.soh_xgb.fit(
                    X_xgb_train,
                    y_soh_train,
                    early_stopping_rounds=self.early_stopping_rounds,
                    **fit_kwargs,
                )
            except TypeError:
                self.soh_xgb.set_params(early_stopping_rounds=self.early_stopping_rounds)
                self.soh_xgb.fit(X_xgb_train, y_soh_train, **fit_kwargs)
        else:
            self.soh_xgb.fit(X_xgb_train, y_soh_train)

        best_soh = getattr(self.soh_xgb, "best_iteration", None)
        if best_soh is not None:
            logger.info("SOH XGBoost early-stopped at iteration %s", best_soh)

        soh_xgb_train = self.soh_xgb.predict(X_xgb_train)

        meta_train = np.column_stack([soh_plsr_train, soh_xgb_train])
        self.soh_meta_scaler = StandardScaler()
        meta_train_s = self.soh_meta_scaler.fit_transform(meta_train)
        self.soh_meta = Ridge(alpha=self.ridge_alpha)
        self.soh_meta.fit(meta_train_s, y_soh_train)

        return self.soh_meta.predict(meta_train_s)

    def _fit_rul_head(
        self,
        X_train: pd.DataFrame,
        y_rul_train: np.ndarray,
        predicted_soh_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_rul_val: np.ndarray | None = None,
        predicted_soh_val: np.ndarray | None = None,
    ) -> None:
        """Fit RUL stack using Predicted_SOH as a chained feature."""
        X_plsr_train = np.column_stack(
            [X_train[self.plsr_features].to_numpy(dtype=float), predicted_soh_train]
        )
        X_xgb_train = np.column_stack(
            [X_train[self.xgb_features].to_numpy(dtype=float), predicted_soh_train]
        )

        self.rul_plsr_scaler = StandardScaler()
        X_plsr_train_s = self.rul_plsr_scaler.fit_transform(X_plsr_train)

        n_comp = min(self.n_plsr_components, X_plsr_train_s.shape[1], max(1, X_plsr_train_s.shape[0] - 1))
        self.rul_plsr = PLSRegression(n_components=n_comp)
        self.rul_plsr.fit(X_plsr_train_s, y_rul_train)
        rul_plsr_train = self.rul_plsr.predict(X_plsr_train_s).ravel()

        self.rul_xgb = self._new_xgb()
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_rul_val is not None and predicted_soh_val is not None:
            X_xgb_val = np.column_stack(
                [X_val[self.xgb_features].to_numpy(dtype=float), predicted_soh_val]
            )
            fit_kwargs = {
                "eval_set": [(X_xgb_val, y_rul_val)],
                "verbose": False,
            }
            try:
                self.rul_xgb.fit(
                    X_xgb_train,
                    y_rul_train,
                    early_stopping_rounds=self.early_stopping_rounds,
                    **fit_kwargs,
                )
            except TypeError:
                self.rul_xgb.set_params(early_stopping_rounds=self.early_stopping_rounds)
                self.rul_xgb.fit(X_xgb_train, y_rul_train, **fit_kwargs)
        else:
            self.rul_xgb.fit(X_xgb_train, y_rul_train)

        best_rul = getattr(self.rul_xgb, "best_iteration", None)
        if best_rul is not None:
            logger.info("RUL XGBoost early-stopped at iteration %s", best_rul)

        rul_xgb_train = self.rul_xgb.predict(X_xgb_train)
        meta_train = np.column_stack([rul_plsr_train, rul_xgb_train])
        self.rul_meta_scaler = StandardScaler()
        meta_train_s = self.rul_meta_scaler.fit_transform(meta_train)
        self.rul_meta = Ridge(alpha=self.ridge_alpha)
        self.rul_meta.fit(meta_train_s, y_rul_train)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_soh_train: np.ndarray | pd.Series,
        y_rul_train: np.ndarray | pd.Series,
        X_val: pd.DataFrame | None = None,
        y_soh_val: np.ndarray | pd.Series | None = None,
        y_rul_val: np.ndarray | pd.Series | None = None,
    ) -> BatteryHealthStacker:
        """Fit the full chained stack. Validation fold is used for XGBoost early stopping."""
        y_soh_train = np.asarray(y_soh_train, dtype=float).ravel()
        y_rul_train = np.asarray(y_rul_train, dtype=float).ravel()
        y_soh_val_arr = (
            None if y_soh_val is None else np.asarray(y_soh_val, dtype=float).ravel()
        )
        y_rul_val_arr = (
            None if y_rul_val is None else np.asarray(y_rul_val, dtype=float).ravel()
        )

        logger.info(
            "Fitting SOH head on %d samples (val=%s)",
            len(X_train),
            "yes" if X_val is not None else "no",
        )
        predicted_soh_train = self._fit_soh_head(
            X_train, y_soh_train, X_val=X_val, y_soh_val=y_soh_val_arr
        )

        predicted_soh_val = None
        if X_val is not None:
            predicted_soh_val = self._predict_soh(X_val)

        logger.info("Fitting RUL head (chained with Predicted_SOH)")
        self._fit_rul_head(
            X_train,
            y_rul_train,
            predicted_soh_train,
            X_val=X_val,
            y_rul_val=y_rul_val_arr,
            predicted_soh_val=predicted_soh_val,
        )

        self.is_fitted_ = True
        self.training_meta_ = {
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)) if X_val is not None else 0,
            "plsr_features": self.plsr_features,
            "xgb_features": self.xgb_features,
            "soh_xgb_best_iteration": getattr(self.soh_xgb, "best_iteration", None),
            "rul_xgb_best_iteration": getattr(self.rul_xgb, "best_iteration", None),
        }
        return self

    def _predict_soh(self, X: pd.DataFrame) -> np.ndarray:
        assert self.soh_plsr_scaler and self.soh_plsr and self.soh_xgb
        assert self.soh_meta_scaler and self.soh_meta

        X_plsr = self.soh_plsr_scaler.transform(
            X[self.plsr_features].to_numpy(dtype=float)
        )
        soh_plsr = self.soh_plsr.predict(X_plsr).ravel()
        soh_xgb = self.soh_xgb.predict(X[self.xgb_features].to_numpy(dtype=float))
        meta = self.soh_meta_scaler.transform(np.column_stack([soh_plsr, soh_xgb]))
        return self.soh_meta.predict(meta)

    def _predict_rul(self, X: pd.DataFrame, predicted_soh: np.ndarray) -> np.ndarray:
        assert self.rul_plsr_scaler and self.rul_plsr and self.rul_xgb
        assert self.rul_meta_scaler and self.rul_meta

        X_plsr = np.column_stack(
            [X[self.plsr_features].to_numpy(dtype=float), predicted_soh]
        )
        X_xgb = np.column_stack(
            [X[self.xgb_features].to_numpy(dtype=float), predicted_soh]
        )
        rul_plsr = self.rul_plsr.predict(self.rul_plsr_scaler.transform(X_plsr)).ravel()
        rul_xgb = self.rul_xgb.predict(X_xgb)
        meta = self.rul_meta_scaler.transform(np.column_stack([rul_plsr, rul_xgb]))
        return self.rul_meta.predict(meta)

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return dict with Predicted_SOH and Predicted_RUL arrays."""
        if not self.is_fitted_:
            raise RuntimeError("BatteryHealthStacker must be fit before predict().")

        predicted_soh = self._predict_soh(X)
        predicted_rul = self._predict_rul(X, predicted_soh)
        return {
            "Predicted_SOH": predicted_soh,
            "Predicted_RUL": predicted_rul,
        }

    def save(self, model_dir: str | Path) -> Path:
        """Persist scalers/PLSR/Ridge via joblib and XGBoost via native save_model."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted BatteryHealthStacker.")

        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "soh_plsr_scaler": self.soh_plsr_scaler,
                "soh_meta_scaler": self.soh_meta_scaler,
                "soh_plsr": self.soh_plsr,
                "soh_meta": self.soh_meta,
                "rul_plsr_scaler": self.rul_plsr_scaler,
                "rul_meta_scaler": self.rul_meta_scaler,
                "rul_plsr": self.rul_plsr,
                "rul_meta": self.rul_meta,
                "plsr_features": self.plsr_features,
                "xgb_features": self.xgb_features,
                "n_plsr_components": self.n_plsr_components,
                "ridge_alpha": self.ridge_alpha,
                "early_stopping_rounds": self.early_stopping_rounds,
                "xgb_params": self.xgb_params,
                "training_meta": self.training_meta_,
            },
            model_dir / "stacker_sklearn.joblib",
        )

        assert self.soh_xgb is not None and self.rul_xgb is not None
        self.soh_xgb.save_model(model_dir / "soh_xgb.json")
        self.rul_xgb.save_model(model_dir / "rul_xgb.json")

        with (model_dir / "manifest.json").open("w") as f:
            json.dump(
                {
                    "plsr_features": self.plsr_features,
                    "xgb_features": self.xgb_features,
                    "training_meta": self.training_meta_,
                    "artifacts": [
                        "stacker_sklearn.joblib",
                        "soh_xgb.json",
                        "rul_xgb.json",
                    ],
                },
                f,
                indent=2,
            )

        logger.info("Saved production stacker to %s", model_dir)
        return model_dir

    @classmethod
    def load(cls, model_dir: str | Path) -> BatteryHealthStacker:
        """Reload a saved stacker for inference."""
        model_dir = Path(model_dir)
        payload = joblib.load(model_dir / "stacker_sklearn.joblib")

        obj = cls(
            n_plsr_components=payload["n_plsr_components"],
            ridge_alpha=payload["ridge_alpha"],
            early_stopping_rounds=payload["early_stopping_rounds"],
            xgb_params=payload.get("xgb_params"),
        )
        obj.plsr_features = payload["plsr_features"]
        obj.xgb_features = payload["xgb_features"]
        obj.soh_plsr_scaler = payload["soh_plsr_scaler"]
        obj.soh_meta_scaler = payload["soh_meta_scaler"]
        obj.soh_plsr = payload["soh_plsr"]
        obj.soh_meta = payload["soh_meta"]
        obj.rul_plsr_scaler = payload["rul_plsr_scaler"]
        obj.rul_meta_scaler = payload["rul_meta_scaler"]
        obj.rul_plsr = payload["rul_plsr"]
        obj.rul_meta = payload["rul_meta"]
        obj.training_meta_ = payload.get("training_meta", {})

        obj.soh_xgb = XGBRegressor()
        obj.soh_xgb.load_model(model_dir / "soh_xgb.json")
        obj.rul_xgb = XGBRegressor()
        obj.rul_xgb.load_model(model_dir / "rul_xgb.json")
        obj.is_fitted_ = True
        return obj
