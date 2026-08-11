#!/usr/bin/env python3
"""Stateful BMS inference engine for pack-level telemetry.

Loads production artifacts from ``models/``:
  - ``tier1_anomaly.pkl`` — IsolationForest + StandardScaler pipeline
  - ``stacker_sklearn.joblib`` — PLSR / Ridge / scalers for SOH & RUL
  - ``soh_xgb.json`` / ``rul_xgb.json`` — XGBoost base learners

(The stacker is the production packaging of the SOH/RUL PLSR+XGB+Ridge heads;
individual ``plsr_*.pkl`` / ``ridge_*.pkl`` / ``scaler.pkl`` files are not used.)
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
import shap

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stacker import PLSR_FEATURES, XGB_FEATURES, BatteryHealthStacker

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "R_internal",
    "dT_dt",
    "CC_CV_Ratio",
    "Variance",
    "Q_retention",
]
FEATURE_COLS = PLSR_FEATURES + XGB_FEATURES
EFC_THRESHOLD = 20.0
PERSISTENCE_WINDOW = 3
IMBALANCE_PCT_THRESHOLD = 5.0
STATUS_DEFECT = "Infant Mortality / Defect"
STATUS_HEALTHY = "Healthy"
STATUS_WARNING = "Warning"
STATUS_EOL = "EOL"


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


class BMSEngine:
    """Stateful pack processor: Tier-1 persistence → Tier-2 SOH/RUL → SHAP."""

    def __init__(self, model_dir: str | Path = ROOT / "models") -> None:
        self.model_dir = Path(model_dir)
        self.anomaly_counters: dict[str, int] = {}
        self.previous_rul: dict[str, float] = {}
        self.defective_cells: set[str] = set()

        self._load_tier1()
        self._load_tier2()
        self._init_shap()
        logger.info("BMSEngine ready (models=%s)", self.model_dir)

    def _load_tier1(self) -> None:
        path = self.model_dir / "tier1_anomaly.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Missing Tier-1 model: {path}")
        artifact = joblib.load(path)
        if isinstance(artifact, dict) and "pipeline" in artifact:
            self.tier1_pipeline = artifact["pipeline"]
            self.tier1_features = list(artifact.get("features", ANOMALY_FEATURES))
            self.efc_threshold = float(artifact.get("efc_threshold", EFC_THRESHOLD))
        else:
            self.tier1_pipeline = artifact
            self.tier1_features = list(ANOMALY_FEATURES)
            self.efc_threshold = EFC_THRESHOLD
        logger.info("Loaded Tier-1 anomaly pipeline from %s", path.name)

    def _load_tier2(self) -> None:
        # Production stacker bundles PLSR/Ridge/scalers + loads XGB JSON heads
        required = [
            self.model_dir / "stacker_sklearn.joblib",
            self.model_dir / "soh_xgb.json",
            self.model_dir / "rul_xgb.json",
        ]
        missing = [str(p.name) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing Tier-2 artifacts in {self.model_dir}: {missing}"
            )
        self.stacker = BatteryHealthStacker.load(self.model_dir)
        self.plsr_features = list(self.stacker.plsr_features)
        self.xgb_features = list(self.stacker.xgb_features)
        logger.info(
            "Loaded Tier-2 stacker (PLSR+XGB+Ridge SOH/RUL) from %s",
            self.model_dir,
        )

    def _init_shap(self) -> None:
        assert self.stacker.soh_xgb is not None
        # TreeExplainer on SOH XGBoost head (unscaled xgb feature space)
        self.shap_explainer = shap.TreeExplainer(self.stacker.soh_xgb)
        logger.info("Initialized SHAP TreeExplainer on soh_xgb")

    def reset_state(self) -> None:
        """Clear pack/cell state (for tests or new fleet sessions)."""
        self.anomaly_counters.clear()
        self.previous_rul.clear()
        self.defective_cells.clear()

    def _prepare_cell_row(self, row: pd.Series) -> pd.DataFrame:
        data = {c: float(row.get(c, 0.0)) if pd.notna(row.get(c, np.nan)) else 0.0 for c in FEATURE_COLS}
        # Ensure EFC available for Tier-1 gating
        if "EFC_k" not in data:
            data["EFC_k"] = float(row.get("EFC_k", 0.0) or 0.0)
        return pd.DataFrame([data])

    def _tier1_check(self, cell_id: str, row_df: pd.DataFrame) -> bool:
        """Update persistence counter. Return True if cell is (now) defective."""
        if cell_id in self.defective_cells:
            return True

        efc = float(row_df["EFC_k"].iloc[0])
        if efc >= self.efc_threshold:
            # Past infant-mortality window: freeze counter, do not escalate
            return False

        X = row_df[self.tier1_features].astype(float).fillna(0.0).to_numpy(dtype=float)
        pred = int(self.tier1_pipeline.predict(X)[0])
        if pred == -1:
            self.anomaly_counters[cell_id] = self.anomaly_counters.get(cell_id, 0) + 1
        else:
            self.anomaly_counters[cell_id] = 0

        if self.anomaly_counters.get(cell_id, 0) >= PERSISTENCE_WINDOW:
            self.defective_cells.add(cell_id)
            logger.warning(
                "Cell %s permanently flagged: %s (counter=%d)",
                cell_id,
                STATUS_DEFECT,
                self.anomaly_counters[cell_id],
            )
            return True
        return False

    def _soh_status(self, soh: float) -> str:
        if soh <= 0.80:
            return STATUS_EOL
        if soh <= 0.85:
            return STATUS_WARNING
        return STATUS_HEALTHY

    def _tier2_infer(self, cell_id: str, row_df: pd.DataFrame) -> dict[str, Any]:
        preds = self.stacker.predict(row_df[FEATURE_COLS])
        soh = float(preds["Predicted_SOH"][0])
        raw_rul = float(preds["Predicted_RUL"][0])

        prev = self.previous_rul.get(cell_id, raw_rul)
        final_rul = float(max(0.0, min(raw_rul, prev)))
        self.previous_rul[cell_id] = final_rul

        return {
            "soh": soh,
            "rul": final_rul,
            "raw_rul": raw_rul,
            "status": self._soh_status(soh),
            "anomaly_counter": int(self.anomaly_counters.get(cell_id, 0)),
            "is_defective": False,
        }

    def _shap_top_features(self, row_df: pd.DataFrame, top_k: int = 3) -> list[dict[str, float | str]]:
        X_xgb = row_df[self.xgb_features].astype(float).fillna(0.0).to_numpy(dtype=float)
        shap_values = self.shap_explainer.shap_values(X_xgb)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        values = np.asarray(shap_values).reshape(-1)
        order = np.argsort(np.abs(values))[::-1][:top_k]
        return [
            {
                "feature": self.xgb_features[int(i)],
                "shap_value": float(values[int(i)]),
                "abs_shap": float(abs(values[int(i)])),
            }
            for i in order
        ]

    def process_pack(self, pack_telemetry_df: pd.DataFrame) -> dict[str, Any]:
        """Process one pack cycle.

        Parameters
        ----------
        pack_telemetry_df :
            DataFrame indexed by ``cell_id`` with the 14 feature columns
            (and ``EFC_k`` for Tier-1 gating — already part of xgb features).

        Returns
        -------
        dict
            JSON-serializable ``{pack_summary, cell_details}``.
        """
        if pack_telemetry_df.empty:
            raise ValueError("pack_telemetry_df is empty")

        df = pack_telemetry_df.copy()
        if df.index.name != "cell_id" and "cell_id" in df.columns:
            df = df.set_index("cell_id")
        df.index = df.index.astype(str)

        cell_details: dict[str, Any] = {}
        for cell_id, row in df.iterrows():
            row_df = self._prepare_cell_row(row)

            if self._tier1_check(cell_id, row_df):
                cell_details[cell_id] = {
                    "soh": None,
                    "rul": None,
                    "status": STATUS_DEFECT,
                    "anomaly_counter": int(self.anomaly_counters.get(cell_id, PERSISTENCE_WINDOW)),
                    "is_defective": True,
                }
                continue

            try:
                cell_details[cell_id] = self._tier2_infer(cell_id, row_df)
            except Exception as exc:
                logger.exception("Tier-2 failed for cell %s: %s", cell_id, exc)
                cell_details[cell_id] = {
                    "soh": None,
                    "rul": None,
                    "status": "Inference Error",
                    "anomaly_counter": int(self.anomaly_counters.get(cell_id, 0)),
                    "is_defective": False,
                    "error": str(exc),
                }

        pack_summary = self._aggregate_pack(cell_details, df)
        return {"pack_summary": pack_summary, "cell_details": cell_details}

    def _aggregate_pack(
        self,
        cell_details: dict[str, Any],
        pack_df: pd.DataFrame,
    ) -> dict[str, Any]:
        healthyish = {
            cid: d
            for cid, d in cell_details.items()
            if not d.get("is_defective") and d.get("soh") is not None
        }
        has_defect = any(d.get("is_defective") for d in cell_details.values())
        has_eol = any(d.get("status") == STATUS_EOL for d in healthyish.values())

        if not healthyish:
            return {
                "pack_soh": None,
                "pack_rul": None,
                "cell_imbalance_pct": None,
                "weakest_cell_id": None,
                "pack_status": "Maintenance Required",
                "weakest_cell_diagnostics": [],
                "n_cells": len(cell_details),
                "n_defective": sum(1 for d in cell_details.values() if d.get("is_defective")),
            }

        sohs = {cid: float(d["soh"]) for cid, d in healthyish.items()}
        ruls = {cid: float(d["rul"]) for cid, d in healthyish.items()}
        pack_soh = min(sohs.values())
        pack_rul = min(ruls.values())
        weakest_cell_id = min(sohs, key=sohs.get)
        imbalance = (max(sohs.values()) - min(sohs.values())) * 100.0

        if has_defect or has_eol:
            pack_status = "Maintenance Required"
        elif imbalance > IMBALANCE_PCT_THRESHOLD:
            pack_status = "Balancing Required"
        else:
            pack_status = "Safe"

        diagnostics: list[dict[str, float | str]] = []
        if weakest_cell_id in pack_df.index:
            try:
                row_df = self._prepare_cell_row(pack_df.loc[weakest_cell_id])
                diagnostics = self._shap_top_features(row_df, top_k=3)
            except Exception as exc:
                logger.warning("SHAP diagnostics failed for %s: %s", weakest_cell_id, exc)

        return {
            "pack_soh": pack_soh,
            "pack_rul": pack_rul,
            "cell_imbalance_pct": imbalance,
            "weakest_cell_id": weakest_cell_id,
            "pack_status": pack_status,
            "weakest_cell_diagnostics": diagnostics,
            "n_cells": len(cell_details),
            "n_defective": sum(1 for d in cell_details.values() if d.get("is_defective")),
        }


def _demo_from_features(
    engine: BMSEngine,
    features_dir: Path,
    n_cells: int = 5,
    cycle_offset: int = 25,
) -> dict[str, Any]:
    """Build a synthetic pack snapshot from MATR feature parquets for smoke test."""
    files = sorted(features_dir.glob("*.parquet"))[:n_cells]
    rows = []
    for path in files:
        df = pd.read_parquet(path)
        # Prefer mid-life cycle so Tier-2 runs; also feed early cycles for Tier-1 demo
        idx = min(cycle_offset, len(df) - 1)
        row = df.iloc[idx].copy()
        row["cell_id"] = path.stem
        rows.append(row)
    pack = pd.DataFrame(rows).set_index("cell_id")
    return engine.process_pack(pack)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "features",
    )
    parser.add_argument("--n-cells", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    engine = BMSEngine(model_dir=args.model_dir)
    result = _demo_from_features(engine, args.features_dir, n_cells=args.n_cells)
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
