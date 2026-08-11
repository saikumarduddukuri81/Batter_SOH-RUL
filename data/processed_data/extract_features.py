#!/usr/bin/env python3
"""Extract sliding-window battery features from MATR .pkl files for ML training."""

from __future__ import annotations

import argparse
import csv
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

Q_NOMINAL = 1.1
WINDOW_MAX = 15
EPSILON = 1e-9
CHARGE_CURRENT_THRESHOLD = 0.01
DISCHARGE_CURRENT_THRESHOLD = -0.01

FEATURE_COLUMNS = [
    "cell_id",
    "cycle_number",
    "window_size",
    "SOH",
    "RUL",
    "Q_retention",
    "Q_window",
    "deltaQ_Wk",
    "Variance",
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

logger = logging.getLogger(__name__)


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def safe_log10(value: float | np.ndarray) -> float:
    return float(np.log10(np.abs(value) + EPSILON))


def load_cell(pkl_path: Path) -> dict:
    with pkl_path.open("rb") as f:
        return pickle.load(f)


def load_eol_lookup(eol_csv: Path) -> dict[str, int]:
    lookup: dict[str, int] = {}
    with eol_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            lookup[row["cell_id"]] = int(row["eol_cycle"])
    return lookup


def as_float_array(values: Any) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    return np.asarray(values, dtype=float)


def max_discharge_capacity(cycle: dict) -> float:
    return float(np.max(as_float_array(cycle["discharge_capacity_in_Ah"])))


def get_qdlin(cycle: dict) -> np.ndarray | None:
    qdlin = cycle.get("Qdlin")
    if qdlin is None:
        return None
    arr = as_float_array(qdlin)
    if arr.size == 0:
        return None
    return arr


def charge_mask(cycle: dict) -> np.ndarray:
    current = as_float_array(cycle["current_in_A"])
    if current.size == 0:
        return np.array([], dtype=bool)
    return current > CHARGE_CURRENT_THRESHOLD


def discharge_mask(cycle: dict) -> np.ndarray:
    current = as_float_array(cycle["current_in_A"])
    if current.size == 0:
        return np.array([], dtype=bool)
    return current < DISCHARGE_CURRENT_THRESHOLD


def interpolate_capacity_at_voltage(
    cycle: dict, target_voltage: float
) -> float:
    voltage_all = as_float_array(cycle["voltage_in_V"])
    capacity_all = as_float_array(cycle["discharge_capacity_in_Ah"])
    if voltage_all.size == 0 or capacity_all.size == 0:
        raise ValueError("empty voltage/capacity arrays")

    mask = discharge_mask(cycle)
    if mask.size == 0 or not np.any(mask):
        mask = np.ones(len(voltage_all), dtype=bool)

    voltage = voltage_all[mask]
    capacity = capacity_all[mask]
    order = np.argsort(voltage)
    voltage = voltage[order]
    capacity = capacity[order]
    return float(np.interp(target_voltage, voltage, capacity))


def calculate_window_stats(
    qdlin_current: np.ndarray | None, qdlin_start: np.ndarray | None
) -> dict[str, float]:
    nan_result = {
        "Variance": np.nan,
        "Minimum": np.nan,
        "Skewness": np.nan,
        "Kurtosis": np.nan,
    }
    if qdlin_current is None or qdlin_start is None:
        return nan_result
    if len(qdlin_current) != len(qdlin_start):
        return nan_result

    delta_q = qdlin_current - qdlin_start
    features: dict[str, float] = {}
    for name, fn in (
        ("Variance", lambda x: safe_log10(np.var(x))),
        ("Minimum", lambda x: safe_log10(np.min(x))),
        ("Skewness", lambda x: safe_log10(stats.skew(x))),
        ("Kurtosis", lambda x: safe_log10(stats.kurtosis(x))),
    ):
        try:
            features[name] = fn(delta_q)
        except Exception as exc:
            logger.debug("calculate_window_stats.%s failed: %s", name, exc)
            features[name] = np.nan
    return features


def extract_plsr_features(
    cycle: dict,
    cycle_k: int,
    window_start: int,
    max_discharge_by_cycle: list[float],
    window_stats: dict[str, float],
) -> dict[str, float]:
    features: dict[str, float] = {}

    try:
        q_k = max_discharge_by_cycle[cycle_k - 1]
        features["Q_retention"] = q_k / Q_NOMINAL
    except Exception as exc:
        logger.debug("Q_retention failed at cycle %s: %s", cycle_k, exc)
        features["Q_retention"] = np.nan

    try:
        q_330 = interpolate_capacity_at_voltage(cycle, 3.30)
        q_335 = interpolate_capacity_at_voltage(cycle, 3.35)
        features["Q_window"] = q_330 - q_335
    except Exception as exc:
        logger.debug("Q_window failed at cycle %s: %s", cycle_k, exc)
        features["Q_window"] = np.nan

    try:
        q_k = max_discharge_by_cycle[cycle_k - 1]
        q_start = max_discharge_by_cycle[window_start - 1]
        features["deltaQ_Wk"] = q_k - q_start
    except Exception as exc:
        logger.debug("deltaQ_Wk failed at cycle %s: %s", cycle_k, exc)
        features["deltaQ_Wk"] = np.nan

    features["Variance"] = window_stats.get("Variance", np.nan)
    return features


def compute_efc(max_discharge_by_cycle: list[float], cycle_k: int) -> float:
    return float(
        np.sum(np.asarray(max_discharge_by_cycle[:cycle_k], dtype=float) / Q_NOMINAL)
    )


def compute_early_capacity(max_discharge_by_cycle: list[float], cycle_k: int) -> float:
    ref_cycle = min(10, cycle_k)
    return max_discharge_by_cycle[ref_cycle - 1]


def compute_capacity_delta(max_discharge_by_cycle: list[float], cycle_k: int) -> float:
    cap_10 = max_discharge_by_cycle[9]
    if cycle_k < 10:
        return 0.0
    if cycle_k < 100:
        return max_discharge_by_cycle[cycle_k - 1] - cap_10
    return max_discharge_by_cycle[99] - cap_10


def compute_r_internal(cycle: dict) -> float:
    value = cycle.get("internal_resistance_in_ohm", cycle.get("internal_resistance"))
    if value is None:
        return np.nan
    return float(value)


def compute_dT_dt(cycle: dict) -> float:
    if cycle.get("temperature_in_C") is None:
        return np.nan

    mask = charge_mask(cycle)
    if not np.any(mask):
        return np.nan

    time_s = as_float_array(cycle["time_in_s"])[mask]
    temperature = as_float_array(cycle["temperature_in_C"])[mask]
    if temperature.size == 0:
        return np.nan

    relative_time = time_s - time_s[0]
    if relative_time[-1] < 300:
        return np.nan

    temp_0 = float(np.interp(0.0, relative_time, temperature))
    temp_300 = float(np.interp(300.0, relative_time, temperature))
    return (temp_300 - temp_0) / 300.0


def compute_cc_cv_ratio(cycle: dict) -> float:
    mask = charge_mask(cycle)
    if not np.any(mask):
        return np.nan

    time_s = as_float_array(cycle["time_in_s"])[mask]
    voltage = as_float_array(cycle["voltage_in_V"])[mask]
    if time_s.size < 2:
        return np.nan

    relative_time = time_s - time_s[0]
    v_max = float(np.max(voltage))
    threshold = 0.995 * v_max
    cc_end_idx = int(np.searchsorted(voltage, threshold, side="left"))
    cc_end_idx = min(max(cc_end_idx, 1), len(relative_time) - 1)

    cc_time = float(relative_time[cc_end_idx])
    cv_time = float(relative_time[-1] - cc_time)
    if cv_time <= 0:
        return np.nan
    return cc_time / cv_time


def compute_abuse_flag(cycle: dict) -> float:
    if cycle.get("temperature_in_C") is None:
        return 0.0

    mask = charge_mask(cycle)
    if not np.any(mask):
        return 0.0

    current = as_float_array(cycle["current_in_A"])[mask]
    temperature = as_float_array(cycle["temperature_in_C"])[mask]
    if temperature.size == 0:
        return 0.0
    if np.max(temperature) > 40.0 and np.max(current) > 1.0:
        return 1.0
    return 0.0


def extract_xgb_features(
    cycle: dict,
    cycle_k: int,
    max_discharge_by_cycle: list[float],
    window_stats: dict[str, float],
) -> dict[str, float]:
    features: dict[str, float] = {}

    try:
        features["EFC_k"] = compute_efc(max_discharge_by_cycle, cycle_k)
    except Exception as exc:
        logger.debug("EFC_k failed at cycle %s: %s", cycle_k, exc)
        features["EFC_k"] = np.nan

    for name in ("Minimum", "Skewness", "Kurtosis"):
        features[name] = window_stats.get(name, np.nan)

    try:
        features["Early_Capacity"] = compute_early_capacity(
            max_discharge_by_cycle, cycle_k
        )
    except Exception as exc:
        logger.debug("Early_Capacity failed at cycle %s: %s", cycle_k, exc)
        features["Early_Capacity"] = np.nan

    try:
        features["Capacity_Delta"] = compute_capacity_delta(
            max_discharge_by_cycle, cycle_k
        )
    except Exception as exc:
        logger.debug("Capacity_Delta failed at cycle %s: %s", cycle_k, exc)
        features["Capacity_Delta"] = np.nan

    try:
        features["R_internal"] = compute_r_internal(cycle)
    except Exception as exc:
        logger.debug("R_internal failed at cycle %s: %s", cycle_k, exc)
        features["R_internal"] = np.nan

    try:
        features["dT_dt"] = compute_dT_dt(cycle)
    except Exception as exc:
        logger.debug("dT_dt failed at cycle %s: %s", cycle_k, exc)
        features["dT_dt"] = np.nan

    try:
        features["CC_CV_Ratio"] = compute_cc_cv_ratio(cycle)
    except Exception as exc:
        logger.debug("CC_CV_Ratio failed at cycle %s: %s", cycle_k, exc)
        features["CC_CV_Ratio"] = np.nan

    try:
        features["Abuse_Flag"] = compute_abuse_flag(cycle)
    except Exception as exc:
        logger.debug("Abuse_Flag failed at cycle %s: %s", cycle_k, exc)
        features["Abuse_Flag"] = np.nan

    return features


def build_feature_row(
    cell_id: str,
    cycle_k: int,
    n_eol: int,
    cycles: list[dict],
    max_discharge_by_cycle: list[float],
) -> dict[str, Any]:
    window_size = min(cycle_k, WINDOW_MAX)
    window_start = cycle_k - window_size + 1
    cycle = cycles[cycle_k - 1]

    q_k = max_discharge_by_cycle[cycle_k - 1]
    soh = q_k / Q_NOMINAL
    rul = n_eol - cycle_k

    start_cycle = cycles[window_start - 1]
    window_stats = calculate_window_stats(
        get_qdlin(cycle),
        get_qdlin(start_cycle),
    )

    plsr = extract_plsr_features(
        cycle=cycle,
        cycle_k=cycle_k,
        window_start=window_start,
        max_discharge_by_cycle=max_discharge_by_cycle,
        window_stats=window_stats,
    )

    xgb = extract_xgb_features(
        cycle=cycle,
        cycle_k=cycle_k,
        max_discharge_by_cycle=max_discharge_by_cycle,
        window_stats=window_stats,
    )

    row = {
        "cell_id": cell_id,
        "cycle_number": cycle_k,
        "window_size": window_size,
        "SOH": soh,
        "RUL": rul,
    }
    row.update({k: plsr[k] for k in ("Q_retention", "Q_window", "deltaQ_Wk", "Variance")})
    row.update(
        {
            k: xgb[k]
            for k in (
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
            )
        }
    )
    return row


def process_cell(
    pkl_path: Path,
    eol_lookup: dict[str, int],
    output_dir: Path,
) -> Path:
    cell = load_cell(pkl_path)
    cell_id = str(cell.get("cell_id", pkl_path.stem))
    cycles = cell["cycle_data"]
    max_discharge_by_cycle = [max_discharge_capacity(c) for c in cycles]

    n_eol = eol_lookup.get(cell_id, len(cycles))
    n_eol = min(n_eol, len(cycles))

    rows = [
        build_feature_row(
            cell_id=cell_id,
            cycle_k=cycle_k,
            n_eol=n_eol,
            cycles=cycles,
            max_discharge_by_cycle=max_discharge_by_cycle,
        )
        for cycle_k in range(1, n_eol + 1)
    ]

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{pkl_path.stem}.parquet"
    df.to_parquet(output_path, index=False)
    return output_path


def extract_features(
    input_dir: Path,
    eol_csv: Path,
    output_dir: Path,
    show_progress: bool = True,
) -> list[Path]:
    eol_lookup = load_eol_lookup(eol_csv)
    pkl_files = sorted(input_dir.glob("MATR_*.pkl"))
    if not pkl_files:
        raise SystemExit(f"No MATR_*.pkl files found in {input_dir}")

    iterator = tqdm(pkl_files, desc="Extracting MATR features") if show_progress else pkl_files
    output_paths: list[Path] = []
    for pkl_path in iterator:
        output_paths.append(process_cell(pkl_path, eol_lookup, output_dir))
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing MATR_*.pkl files",
    )
    parser.add_argument(
        "--eol-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "matr_eol.csv",
        help="CSV with per-cell EOL cycle numbers",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "features",
        help="Directory for per-cell parquet feature files",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    configure_logging(args.verbose)
    if not args.eol_csv.exists():
        raise SystemExit(
            f"EOL CSV not found: {args.eol_csv}. "
            "Run extract_matr_eol.py first."
        )
    extract_features(args.input_dir, args.eol_csv, args.output_dir)


if __name__ == "__main__":
    main()
