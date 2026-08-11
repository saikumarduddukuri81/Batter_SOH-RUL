#!/usr/bin/env python3
"""Extract session-level BatICM features and SOH/RUL targets from NMC vehicle CSVs.

Memory-efficient: one vehicle file at a time, typed column subset, release after write.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

C_NOMINAL = 145.0  # Ah
C_EOL = 116.0  # Ah (80% SOH)
RUL_CAP = 500
CHARGE_CURRENT_THRESHOLD = -2.0  # A (negative = charging)
GAP_SECONDS = 120.0
MIN_DURATION_S = 600.0
MIN_DELTA_SOC = 25.0  # percentage points
WINDOW_SESSIONS = 15

COL_TIME = "record_time"
COL_SOC = "soc"
COL_PACK_V = "pack_voltage (V)"
COL_I = "charge_current (A)"
COL_VMAX = "max_cell_voltage (V)"
COL_VMIN = "min_cell_voltage (V)"
COL_TMAX = "max_temperature (℃)"
COL_TMIN = "min_temperature (℃)"

USECOLS = [
    COL_TIME,
    COL_SOC,
    COL_PACK_V,
    COL_I,
    COL_VMAX,
    COL_VMIN,
    COL_TMAX,
    COL_TMIN,
]

DTYPES = {
    COL_TIME: "int64",
    COL_SOC: "float32",
    COL_PACK_V: "float32",
    COL_I: "float32",
    COL_VMAX: "float32",
    COL_VMIN: "float32",
    COL_TMAX: "float32",
    COL_TMIN: "float32",
}

OUTPUT_COLUMNS = [
    "cell_id",
    "cycle_number",
    "session_start",
    "session_end",
    "duration_s",
    "delta_soc",
    "Q_charged_ah",
    "C_est_raw",
    "C_clean",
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
    "v_imbalance",
]


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def vehicle_id_from_path(path: Path) -> str:
    match = re.search(r"#(\d+)", path.name)
    if match:
        return f"vehicle_{match.group(1)}"
    return f"vehicle_{path.stem}"


def parse_record_time(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series.astype(str).str.zfill(14), format="%Y%m%d%H%M%S", errors="coerce")


def load_vehicle_csv(path: Path) -> pd.DataFrame | None:
    if path.stat().st_size == 0:
        logger.warning("Skipping empty file: %s", path.name)
        return None

    df = pd.read_csv(
        path,
        usecols=lambda c: c in USECOLS,
        dtype={k: v for k, v in DTYPES.items() if k != COL_TIME},
        low_memory=True,
    )
    missing = [c for c in USECOLS if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name} missing columns: {missing}")

    df[COL_TIME] = parse_record_time(df[COL_TIME])
    df = df.dropna(subset=[COL_TIME]).sort_values(COL_TIME, kind="mergesort")
    df = df.drop_duplicates(subset=[COL_TIME], keep="last").reset_index(drop=True)
    return df


def segment_charge_sessions(df: pd.DataFrame) -> list[tuple[int, int]]:
    """Return inclusive (start_idx, end_idx) charge session slices."""
    charging = df[COL_I].to_numpy(dtype=float) < CHARGE_CURRENT_THRESHOLD
    if not np.any(charging):
        return []

    times = df[COL_TIME].to_numpy()
    sessions: list[tuple[int, int]] = []
    start = None
    prev_i = None

    for i, is_chg in enumerate(charging):
        if is_chg:
            if start is None:
                start = i
            elif prev_i is not None:
                gap = (times[i] - times[prev_i]) / np.timedelta64(1, "s")
                if gap > GAP_SECONDS:
                    sessions.append((start, prev_i))
                    start = i
            prev_i = i
        else:
            if start is not None and prev_i is not None:
                sessions.append((start, prev_i))
            start = None
            prev_i = None

    if start is not None and prev_i is not None:
        sessions.append((start, prev_i))
    return sessions


def _interp_at(t_rel: np.ndarray, y: np.ndarray, t_query: float) -> float:
    if t_rel.size == 0 or y.size == 0:
        return np.nan
    if t_query <= t_rel[0]:
        return float(y[0])
    if t_query >= t_rel[-1]:
        return float(y[-1])
    return float(np.interp(t_query, t_rel, y))


def extract_session_features(sess: pd.DataFrame) -> dict[str, float | object] | None:
    if len(sess) < 2:
        return None

    t = sess[COL_TIME].to_numpy()
    t_rel = ((t - t[0]) / np.timedelta64(1, "s")).astype(float)
    duration = float(t_rel[-1] - t_rel[0])
    if duration < MIN_DURATION_S:
        return None

    soc = sess[COL_SOC].to_numpy(dtype=float)
    soc_start, soc_end = float(soc[0]), float(soc[-1])
    delta_soc = soc_end - soc_start
    if delta_soc < MIN_DELTA_SOC:
        return None

    current = sess[COL_I].to_numpy(dtype=float)
    pack_v = sess[COL_PACK_V].to_numpy(dtype=float)
    vmax = sess[COL_VMAX].to_numpy(dtype=float)
    vmin = sess[COL_VMIN].to_numpy(dtype=float)
    tmax = sess[COL_TMAX].to_numpy(dtype=float)

    dt = np.diff(t_rel, prepend=t_rel[0])
    dt[0] = 0.0
    dt = np.clip(dt, 0.0, None)
    # Trapezoidal-ish Ah: |I| * dt / 3600 using mid-point current where possible
    abs_i = np.abs(current)
    if len(abs_i) > 1:
        i_mid = np.empty_like(abs_i)
        i_mid[0] = abs_i[0]
        i_mid[1:] = 0.5 * (abs_i[1:] + abs_i[:-1])
    else:
        i_mid = abs_i
    q_charged = float(np.sum(i_mid * dt) / 3600.0)
    if not np.isfinite(q_charged) or q_charged <= 0:
        return None

    c_est_raw = q_charged / (delta_soc / 100.0)
    if not np.isfinite(c_est_raw) or c_est_raw <= 0:
        return None

    # Q_window: Ah while 3.70V <= max_cell_voltage <= 4.00V
    in_window = (vmax >= 3.70) & (vmax <= 4.00)
    q_window = float(np.sum(i_mid[in_window] * dt[in_window]) / 3600.0)

    # R_internal at ~30s into charge
    v0 = _interp_at(t_rel, pack_v, 0.0)
    v30 = _interp_at(t_rel, pack_v, 30.0)
    i30 = abs(_interp_at(t_rel, current, 30.0))
    r_internal = float((v30 - v0) / i30) if i30 > 1e-3 else np.nan

    # Thermal slope over first 300s
    t0 = _interp_at(t_rel, tmax, 0.0)
    t300 = _interp_at(t_rel, tmax, 300.0)
    dT_dt = float((t300 - t0) / 300.0) if np.isfinite(t0) and np.isfinite(t300) else np.nan

    # CC / CV split: CV when max cell voltage >= 4.15V
    cv_mask = vmax >= 4.15
    cc_mask = ~cv_mask
    cc_time = float(np.sum(dt[cc_mask]))
    cv_time = float(np.sum(dt[cv_mask]))
    cc_cv_ratio = float(cc_time / cv_time) if cv_time > 1e-6 else np.nan

    abuse = 1.0 if np.nanmax(tmax) > 42.0 else 0.0
    if np.any(cc_mask):
        v_imbalance = float(np.mean(vmax[cc_mask] - vmin[cc_mask]))
    else:
        v_imbalance = float(np.mean(vmax - vmin))

    return {
        "session_start": pd.Timestamp(t[0]),
        "session_end": pd.Timestamp(t[-1]),
        "duration_s": duration,
        "delta_soc": float(delta_soc),
        "Q_charged_ah": q_charged,
        "C_est_raw": float(c_est_raw),
        "Q_retention": float(c_est_raw / C_NOMINAL),
        "Q_window": q_window,
        "R_internal": r_internal,
        "dT_dt": dT_dt,
        "CC_CV_Ratio": cc_cv_ratio,
        "Abuse_Flag": abuse,
        "v_imbalance": v_imbalance,
    }


def smooth_capacity(c_est: np.ndarray) -> np.ndarray:
    n = len(c_est)
    if n < 3:
        return c_est.astype(float).copy()
    window = min(15, n)
    if window % 2 == 0:
        window -= 1
    window = max(window, 3)
    poly = min(2, window - 1)
    try:
        return savgol_filter(c_est.astype(float), window_length=window, polyorder=poly)
    except Exception as exc:
        logger.debug("savgol_filter failed (%s); using raw capacity", exc)
        return c_est.astype(float).copy()


def project_k_eol(c_clean: np.ndarray) -> float:
    """Linear projection of session index where C_clean reaches C_EOL."""
    n = len(c_clean)
    if n < 2:
        return float(n - 1 + RUL_CAP)

    k = np.arange(n, dtype=float)
    # Cap extreme outliers before fit
    y = np.clip(c_clean.astype(float), 0.5 * C_EOL, 1.5 * C_NOMINAL)
    slope, intercept = np.polyfit(k, y, 1)

    if slope >= -1e-6:
        # No meaningful decay — far-horizon RUL
        return float(n - 1 + RUL_CAP)

    k_eol = (C_EOL - intercept) / slope
    if not np.isfinite(k_eol):
        return float(n - 1 + RUL_CAP)
    return float(k_eol)


def add_targets_and_window_features(sessions: pd.DataFrame) -> pd.DataFrame:
    out = sessions.sort_values("session_start").reset_index(drop=True)
    out["cycle_number"] = np.arange(1, len(out) + 1)

    c_raw = out["C_est_raw"].to_numpy(dtype=float)
    c_clean = smooth_capacity(c_raw)
    out["C_clean"] = c_clean
    out["SOH"] = c_clean / C_NOMINAL

    # Cumulative EFC odometer
    cum_ah = np.cumsum(out["Q_charged_ah"].to_numpy(dtype=float))
    out["EFC_k"] = cum_ah / (2.0 * C_NOMINAL)

    k_eol = project_k_eol(c_clean)
    idx = np.arange(len(out), dtype=float)
    rul = np.maximum(0.0, np.minimum(float(RUL_CAP), k_eol - idx))
    out["RUL"] = rul

    soh = out["SOH"]
    baseline = float(soh.iloc[0]) if len(soh) else np.nan
    shifted = soh.shift(WINDOW_SESSIONS)
    out["deltaQ_Wk"] = soh - shifted.fillna(baseline)

    early_idx = min(10, max(len(out) - 1, 0))
    late_idx = min(100, max(len(out) - 1, 0))
    early_cap = float(soh.iloc[early_idx]) if len(soh) else np.nan
    late_cap = float(soh.iloc[late_idx]) if len(soh) else np.nan
    out["Early_Capacity"] = early_cap
    out["Capacity_Delta"] = late_cap - early_cap

    # Severson-style placeholders (no Qdlin in field data)
    out["Variance"] = 0.0
    out["Minimum"] = 0.0
    out["Skewness"] = 0.0
    out["Kurtosis"] = 0.0

    # Zero-impute remaining numeric feature NaNs
    feature_cols = [
        "Q_retention",
        "Q_window",
        "deltaQ_Wk",
        "EFC_k",
        "R_internal",
        "dT_dt",
        "CC_CV_Ratio",
        "Abuse_Flag",
        "v_imbalance",
        "Early_Capacity",
        "Capacity_Delta",
    ]
    out[feature_cols] = out[feature_cols].astype(float).fillna(0.0)
    return out


def process_vehicle(path: Path, output_dir: Path) -> Path | None:
    vehicle_id = vehicle_id_from_path(path)
    logger.info("Processing %s → %s", path.name, vehicle_id)

    df = load_vehicle_csv(path)
    if df is None or df.empty:
        logger.warning("%s: no usable rows", path.name)
        return None

    logger.info("%s: loaded %d rows (%s → %s)", vehicle_id, len(df), df[COL_TIME].iloc[0], df[COL_TIME].iloc[-1])
    spans = segment_charge_sessions(df)
    logger.info("%s: %d raw charge segments", vehicle_id, len(spans))

    rows: list[dict] = []
    for start, end in spans:
        sess = df.iloc[start : end + 1]
        feats = extract_session_features(sess)
        if feats is None:
            continue
        feats["cell_id"] = vehicle_id
        rows.append(feats)

    # Release raw telemetry ASAP
    del df

    if not rows:
        logger.warning("%s: no sessions passed QC (duration>=600s, ΔSOC>=25%%)", vehicle_id)
        return None

    sessions = pd.DataFrame(rows)
    result = add_targets_and_window_features(sessions)
    result = result.reindex(columns=OUTPUT_COLUMNS)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{vehicle_id}_features.parquet"
    result.to_parquet(out_path, index=False)
    logger.info(
        "%s: wrote %d sessions → %s | SOH[0]=%.3f SOH[-1]=%.3f | RUL[0]=%.0f",
        vehicle_id,
        len(result),
        out_path.name,
        float(result["SOH"].iloc[0]),
        float(result["SOH"].iloc[-1]),
        float(result["RUL"].iloc[0]),
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "NMC_data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "baticm_features",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    csv_files = sorted(args.input_dir.glob("#*.csv"), key=lambda p: int(re.search(r"\d+", p.stem).group()) if re.search(r"\d+", p.stem) else 0)
    if not csv_files:
        raise SystemExit(f"No #*.csv files found in {args.input_dir}")

    logger.info(
        "BatICM extraction | C_NOMINAL=%.1f Ah | C_EOL=%.1f Ah | files=%d",
        C_NOMINAL,
        C_EOL,
        len(csv_files),
    )

    written = 0
    skipped = 0
    for path in csv_files:
        try:
            out = process_vehicle(path, args.output_dir)
            if out is None:
                skipped += 1
            else:
                written += 1
        except Exception:
            skipped += 1
            logger.exception("Failed on %s", path.name)

    logger.info("Done. Wrote %d parquet files (%d skipped) → %s", written, skipped, args.output_dir)


if __name__ == "__main__":
    main()
