#!/usr/bin/env python3
"""Extract sliding-window features from HUST .pkl cells (MATR-identical pipeline).

HUST notes:
  - No Qdlin → Variance / Minimum / Skewness / Kurtosis become NaN (imputed later).
  - Temperature / IR often missing → dT_dt / R_internal NaN; Abuse_Flag = 0.
  - EOL is defined as total recorded cycles (HUST rarely hits 80% of C_nom).
  - RUL targets are capped at 500 cycles for OOD parity with MATR training.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed_data"
if str(PROCESSED) not in sys.path:
    sys.path.insert(0, str(PROCESSED))

from extract_features import (  # noqa: E402
    FEATURE_COLUMNS,
    Q_NOMINAL,
    build_feature_row,
    configure_logging,
    load_cell,
    max_discharge_capacity,
)

logger = logging.getLogger(__name__)

RUL_CAP = 500


def resolve_input_dir(preferred: Path) -> Path:
    """Prefer data/raw/HUST; fall back to processed_data where HUST_*.pkl live."""
    if preferred.exists() and any(preferred.glob("HUST_*.pkl")):
        return preferred
    fallback = PROCESSED
    if any(fallback.glob("HUST_*.pkl")):
        logger.warning(
            "No HUST_*.pkl in %s — using fallback %s", preferred, fallback
        )
        return fallback
    raise SystemExit(
        f"No HUST_*.pkl found in {preferred} or {fallback}"
    )


def write_hust_eol_csv(pkl_files: list[Path], eol_csv: Path) -> dict[str, int]:
    """Record total cycles per HUST cell (used as N_EOL for RUL labels)."""
    rows: list[dict[str, int | str]] = []
    lookup: dict[str, int] = {}
    for pkl_path in pkl_files:
        cell = load_cell(pkl_path)
        cell_id = str(cell.get("cell_id", pkl_path.stem))
        total_cycles = len(cell["cycle_data"])
        lookup[cell_id] = total_cycles
        rows.append(
            {
                "cell_id": cell_id,
                "eol_cycle": total_cycles,
                "total_cycles": total_cycles,
            }
        )

    eol_csv.parent.mkdir(parents=True, exist_ok=True)
    with eol_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["cell_id", "eol_cycle", "total_cycles"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return lookup


def process_hust_cell(
    pkl_path: Path,
    eol_lookup: dict[str, int],
    output_dir: Path,
    rul_cap: int = RUL_CAP,
) -> Path:
    cell = load_cell(pkl_path)
    cell_id = str(cell.get("cell_id", pkl_path.stem))
    cycles = cell["cycle_data"]
    max_discharge_by_cycle = [max_discharge_capacity(c) for c in cycles]

    n_eol = min(eol_lookup.get(cell_id, len(cycles)), len(cycles))

    rows = []
    for cycle_k in range(1, n_eol + 1):
        row = build_feature_row(
            cell_id=cell_id,
            cycle_k=cycle_k,
            n_eol=n_eol,
            cycles=cycles,
            max_discharge_by_cycle=max_discharge_by_cycle,
        )
        row["RUL"] = float(np.minimum(row["RUL"], rul_cap))
        # Keep SOH consistent with Q_nominal assumption
        row["SOH"] = max_discharge_by_cycle[cycle_k - 1] / Q_NOMINAL
        rows.append(row)

    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{pkl_path.stem}.parquet"
    df.to_parquet(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "HUST",
        help="Directory containing HUST_*.pkl files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED / "hust_features",
        help="Directory for per-cell HUST feature parquet files",
    )
    parser.add_argument(
        "--eol-csv",
        type=Path,
        default=PROCESSED / "hust_eol.csv",
        help="Output CSV with total cycles per HUST cell",
    )
    parser.add_argument("--rul-cap", type=int, default=RUL_CAP)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

    input_dir = resolve_input_dir(args.input_dir)
    pkl_files = sorted(input_dir.glob("HUST_*.pkl"))
    logger.info("Found %d HUST cells in %s", len(pkl_files), input_dir)

    eol_lookup = write_hust_eol_csv(pkl_files, args.eol_csv)
    logger.info("Wrote EOL record → %s", args.eol_csv)

    for pkl_path in tqdm(pkl_files, desc="Extracting HUST features"):
        process_hust_cell(
            pkl_path, eol_lookup, args.output_dir, rul_cap=args.rul_cap
        )

    logger.info(
        "Wrote %d parquet files to %s (Q_nominal=%.1f, RUL_cap=%d)",
        len(pkl_files),
        args.output_dir,
        Q_NOMINAL,
        args.rul_cap,
    )


if __name__ == "__main__":
    main()
