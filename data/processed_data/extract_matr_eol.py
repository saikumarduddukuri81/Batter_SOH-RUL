#!/usr/bin/env python3
"""Extract EOL cycle for each MATR cell into a single CSV.

EOL criterion: first cycle where Q_d <= 0.8 * C_nom.
If the threshold is never reached, EOL is set to total cycle count.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path

try:
    import numpy as np  # noqa: F401 - required to unpickle MATR files
except ImportError as exc:
    raise SystemExit(
        "numpy is required. Install with: pip install numpy\n"
        "Or activate the project env: conda activate batteryml"
    ) from exc

EOL_FRACTION = 0.8


def load_cell(pkl_path: Path) -> dict:
    with pkl_path.open("rb") as f:
        return pickle.load(f)


def compute_eol_cycle(cell: dict) -> tuple[str, int, int]:
    cell_id = str(cell.get("cell_id", "unknown"))
    c_nom = float(cell["nominal_capacity_in_Ah"])
    threshold = EOL_FRACTION * c_nom
    total_cycles = len(cell["cycle_data"])

    eol_cycle = total_cycles
    for cycle in cell["cycle_data"]:
        q_d = float(max(cycle["discharge_capacity_in_Ah"]))
        if q_d <= threshold:
            eol_cycle = int(cycle["cycle_number"])
            break

    return cell_id, eol_cycle, total_cycles


def extract_matr_eol(input_dir: Path, output_csv: Path) -> None:
    pkl_files = sorted(input_dir.glob("MATR_*.pkl"))
    if not pkl_files:
        raise SystemExit(f"No MATR_*.pkl files found in {input_dir}")

    rows: list[dict[str, int | str]] = []
    for pkl_path in pkl_files:
        cell = load_cell(pkl_path)
        cell_id, eol_cycle, total_cycles = compute_eol_cycle(cell)
        rows.append(
            {
                "cell_id": cell_id,
                "eol_cycle": eol_cycle,
                "total_cycles": total_cycles,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["cell_id", "eol_cycle", "total_cycles"]
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing MATR_*.pkl files",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "matr_eol.csv",
        help="Output CSV path for MATR EOL records",
    )
    args = parser.parse_args()
    extract_matr_eol(args.input_dir, args.output_csv)


if __name__ == "__main__":
    main()
