#!/usr/bin/env python3
"""Extract EOL labels from BatteryML-style processed cell pickle files.

EOL criterion: Q_d <= 0.8 * C_nom
  - Q_d: maximum discharge capacity (Ah) in a cycle
  - C_nom: nominal_capacity_in_Ah from the pickle metadata
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

try:
    import numpy as np  # noqa: F401 - required to unpickle MATR .pkl files
except ImportError as exc:
    raise SystemExit(
        "numpy is required to load .pkl files (MATR cells store numpy arrays).\n"
        "Install it with: pip install numpy\n"
        "Or use the project env: conda activate batteryml"
    ) from exc


EOL_FRACTION = 0.8


def load_cell(pkl_path: Path) -> dict:
    with pkl_path.open("rb") as f:
        return pickle.load(f)


def cycle_discharge_capacity_ah(cycle: dict) -> float:
    discharge = cycle["discharge_capacity_in_Ah"]
    if discharge is None:
        raise ValueError("missing discharge_capacity_in_Ah")
    return float(max(discharge))


def extract_eol_labels(cell: dict) -> tuple[list[dict], dict]:
    c_nom = float(cell["nominal_capacity_in_Ah"])
    eol_threshold = EOL_FRACTION * c_nom
    cell_id = cell.get("cell_id", "unknown")

    rows: list[dict] = []
    eol_cycle = None

    for cycle in cell["cycle_data"]:
        q_d = cycle_discharge_capacity_ah(cycle)
        cycle_number = int(cycle["cycle_number"])
        eol_label = int(q_d <= eol_threshold)

        if eol_label and eol_cycle is None:
            eol_cycle = cycle_number

        rows.append(
            {
                "cell_id": cell_id,
                "cycle_number": cycle_number,
                "Q_d_Ah": q_d,
                "C_nom_Ah": c_nom,
                "eol_threshold_Ah": eol_threshold,
                "retention": q_d / c_nom,
                "eol_label": eol_label,
            }
        )

    q_d_values = [row["Q_d_Ah"] for row in rows]
    min_q_d = min(q_d_values)
    initial_q_d = q_d_values[0]
    final_q_d = q_d_values[-1]

    summary = {
        "cell_id": cell_id,
        "C_nom_Ah": c_nom,
        "eol_threshold_Ah": eol_threshold,
        "total_cycles": len(rows),
        "reached_eol": eol_cycle is not None,
        "eol_cycle": eol_cycle,
        "initial_Q_d_Ah": initial_q_d,
        "final_Q_d_Ah": final_q_d,
        "min_Q_d_Ah": min_q_d,
        "final_retention_vs_C_nom": final_q_d / c_nom,
        "min_retention_vs_C_nom": min_q_d / c_nom,
    }
    return rows, summary


def save_labels(rows: list[dict], summary: dict, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{stem}_eol_labels.csv"
    fieldnames = [
        "cell_id",
        "cycle_number",
        "Q_d_Ah",
        "C_nom_Ah",
        "eol_threshold_Ah",
        "retention",
        "eol_label",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / f"{stem}_eol_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)


def process_pkl(pkl_path: Path, output_dir: Path) -> dict:
    cell = load_cell(pkl_path)
    rows, summary = extract_eol_labels(cell)
    save_labels(rows, summary, output_dir, pkl_path.stem)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing .pkl files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "eol_labels",
        help="Directory to write EOL label outputs",
    )
    args = parser.parse_args()

    pkl_files = sorted(args.input_dir.glob("*.pkl"))
    if not pkl_files:
        raise SystemExit(f"No .pkl files found in {args.input_dir}")

    summaries = []
    failures: list[str] = []
    for pkl_path in pkl_files:
        try:
            summary = process_pkl(pkl_path, args.output_dir)
        except Exception as exc:
            failures.append(f"{pkl_path.name}: {exc}")
            print(f"ERROR {pkl_path.name}: {exc}", file=sys.stderr)
            continue

        summaries.append(summary)
        if summary["reached_eol"]:
            status = f"EOL cycle {summary['eol_cycle']}"
        else:
            status = (
                "no EOL "
                f"(min Q_d={summary['min_Q_d_Ah']:.4f} Ah > "
                f"threshold={summary['eol_threshold_Ah']:.4f} Ah)"
            )
        print(f"{summary['cell_id']}: {summary['total_cycles']} cycles, {status}")

    master_summary_path = args.output_dir / "eol_summary_all.json"
    with master_summary_path.open("w") as f:
        json.dump(summaries, f, indent=2)

    reached = sum(1 for s in summaries if s["reached_eol"])
    print(
        f"\nProcessed {len(summaries)} cells "
        f"({reached} reached EOL, {len(summaries) - reached} did not)."
    )
    if failures:
        print(f"Failed on {len(failures)} file(s).", file=sys.stderr)
        raise SystemExit(1)
    print(f"Outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()
