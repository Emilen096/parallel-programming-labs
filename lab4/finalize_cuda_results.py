import csv
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

from verify_result import read_numbers, verify_files


ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "result" / "raw_cuda_measurements.csv"
SERIAL_CSV = ROOT / "result" / "serial_measurements.csv"
SUMMARY_CSV = ROOT / "benchmark_results.csv"


def main() -> None:
    with RAW_CSV.open("r", newline="", encoding="utf-8") as file:
        raw_rows = list(csv.DictReader(file))
    if not raw_rows:
        raise SystemExit("No CUDA measurements found in result/raw_cuda_measurements.csv")

    groups = {}
    for row in raw_rows:
        key = (int(row["matrix_size"]), int(row["block_size"]))
        groups.setdefault(key, []).append(row)

    with SERIAL_CSV.open("r", newline="", encoding="utf-8") as file:
        serial_rows = list(csv.DictReader(file))
    serial_groups = {}
    for row in serial_rows:
        serial_groups.setdefault(int(row["matrix_size"]), []).append(row)

    summary_rows = []
    for (size, block), rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row["run"]))
        if len(rows) != 3:
            raise SystemExit(f"Expected 3 runs for n={size}, block={block}; found {len(rows)}")
        if [int(row["run"]) for row in rows] != [1, 2, 3]:
            raise SystemExit(f"Run numbers are incomplete for n={size}, block={block}")

        cpu_rows = serial_groups.get(size, [])
        cpu_rows.sort(key=lambda row: int(row["run"]))
        if len(cpu_rows) != 3 or [int(row["run"]) for row in cpu_rows] != [1, 2, 3]:
            raise SystemExit(f"Expected three sequential timings for n={size}")

        timings = [float(row["kernel_milliseconds"]) for row in rows]
        serial_timings = [float(row["seconds"]) for row in cpu_rows]
        result_path = ROOT / "data" / f"result_{size}_block_{block}.txt"
        serial_result_path = ROOT / "data" / f"sequential_result_{size}.txt"
        input_path = ROOT / "data" / f"matrix_{size}.txt"
        correct, max_difference = verify_files(input_path, result_path)
        if not correct:
            raise SystemExit(
                f"NumPy verification failed for n={size}, block={block}; "
                f"max difference={max_difference:g}"
            )

        cuda_values = read_numbers(result_path)
        serial_values = read_numbers(serial_result_path)
        if cuda_values.size != serial_values.size:
            raise SystemExit(f"CUDA and sequential output sizes differ for n={size}")
        serial_difference = float(np.abs(cuda_values - serial_values).max())
        if not np.allclose(cuda_values, serial_values, rtol=1e-12, atol=1e-12):
            raise SystemExit(
                f"Sequential comparison failed for n={size}, block={block}; "
                f"max difference={serial_difference:g}"
            )

        serial_median = statistics.median(serial_timings)

        summary_rows.append(
            {
                "matrix_size": size,
                "block_size": block,
                "grid_blocks_per_side": int(rows[-1]["grid_blocks_per_side"]),
                "device": rows[-1]["device"],
                "repeats": len(rows),
                "minimum_kernel_ms": min(timings),
                "median_kernel_ms": statistics.median(timings),
                "maximum_kernel_ms": max(timings),
                "serial_median_seconds": serial_median,
                "kernel_speedup_vs_serial": (serial_median * 1000.0) / statistics.median(timings),
                "verified": "yes",
                "max_abs_difference": max_difference,
                "max_abs_difference_vs_serial": serial_difference,
            }
        )

    fieldnames = list(summary_rows[0].keys())
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    subprocess.run(
        [sys.executable, str(ROOT / "plot_cuda_results.py"), str(SUMMARY_CSV)],
        check=True,
    )
    print(f"Verified {len(summary_rows)} size/block configurations with NumPy and sequential C++.")
    print(f"Saved summary to {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
