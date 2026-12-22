import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

from generate_input import write_input
from verify_result import verify_files


ROOT = Path(__file__).resolve().parent
DEFAULT_SIZES = [200, 400, 800, 1200, 1600, 2000]
REPEATS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and verify sequential matrix multiplication experiments.")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")

    executable = ROOT / "matrix_multiply.exe"
    if not executable.exists():
        raise SystemExit("Compile matrix_multiply.cpp first; matrix_multiply.exe was not found.")

    data_dir = ROOT / "data"
    rows = []
    for size in args.sizes:
        input_path = data_dir / f"matrix_{size}.txt"
        result_path = data_dir / f"result_{size}.txt"
        write_input(size, input_path)

        timings = []
        for repetition in range(1, args.repeats + 1):
            process = subprocess.run(
                [str(executable), str(input_path), str(result_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            match = re.search(r"calculation_seconds=([0-9.eE+-]+)", process.stdout)
            if match is None:
                raise RuntimeError(f"Could not read calculation time from program output:\n{process.stdout}")

            seconds = float(match.group(1))
            correct, max_difference = verify_files(input_path, result_path)
            if not correct:
                raise RuntimeError(f"Verification failed for n={size}, repetition {repetition}.")
            timings.append(seconds)
            print(f"n={size}, run={repetition}, seconds={seconds:.6f}, verified=yes, max_diff={max_difference:g}")

        rows.append(
            {
                "matrix_size": size,
                "repeats": args.repeats,
                "minimum_seconds": min(timings),
                "median_seconds": statistics.median(timings),
                "maximum_seconds": max(timings),
                "verified": "yes",
            }
        )

    results_path = ROOT / "benchmark_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plot_script = ROOT / "plot_results.py"
    subprocess.run([sys.executable, str(plot_script), str(results_path)], check=True)
    print(f"Saved measurements to {results_path}")


if __name__ == "__main__":
    main()
