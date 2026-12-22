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
DEFAULT_THREADS = [1, 2, 4, 8]
DEFAULT_REPEATS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure OpenMP matrix multiplication and verify each result.")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--threads", nargs="+", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args()
    if args.repeats <= 0 or any(value <= 0 for value in args.threads):
        parser.error("repeat count and thread counts must be positive")

    executable = ROOT / "matrix_multiply_omp.exe"
    baseline_path = ROOT.parent / "Lab1" / "benchmark_results.csv"
    if not executable.exists():
        raise SystemExit("Compile matrix_multiply_omp.cpp first; the executable was not found.")
    if not baseline_path.exists():
        raise SystemExit(f"Sequential baseline is missing: {baseline_path}")

    with baseline_path.open(encoding="utf-8", newline="") as file:
        baseline = {int(row["matrix_size"]): float(row["median_seconds"]) for row in csv.DictReader(file)}

    data_dir = ROOT / "data"
    rows = []
    for size in args.sizes:
        if size not in baseline:
            raise SystemExit(f"No sequential baseline measurement for n={size}.")
        input_path = data_dir / f"matrix_{size}.txt"
        write_input(size, input_path)
        for requested_threads in args.threads:
            timings = []
            actual_threads = requested_threads
            result_path = data_dir / f"result_{size}_{requested_threads}.txt"
            for repetition in range(1, args.repeats + 1):
                process = subprocess.run(
                    [str(executable), str(input_path), str(result_path), str(requested_threads)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                time_match = re.search(r"calculation_seconds=([0-9.eE+-]+)", process.stdout)
                thread_match = re.search(r"actual_threads=(\d+)", process.stdout)
                if time_match is None or thread_match is None:
                    raise RuntimeError(f"Could not parse OpenMP output:\n{process.stdout}")
                seconds = float(time_match.group(1))
                actual_threads = int(thread_match.group(1))
                correct, max_difference = verify_files(input_path, result_path)
                if not correct:
                    raise RuntimeError(f"Verification failed for n={size}, threads={requested_threads}.")
                timings.append(seconds)
                print(
                    f"n={size}, requested={requested_threads}, actual={actual_threads}, "
                    f"run={repetition}, seconds={seconds:.6f}, verified=yes, max_diff={max_difference:g}",
                    flush=True,
                )

            median = statistics.median(timings)
            speedup = baseline[size] / median
            rows.append(
                {
                    "matrix_size": size,
                    "requested_threads": requested_threads,
                    "actual_threads": actual_threads,
                    "repeats": args.repeats,
                    "minimum_seconds": min(timings),
                    "median_seconds": median,
                    "maximum_seconds": max(timings),
                    "speedup_vs_lab1": speedup,
                    "efficiency": speedup / actual_threads,
                    "verified": "yes",
                }
            )

    results_path = ROOT / "benchmark_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, str(ROOT / "plot_omp_results.py"), str(results_path)], check=True)
    print(f"Saved measurements to {results_path}")


if __name__ == "__main__":
    main()
