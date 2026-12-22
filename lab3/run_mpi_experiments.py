import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import List

from generate_input import write_input
from verify_result import verify_files


ROOT = Path(__file__).resolve().parent
DEFAULT_SIZES = [200, 400, 800, 1200, 1600, 2000]
DEFAULT_PROCESSES = [1, 2, 4, 8]


def run_and_read_time(command: List[str], pattern: str) -> float:
    # Python 3.6 is installed on the cluster; capture_output/text were added
    # to subprocess.run in Python 3.7.
    process = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    match = re.search(pattern, process.stdout)
    if match is None:
        raise RuntimeError(f"Could not read elapsed time from:\n{process.stdout}")
    return float(match.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure MPI matrix multiplication on the current MPI system.")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--processes", nargs="+", type=int, default=DEFAULT_PROCESSES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--launcher", nargs="+", default=["mpirun", "-r", "ssh"])
    args = parser.parse_args()
    if args.repeats <= 0 or any(count <= 0 for count in args.processes):
        parser.error("repeat count and process counts must be positive")

    serial_executable = ROOT / "matrix_multiply_seq"
    mpi_executable = ROOT / "matrix_multiply_mpi"
    if not serial_executable.exists() or not mpi_executable.exists():
        raise SystemExit("Build matrix_multiply_seq and matrix_multiply_mpi on the cluster before running this script.")

    rows = []
    data_dir = ROOT / "data"
    for size in args.sizes:
        input_path = data_dir / f"matrix_{size}.txt"
        write_input(size, input_path)

        serial_times = []
        serial_result = data_dir / f"result_seq_{size}.txt"
        for repetition in range(1, args.repeats + 1):
            elapsed = run_and_read_time(
                [str(serial_executable), str(input_path), str(serial_result)],
                r"calculation_seconds=([0-9.eE+-]+)",
            )
            correct, _ = verify_files(input_path, serial_result)
            if not correct:
                raise RuntimeError(f"Sequential verification failed for n={size}.")
            serial_times.append(elapsed)

        serial_median = statistics.median(serial_times)
        for process_count in args.processes:
            mpi_times = []
            result_path = data_dir / f"result_mpi_{size}_{process_count}.txt"
            command = args.launcher + ["-n", str(process_count), str(mpi_executable), str(input_path), str(result_path)]
            for repetition in range(1, args.repeats + 1):
                elapsed = run_and_read_time(command, r"maximum_elapsed_seconds=([0-9.eE+-]+)")
                correct, max_difference = verify_files(input_path, result_path)
                if not correct:
                    raise RuntimeError(f"MPI verification failed for n={size}, processes={process_count}.")
                mpi_times.append(elapsed)
                print(
                    f"n={size}, processes={process_count}, run={repetition}, seconds={elapsed:.6f}, "
                    f"verified=yes, max_diff={max_difference:g}",
                    flush=True,
                )

            mpi_median = statistics.median(mpi_times)
            speedup = serial_median / mpi_median
            rows.append(
                {
                    "matrix_size": size,
                    "processes": process_count,
                    "repeats": args.repeats,
                    "serial_median_seconds": serial_median,
                    "mpi_minimum_seconds": min(mpi_times),
                    "mpi_median_seconds": mpi_median,
                    "mpi_maximum_seconds": max(mpi_times),
                    "speedup": speedup,
                    "efficiency": speedup / process_count,
                    "verified": "yes",
                }
            )

    csv_path = ROOT / "benchmark_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, str(ROOT / "plot_mpi_results.py"), str(csv_path)], check=True)
    print(f"Saved measurements to {csv_path}")


if __name__ == "__main__":
    main()
