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
DEFAULT_BLOCKS = [8, 16, 32]
DEFAULT_REPEATS = 3


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure CUDA matrix multiplication and verify every result.")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--blocks", nargs="+", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    args = parser.parse_args()
    if args.repeats <= 0 or any(value <= 0 for value in args.blocks):
        parser.error("repeat count and block sizes must be positive")

    executable = ROOT / "matrix_multiply_cuda.exe"
    if not executable.exists():
        raise SystemExit("Compile matrix_multiply_cuda.cu with nvcc first; the executable was not found.")

    rows = []
    data_dir = ROOT / "data"
    for size in args.sizes:
        input_path = data_dir / f"matrix_{size}.txt"
        write_input(size, input_path)
        for block_size in args.blocks:
            timings = []
            result_path = data_dir / f"result_{size}_block_{block_size}.txt"
            device_name = ""
            for repetition in range(1, args.repeats + 1):
                process = subprocess.run(
                    [str(executable), str(input_path), str(result_path), str(block_size)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
                kernel_match = re.search(r"kernel_milliseconds=([0-9.eE+-]+)", process.stdout)
                device_match = re.search(r"device=(.+)", process.stdout)
                if kernel_match is None or device_match is None:
                    raise RuntimeError(f"Could not parse CUDA output:\n{process.stdout}")
                timings.append(float(kernel_match.group(1)))
                device_name = device_match.group(1).strip()
                correct, max_difference = verify_files(input_path, result_path)
                if not correct:
                    raise RuntimeError(f"Verification failed for n={size}, block={block_size}.")
                print(
                    f"n={size}, block={block_size}x{block_size}, run={repetition}, "
                    f"kernel_ms={timings[-1]:.6f}, verified=yes, max_diff={max_difference:g}",
                    flush=True,
                )
            rows.append(
                {
                    "matrix_size": size,
                    "block_size": block_size,
                    "grid_blocks_per_side": (size + block_size - 1) // block_size,
                    "device": device_name,
                    "repeats": args.repeats,
                    "minimum_kernel_ms": min(timings),
                    "median_kernel_ms": statistics.median(timings),
                    "maximum_kernel_ms": max(timings),
                    "verified": "yes",
                }
            )

    results_path = ROOT / "benchmark_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    subprocess.run([sys.executable, str(ROOT / "plot_cuda_results.py"), str(results_path)], check=True)
    print(f"Saved measurements to {results_path}")


if __name__ == "__main__":
    main()
