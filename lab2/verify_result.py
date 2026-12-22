import argparse
from pathlib import Path

import numpy as np


def verify_files(input_path: Path, result_path: Path) -> tuple[bool, float]:
    inputs = np.fromfile(input_path, dtype=np.float64, sep=" ")
    results = np.fromfile(result_path, dtype=np.float64, sep=" ")
    if inputs.size == 0 or results.size == 0:
        raise ValueError("Input or result file is empty.")

    n = int(inputs[0])
    if n <= 0 or inputs[0] != n or inputs.size != 1 + 2 * n * n:
        raise ValueError("Input file has an invalid size or number of matrix values.")
    if results[0] != n or results.size != 1 + n * n:
        raise ValueError("Result file has an invalid matrix size or number of values.")

    matrix_a = inputs[1 : 1 + n * n].reshape(n, n)
    matrix_b = inputs[1 + n * n :].reshape(n, n)
    actual = results[1:].reshape(n, n)
    expected = matrix_a @ matrix_b
    max_difference = float(np.abs(actual - expected).max(initial=0.0))
    return bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-12)), max_difference


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare an OpenMP result with NumPy.")
    parser.add_argument("input", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    correct, max_difference = verify_files(args.input, args.result)
    if not correct:
        raise SystemExit(f"FAIL: maximum absolute difference is {max_difference:g}.")
    print(f"PASS: NumPy agrees; max absolute difference = {max_difference:g}.")


if __name__ == "__main__":
    main()
