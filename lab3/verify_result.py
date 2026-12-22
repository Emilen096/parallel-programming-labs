import argparse
from pathlib import Path
from typing import Tuple

import numpy as np


def read_numbers(path: Path) -> np.ndarray:
    # NumPy 1.16 on the cluster expects a string path, not pathlib.Path.
    values = np.fromfile(str(path), dtype=np.float64, sep=" ")
    if values.size == 0:
        raise ValueError(f"File is empty: {path}")
    return values


def verify_files(input_path: Path, result_path: Path) -> Tuple[bool, float]:
    input_values = read_numbers(input_path)
    result_values = read_numbers(result_path)

    n = int(input_values[0])
    if n <= 0 or input_values[0] != n:
        raise ValueError("The input file must start with a positive integer matrix size.")
    expected_input_count = 1 + 2 * n * n
    if input_values.size != expected_input_count:
        raise ValueError(
            f"Input file has {input_values.size - 1} matrix values; expected {2 * n * n}."
        )

    result_n = int(result_values[0])
    if result_values[0] != result_n or result_n != n:
        raise ValueError("The result file has an invalid or mismatched matrix size.")
    if result_values.size != 1 + n * n:
        raise ValueError(f"Result file has {result_values.size - 1} values; expected {n * n}.")

    matrix_a = input_values[1 : 1 + n * n].reshape(n, n)
    matrix_b = input_values[1 + n * n :].reshape(n, n)
    actual = result_values[1:].reshape(n, n)

    # NumPy computes an independent reference result outside the C++ program.
    expected = matrix_a @ matrix_b
    difference = np.abs(actual - expected)
    max_difference = float(difference.max(initial=0.0))
    correct = bool(np.allclose(actual, expected, rtol=1e-12, atol=1e-12))
    return correct, max_difference


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a C++ matrix result using NumPy.")
    parser.add_argument("input", type=Path, help="input file containing n, A, and B")
    parser.add_argument("result", type=Path, help="result file produced by matrix_multiply")
    args = parser.parse_args()

    correct, max_difference = verify_files(args.input, args.result)
    if not correct:
        raise SystemExit(f"FAIL: result differs from NumPy (max absolute difference {max_difference:g}).")
    print(f"PASS: NumPy agrees with the C++ result; max absolute difference = {max_difference:g}.")


if __name__ == "__main__":
    main()
