import argparse
from pathlib import Path


def write_input(size: int, output_path: Path) -> None:
    """Write one size value, then matrix A and matrix B in row order."""
    if size <= 0:
        raise ValueError("Matrix size must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii", newline="\n") as file:
        file.write(f"{size}\n")

        for row in range(size):
            values = [str((row + 2 * column) % 11 - 5) for column in range(size)]
            file.write(" ".join(values) + "\n")

        for row in range(size):
            values = [str((3 * row + column) % 13 - 6) for column in range(size)]
            file.write(" ".join(values) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a deterministic input file for matrix_multiply.")
    parser.add_argument("size", type=int, help="number of rows and columns in each square matrix")
    parser.add_argument("output", type=Path, help="path of the input text file to create")
    args = parser.parse_args()
    write_input(args.size, args.output)
    print(f"Created {args.output} for two {args.size}x{args.size} matrices.")


if __name__ == "__main__":
    main()
