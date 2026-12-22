import argparse
from pathlib import Path


def write_input(size: int, output_path: Path) -> None:
    if size <= 0:
        raise ValueError("Matrix size must be positive.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii", newline="\n") as file:
        file.write(f"{size}\n")
        for row in range(size):
            file.write(" ".join(str((row + 2 * column) % 11 - 5) for column in range(size)) + "\n")
        for row in range(size):
            file.write(" ".join(str((3 * row + column) % 13 - 6) for column in range(size)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an input file for two square matrices.")
    parser.add_argument("size", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_input(args.size, args.output)
    print(f"Created {args.output} for two {args.size}x{args.size} matrices.")


if __name__ == "__main__":
    main()
