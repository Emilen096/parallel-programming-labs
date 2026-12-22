import csv
import sys
from pathlib import Path


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("benchmark_results.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit("The MPI results CSV is empty.")
    largest_size = max(int(row["matrix_size"]) for row in rows)
    rows = [row for row in rows if int(row["matrix_size"]) == largest_size]
    rows.sort(key=lambda row: int(row["processes"]))

    width, height = 720, 440
    left, right, top, bottom = 85, 30, 35, 65
    pw, ph = width - left - right, height - top - bottom
    process_counts = [int(row["processes"]) for row in rows]
    speedups = [float(row["speedup"]) for row in rows]
    max_p = max(process_counts) or 1
    max_s = max(speedups) or 1.0
    points = []
    for p, speedup in zip(process_counts, speedups):
        x = left + p / max_p * pw
        y = top + ph - speedup / max_s * ph
        points.append((x, y))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px;fill:#222}.grid{stroke:#ddd}.axis{stroke:#333;stroke-width:1.5}.line{fill:none;stroke:#7c3aed;stroke-width:3}.point{fill:#7c3aed}</style>',
        f'<text x="360" y="22" text-anchor="middle" font-size="17">MPI speedup, n={largest_size}</text>',
    ]
    for tick in range(6):
        fraction = tick / 5
        y = top + ph - fraction * ph
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end">{max_s*fraction:.2g}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top+ph}" x2="{width-right}" y2="{top+ph}"/>')
    for p, (x, y) in zip(process_counts, points):
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top+ph}" x2="{x:.1f}" y2="{top+ph+5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+ph+22}" text-anchor="middle">{p}</text>')
    point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    parts.append(f'<polyline class="line" points="{point_text}"/>')
    for x, y in points:
        parts.append(f'<circle class="point" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')
    parts.append(f'<text x="{left+pw/2:.1f}" y="{height-18}" text-anchor="middle">MPI processes</text>')
    parts.append(f'<text x="20" y="{top+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {top+ph/2:.1f})">Speedup</text>')
    parts.append('</svg>')

    image_dir = Path(__file__).with_name("images")
    image_dir.mkdir(exist_ok=True)
    output = image_dir / "speedup_vs_processes.svg"
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved graph to {output}")


if __name__ == "__main__":
    main()
