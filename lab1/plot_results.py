import csv
import sys
from pathlib import Path


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("benchmark_results.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit("The results CSV is empty.")

    sizes = [int(row["matrix_size"]) for row in rows]
    times = [float(row["median_seconds"]) for row in rows]

    width, height = 800, 500
    left, right, top, bottom = 85, 30, 30, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    max_size = max(sizes) or 1
    max_time = max(times) or 1.0

    points = []
    for size, seconds in zip(sizes, times):
        x = left + (size / max_size) * plot_width
        y = top + plot_height - (seconds / max_time) * plot_height
        points.append((x, y))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:14px;fill:#222}.grid{stroke:#ddd;stroke-width:1}.axis{stroke:#333;stroke-width:1.5}.line{fill:none;stroke:#2563eb;stroke-width:3}.point{fill:#2563eb}</style>',
        '<text x="400" y="20" text-anchor="middle" font-size="17">Sequential matrix multiplication</text>',
    ]

    for tick in range(6):
        fraction = tick / 5
        y = top + plot_height - fraction * plot_height
        label = max_time * fraction
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end">{label:.3g}</text>')

    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}"/>')

    for size in sizes:
        x = left + (size / max_size) * plot_width
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top+plot_height}" x2="{x:.1f}" y2="{top+plot_height+5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_height+25}" text-anchor="middle">{size}</text>')

    point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    parts.append(f'<polyline class="line" points="{point_text}"/>')
    for x, y in points:
        parts.append(f'<circle class="point" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')

    parts.append(f'<text x="{left + plot_width/2:.1f}" y="{height-20}" text-anchor="middle">Matrix size n</text>')
    parts.append(f'<text x="20" y="{top + plot_height/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {top + plot_height/2:.1f})">Median calculation time (seconds)</text>')
    parts.append('</svg>')

    images_dir = Path(__file__).with_name("images")
    images_dir.mkdir(exist_ok=True)
    output_path = images_dir / "runtime.svg"
    output_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved graph to {output_path}")


if __name__ == "__main__":
    main()
