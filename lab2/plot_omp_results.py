import csv
import sys
from pathlib import Path


COLORS = {1: "#1d4ed8", 2: "#059669", 4: "#d97706", 8: "#dc2626"}


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("benchmark_results.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit("The results CSV is empty.")

    sizes = sorted({int(row["matrix_size"]) for row in rows})
    threads = sorted({int(row["requested_threads"]) for row in rows})
    grouped = {(int(row["matrix_size"]), int(row["requested_threads"])): float(row["median_seconds"]) for row in rows}
    max_time = max(grouped.values()) or 1.0
    width, height = 850, 520
    left, right, top, bottom = 85, 35, 40, 85
    plot_width, plot_height = width - left - right, height - top - bottom
    min_size, max_size = min(sizes), max(sizes)

    def x_for(size: int) -> float:
        if max_size == min_size:
            return left + plot_width / 2
        return left + (size - min_size) / (max_size - min_size) * plot_width

    def y_for(seconds: float) -> float:
        return top + plot_height - seconds / max_time * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px;fill:#222}.grid{stroke:#ddd}.axis{stroke:#333;stroke-width:1.5}.point{stroke:white;stroke-width:1}</style>',
        '<text x="425" y="22" text-anchor="middle" font-size="17">OpenMP: calculation time by matrix size</text>',
    ]
    for tick in range(6):
        fraction = tick / 5
        y = top + plot_height - fraction * plot_height
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end">{max_time*fraction:.3g}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}"/>')
    for size in sizes:
        x = x_for(size)
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top+plot_height}" x2="{x:.1f}" y2="{top+plot_height+5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_height+22}" text-anchor="middle">{size}</text>')
    for thread_count in threads:
        points = [(x_for(size), y_for(grouped[(size, thread_count)])) for size in sizes if (size, thread_count) in grouped]
        color = COLORS.get(thread_count, "#6b7280")
        point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{point_text}"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" class="point"/>')
    parts.append(f'<text x="{left+plot_width/2:.1f}" y="{height-20}" text-anchor="middle">Matrix size n</text>')
    parts.append(f'<text x="20" y="{top+plot_height/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {top+plot_height/2:.1f})">Median calculation time (seconds)</text>')
    for i, count in enumerate(threads):
        x = width - right - 90
        y = top + 18 * i
        color = COLORS.get(count, "#6b7280")
        parts.append(f'<line x1="{x}" y1="{y}" x2="{x+22}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x+28}" y="{y+4}">{count} thread(s)</text>')
    parts.append('</svg>')

    images = Path(__file__).with_name("images")
    images.mkdir(exist_ok=True)
    output = images / "runtime_by_threads.svg"
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved graph to {output}")


if __name__ == "__main__":
    main()
