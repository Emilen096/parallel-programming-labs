import csv
import sys
from pathlib import Path


COLORS = {
    (1, "contiguous"): "#1d4ed8",
    (1, "cyclic"): "#059669",
    (2, "contiguous"): "#d97706",
    (2, "cyclic"): "#dc2626",
}


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit("Mandelbrot results CSV is empty.")
    thread_counts = sorted({int(row["threads"]) for row in rows})
    series = sorted({(int(row["view"]), row["schedule"]) for row in rows})
    speedups = {(int(row["view"]), row["schedule"], int(row["threads"])): float(row["speedup"]) for row in rows}
    max_speedup = max(speedups.values()) or 1.0
    width, height = 850, 520
    left, right, top, bottom = 85, 35, 40, 85
    plot_width, plot_height = width - left - right, height - top - bottom
    min_threads, max_threads = min(thread_counts), max(thread_counts)

    def x_for(count: int) -> float:
        if min_threads == max_threads:
            return left + plot_width / 2
        return left + (count - min_threads) / (max_threads - min_threads) * plot_width

    def y_for(speedup: float) -> float:
        return top + plot_height - speedup / max_speedup * plot_height

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px;fill:#222}.grid{stroke:#ddd}.axis{stroke:#333;stroke-width:1.5}.point{stroke:white;stroke-width:1}</style>',
        '<text x="425" y="22" text-anchor="middle" font-size="17">Mandelbrot speedup by threads</text>',
    ]
    for tick in range(6):
        fraction = tick / 5
        y = top + plot_height - fraction * plot_height
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end">{max_speedup*fraction:.2g}</text>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}"/>')
    parts.append(f'<line class="axis" x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}"/>')
    for count in thread_counts:
        x = x_for(count)
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top+plot_height}" x2="{x:.1f}" y2="{top+plot_height+5}"/>')
        parts.append(f'<text x="{x:.1f}" y="{top+plot_height+22}" text-anchor="middle">{count}</text>')
    for view, schedule in series:
        points = [(x_for(count), y_for(speedups[(view, schedule, count)])) for count in thread_counts if (view, schedule, count) in speedups]
        color = COLORS.get((view, schedule), "#6b7280")
        point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{point_text}"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" class="point"/>')
    parts.append(f'<text x="{left+plot_width/2:.1f}" y="{height-20}" text-anchor="middle">Number of threads</text>')
    parts.append(f'<text x="20" y="{top+plot_height/2:.1f}" text-anchor="middle" transform="rotate(-90 20 {top+plot_height/2:.1f})">Speedup</text>')
    for i, (view, schedule) in enumerate(series):
        x = width - right - 145
        y = top + 18 * i
        color = COLORS.get((view, schedule), "#6b7280")
        parts.append(f'<line x1="{x}" y1="{y}" x2="{x+22}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x+28}" y="{y+4}">view {view}, {schedule}</text>')
    parts.append('</svg>')

    image_dir = Path(__file__).with_name("images")
    image_dir.mkdir(exist_ok=True)
    output = image_dir / "speedup_by_threads.svg"
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Saved graph to {output}")


if __name__ == "__main__":
    main()
