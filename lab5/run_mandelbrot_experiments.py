import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_THREADS = [2, 3, 4, 5, 6, 7, 8, 16]
DEFAULT_VIEWS = [1, 2]
DEFAULT_SCHEDULES = ["contiguous", "cyclic"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Stanford CS149 Assignment 1 Program 1.")
    parser.add_argument("--threads", nargs="+", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--views", nargs="+", type=int, default=DEFAULT_VIEWS)
    parser.add_argument("--schedules", nargs="+", choices=DEFAULT_SCHEDULES, default=DEFAULT_SCHEDULES)
    args = parser.parse_args()

    executable = ROOT / "mandelbrot.exe"
    if not executable.exists():
        raise SystemExit("Build Lab5.vcxproj in Visual Studio first; mandelbrot.exe was not found.")

    rows = []
    thread_rows = []
    for view in args.views:
        for schedule in args.schedules:
            for thread_count in args.threads:
                command = [
                    str(executable),
                    "--threads", str(thread_count),
                    "--view", str(view),
                    "--schedule", schedule,
                ]
                # The assignment asks for per-thread timings to explain imbalance.
                # Keep the extra profiling pass for the original contiguous split.
                if schedule == "contiguous":
                    command.append("--thread-times")
                process = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
                values = {}
                for key in ["view", "schedule", "threads", "serial_milliseconds", "threaded_milliseconds", "speedup", "output_matches_serial"]:
                    match = re.search(rf"^{key}=(.+)$", process.stdout, flags=re.MULTILINE)
                    if match is not None:
                        values[key] = match.group(1).strip()
                if values.get("output_matches_serial") != "yes":
                    raise RuntimeError(f"Serial comparison failed for view={view}, threads={thread_count}, schedule={schedule}.")
                if not all(key in values for key in ["serial_milliseconds", "threaded_milliseconds", "speedup"]):
                    raise RuntimeError(f"Could not parse program output:\n{process.stdout}")

                rows.append(
                    {
                        "view": view,
                        "schedule": schedule,
                        "threads": thread_count,
                        "serial_milliseconds": float(values["serial_milliseconds"]),
                        "threaded_milliseconds": float(values["threaded_milliseconds"]),
                        "speedup": float(values["speedup"]),
                        "correct": "yes",
                    }
                )
                if schedule == "contiguous":
                    for match in re.finditer(r"^thread_(\d+)_seconds=([0-9.eE+-]+)$", process.stdout, flags=re.MULTILINE):
                        thread_rows.append(
                            {
                                "view": view,
                                "schedule": schedule,
                                "threads": thread_count,
                                "thread_id": int(match.group(1)),
                                "elapsed_seconds": float(match.group(2)),
                            }
                        )
                print(
                    f"view={view}, schedule={schedule}, threads={thread_count}, "
                    f"serial_ms={values['serial_milliseconds']}, threaded_ms={values['threaded_milliseconds']}, "
                    f"speedup={values['speedup']}, verified=yes",
                    flush=True,
                )

    results_path = ROOT / "results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    thread_path = ROOT / "thread_times.csv"
    with thread_path.open("w", encoding="utf-8", newline="") as file:
        fieldnames = ["view", "schedule", "threads", "thread_id", "elapsed_seconds"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(thread_rows)

    subprocess.run([sys.executable, str(ROOT / "plot_mandelbrot_results.py"), str(results_path)], check=True)
    print(f"Saved measurements to {results_path}")
    print(f"Saved per-thread timings to {thread_path}")


if __name__ == "__main__":
    main()
