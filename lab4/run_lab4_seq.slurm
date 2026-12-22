#!/bin/bash
#SBATCH --job-name=lab4-seq
#SBATCH --partition=batch
#SBATCH --nodelist=n243
#SBATCH --ntasks=1
#SBATCH --time=00:10:00
#SBATCH --output=lab4-seq-%j.out

set -e
cd /home/2026-06206/Emilen/lab4

g++ -O2 -std=c++11 matrix_multiply_seq.cpp -o matrix_multiply_seq
echo "node=$(hostname)"
echo "matrix_size,run,seconds" > result/serial_measurements.csv

for n in 200 400 800 1200 1600 2000; do
    input="data/matrix_${n}.txt"
    output="data/sequential_result_${n}.txt"
    if [ ! -s "$input" ]; then
        echo "Missing input file: $input" >&2
        exit 1
    fi
    for repetition in 1 2 3; do
        log="result/seq-n${n}-r${repetition}.log"
        ./matrix_multiply_seq "$input" "$output" > "$log"
        seconds=$(sed -n 's/^calculation_seconds=//p' "$log" | head -n 1)
        if [ -z "$seconds" ]; then
            echo "Could not read sequential timing from $log" >&2
            cat "$log" >&2
            exit 1
        fi
        printf '%s,%s,%s\n' "$n" "$repetition" "$seconds" >> result/serial_measurements.csv
        echo "n=$n sequential_run=$repetition seconds=$seconds"
    done
done

echo "Saved serial timings to result/serial_measurements.csv"
