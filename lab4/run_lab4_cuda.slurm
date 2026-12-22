#!/bin/bash
#SBATCH --job-name=lab4-cuda
#SBATCH --partition=batch
#SBATCH --gres=gpu:tesla:1
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --output=lab4-cuda-%j.out

set -e
cd /home/2026-06206/Emilen/lab4
module load cuda/8.0

echo "node=$(hostname)"
nvidia-smi
nvcc -O2 -std=c++11 matrix_multiply_cuda.cu -o matrix_multiply_cuda

mkdir -p result data
raw_csv=result/raw_cuda_measurements.csv
echo "matrix_size,block_size,run,kernel_milliseconds,grid_blocks_per_side,device" > "$raw_csv"

for n in 200 400 800 1200 1600 2000; do
    input="data/matrix_${n}.txt"
    if [ ! -s "$input" ]; then
        echo "Missing input file: $input (generate it on login2 before submitting)" >&2
        exit 1
    fi
    for block in 8 16 32; do
        grid=$(((n + block - 1) / block))
        output="data/result_${n}_block_${block}.txt"
        for repetition in 1 2 3; do
            log="result/cuda-n${n}-b${block}-r${repetition}.log"
            ./matrix_multiply_cuda "$input" "$output" "$block" > "$log"
            kernel_ms=$(sed -n 's/^kernel_milliseconds=//p' "$log" | tail -n 1)
            device=$(sed -n 's/^device=//p' "$log" | head -n 1)
            if [ -z "$kernel_ms" ] || [ -z "$device" ]; then
                echo "Could not read CUDA timing from $log" >&2
                cat "$log" >&2
                exit 1
            fi
            printf '%s,%s,%s,%s,%s,%s\n' "$n" "$block" "$repetition" "$kernel_ms" "$grid" "$device" >> "$raw_csv"
            echo "n=$n block=${block}x${block} run=$repetition kernel_ms=$kernel_ms device=$device"
        done
    done
done

echo "Saved raw timings to $raw_csv"
