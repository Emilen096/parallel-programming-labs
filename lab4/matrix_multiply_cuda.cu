#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

__global__ void multiply_matrices_tiled(
    const double* matrix_a,
    const double* matrix_b,
    double* matrix_c,
    int n)
{
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int block_size = blockDim.x;
    extern __shared__ double tiles[];
    double* tile_a = tiles;
    double* tile_b = tiles + block_size * block_size;

    double sum = 0.0;
    const int tile_count = (n + block_size - 1) / block_size;
    for (int tile_index = 0; tile_index < tile_count; ++tile_index)
    {
        const int a_column = tile_index * block_size + threadIdx.x;
        const int b_row = tile_index * block_size + threadIdx.y;

        tile_a[threadIdx.y * block_size + threadIdx.x] =
            (row < n && a_column < n) ? matrix_a[row * n + a_column] : 0.0;
        tile_b[threadIdx.y * block_size + threadIdx.x] =
            (b_row < n && column < n) ? matrix_b[b_row * n + column] : 0.0;
        __syncthreads();

        for (int k = 0; k < block_size; ++k)
        {
            sum += tile_a[threadIdx.y * block_size + k] *
                   tile_b[k * block_size + threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && column < n)
    {
        matrix_c[row * n + column] = sum;
    }
}

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
    {
        std::cerr << "CUDA error during " << operation << ": " << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::cerr << "Usage: matrix_multiply_cuda <input_file> <output_file> <square_block_size>\n";
        return 1;
    }

    const int block_size = std::atoi(argv[3]);
    if (block_size <= 0)
    {
        std::cerr << "Error: square_block_size must be positive.\n";
        return 1;
    }

    std::ifstream input(argv[1]);
    int n = 0;
    if (!input || !(input >> n) || n <= 0)
    {
        std::cerr << "Error: could not read a positive matrix size from the input file.\n";
        return 1;
    }

    const std::size_t size = static_cast<std::size_t>(n);
    const std::size_t element_count = size * size;
    std::vector<double> matrix_a(element_count);
    std::vector<double> matrix_b(element_count);
    std::vector<double> matrix_c(element_count);
    for (double& value : matrix_a)
    {
        if (!(input >> value))
        {
            std::cerr << "Error: input file does not contain all values of matrix A.\n";
            return 1;
        }
    }
    for (double& value : matrix_b)
    {
        if (!(input >> value))
        {
            std::cerr << "Error: input file does not contain all values of matrix B.\n";
            return 1;
        }
    }

    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "checking for CUDA devices");
    if (device_count == 0)
    {
        std::cerr << "Error: no CUDA-capable device was found.\n";
        return 1;
    }

    cudaDeviceProp device_properties{};
    check_cuda(cudaGetDeviceProperties(&device_properties, 0), "reading device properties");
    if (block_size > device_properties.maxThreadsDim[0] ||
        block_size > device_properties.maxThreadsDim[1] ||
        static_cast<std::uint64_t>(block_size) * block_size > device_properties.maxThreadsPerBlock)
    {
        std::cerr << "Error: requested block is larger than this GPU allows.\n";
        return 1;
    }

    const std::size_t shared_bytes =
        2 * static_cast<std::size_t>(block_size) * static_cast<std::size_t>(block_size) * sizeof(double);
    if (shared_bytes > device_properties.sharedMemPerBlock)
    {
        std::cerr << "Error: requested block requires more shared memory than this GPU allows.\n";
        return 1;
    }

    const std::size_t bytes = element_count * sizeof(double);
    double* device_a = nullptr;
    double* device_b = nullptr;
    double* device_c = nullptr;

    const auto total_start = std::chrono::steady_clock::now();
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_a), bytes), "allocating matrix A on the GPU");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_b), bytes), "allocating matrix B on the GPU");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_c), bytes), "allocating matrix C on the GPU");
    check_cuda(cudaMemcpy(device_a, matrix_a.data(), bytes, cudaMemcpyHostToDevice), "copying matrix A to the GPU");
    check_cuda(cudaMemcpy(device_b, matrix_b.data(), bytes, cudaMemcpyHostToDevice), "copying matrix B to the GPU");

    const int blocks_per_side = (n + block_size - 1) / block_size;
    const dim3 threads(block_size, block_size);
    const dim3 blocks(blocks_per_side, blocks_per_side);

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    check_cuda(cudaEventCreate(&start_event), "creating the start event");
    check_cuda(cudaEventCreate(&stop_event), "creating the stop event");
    check_cuda(cudaEventRecord(start_event), "recording the start event");

    multiply_matrices_tiled<<<blocks, threads, shared_bytes>>>(device_a, device_b, device_c, n);
    check_cuda(cudaGetLastError(), "launching the matrix kernel");
    check_cuda(cudaEventRecord(stop_event), "recording the stop event");
    check_cuda(cudaEventSynchronize(stop_event), "waiting for the matrix kernel");

    float kernel_milliseconds = 0.0f;
    check_cuda(cudaEventElapsedTime(&kernel_milliseconds, start_event, stop_event), "measuring kernel time");
    check_cuda(cudaMemcpy(matrix_c.data(), device_c, bytes, cudaMemcpyDeviceToHost), "copying matrix C to the CPU");
    const auto total_finish = std::chrono::steady_clock::now();
    const double total_seconds = std::chrono::duration<double>(total_finish - total_start).count();

    check_cuda(cudaEventDestroy(start_event), "destroying the start event");
    check_cuda(cudaEventDestroy(stop_event), "destroying the stop event");
    check_cuda(cudaFree(device_a), "freeing matrix A on the GPU");
    check_cuda(cudaFree(device_b), "freeing matrix B on the GPU");
    check_cuda(cudaFree(device_c), "freeing matrix C on the GPU");

    std::ofstream output(argv[2]);
    if (!output)
    {
        std::cerr << "Error: could not open output file: " << argv[2] << '\n';
        return 1;
    }
    output << n << '\n' << std::setprecision(17);
    for (int row = 0; row < n; ++row)
    {
        for (int column = 0; column < n; ++column)
        {
            if (column > 0) output << ' ';
            output << matrix_c[static_cast<std::size_t>(row) * size + static_cast<std::size_t>(column)];
        }
        output << '\n';
    }
    if (!output)
    {
        std::cerr << "Error: failed while writing the output file.\n";
        return 1;
    }

    const std::uint64_t n64 = static_cast<std::uint64_t>(n);
    const std::uint64_t approximate_operations = 2ULL * n64 * n64 * n64;
    const std::string information_path = std::string(argv[2]) + ".info.txt";
    std::ofstream information(information_path);
    if (!information)
    {
        std::cerr << "Error: could not write run information file: " << information_path << '\n';
        return 1;
    }
    information << "matrix_size=" << n << 'x' << n << '\n';
    information << "device=" << device_properties.name << '\n';
    information << "block=" << block_size << 'x' << block_size << '\n';
    information << "grid=" << blocks_per_side << 'x' << blocks_per_side << '\n';
    information << "shared_memory_bytes=" << shared_bytes << '\n';
    information << "kernel_milliseconds=" << kernel_milliseconds << '\n';
    information << "total_seconds=" << std::setprecision(9) << total_seconds << '\n';
    information << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";

    std::cout << "matrix_size=" << n << 'x' << n << '\n';
    std::cout << "device=" << device_properties.name << '\n';
    std::cout << "block=" << block_size << 'x' << block_size << '\n';
    std::cout << "grid=" << blocks_per_side << 'x' << blocks_per_side << '\n';
    std::cout << "shared_memory_bytes=" << shared_bytes << '\n';
    std::cout << "kernel_milliseconds=" << kernel_milliseconds << '\n';
    std::cout << "total_seconds=" << std::setprecision(9) << total_seconds << '\n';
    std::cout << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";
    return 0;
}
