#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <omp.h>
#include <string>
#include <vector>

int main(int argc, char* argv[])
{
    if (argc != 4)
    {
        std::cerr << "Usage: matrix_multiply_omp <input_file> <output_file> <thread_count>\n";
        return 1;
    }

    const int requested_threads = std::atoi(argv[3]);
    if (requested_threads <= 0)
    {
        std::cerr << "Error: thread_count must be a positive integer.\n";
        return 1;
    }

    std::ifstream input(argv[1]);
    if (!input)
    {
        std::cerr << "Error: could not open input file: " << argv[1] << '\n';
        return 1;
    }

    int n = 0;
    if (!(input >> n) || n <= 0)
    {
        std::cerr << "Error: the first value in the input file must be a positive matrix size.\n";
        return 1;
    }

    const std::size_t size = static_cast<std::size_t>(n);
    if (size > std::numeric_limits<std::size_t>::max() / size)
    {
        std::cerr << "Error: matrix size is too large.\n";
        return 1;
    }

    const std::size_t element_count = size * size;
    std::vector<double> matrix_a(element_count);
    std::vector<double> matrix_b(element_count);
    std::vector<double> matrix_c(element_count, 0.0);

    for (std::size_t i = 0; i < element_count; ++i)
    {
        if (!(input >> matrix_a[i]))
        {
            std::cerr << "Error: input file does not contain all values of matrix A.\n";
            return 1;
        }
    }
    for (std::size_t i = 0; i < element_count; ++i)
    {
        if (!(input >> matrix_b[i]))
        {
            std::cerr << "Error: input file does not contain all values of matrix B.\n";
            return 1;
        }
    }

    omp_set_dynamic(0);
    int actual_threads = 1;
    const auto start = std::chrono::steady_clock::now();

#pragma omp parallel num_threads(requested_threads)
    {
#pragma omp single
        {
            actual_threads = omp_get_num_threads();
        }

#pragma omp for schedule(static)
        for (int row = 0; row < n; ++row)
        {
            for (int column = 0; column < n; ++column)
            {
                double sum = 0.0;
                for (int k = 0; k < n; ++k)
                {
                    const std::size_t a_index = static_cast<std::size_t>(row) * size + static_cast<std::size_t>(k);
                    const std::size_t b_index = static_cast<std::size_t>(k) * size + static_cast<std::size_t>(column);
                    sum += matrix_a[a_index] * matrix_b[b_index];
                }

                const std::size_t c_index = static_cast<std::size_t>(row) * size + static_cast<std::size_t>(column);
                matrix_c[c_index] = sum;
            }
        }
    }

    const auto finish = std::chrono::steady_clock::now();
    const double calculation_seconds = std::chrono::duration<double>(finish - start).count();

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
            if (column > 0)
            {
                output << ' ';
            }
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
    information << "requested_threads=" << requested_threads << '\n';
    information << "actual_threads=" << actual_threads << '\n';
    information << "calculation_seconds=" << std::setprecision(9) << calculation_seconds << '\n';
    information << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";

    std::cout << "matrix_size=" << n << 'x' << n << '\n';
    std::cout << "requested_threads=" << requested_threads << '\n';
    std::cout << "actual_threads=" << actual_threads << '\n';
    std::cout << "calculation_seconds=" << std::setprecision(9) << calculation_seconds << '\n';
    std::cout << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";
    return 0;
}
