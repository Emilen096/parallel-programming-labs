#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank = 0;
    int process_count = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &process_count);

    if (argc != 3)
    {
        if (rank == 0)
        {
            std::cerr << "Usage: matrix_multiply_mpi <input_file> <output_file>\n";
        }
        MPI_Finalize();
        return 1;
    }

    int input_is_valid = 1;
    int n = 0;
    std::vector<double> matrix_a;
    std::vector<double> matrix_b;
    std::vector<double> matrix_c;

    if (rank == 0)
    {
        std::ifstream input(argv[1]);
        if (!input || !(input >> n) || n <= 0)
        {
            std::cerr << "Error: could not read a positive matrix size from the input file.\n";
            input_is_valid = 0;
        }
        else
        {
            const long long element_count = static_cast<long long>(n) * n;
            if (element_count > std::numeric_limits<int>::max())
            {
                std::cerr << "Error: matrix is too large for this MPI example.\n";
                input_is_valid = 0;
            }
            else
            {
                matrix_a.resize(static_cast<std::size_t>(element_count));
                matrix_b.resize(static_cast<std::size_t>(element_count));
                matrix_c.resize(static_cast<std::size_t>(element_count));
                for (double& value : matrix_a)
                {
                    if (!(input >> value))
                    {
                        std::cerr << "Error: input file does not contain all values of matrix A.\n";
                        input_is_valid = 0;
                        break;
                    }
                }
                if (input_is_valid)
                {
                    for (double& value : matrix_b)
                    {
                        if (!(input >> value))
                        {
                            std::cerr << "Error: input file does not contain all values of matrix B.\n";
                            input_is_valid = 0;
                            break;
                        }
                    }
                }
            }
        }
    }

    MPI_Bcast(&input_is_valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!input_is_valid)
    {
        MPI_Finalize();
        return 1;
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    const std::size_t size = static_cast<std::size_t>(n);
    const int total_elements = n * n;
    if (rank != 0)
    {
        matrix_b.resize(static_cast<std::size_t>(total_elements));
    }

    std::vector<int> row_counts(static_cast<std::size_t>(process_count));
    std::vector<int> element_counts(static_cast<std::size_t>(process_count));
    std::vector<int> displacements(static_cast<std::size_t>(process_count));
    int first_row = 0;
    for (int process = 0; process < process_count; ++process)
    {
        const int rows = n / process_count + (process < n % process_count ? 1 : 0);
        row_counts[static_cast<std::size_t>(process)] = rows;
        element_counts[static_cast<std::size_t>(process)] = rows * n;
        displacements[static_cast<std::size_t>(process)] = first_row * n;
        first_row += rows;
    }

    const int local_rows = row_counts[static_cast<std::size_t>(rank)];
    const int local_elements = element_counts[static_cast<std::size_t>(rank)];
    std::vector<double> local_a(static_cast<std::size_t>(local_elements));
    std::vector<double> local_c(static_cast<std::size_t>(local_elements), 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start_time = MPI_Wtime();

    MPI_Bcast(matrix_b.data(), total_elements, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(
        rank == 0 ? matrix_a.data() : nullptr,
        element_counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        local_a.data(),
        local_elements,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    for (int local_row = 0; local_row < local_rows; ++local_row)
    {
        for (int column = 0; column < n; ++column)
        {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
            {
                const std::size_t a_index = static_cast<std::size_t>(local_row) * size + static_cast<std::size_t>(k);
                const std::size_t b_index = static_cast<std::size_t>(k) * size + static_cast<std::size_t>(column);
                sum += local_a[a_index] * matrix_b[b_index];
            }
            local_c[static_cast<std::size_t>(local_row) * size + static_cast<std::size_t>(column)] = sum;
        }
    }

    MPI_Gatherv(
        local_c.data(),
        local_elements,
        MPI_DOUBLE,
        rank == 0 ? matrix_c.data() : nullptr,
        element_counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    // Intel MPI 4.1 ships a C++ header whose MPI_Reduce declaration takes a
    // non-const send buffer. Keep this value mutable for compatibility.
    double local_elapsed = MPI_Wtime() - start_time;
    double maximum_elapsed = 0.0;
    MPI_Reduce(&local_elapsed, &maximum_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    int output_is_valid = 1;
    if (rank == 0)
    {
        std::ofstream output(argv[2]);
        if (!output)
        {
            std::cerr << "Error: could not open output file: " << argv[2] << '\n';
            output_is_valid = 0;
        }
        else
        {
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
            if (!output) output_is_valid = 0;
        }

        const std::uint64_t n64 = static_cast<std::uint64_t>(n);
        const std::uint64_t approximate_operations = 2ULL * n64 * n64 * n64;
        const std::string information_path = std::string(argv[2]) + ".info.txt";
        std::ofstream information(information_path);
        if (!information)
        {
            std::cerr << "Error: could not write run information file: " << information_path << '\n';
            output_is_valid = 0;
        }
        else
        {
            information << "matrix_size=" << n << 'x' << n << '\n';
            information << "processes=" << process_count << '\n';
            information << "maximum_elapsed_seconds=" << std::setprecision(9) << maximum_elapsed << '\n';
            information << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";
        }

        std::cout << "matrix_size=" << n << 'x' << n << '\n';
        std::cout << "processes=" << process_count << '\n';
        std::cout << "maximum_elapsed_seconds=" << std::setprecision(9) << maximum_elapsed << '\n';
        std::cout << "approximate_operations=" << approximate_operations << " (about 2*n^3)\n";
    }

    MPI_Bcast(&output_is_valid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return output_is_valid ? 0 : 1;
}
