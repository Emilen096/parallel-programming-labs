#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/time.h>
#include <vector>

int main(int argc, char* argv[])
{
    if (argc != 3)
    {
        std::cerr << "Usage: matrix_multiply_seq <input_file> <output_file>\n";
        return 1;
    }
    std::ifstream input(argv[1]);
    int n = 0;
    if (!input || !(input >> n) || n <= 0)
    {
        std::cerr << "Error: could not read matrix size.\n";
        return 1;
    }
    const std::size_t size = static_cast<std::size_t>(n);
    const std::size_t count = size * size;
    std::vector<double> a(count), b(count), c(count, 0.0);
    for (double& value : a) if (!(input >> value)) { std::cerr << "Incomplete A matrix.\n"; return 1; }
    for (double& value : b) if (!(input >> value)) { std::cerr << "Incomplete B matrix.\n"; return 1; }

    timeval start{};
    gettimeofday(&start, nullptr);
    for (int row = 0; row < n; ++row)
        for (int column = 0; column < n; ++column)
        {
            double sum = 0.0;
            for (int k = 0; k < n; ++k)
                sum += a[static_cast<std::size_t>(row) * size + k] * b[static_cast<std::size_t>(k) * size + column];
            c[static_cast<std::size_t>(row) * size + column] = sum;
        }
    timeval finish{};
    gettimeofday(&finish, nullptr);
    const double seconds = static_cast<double>(finish.tv_sec - start.tv_sec) +
        static_cast<double>(finish.tv_usec - start.tv_usec) / 1000000.0;

    std::ofstream output(argv[2]);
    if (!output) { std::cerr << "Could not open result file.\n"; return 1; }
    output << n << '\n' << std::setprecision(17);
    for (int row = 0; row < n; ++row)
    {
        for (int column = 0; column < n; ++column)
        {
            if (column > 0) output << ' ';
            output << c[static_cast<std::size_t>(row) * size + column];
        }
        output << '\n';
    }
    std::cout << "matrix_size=" << n << 'x' << n << '\n';
    std::cout << "calculation_seconds=" << std::setprecision(9) << seconds << '\n';
    return output ? 0 : 1;
}
