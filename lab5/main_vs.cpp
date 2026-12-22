#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "CycleTimer.h"

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

extern void mandelbrotThreadWithOptions(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[], int schedule, bool printThreadTimes);

extern void writePPMImage(int* data, int width, int height, const char* filename, int maxIterations);

namespace
{
void scaleAndShift(float& x0, float& x1, float& y0, float& y1,
                   float scale, float shiftX, float shiftY)
{
    x0 = x0 * scale + shiftX;
    x1 = x1 * scale + shiftX;
    y0 = y0 * scale + shiftY;
    y1 = y1 * scale + shiftY;
}

bool verifyResult(const int* expected, const int* actual, int width, int height)
{
    for (int i = 0; i < width * height; ++i)
    {
        if (expected[i] != actual[i])
        {
            std::printf("Mismatch at flat index %d: expected %d, actual %d\n", i, expected[i], actual[i]);
            return false;
        }
    }
    return true;
}

void printUsage(const char* program)
{
    std::printf("Usage: %s [--threads N] [--view 1|2] [--schedule contiguous|cyclic] [--thread-times]\n", program);
}
}

int main(int argc, char** argv)
{
    const int width = 1600;
    const int height = 1200;
    const int maxIterations = 256;
    int threadCount = 2;
    int view = 1;
    int schedule = 0; // 0 = contiguous rows, 1 = cyclic static rows
    bool printThreadTimes = false;

    for (int i = 1; i < argc; ++i)
    {
        const std::string option = argv[i];
        if (option == "--threads" || option == "-t")
        {
            if (i + 1 >= argc) { printUsage(argv[0]); return 1; }
            threadCount = std::atoi(argv[++i]);
        }
        else if (option == "--view" || option == "-v")
        {
            if (i + 1 >= argc) { printUsage(argv[0]); return 1; }
            view = std::atoi(argv[++i]);
        }
        else if (option == "--schedule")
        {
            if (i + 1 >= argc) { printUsage(argv[0]); return 1; }
            const std::string scheduleName = argv[++i];
            if (scheduleName == "contiguous") schedule = 0;
            else if (scheduleName == "cyclic") schedule = 1;
            else { std::fprintf(stderr, "Schedule must be contiguous or cyclic.\n"); return 1; }
        }
        else if (option == "--thread-times")
        {
            printThreadTimes = true;
        }
        else if (option == "--help" || option == "-?")
        {
            printUsage(argv[0]);
            return 0;
        }
        else
        {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            printUsage(argv[0]);
            return 1;
        }
    }

    if (threadCount < 1 || threadCount > 32)
    {
        std::fprintf(stderr, "Thread count must be between 1 and 32.\n");
        return 1;
    }
    if (view != 1 && view != 2)
    {
        std::fprintf(stderr, "View must be 1 or 2.\n");
        return 1;
    }

    float x0 = -2.0f;
    float x1 = 1.0f;
    float y0 = -1.0f;
    float y1 = 1.0f;
    if (view == 2)
    {
        scaleAndShift(x0, x1, y0, y1, 0.015f, -0.986f, 0.30f);
    }

    std::vector<int> serialOutput(static_cast<std::size_t>(width) * height, 0);
    std::vector<int> threadedOutput(static_cast<std::size_t>(width) * height, 0);

    double minimumSerialSeconds = 1e30;
    for (int repetition = 0; repetition < 5; ++repetition)
    {
        const double start = CycleTimer::currentSeconds();
        mandelbrotSerial(x0, y0, x1, y1, width, height, 0, height, maxIterations, serialOutput.data());
        const double elapsed = CycleTimer::currentSeconds() - start;
        minimumSerialSeconds = std::min(minimumSerialSeconds, elapsed);
    }

    double minimumThreadedSeconds = 1e30;
    for (int repetition = 0; repetition < 5; ++repetition)
    {
        std::fill(threadedOutput.begin(), threadedOutput.end(), 0);
        const double start = CycleTimer::currentSeconds();
        mandelbrotThreadWithOptions(threadCount, x0, y0, x1, y1, width, height,
                                    maxIterations, threadedOutput.data(), schedule, false);
        const double elapsed = CycleTimer::currentSeconds() - start;
        minimumThreadedSeconds = std::min(minimumThreadedSeconds, elapsed);
    }

    const bool outputMatches = verifyResult(serialOutput.data(), threadedOutput.data(), width, height);
    std::printf("view=%d\n", view);
    std::printf("schedule=%s\n", schedule == 0 ? "contiguous" : "cyclic");
    std::printf("threads=%d\n", threadCount);
    std::printf("serial_milliseconds=%.3f\n", minimumSerialSeconds * 1000.0);
    std::printf("threaded_milliseconds=%.3f\n", minimumThreadedSeconds * 1000.0);
    std::printf("speedup=%.3f\n", minimumSerialSeconds / minimumThreadedSeconds);
    std::printf("output_matches_serial=%s\n", outputMatches ? "yes" : "no");

    writePPMImage(serialOutput.data(), width, height, "mandelbrot-serial.ppm", maxIterations);
    writePPMImage(threadedOutput.data(), width, height, "mandelbrot-thread.ppm", maxIterations);

    if (printThreadTimes)
    {
        std::fill(threadedOutput.begin(), threadedOutput.end(), 0);
        mandelbrotThreadWithOptions(threadCount, x0, y0, x1, y1, width, height,
                                    maxIterations, threadedOutput.data(), schedule, true);
        if (!verifyResult(serialOutput.data(), threadedOutput.data(), width, height))
        {
            std::printf("output_matches_serial=no\n");
            return 1;
        }
    }

    return outputMatches ? 0 : 1;
}
