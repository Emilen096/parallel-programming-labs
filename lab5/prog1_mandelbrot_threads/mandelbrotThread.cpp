#include <stdio.h>
#include <cstdlib>
#include <thread>

#include "CycleTimer.h"

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
    int schedule;
    double elapsedSeconds;
} WorkerArgs;


extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);


//
// workerThreadStart --
//
// Thread entrypoint.
void workerThreadStart(WorkerArgs * const args) {
    const double startTime = CycleTimer::currentSeconds();
    if (args->schedule == 0)
    {
        // Contiguous rows: with two threads this gives the top and bottom halves.
        const int firstRow = static_cast<int>(args->height) * args->threadId / args->numThreads;
        const int endRow = static_cast<int>(args->height) * (args->threadId + 1) / args->numThreads;
        mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                         static_cast<int>(args->width), static_cast<int>(args->height),
                         firstRow, endRow - firstRow, args->maxIterations, args->output);
    }
    else
    {
        // Cyclic static rows spread expensive and inexpensive work across workers.
        for (int row = args->threadId; row < static_cast<int>(args->height); row += args->numThreads)
        {
            mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                             static_cast<int>(args->width), static_cast<int>(args->height),
                             row, 1, args->maxIterations, args->output);
        }
    }
    args->elapsedSeconds = CycleTimer::currentSeconds() - startTime;
}

//
// MandelbrotThread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
void mandelbrotThreadWithOptions(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[], int schedule, bool printThreadTimes)
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads < 1 || numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: thread count must be between 1 and %d\n", MAX_THREADS);
        std::exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS]{};

    for (int i=0; i<numThreads; i++) {
      
        // TODO FOR CS149 STUDENTS: You may or may not wish to modify
        // the per-thread arguments here.  The code below copies the
        // same arguments for each thread
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].threadId = i;
        args[i].schedule = schedule;
        args[i].elapsedSeconds = 0.0;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i=1; i<numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }
    
    workerThreadStart(&args[0]);

    // join worker threads
    for (int i=1; i<numThreads; i++) {
        workers[i].join();
    }

    if (printThreadTimes)
    {
        for (int i = 0; i < numThreads; ++i)
        {
            printf("thread_%d_seconds=%.9f\n", i, args[i].elapsedSeconds);
        }
    }
}

// Keep the original entry point so the repository's Makefile still builds.
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    mandelbrotThreadWithOptions(numThreads, x0, y0, x1, y1, width, height,
                                maxIterations, output, 0, false);
}

