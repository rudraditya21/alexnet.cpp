#include "parallel.h"

#include <algorithm>
#include <thread>
#include <vector>

#if ALEXNET_USE_OPENMP
#include <omp.h>
#endif

namespace
{
constexpr std::size_t kMinParallelWork = 1024;

void RunSequential(std::size_t begin, std::size_t end,
                   const IndexFunction &fn)
{
    for (std::size_t i = begin; i < end; ++i)
    {
        fn(i);
    }
}
} // namespace

std::size_t HardwareThreads()
{
#if ALEXNET_USE_OPENMP
    return static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#else
    const std::size_t n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : n;
#endif
}

void ParallelFor(std::size_t begin, std::size_t end, const IndexFunction &fn)
{
    if (end <= begin)
    {
        return;
    }
    const std::size_t total = end - begin;
    const std::size_t thread_count = std::min(HardwareThreads(), total);
    if (thread_count <= 1 || total < kMinParallelWork)
    {
        RunSequential(begin, end, fn);
        return;
    }

#if ALEXNET_USE_OPENMP
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(begin);
         i < static_cast<std::ptrdiff_t>(end); ++i)
    {
        fn(static_cast<std::size_t>(i));
    }
#else
    const std::size_t block = (total + thread_count - 1) / thread_count;
    std::vector<std::thread> workers;
    workers.reserve(thread_count);

    for (std::size_t t = 0; t < thread_count; ++t)
    {
        const std::size_t chunk_begin = begin + t * block;
        if (chunk_begin >= end)
        {
            break;
        }
        const std::size_t chunk_end = std::min(end, chunk_begin + block);
        workers.emplace_back([chunk_begin, chunk_end, &fn]()
                             {
for (std::size_t i = chunk_begin; i < chunk_end; ++i) {
        fn(i);
      } });
    }

    for (auto &worker : workers)
    {
        worker.join();
    }
#endif
}
