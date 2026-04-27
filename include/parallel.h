#ifndef PARALLEL_H_
#define PARALLEL_H_

#include <cstddef>
#include <functional>

using IndexFunction = std::function<void(std::size_t)>;

std::size_t HardwareThreads();
void ParallelFor(std::size_t begin, std::size_t end, const IndexFunction &fn);

#endif // PARALLEL_H_