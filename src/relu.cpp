#include "relu.h"

#include <algorithm>

#include "parallel.h"

Tensor ReLU::forward(const Tensor &input) const
{
    Tensor output = input;
    float *out = output.data();
    ParallelFor(0, output.numel(), [out](std::size_t i)
                { out[i] = std::max(0.0f, out[i]); });
    return output;
}
