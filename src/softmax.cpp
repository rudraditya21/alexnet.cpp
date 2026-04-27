#include "softmax.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.h"

Tensor Softmax::forward(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NF)
    {
        throw std::invalid_argument("Softmax expects rank 2 input (N, C)");
    }

    const std::size_t n = input.dim(AXIS_N);
    const std::size_t c = input.dim(AXIS_F);
    Tensor output({n, c}, 0.0f);

    const float *in_data = input.data();
    float *out_data = output.data();

    ParallelFor(0, n, [&](std::size_t row)
                {
    const std::size_t offset = row * c;
    float max_logit = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < c; ++i) {
      if (in_data[offset + i] > max_logit) {
        max_logit = in_data[offset + i];
      }
    }

    float sum = 0.0f;
    for (std::size_t i = 0; i < c; ++i) {
      const float e = std::exp(in_data[offset + i] - max_logit);
      out_data[offset + i] = e;
      sum += e;
    }

    for (std::size_t i = 0; i < c; ++i) {
      out_data[offset + i] /= sum;
    } });

    return output;
}
