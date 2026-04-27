#include "lrn.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "parallel.h"

LRN::LRN(std::size_t size, float alpha, float beta, float k)
    : size_(size), alpha_(alpha), beta_(beta), k_(k)
{
    if (size_ == 0 || size_ % 2 == 0)
    {
        throw std::invalid_argument("LRN size must be odd and > 0");
    }
}

Tensor LRN::forward(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NCHW)
    {
        throw std::invalid_argument("LRN expects input rank 4 (N, C, H, W)");
    }

    const std::size_t n = input.dim(AXIS_N);
    const std::size_t c = input.dim(AXIS_C);
    const std::size_t h = input.dim(AXIS_H);
    const std::size_t w = input.dim(AXIS_W);

    Tensor output({n, c, h, w}, 0.0f);
    const float *in_data = input.data();
    float *out_data = output.data();

    const std::size_t half = size_ / 2;

    ParallelFor(0, n * h * w, [&](std::size_t index)
                {
    const std::size_t batch = index / (h * w);
    const std::size_t hw = index % (h * w);
    const std::size_t y = hw / w;
    const std::size_t x = hw % w;

    for (std::size_t channel = 0; channel < c; ++channel) {
      const std::size_t c_start = channel > half ? channel - half : 0;
      const std::size_t c_end = std::min(c - 1, channel + half);

      float sq_sum = 0.0f;
      for (std::size_t ci = c_start; ci <= c_end; ++ci) {
        const std::size_t idx = (((batch * c + ci) * h + y) * w) + x;
        sq_sum += in_data[idx] * in_data[idx];
      }

      const float norm = std::pow(k_ + (alpha_ / static_cast<float>(size_)) * sq_sum,
                                  beta_);
      const std::size_t out_idx = (((batch * c + channel) * h + y) * w) + x;
      out_data[out_idx] = in_data[out_idx] / norm;
    } });

    return output;
}
