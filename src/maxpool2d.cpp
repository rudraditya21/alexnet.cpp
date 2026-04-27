#include "maxpool2d.h"

#include <limits>
#include <stdexcept>

#include "parallel.h"

MaxPool2D::MaxPool2D(std::size_t kernel_h, std::size_t kernel_w,
                     std::size_t stride_h, std::size_t stride_w,
                     std::size_t pad_h, std::size_t pad_w)
    : kernel_h_(kernel_h),
      kernel_w_(kernel_w),
      stride_h_(stride_h),
      stride_w_(stride_w),
      pad_h_(pad_h),
      pad_w_(pad_w)
{
    if (kernel_h_ == 0 || kernel_w_ == 0)
    {
        throw std::invalid_argument("MaxPool2D kernel sizes must be > 0");
    }
    if (stride_h_ == 0 || stride_w_ == 0)
    {
        throw std::invalid_argument("MaxPool2D stride sizes must be > 0");
    }
}

Tensor MaxPool2D::forward(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NCHW)
    {
        throw std::invalid_argument("MaxPool2D expects input rank 4 (N, C, H, W)");
    }

    const std::size_t n = input.dim(AXIS_N);
    const std::size_t c = input.dim(AXIS_C);
    const std::size_t h = input.dim(AXIS_H);
    const std::size_t w = input.dim(AXIS_W);

    if (h + 2 * pad_h_ < kernel_h_ || w + 2 * pad_w_ < kernel_w_)
    {
        throw std::invalid_argument("MaxPool2D kernel larger than padded input");
    }

    const std::size_t out_h = (h + 2 * pad_h_ - kernel_h_) / stride_h_ + 1;
    const std::size_t out_w = (w + 2 * pad_w_ - kernel_w_) / stride_w_ + 1;

    Tensor output({n, c, out_h, out_w}, 0.0f);
    const float *in_data = input.data();
    float *out_data = output.data();

    ParallelFor(0, n * c, [&](std::size_t idx)
                {
    const std::size_t batch = idx / c;
    const std::size_t channel = idx % c;

    for (std::size_t oh = 0; oh < out_h; ++oh) {
      for (std::size_t ow = 0; ow < out_w; ++ow) {
        float max_value = -std::numeric_limits<float>::infinity();

        for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
          const std::ptrdiff_t ih =
              static_cast<std::ptrdiff_t>(oh * stride_h_ + kh) -
              static_cast<std::ptrdiff_t>(pad_h_);
          if (ih < 0 || ih >= static_cast<std::ptrdiff_t>(h)) {
            continue;
          }
          for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
            const std::ptrdiff_t iw =
                static_cast<std::ptrdiff_t>(ow * stride_w_ + kw) -
                static_cast<std::ptrdiff_t>(pad_w_);
            if (iw < 0 || iw >= static_cast<std::ptrdiff_t>(w)) {
              continue;
            }

            const std::size_t in_idx =
                (((batch * c + channel) * h + static_cast<std::size_t>(ih)) * w) +
                static_cast<std::size_t>(iw);
            if (in_data[in_idx] > max_value) {
              max_value = in_data[in_idx];
            }
          }
        }

        const std::size_t out_idx =
            (((batch * c + channel) * out_h + oh) * out_w) + ow;
        out_data[out_idx] = max_value;
      }
    } });

    return output;
}
