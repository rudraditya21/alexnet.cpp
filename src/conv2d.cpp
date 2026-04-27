#include "conv2d.h"

#include <cmath>
#include <random>
#include <stdexcept>

#include "parallel.h"

Conv2D::Conv2D(std::size_t in_channels, std::size_t out_channels,
               std::size_t kernel_h, std::size_t kernel_w,
               std::size_t stride_h, std::size_t stride_w,
               std::size_t pad_h, std::size_t pad_w, std::size_t groups,
               bool use_bias, std::uint32_t seed)
    : in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_h_(kernel_h),
      kernel_w_(kernel_w),
      stride_h_(stride_h),
      stride_w_(stride_w),
      pad_h_(pad_h),
      pad_w_(pad_w),
      groups_(groups),
      use_bias_(use_bias),
      weights_({out_channels, in_channels / groups, kernel_h, kernel_w}, 0.0f),
      bias_(out_channels, 0.0f)
{
    if (groups_ == 0)
    {
        throw std::invalid_argument("groups must be >= 1");
    }
    if (in_channels_ % groups_ != 0 || out_channels_ % groups_ != 0)
    {
        throw std::invalid_argument("channels must be divisible by groups");
    }

    std::mt19937 gen(seed);
    const float fan_in = static_cast<float>((in_channels_ / groups_) * kernel_h_ * kernel_w_);
    const float stddev = std::sqrt(2.0f / fan_in);
    std::normal_distribution<float> dist(0.0f, stddev);
    for (std::size_t i = 0; i < weights_.numel(); ++i)
    {
        weights_[i] = dist(gen);
    }
}

Tensor Conv2D::forward(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NCHW)
    {
        throw std::invalid_argument("Conv2D expects input rank 4 (N, C, H, W)");
    }

    const std::size_t n = input.dim(AXIS_N);
    const std::size_t c = input.dim(AXIS_C);
    const std::size_t h = input.dim(AXIS_H);
    const std::size_t w = input.dim(AXIS_W);

    if (c != in_channels_)
    {
        throw std::invalid_argument("Conv2D input channels mismatch");
    }

    if (h + 2 * pad_h_ < kernel_h_ || w + 2 * pad_w_ < kernel_w_)
    {
        throw std::invalid_argument("Conv2D kernel larger than padded input");
    }

    const std::size_t out_h = (h + 2 * pad_h_ - kernel_h_) / stride_h_ + 1;
    const std::size_t out_w = (w + 2 * pad_w_ - kernel_w_) / stride_w_ + 1;

    Tensor output({n, out_channels_, out_h, out_w}, 0.0f);

    const std::size_t in_per_group = in_channels_ / groups_;
    const std::size_t out_per_group = out_channels_ / groups_;
    const float *in_data = input.data();
    const float *w_data = weights_.data();
    float *out_data = output.data();

    ParallelFor(0, n * out_channels_, [&](std::size_t i)
                {
    const std::size_t batch = i / out_channels_;
    const std::size_t oc = i % out_channels_;
    const std::size_t group = oc / out_per_group;

    const std::size_t ic_begin = group * in_per_group;
    const std::size_t ic_end = ic_begin + in_per_group;

    for (std::size_t oh = 0; oh < out_h; ++oh) {
      for (std::size_t ow = 0; ow < out_w; ++ow) {
        float sum = use_bias_ ? bias_[oc] : 0.0f;

        for (std::size_t ic = ic_begin; ic < ic_end; ++ic) {
          const std::size_t w_ic = ic - ic_begin;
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

              const std::size_t input_idx =
                  (((batch * c + ic) * h + static_cast<std::size_t>(ih)) * w) +
                  static_cast<std::size_t>(iw);
              const std::size_t weight_idx =
                  (((oc * in_per_group + w_ic) * kernel_h_ + kh) * kernel_w_) +
                  kw;
              sum += in_data[input_idx] * w_data[weight_idx];
            }
          }
        }

        const std::size_t out_idx =
            (((batch * out_channels_ + oc) * out_h + oh) * out_w) + ow;
        out_data[out_idx] = sum;
      }
    } });

    return output;
}

void Conv2D::set_weights(const Tensor &weights)
{
    const std::vector<std::size_t> expected = {out_channels_, in_channels_ / groups_,
                                               kernel_h_, kernel_w_};
    if (weights.shape() != expected)
    {
        throw std::invalid_argument("Conv2D weights shape mismatch");
    }
    weights_ = weights;
}

void Conv2D::set_bias(const std::vector<float> &bias)
{
    if (bias.size() != out_channels_)
    {
        throw std::invalid_argument("Conv2D bias shape mismatch");
    }
    bias_ = bias;
}
