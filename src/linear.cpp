#include "linear.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

#include "parallel.h"

Linear::Linear(std::size_t in_features, std::size_t out_features,
               bool use_bias, std::uint32_t seed)
    : in_features_(in_features),
      out_features_(out_features),
      use_bias_(use_bias),
      weights_({out_features, in_features}, 0.0f),
      bias_(out_features, 0.0f)
{
    std::mt19937 gen(seed);
    const float stddev = std::sqrt(2.0f / static_cast<float>(in_features_));
    std::normal_distribution<float> dist(0.0f, stddev);
    for (std::size_t i = 0; i < weights_.numel(); ++i)
    {
        weights_[i] = dist(gen);
    }
}

Tensor Linear::forward(const Tensor &input) const
{
    if (input.ndim() != TENSOR_RANK_NF)
    {
        throw std::invalid_argument("Linear expects rank 2 input (N, F)");
    }
    if (input.dim(AXIS_F) != in_features_)
    {
        throw std::invalid_argument(
            "Linear input feature size mismatch: got " +
            std::to_string(input.dim(AXIS_F)) + ", expected " +
            std::to_string(in_features_));
    }

    const std::size_t n = input.dim(AXIS_N);
    Tensor output({n, out_features_}, 0.0f);

    const float *in_data = input.data();
    const float *w_data = weights_.data();
    float *out_data = output.data();

    ParallelFor(0, n, [&](std::size_t batch)
                {
    const std::size_t in_row_offset = batch * in_features_;
    const std::size_t out_row_offset = batch * out_features_;

    for (std::size_t out_f = 0; out_f < out_features_; ++out_f) {
      float sum = use_bias_ ? bias_[out_f] : 0.0f;
      const std::size_t w_row_offset = out_f * in_features_;

      for (std::size_t in_f = 0; in_f < in_features_; ++in_f) {
        sum += in_data[in_row_offset + in_f] * w_data[w_row_offset + in_f];
      }
      out_data[out_row_offset + out_f] = sum;
    } });

    return output;
}

void Linear::set_weights(const Tensor &weights)
{
    const std::vector<std::size_t> expected = {out_features_, in_features_};
    if (weights.shape() != expected)
    {
        throw std::invalid_argument("Linear weights shape mismatch");
    }
    weights_ = weights;
}

void Linear::set_bias(const std::vector<float> &bias)
{
    if (bias.size() != out_features_)
    {
        throw std::invalid_argument("Linear bias shape mismatch");
    }
    bias_ = bias;
}
