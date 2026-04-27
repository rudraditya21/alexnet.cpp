#include "dropout.h"

#include <random>
#include <stdexcept>

Dropout::Dropout(float probability, std::uint32_t seed)
    : probability_(probability), seed_(seed), call_index_(0)
{
    if (probability_ < 0.0f || probability_ >= 1.0f)
    {
        throw std::invalid_argument("Dropout probability must be in [0, 1)");
    }
}

Tensor Dropout::forward(const Tensor &input, bool training) const
{
    if (!training || probability_ == 0.0f)
    {
        return input;
    }

    Tensor output = input;
    float *out = output.data();

    const std::uint64_t call_id = call_index_.fetch_add(1, std::memory_order_relaxed);
    std::mt19937 gen(static_cast<std::uint32_t>(seed_ + call_id));
    std::bernoulli_distribution keep_dist(1.0 - static_cast<double>(probability_));
    const float scale = 1.0f / (1.0f - probability_);

    for (std::size_t i = 0; i < output.numel(); ++i)
    {
        out[i] = keep_dist(gen) ? out[i] * scale : 0.0f;
    }

    return output;
}
