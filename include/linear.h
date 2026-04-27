#ifndef LINEAR_H_
#define LINEAR_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tensor.h"

class Linear
{
public:
    Linear(std::size_t in_features, std::size_t out_features, bool use_bias, std::uint32_t seed);

    Tensor forward(const Tensor &input) const;

    void set_weights(const Tensor &weights);
    void set_bias(const std::vector<float> &bias);

private:
    std::size_t in_features_;
    std::size_t out_features_;
    bool use_bias_;

    Tensor weights_;
    std::vector<float> bias_;
};

#endif //  LINEAR_H_