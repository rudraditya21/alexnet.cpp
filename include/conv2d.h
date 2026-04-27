#ifndef CONV2D_H_
#define CONV2D_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "tensor.h"

class Conv2D
{
public:
    Conv2D(std::size_t in_channels, std::size_t out_channels, std::size_t kernel_h, std::size_t kernel_w, std::size_t stride_h, std::size_t stride_w, std::size_t pad_h, std::size_t pad_w, std::size_t groups, bool use_bias, std::uint32_t seed);

    Tensor forward(const Tensor &input) const;

    void set_weights(const Tensor &weights);
    void set_bias(const std::vector<float> &bias);

    const Tensor &weights() const { return weights_; }
    const std::vector<float> &bias() const
    {
        return bias_;
    }

private:
    std::size_t in_channels_;
    std::size_t out_channels_;
    std::size_t kernel_h_;
    std::size_t kernel_w_;
    std::size_t stride_h_;
    std::size_t stride_w_;
    std::size_t pad_h_;
    std::size_t pad_w_;
    std::size_t groups_;
    bool use_bias_;

    Tensor weights_;
    std::vector<float> bias_;
};

#endif // CONV2D_H_
