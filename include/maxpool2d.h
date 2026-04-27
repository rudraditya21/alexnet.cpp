#ifndef MAXPOOL2D_H_
#define MAXPOOL2D_H_

#include "tensor.h"

class MaxPool2D
{
public:
    MaxPool2D(std::size_t kernel_h, std::size_t kernel_w, std::size_t stride_h, std::size_t stride_w, std::size_t pad_h, std::size_t pad_w);

    Tensor forward(const Tensor &input) const;

private:
    std::size_t kernel_h_;
    std::size_t kernel_w_;
    std::size_t stride_h_;
    std::size_t stride_w_;
    std::size_t pad_h_;
    std::size_t pad_w_;
};

#endif // MAXPOOL2D_H_