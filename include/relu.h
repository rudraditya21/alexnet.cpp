#ifndef RELU_H_
#define RELU_H_

#include "tensor.h"

class ReLU
{
public:
    Tensor forward(const Tensor &input) const;
};

#endif // RELU_H_
