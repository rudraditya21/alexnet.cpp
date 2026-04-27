#ifndef SOFTMAX_H_
#define SOFTMAX_H_

#include "tensor.h"

class Softmax
{
public:
    Tensor forward(const Tensor &input) const;
};

#endif // SOFTMAX_H_