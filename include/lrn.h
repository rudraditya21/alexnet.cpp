#ifndef LRN_H_
#define LRN_H_

#include <cstddef>

#include "tensor.h"

class LRN
{
public:
    LRN(std::size_t size, float alpha, float beta, float k);

    Tensor forward(const Tensor &input) const;

private:
    std::size_t size_;
    float alpha_;
    float beta_;
    float k_;
};

#endif // LRN_H_