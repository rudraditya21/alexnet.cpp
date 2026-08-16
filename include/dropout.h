#ifndef DROPOUT_H_
#define DROPOUT_H_

#include <atomic>
#include <cstdint>

#include "tensor.h"

class Dropout
{
public:
    Dropout(float probability, std::uint32_t seed);

    Tensor forward(const Tensor &input, bool training) const;

private:
    float probability_;
    std::uint32_t seed_;
    mutable std::atomic<std::uint64_t> call_index_;
};

#endif // DROPOUT_H_