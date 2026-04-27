#ifndef TENSOR_H_
#define TENSOR_H_

#include "config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

class Tensor
{
public:
    Tensor() = default;
    explicit Tensor(const std::vector<std::size_t> &shape, float value = 0.0f);

    static Tensor Zeros(const std::vector<std::size_t> &shape);
    static Tensor RandomUniform(const std::vector<std::size_t> &shape, float low, float high, std::uint32_t seed);

    const std::vector<std::size_t> &shape() const { return shape_; }
    std::size_t ndim() const { return shape_.size(); }
    std::size_t dim(std::size_t axis) const;
    std::size_t numel() const { return data_.size(); }

    float *data() { return data_.data(); }
    const float *data() const { return data_.data(); }

    float &operator[](std::size_t idx) { return data_[idx]; }
    const float &operator[](std::size_t idx) const { return data_[idx]; }

    std::size_t offset(const std::vector<std::size_t> &indices) const;
    float &at(const std::vector<std::size_t> &indices);
    const float &at(const std::vector<std::size_t> &indices) const;

    void fill(float value);
    void reshape(const std::vector<std::size_t> &new_shape);

private:
    void RecomputeStrides();

    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
    std::vector<float> data_;
};

std::size_t NumElements(const std::vector<std::size_t> &shape);

#endif // TENSOR_H_