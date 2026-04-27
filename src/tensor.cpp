#include "tensor.h"

#include <numeric>
#include <random>
#include <stdexcept>

std::size_t Product(const std::vector<std::size_t> &shape)
{
    return std::accumulate(shape.begin(), shape.end(), std::size_t(1), std::multiplies<std::size_t>());
}

Tensor::Tensor(const std::vector<std::size_t> &shape, float value) : shape_(shape), data_(Product(shape), value)
{
    RecomputeStrides();
}

Tensor Tensor::Zeros(const std::vector<std::size_t> &shape)
{
    return Tensor(shape, 0.0f);
}

Tensor Tensor::RandomUniform(const std::vector<std::size_t> &shape, float low, float high, std::uint32_t seed)
{
    Tensor tensor(shape, 0.0f);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(low, high);
    for (float &v : tensor.data_)
    {
        v = dist(gen);
    }
    return tensor;
}

std::size_t Tensor::dim(std::size_t axis) const
{
    if (axis >= shape_.size())
    {
        throw std::out_of_range("Tensor axis out of range");
    }
    return shape_[axis];
}

std::size_t Tensor::offset(const std::vector<std::size_t> &indices) const
{
    if (indices.size() != shape_.size())
    {
        throw std::invalid_argument("Tensor indices rank mismatch");
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        if (indices[i] >= shape_[i])
        {
            throw std::out_of_range("Tensor index out of range");
        }
        off += indices[i] * strides_[i];
    }
    return off;
}

float &Tensor::at(const std::vector<std::size_t> &indices)
{
    return data_[offset(indices)];
}

const float &Tensor ::at(const std::vector<std::size_t> &indices) const
{
    return data_[offset(indices)];
}

void Tensor::fill(float value)
{
    std::fill(data_.begin(), data_.end(), value);
}

void Tensor::reshape(const std::vector<std::size_t> &new_shape)
{
    const std::size_t old_numel = numel();
    const std::size_t new_numel = Product(new_shape);
    if (old_numel != new_numel)
    {
        throw std::invalid_argument("reshape would change tensor size");
    }
    shape_ = new_shape;
    RecomputeStrides();
}

void Tensor::RecomputeStrides()
{
    strides_.assign(shape_.size(), 1);
    if (shape_.empty())
    {
        return;
    }
    for (std::ptrdiff_t i = static_cast<std::ptrdiff_t>(shape_.size()) - 2; i >= 0; --i)
    {
        strides_[i] = strides_[i + 1] * shape_[i + 1];
    }
}

std::size_t NumElements(const std::vector<std::size_t> &shape)
{
    return Product(shape);
}
